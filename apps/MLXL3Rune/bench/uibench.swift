// One measured run of a desktop app: launch → first on-screen window, then idle and streaming
// phases measured with proc_pid_rusage (CPU, energy, footprint) and the AGX accumulated GPU time.
//
// usage: uibench --label L --exe PATH --scenario home|chat|long --log FAKE_LOG --out JSON
//                [--env K=V]... [--idle 20] [--width 1280 --height 820] [--background X,Y,W,H]
//
// --background (UI-RUNE-CMP-2): the run never takes the front. The app is launched inactive (an
// .app through NSWorkspace with `activates = false`; a bare binary as is, with RUNE_OPEN_INACTIVE
// passed by the caller), its window is moved onto the display at X,Y,W,H (a virtual display, global
// points), and nothing is clicked or typed: only idle phases are measured. The run fails if the
// window leaves that display, another window covers it, or the app becomes frontmost.
//
// The run is written to --out even when it fails ("ok": false with the reason).

import AppKit
import ApplicationServices
import CoreGraphics
import Darwin
import Foundation

struct Options {
    var label = "", exe = "", scenario = "home", log = "", out = ""
    var env: [String: String] = [:]
    var idle = 20.0, width = 1280.0, height = 820.0
    var background: CGRect? = nil
}

func parse() -> Options {
    var o = Options()
    var it = CommandLine.arguments.dropFirst().makeIterator()
    while let a = it.next() {
        guard let v = it.next() else { fatalError("missing value for \(a)") }
        switch a {
        case "--label": o.label = v
        case "--exe": o.exe = v
        case "--scenario": o.scenario = v
        case "--log": o.log = v
        case "--out": o.out = v
        case "--idle": o.idle = Double(v)!
        case "--width": o.width = Double(v)!
        case "--height": o.height = Double(v)!
        case "--background":
            let n = v.split(separator: ",").compactMap { Double($0) }
            precondition(n.count == 4, "--background X,Y,W,H")
            o.background = CGRect(x: n[0], y: n[1], width: n[2], height: n[3])
        case "--env":
            let kv = v.split(separator: "=", maxSplits: 1).map(String.init)
            o.env[kv[0]] = kv.count > 1 ? kv[1] : ""
        default: fatalError("unknown option \(a)")
        }
    }
    precondition(!o.exe.isEmpty && !o.out.isEmpty && !o.log.isEmpty, "--exe, --log and --out are required")
    return o
}

let timebase: (numer: UInt32, denom: UInt32) = { var t = mach_timebase_info(); mach_timebase_info(&t); return (t.numer, t.denom) }()
func ticksToSeconds(_ t: UInt64) -> Double { Double(t) * Double(timebase.numer) / Double(timebase.denom) / 1e9 }
func now() -> Double { ticksToSeconds(mach_absolute_time()) }

struct Usage {
    var cpu: Double            // user + system seconds
    var energy: Double         // ri_energy_nj, joules
    var footprint: Double      // phys_footprint, MiB
    var intervalMax: Double    // max footprint since the last interval read, MiB
    var instructions: Double
    var gpu: Double            // AGX accumulated GPU time, seconds (ns counter)
}

func rusage(_ pid: pid_t) -> rusage_info_v6? {
    var info = rusage_info_v6()
    let r = withUnsafeMutablePointer(to: &info) { p in
        p.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(pid, RUSAGE_INFO_V6, $0) }
    }
    return r == 0 ? info : nil
}

/// Sum of `accumulatedGPUTime` over every AGX user client the process created.
func gpuTimes() -> [pid_t: Double] {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/sbin/ioreg")
    p.arguments = ["-r", "-c", "AGXDeviceUserClient", "-l", "-d", "1"]
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = FileHandle.nullDevice
    try? p.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    // Each client is one "+-o AGXDeviceUserClient" block; "AppUsage" sorts before "IOUserClientCreator".
    var out: [pid_t: Double] = [:]
    var block = 0.0
    let creator = try! NSRegularExpression(pattern: #""IOUserClientCreator" = "pid (\d+),"#)
    let acc = try! NSRegularExpression(pattern: #""accumulatedGPUTime"=(\d+)"#)
    for line in String(decoding: data, as: UTF8.self).split(separator: "\n") {
        let s = String(line), r = NSRange(s.startIndex..., in: s)
        if s.hasPrefix("+-o") { block = 0; continue }
        for m in acc.matches(in: s, range: r) {
            if let vr = Range(m.range(at: 1), in: s) { block += Double(s[vr])! / 1e9 }
        }
        if let m = creator.firstMatch(in: s, range: r), let pr = Range(m.range(at: 1), in: s), let pid = pid_t(s[pr]) {
            out[pid, default: 0] += block
            block = 0
        }
    }
    return out
}

func usage(_ pid: pid_t, gpu: [pid_t: Double]) -> Usage? {
    guard let i = rusage(pid) else { return nil }
    return Usage(cpu: ticksToSeconds(i.ri_user_time + i.ri_system_time), energy: Double(i.ri_energy_nj) / 1e9,
                 footprint: Double(i.ri_phys_footprint) / 1048576, intervalMax: Double(i.ri_interval_max_phys_footprint) / 1048576,
                 instructions: Double(i.ri_instructions), gpu: gpu[pid] ?? 0)
}

/// Every descendant of `pid` except the fake engine (Python): the app's own helpers (pi, node, …).
func helpers(of pid: pid_t) -> [pid_t: String] {
    var out: [pid_t: String] = [:]
    var queue = [pid]
    while let p = queue.popLast() {
        let n = proc_listchildpids(p, nil, 0)
        guard n > 0 else { continue }
        var kids = [pid_t](repeating: 0, count: Int(n) * 2)
        let got = proc_listchildpids(p, &kids, Int32(kids.count * MemoryLayout<pid_t>.size))
        for k in kids.prefix(Int(max(0, got))) where k > 0 {
            var name = [CChar](repeating: 0, count: 256)
            proc_name(k, &name, 256)
            let s = String(cString: name)
            queue.append(k)
            if !s.lowercased().hasPrefix("python") { out[k] = s }
        }
    }
    return out
}

func helperUsage(_ pids: [pid_t: String], gpu: [pid_t: Double]) -> Usage {
    var u = Usage(cpu: 0, energy: 0, footprint: 0, intervalMax: 0, instructions: 0, gpu: 0)
    for (p, _) in pids {
        guard let i = usage(p, gpu: gpu) else { continue }
        u.cpu += i.cpu; u.energy += i.energy; u.footprint += i.footprint; u.instructions += i.instructions; u.gpu += i.gpu
    }
    return u
}

func windowServerPid() -> pid_t? {
    NSWorkspace.shared.runningApplications.first { $0.bundleIdentifier == "com.apple.WindowServer" }?.processIdentifier
        ?? {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
            p.arguments = ["-x", "WindowServer"]
            let pipe = Pipe(); p.standardOutput = pipe
            try? p.run(); p.waitUntilExit()
            return pid_t(String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                .trimmingCharacters(in: .whitespacesAndNewlines))
        }()
}

/// WindowServer CPU seconds from `ps` (10 ms resolution; WindowServer belongs to another user).
func psCPU(_ pid: pid_t) -> Double? {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/bin/ps")
    p.arguments = ["-o", "cputime=", "-p", String(pid)]
    let pipe = Pipe(); p.standardOutput = pipe
    try? p.run(); p.waitUntilExit()
    let s = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    var total = 0.0
    for part in s.split(separator: ":") { total = total * 60 + (Double(part) ?? .nan) }
    return total.isNaN ? nil : total
}

func window(of pid: pid_t) -> CGRect? {
    guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else { return nil }
    for w in list where (w[kCGWindowOwnerPID as String] as? Int32) == pid && (w[kCGWindowLayer as String] as? Int) == 0 {
        if let b = w[kCGWindowBounds as String] as? NSDictionary, let r = CGRect(dictionaryRepresentation: b), r.width >= 400, r.height >= 300 {
            return r
        }
    }
    return nil
}

func place(_ pid: pid_t, _ o: Options) -> Bool {
    let app = AXUIElementCreateApplication(pid)
    var value: CFTypeRef?
    guard AXUIElementCopyAttributeValue(app, kAXWindowsAttribute as CFString, &value) == .success,
          let windows = value as? [AXUIElement], let w = windows.first else { return false }
    var pos = o.background.map { CGPoint(x: $0.minX + 40, y: $0.minY + 40) } ?? CGPoint(x: 80, y: 60)
    var size = CGSize(width: o.width, height: o.height)
    let okPos = AXUIElementSetAttributeValue(w, kAXPositionAttribute as CFString, AXValueCreate(.cgPoint, &pos)!) == .success
    let okSize = AXUIElementSetAttributeValue(w, kAXSizeAttribute as CFString, AXValueCreate(.cgSize, &size)!) == .success
    return okPos && okSize
}

func pause(_ s: Double) { Thread.sleep(forTimeInterval: s) }

func logEvents(_ path: String) -> [String] {
    guard let s = try? String(contentsOfFile: path, encoding: .utf8) else { return [] }
    return s.split(separator: "\n").map(String.init)
}

/// The front window under `p` belongs to `pid` and the app is frontmost: a real click lands there.
func owns(_ pid: pid_t, _ p: CGPoint) -> Bool {
    guard NSWorkspace.shared.frontmostApplication?.processIdentifier == pid,
          let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else { return false }
    for w in list where (w[kCGWindowLayer as String] as? Int) == 0 {
        guard let b = w[kCGWindowBounds as String] as? NSDictionary, let r = CGRect(dictionaryRepresentation: b), r.contains(p) else { continue }
        return (w[kCGWindowOwnerPID as String] as? Int32) == pid
    }
    return false
}

/// Background runs: the window lies inside `display`, no other window above it overlaps it, and
/// the app is not frontmost (it would then take the user's keyboard).
func uncovered(_ pid: pid_t, _ display: CGRect) -> String? {
    if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { return "the app became frontmost" }
    guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else { return "no window list" }
    var above: [CGRect] = []
    for w in list {   // front to back
        guard let b = w[kCGWindowBounds as String] as? NSDictionary, let r = CGRect(dictionaryRepresentation: b) else { continue }
        let owner = w[kCGWindowOwnerPID as String] as? Int32, layer = w[kCGWindowLayer as String] as? Int ?? 0
        if owner == pid && layer == 0 && r.width >= 400 && r.height >= 300 {
            guard display.contains(r) else { return "the window left the bench display" }
            if let hit = above.first(where: { $0.intersects(r) }) { return "covered by another window at \(hit)" }
            return nil
        }
        if owner != pid && layer >= 0 && layer < 1000 && (w[kCGWindowAlpha as String] as? Double ?? 1) > 0 { above.append(r) }
    }
    return "window not found"
}

func click(_ pid: pid_t, _ p: CGPoint) {
    for type in [CGEventType.leftMouseDown, .leftMouseUp] {
        CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: p, mouseButton: .left)?.post(tap: .cghidEventTap)
        pause(0.05)
    }
}

func type(_ pid: pid_t, _ text: String) {
    for ch in text.utf16 {
        for down in [true, false] {
            let e = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: down)!
            var c = ch
            e.keyboardSetUnicodeString(stringLength: 1, unicodeString: &c)
            e.postToPid(pid)
        }
        pause(0.02)
    }
}

/// ⌘N: a new conversation, which shows the home screen in both apps.
func pressCommandN(_ pid: pid_t) {
    for down in [true, false] {
        let e = CGEvent(keyboardEventSource: nil, virtualKey: 45, keyDown: down)!
        e.flags = .maskCommand
        e.postToPid(pid)
        pause(0.03)
    }
}

func pressReturn(_ pid: pid_t) {
    for down in [true, false] { CGEvent(keyboardEventSource: nil, virtualKey: 36, keyDown: down)!.postToPid(pid) }
}

struct Phase {
    let name: String
    let seconds: Double
    let start: Usage, end: Usage
    let wsCPU: Double?, wsGPU: Double?
    let h0: Usage, h1: Usage, helperNames: [String]
    var json: [String: Any] {
        var j: [String: Any] = [
            "name": name, "seconds": seconds,
            "cpu_s": end.cpu - start.cpu, "cpu_pct": (end.cpu - start.cpu) / seconds * 100,
            "energy_j": end.energy - start.energy, "power_mw": (end.energy - start.energy) / seconds * 1000,
            "gpu_s": end.gpu - start.gpu, "gpu_pct": (end.gpu - start.gpu) / seconds * 100,
            "instructions_g": (end.instructions - start.instructions) / 1e9,
            "footprint_mib_end": end.footprint, "footprint_mib_max": end.intervalMax,
        ]
        j["helpers"] = helperNames.sorted()
        j["helpers_cpu_pct"] = (h1.cpu - h0.cpu) / seconds * 100
        j["helpers_power_mw"] = (h1.energy - h0.energy) / seconds * 1000
        j["helpers_footprint_mib_end"] = h1.footprint
        if let c = wsCPU { j["windowserver_cpu_pct"] = c / seconds * 100 }
        if let g = wsGPU { j["windowserver_gpu_pct"] = g / seconds * 100 }
        return j
    }
}

func measure(_ name: String, _ pid: pid_t, ws: pid_t?, _ body: () -> Double?) -> Phase? {
    let g0 = gpuTimes()
    guard let u0 = usage(pid, gpu: g0) else { return nil }
    let ws0 = ws.flatMap(psCPU), wsg0 = ws.flatMap { g0[$0] }
    let hp = helpers(of: pid)
    let h0 = helperUsage(hp, gpu: g0)
    let t0 = now()
    guard body() != nil else { return nil }
    let t1 = now()
    let g1 = gpuTimes()
    guard let u1 = usage(pid, gpu: g1) else { return nil }
    let ws1 = ws.flatMap(psCPU), wsg1 = ws.flatMap { g1[$0] }
    // A helper started during the phase (pi on the first message) counts from zero.
    let hp1 = helpers(of: pid)
    let h1 = helperUsage(hp1, gpu: g1)
    let hpAll = hp.merging(hp1) { a, _ in a }
    return Phase(name: name, seconds: t1 - t0, start: u0, end: u1,
                 wsCPU: ws0.flatMap { a in ws1.map { $0 - a } }, wsGPU: wsg0.flatMap { a in wsg1.map { $0 - a } },
                 h0: h0, h1: h1, helperNames: Array(Set(hpAll.values)))
}

let o = parse()
var result: [String: Any] = ["label": o.label, "scenario": o.scenario, "exe": o.exe, "ok": false,
                             "started": ISO8601DateFormatter().string(from: Date())]
func finish(_ error: String?) -> Never {
    if let e = error { result["error"] = e } else { result["ok"] = true }
    let data = try! JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
    FileManager.default.createFile(atPath: o.out, contents: data)
    print(String(decoding: data, as: UTF8.self))
    exit(error == nil ? 0 : 1)
}

guard AXIsProcessTrusted() else { finish("accessibility permission missing") }
try? FileManager.default.removeItem(atPath: o.log)

// WindowServer before the app exists: the rest of the screen's own cost, to compare against.
if let ws = windowServerPid() {
    let g0 = gpuTimes(), c0 = psCPU(ws), t0 = now()
    pause(8)
    let g1 = gpuTimes(), c1 = psCPU(ws), dt = now() - t0
    var base: [String: Any] = ["seconds": dt]
    if let a = c0, let b = c1 { base["windowserver_cpu_pct"] = (b - a) / dt * 100 }
    if let a = g0[ws], let b = g1[ws] { base["windowserver_gpu_pct"] = (b - a) / dt * 100 }
    result["baseline"] = base
}

var env = ProcessInfo.processInfo.environment
for (k, v) in o.env { env[k] = v }
env["FAKE_ENGINE_LOG"] = o.log
let proc = Process()
var launched = now()
var pid: pid_t = 0
if o.background != nil, let r = o.exe.range(of: ".app/Contents/MacOS/") {
    // An app bundle, opened without activation: it must not take the user's keyboard.
    let bundle = URL(fileURLWithPath: String(o.exe[..<r.lowerBound]) + ".app")
    let config = NSWorkspace.OpenConfiguration()
    config.activates = false
    config.addsToRecentItems = false
    config.createsNewApplicationInstance = true
    config.environment = env
    let done = DispatchSemaphore(value: 0)
    var failure: Error?
    launched = now()
    NSWorkspace.shared.openApplication(at: bundle, configuration: config) { app, error in
        pid = app?.processIdentifier ?? 0; failure = error; done.signal()
    }
    if done.wait(timeout: .now() + 30) == .timedOut || pid == 0 { finish("launch failed: \(String(describing: failure))") }
} else {
    proc.executableURL = URL(fileURLWithPath: o.exe)
    proc.environment = env
    proc.standardOutput = FileHandle.nullDevice
    proc.standardError = FileHandle.nullDevice
    launched = now()
    do { try proc.run() } catch { finish("launch failed: \(error)") }
    pid = proc.processIdentifier
}
func alive() -> Bool {
    if proc.processIdentifier == pid { return proc.isRunning }
    return kill(pid, 0) == 0
}
func stop() {
    kill(pid, SIGTERM)
    let deadline = now() + 5
    while alive() && now() < deadline { pause(0.05) }
    if alive() { kill(pid, SIGKILL); result["killed"] = true }
}

var frame: CGRect?
while now() - launched < 30 {
    if let r = window(of: pid) { frame = r; break }
    if !alive() { finish("exited before a window") }
    pause(0.005)
}
guard frame != nil else { stop(); finish("no window in 30 s") }
result["launch_to_window_s"] = now() - launched
if let i = rusage(pid) { result["footprint_mib_at_window"] = Double(i.ri_phys_footprint) / 1048576 }

if o.background == nil { NSRunningApplication(processIdentifier: pid)?.activate(); pause(0.3) }
result["placed"] = place(pid, o)
pause(1.0)
// Activation (UI-RUNE-FIX F4): an app that was never clicked may stay inactive, and SwiftUI then
// stills its home texture. Click an empty spot above the home title (no control there in either
// app), guarded: never into another app.
var neutral: CGPoint? = nil
if o.background == nil, let r = window(of: pid) {
    let p = CGPoint(x: r.minX + 232 + (r.width - 232) / 2, y: r.minY + 140)
    guard owns(pid, p) else { stop(); finish("the window was not frontmost for activation") }
    click(pid, p)
    neutral = p
}
result["activated"] = neutral != nil
// The SwiftUI app reopens the last conversation; ⌘N puts both apps on their home screen.
if o.scenario == "home" && o.background == nil { pause(0.5); pressCommandN(pid) }
pause(4.7)   // the engine loads (0.3 s), the history settles, launch work ends
guard alive() else { finish("exited during settle") }
if let d = o.background, let why = uncovered(pid, d) { stop(); finish("before idle: \(why)") }
let ready = logEvents(o.log).contains { $0.contains("\"bridge\"") || $0.contains("\"serve\"") }
result["engine_ready"] = ready
if let r = window(of: pid) { result["window"] = [r.origin.x, r.origin.y, r.width, r.height] }
let ws = windowServerPid()

var phases: [[String: Any]] = []
guard let idle = measure("idle", pid, ws: ws, { pause(o.idle); return alive() ? 0 : nil }) else { stop(); finish("idle phase failed") }
phases.append(idle.json)
// Still the active app at the end of the idle phase, or the phase is not comparable.
if let p = neutral, !owns(pid, p) { result["phases"] = phases; stop(); finish("lost the front during idle") }
if let d = o.background, let why = uncovered(pid, d) { result["phases"] = phases; stop(); finish("after idle: \(why)") }

if o.scenario == "chat" && o.background == nil {
    guard ready else { result["phases"] = phases; stop(); finish("engine never ready") }
    guard let r = window(of: pid) else { stop(); finish("window gone") }
    NSRunningApplication(processIdentifier: pid)?.activate()
    pause(0.3)
    // The composer sits at the bottom of the workspace (right of a 232 pt sidebar) in both apps.
    let target = CGPoint(x: r.minX + 232 + (r.width - 232) / 2, y: r.maxY - 82)
    // Never click into another app: the run fails instead.
    guard owns(pid, target) else { result["phases"] = phases; stop(); finish("the window was not frontmost at the composer") }
    click(pid, target)
    pause(0.3)
    type(pid, "Write the summary for the team.")
    pause(0.3)
    let before = logEvents(o.log).filter { $0.contains("\"generate\"") }.count
    var started = 0.0, done = 0.0
    let stream = measure("stream", pid, ws: ws) {
        pressReturn(pid)
        started = now()
        while now() - started < 60 {
            let ev = logEvents(o.log)
            if ev.filter({ $0.contains("\"generate\"") }).count > before, ev.contains(where: { $0.contains("\"complete\"") }) {
                done = now(); break
            }
            if !alive() { return nil }
            pause(0.02)
        }
        if done == 0 { return nil }
        pause(1.0)   // the last flush and the final layout
        return 0
    }
    guard let stream else {
        result["phases"] = phases
        let n = logEvents(o.log).filter { $0.contains("\"generate\"") }.count
        stop(); finish(n > before ? "reply did not complete in 60 s" : "the message never reached the engine")
    }
    result["return_to_complete_s"] = done - started
    phases.append(stream.json)
    // Idle again after the reply: a finished conversation must go back to rest.
    if let after = measure("after", pid, ws: ws, { pause(10); return alive() ? 0 : nil }) { phases.append(after.json) }
}

result["phases"] = phases
stop()
finish(nil)
