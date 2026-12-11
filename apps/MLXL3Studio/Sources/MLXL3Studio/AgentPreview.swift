import AppKit
import WebKit

/// AGENT-2026-12-04-LOGS-FIXES F6: the Agent's `preview` tool. A helper process
/// (`--agent-preview <root> <file> <steps JSON> <budget seconds> <net|offline>`) loads one HTML
/// file of the task with the app's own preview (`HTMLPreview.makeWebView`: files of the task
/// only, the dependency CDNs only, and those only with Internet), in a window off every screen,
/// plays the steps (`AgentPreviewSteps`: waits, keys, clicks, text, snapshots), then prints one
/// JSON line: what went wrong (console errors, uncaught exceptions, resources that did not
/// load), whether animation frames ran, the visible text, and each snapshot described by
/// `AgentImage`. The model reads no image; this is its view.
@MainActor
enum AgentPreview {
  static let size = NSSize(width: 960, height: 640)

  /// Installed before the page's scripts: keeps errors, warnings, failed resources and the
  /// number of animation frames in `window.__mlxl3Preview`.
  static let startScript = #"""
    (() => {
      if (window.__mlxl3Preview) return;
      const log = window.__mlxl3Preview = { messages: [], errors: [], failed: [], frames: 0, storage: [], own: 0, uncaughtStorage: 0 };
      const keep = (list, text) => { if (list.length < 30) list.push(String(text).slice(0, 400)); };
      const show = (value) => {
        if (value instanceof Error) return value.stack || value.message;
        if (typeof value === "object" && value !== null) { try { return JSON.stringify(value); } catch (_) {} }
        return String(value);
      };
      for (const level of ["error", "warn"]) {
        const original = console[level];
        console[level] = function (...values) {
          keep(log.messages, level + ": " + values.map(show).join(" "));
          return original.apply(this, values);
        };
      }
      const place = (name) => String(name || "").replace(/^mlxl3-preview:\/\/document\//, "");
      addEventListener("error", (event) => {
        const target = event.target;
        if (target && target !== window && (target.src || target.href)) {
          keep(log.failed, (target.tagName || "").toLowerCase() + " " + place(target.src || target.href));
        } else if (log.own > 0 && event.message === "Script error.") {
          // Thrown by the storage stand-ins below (kept in `storage`) and not caught.
          log.own -= 1;
          log.uncaughtStorage += 1;
        } else {
          keep(log.errors, (event.message || "error") + (event.filename ? " at " + place(event.filename) + ":" + event.lineno + ":" + event.colno : ""));
        }
      }, true);
      addEventListener("unhandledrejection", (event) => {
        const reason = event.reason;
        keep(log.errors, "unhandled rejection: " + (reason && (reason.stack || reason.message) || String(reason)));
      });
      // The page keeps its origin here (`HTMLPreview.sameOriginPolicy`) for readable errors;
      // storage still fails as in the app's sandboxed preview, where the user opens the page.
      for (const name of ["localStorage", "sessionStorage", "indexedDB"]) {
        try {
          Object.defineProperty(window, name, { configurable: true, get() {
            const where = (new Error().stack || "").split("\n").slice(1).find((line) => line.includes("mlxl3-preview:"));
            keep(log.storage, name + (where ? " at " + place(where.replace(/^.*@/, "")) : ""));
            log.own += 1;
            throw new DOMException("The operation is insecure.", "SecurityError");
          } });
        } catch (_) {}
      }
      const frame = window.requestAnimationFrame.bind(window);
      window.requestAnimationFrame = (callback) => frame((time) => { log.frames += 1; callback(time); });
    })();
    """#

  static let reportScript = #"""
    (() => {
      const log = window.__mlxl3Preview || { messages: [], errors: [], failed: [], frames: -1 };
      const text = document.body ? document.body.innerText.replace(/\s+/g, " ").trim() : "";
      return JSON.stringify({
        title: document.title, state: document.readyState, visibility: document.visibilityState,
        messages: log.messages, errors: log.errors, failed: log.failed, frames: log.frames,
        storage: log.storage || [], uncaughtStorage: log.uncaughtStorage || 0,
        canvases: Array.from(document.querySelectorAll("canvas")).slice(0, 8).map((c) => c.width + "×" + c.height),
        elements: document.getElementsByTagName("*").length, text: text.slice(0, 600),
      });
    })()
    """#

  /// Keys go down or up together on the focused element (the body when nothing has focus),
  /// so they reach listeners on the element, the document and the window.
  static let keysScript = #"""
    const target = document.activeElement || document.body || document.documentElement;
    const has = (name) => keys.some((k) => k.key === name);
    const down = phase === "keydown";
    const flags = { shiftKey: down && has("Shift"), ctrlKey: down && has("Control"), altKey: down && has("Alt"), metaKey: down && has("Meta") };
    for (const k of keys) {
      const event = new KeyboardEvent(phase, { key: k.key, code: k.code, bubbles: true, cancelable: true, composed: true, ...flags });
      Object.defineProperty(event, "keyCode", { get: () => k.keyCode });
      Object.defineProperty(event, "which", { get: () => k.keyCode });
      target.dispatchEvent(event);
    }
    return target === document.body ? "the page" : target.tagName.toLowerCase() + (target.id ? "#" + target.id : "");
    """#

  /// Each character: keydown, keypress, the text itself in a field that takes it, keyup.
  static let typeScript = #"""
    const target = document.activeElement || document.body || document.documentElement;
    const editable = target.isContentEditable || target.tagName === "TEXTAREA" ||
      (target.tagName === "INPUT" && !["checkbox", "radio", "button", "submit", "range", "color", "file"].includes(target.type));
    const code = (c) => /[a-z]/i.test(c) ? "Key" + c.toUpperCase() : /[0-9]/.test(c) ? "Digit" + c : c === " " ? "Space" : "";
    const keyCode = (c) => /[a-z]/i.test(c) ? c.toUpperCase().charCodeAt(0) : /[0-9 ]/.test(c) ? c.charCodeAt(0) : 0;
    for (const c of Array.from(text)) {
      const send = (phase) => {
        const value = phase === "keypress" ? c.charCodeAt(0) : keyCode(c);
        const event = new KeyboardEvent(phase, { key: c, code: code(c), bubbles: true, cancelable: true, composed: true });
        Object.defineProperty(event, "keyCode", { get: () => value });
        Object.defineProperty(event, "which", { get: () => value });
        return target.dispatchEvent(event);
      };
      const go = send("keydown");
      send("keypress");
      if (go && editable) document.execCommand("insertText", false, c);
      send("keyup");
    }
    return (editable ? "into " : "on ") + (target === document.body ? "the page" : target.tagName.toLowerCase() + (target.id ? "#" + target.id : ""));
    """#

  /// A click at a point, or at the centre of the first element a selector matches.
  static let clickScript = #"""
    let element;
    if (selector !== null) {
      try { element = document.querySelector(selector); } catch (_) { return "nothing: invalid selector"; }
      if (!element) return "nothing: no element matches";
      const box = element.getBoundingClientRect();
      x = box.left + box.width / 2; y = box.top + box.height / 2;
    } else {
      element = document.elementFromPoint(x, y);
      if (!element) return "nothing: no element there";
    }
    const base = { bubbles: true, cancelable: true, composed: true, view: window, clientX: x, clientY: y, screenX: x, screenY: y, button: 0 };
    const pointer = { ...base, pointerId: 1, pointerType: "mouse", isPrimary: true };
    element.dispatchEvent(new PointerEvent("pointermove", { ...pointer, buttons: 0 }));
    element.dispatchEvent(new MouseEvent("mousemove", { ...base, buttons: 0 }));
    element.dispatchEvent(new PointerEvent("pointerdown", { ...pointer, buttons: 1 }));
    element.dispatchEvent(new MouseEvent("mousedown", { ...base, buttons: 1 }));
    if (typeof element.focus === "function") element.focus();
    element.dispatchEvent(new PointerEvent("pointerup", { ...pointer, buttons: 0 }));
    element.dispatchEvent(new MouseEvent("mouseup", { ...base, buttons: 0 }));
    element.dispatchEvent(new MouseEvent("click", { ...base, buttons: 0 }));
    return element.tagName.toLowerCase() + (element.id ? "#" + element.id : "") + " at (" + Math.round(x) + ", " + Math.round(y) + ")";
    """#

  /// The helper's entry point: never returns.
  nonisolated static func mode(arguments: [String]) -> Never {
    guard arguments.count == 7,
      let steps = (try? JSONSerialization.jsonObject(with: Data(arguments[4].utf8))) as? [[String: Any]],
      steps.count <= AgentPreviewSteps.maximumSteps + 2,
      let budget = Double(arguments[5]), budget.isFinite, budget > 0, budget <= AgentJavaScript.longestWall
    else { finish(["ok": false, "error": "invalid preview arguments"]) }
    let root = URL(fileURLWithPath: arguments[2], isDirectory: true)
    let file = arguments[3], network = arguments[6] == "net"
    let deadline = ProcessInfo.processInfo.systemUptime + budget
    nonisolated(unsafe) let unsafeSteps = steps
    MainActor.assumeIsolated {
      let application = NSApplication.shared
      application.setActivationPolicy(.prohibited)
      // A page that never settles still gets an answer before the kernel gives up on it.
      DispatchQueue.main.asyncAfter(deadline: .now() + max(0.5, budget - 0.3)) {
        finish(["ok": false, "error": "the page did not answer in time"])
      }
      Task { @MainActor in
        do {
          let value = try await report(
            root: root, file: file, steps: unsafeSteps, deadline: deadline, network: network)
          finish(["ok": true, "value": value])
        } catch {
          finish(["ok": false, "error": "preview failed: \(error.localizedDescription)"])
        }
      }
      application.run()
    }
    exit(1)
  }

  /// AGENT-2026-12-05-MINECRAFT-FIXES: `--agent-screenshot <root> <file> <steps JSON or ""> <wait or "">
  /// <picture folder>`, run by pi's `screenshot` tool for a model that reads images. Same page,
  /// window and steps as `preview` (the steps are checked here), with Internet; each snapshot is
  /// also written to the folder as `snapshot-N.png` (960×640) and the reply lists them in
  /// `pictures`. The report names the pictures instead of drawing them in text.
  nonisolated static func screenshotMode(arguments: [String]) -> Never {
    guard arguments.count == 7 else { finish(["ok": false, "error": "invalid screenshot arguments"]) }
    let root = URL(fileURLWithPath: arguments[2], isDirectory: true)
    let file = arguments[3], pictures = URL(fileURLWithPath: arguments[6], isDirectory: true)
    let steps: [[String: Any]]
    do {
      steps = try AgentPreviewSteps.parse(
        arguments[4].isEmpty ? nil : arguments[4], wait: arguments[5].isEmpty ? nil : AgentPreviewSteps.number(arguments[5]),
        defaultWait: screenshotWait)
    } catch let error as AgentPreviewSteps.Invalid {
      finish(["ok": false, "error": error.text])
    } catch { finish(["ok": false, "error": "the steps are invalid"]) }
    // Loading (6 s at most), the steps, then the report.
    let budget = AgentPreviewSteps.duration(steps) + 9
    guard budget <= screenshotLongest else {
      finish(["ok": false, "error": "these steps last about \(AgentPreviewSteps.text(budget - 9)) s; keep them under \(Int(screenshotLongest - 9)) s"])
    }
    let deadline = ProcessInfo.processInfo.systemUptime + budget
    nonisolated(unsafe) let unsafeSteps = steps
    MainActor.assumeIsolated {
      let application = NSApplication.shared
      application.setActivationPolicy(.prohibited)
      DispatchQueue.main.asyncAfter(deadline: .now() + budget + 1) {
        finish(["ok": false, "error": "the page did not answer in time"])
      }
      Task { @MainActor in
        do {
          var files: [String] = []
          let value = try await report(
            root: root, file: file, steps: unsafeSteps, deadline: deadline, network: true, pictures: pictures, written: &files)
          finish(["ok": true, "value": value, "pictures": files])
        } catch {
          finish(["ok": false, "error": "screenshot failed: \(error.localizedDescription)"])
        }
      }
      application.run()
    }
    exit(1)
  }

  /// Seconds a screenshot waits after loading when it has no steps, and the longest call.
  nonisolated static let screenshotWait = 1.5
  nonisolated static let screenshotLongest = 60.0

  nonisolated static func finish(_ reply: [String: Any]) -> Never {
    if let data = try? JSONSerialization.data(withJSONObject: reply) {
      FileHandle.standardOutput.write(data + Data("\n".utf8))
    }
    exit(0)
  }

  struct Snapshot {
    let label: String
    let seconds: Double
    let frames: Int
    let picture: AgentImage.Pixels?
    var file: String? = nil
  }

  static func report(
    root: URL, file: String, steps: [[String: Any]], deadline: Double, network: Bool
  ) async throws -> String {
    var none: [String] = []
    return try await report(root: root, file: file, steps: steps, deadline: deadline, network: network, pictures: nil, written: &none)
  }

  /// `pictures`: a folder each snapshot is also written to as a PNG (paths in `written`).
  static func report(
    root: URL, file: String, steps: [[String: Any]], deadline: Double, network: Bool, pictures: URL?,
    written: inout [String]
  ) async throws -> String {
    func now() -> Double { ProcessInfo.processInfo.systemUptime }
    let workspace = try AgentSandbox.canonicalRoot(root)
    let url = workspace.appendingPathComponent(file)
    let source = try HTMLPreview.source(at: url, in: workspace)
    let view = try await HTMLPreview.makeWebView(
      source: source, workspace: workspace, file: url, remote: network, startScript: startScript, sameOrigin: true)
    view.frame = NSRect(origin: .zero, size: size)
    // Off every screen, yet ordered in, so the page counts as shown: a hidden page gets no
    // animation frames, and most canvas scenes draw only in them.
    let window = NSWindow(
      contentRect: NSRect(origin: NSPoint(x: -40_000, y: -40_000), size: size), styleMask: [.borderless],
      backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    window.ignoresMouseEvents = true
    window.contentView = view
    let occlusion = NSSelectorFromString("_setWindowOcclusionDetectionEnabled:")
    if view.responds(to: occlusion) { view.perform(occlusion, with: false) }
    window.orderFrontRegardless()
    defer { window.orderOut(nil) }
    // Loaded, or given up when the steps would not fit any more (6 s at most).
    let needed = AgentPreviewSteps.duration(steps)
    let loadEnd = now() + min(6, max(0.5, deadline - now() - needed - 1.5))
    var loaded = false
    while now() < loadEnd {
      if (try? await view.evaluateJavaScript("document.readyState")) as? String == "complete" {
        loaded = true
        break
      }
      try await Task.sleep(nanoseconds: 100_000_000)
    }
    let start = now()
    var log: [String] = [], snapshots: [Snapshot] = []
    func pause(_ seconds: Double) async throws {
      if seconds > 0 { try await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000)) }
    }
    func stamp() -> String { "[" + AgentPreviewSteps.text(now() - start) + " s] " }
    func keys(_ list: Any?, _ phase: String) async -> String {
      let answer = try? await view.callAsyncJavaScript(
        keysScript, arguments: ["keys": list ?? [Any](), "phase": phase], contentWorld: .page)
      return answer as? String ?? "the page"
    }
    for (index, step) in steps.enumerated() {
      let op = step["op"] as? String ?? ""
      // 1 s kept for the report and a last picture.
      if op != "snapshot" && now() + AgentPreviewSteps.duration([step]) > deadline - 1 {
        log.append(stamp() + "no time left: steps \(index + 1)–\(steps.count) were skipped")
        break
      }
      switch op {
      case "wait":
        try await pause(AgentPreviewSteps.number(step["seconds"]) ?? 0)
        log.append(stamp() + AgentPreviewSteps.describe(step))
      case "press":
        var target = "the page"
        for key in step["keys"] as? [Any] ?? [] {
          target = await keys([key], "keydown")
          try await pause(AgentPreviewSteps.tapSeconds)
          _ = await keys([key], "keyup")
        }
        log.append(stamp() + AgentPreviewSteps.describe(step) + " on " + target)
      case "hold":
        let target = await keys(step["keys"], "keydown")
        try await pause(AgentPreviewSteps.number(step["seconds"]) ?? 0)
        _ = await keys(step["keys"], "keyup")
        log.append(stamp() + AgentPreviewSteps.describe(step) + " on " + target)
      case "click":
        let answer = try? await view.callAsyncJavaScript(
          clickScript,
          arguments: [
            "x": AgentPreviewSteps.number(step["x"]) ?? 0, "y": AgentPreviewSteps.number(step["y"]) ?? 0,
            "selector": step["selector"] as? String ?? NSNull(),
          ], contentWorld: .page)
        try await pause(AgentPreviewSteps.clickSeconds)
        log.append(stamp() + AgentPreviewSteps.describe(step) + " → " + (answer as? String ?? "nothing"))
      case "type":
        let answer = try? await view.callAsyncJavaScript(
          typeScript, arguments: ["text": step["text"] as? String ?? ""], contentWorld: .page)
        log.append(stamp() + AgentPreviewSteps.describe(step) + " " + (answer as? String ?? ""))
      case "snapshot":
        guard now() < deadline - 0.4 else {
          log.append(stamp() + "no time left for the snapshot")
          continue
        }
        let frames =
          (try? await view.evaluateJavaScript("window.__mlxl3Preview ? window.__mlxl3Preview.frames : -1")) as? Int ?? -1
        let picture = try? await snapshot(view)
        var saved: String?
        if let pictures {
          let target = pictures.appendingPathComponent("snapshot-\(snapshots.count + 1).png")
          if (try? await savePNG(view, to: target)) != nil {
            saved = target.path
            written.append(target.path)
          }
        }
        snapshots.append(
          Snapshot(
            label: step["label"] as? String ?? "", seconds: now() - start, frames: frames, picture: picture, file: saved))
        log.append(stamp() + "snapshot \(snapshots.count)")
      default: break
      }
    }
    let raw = (try? await view.evaluateJavaScript(reportScript)) as? String ?? "{}"
    let page = (try? JSONSerialization.jsonObject(with: Data(raw.utf8))) as? [String: Any] ?? [:]
    // A plain preview (a wait, then the picture) needs no step list.
    let played = steps.contains { !["wait", "snapshot"].contains($0["op"] as? String ?? "") } || steps.count > 2
    return describe(page: page, snapshots: snapshots, log: played ? log : [], file: file, loaded: loaded, network: network)
  }

  static func snapshot(_ view: WKWebView) async throws -> AgentImage.Pixels? {
    let image = try await view.takeSnapshot(configuration: nil)
    guard let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return nil }
    return AgentImage.scaled(cgImage)
  }

  /// The page as a 960×640 PNG at `url`, whatever the screen's scale.
  static func savePNG(_ view: WKWebView, to url: URL) async throws {
    let image = try await view.takeSnapshot(configuration: nil)
    guard let source = image.cgImage(forProposedRect: nil, context: nil, hints: nil),
      let context = CGContext(
        data: nil, width: Int(size.width), height: Int(size.height), bitsPerComponent: 8, bytesPerRow: 0,
        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { throw CocoaError(.fileWriteUnknown) }
    context.interpolationQuality = .high
    context.draw(source, in: CGRect(origin: .zero, size: size))
    guard let scaled = context.makeImage(),
      let data = NSBitmapImageRep(cgImage: scaled).representation(using: .png, properties: [:])
    else { throw CocoaError(.fileWriteUnknown) }
    try data.write(to: url, options: .atomic)
  }

  /// The text the model reads.
  static func describe(
    page: [String: Any], snapshots: [Snapshot], log: [String], file: String, loaded: Bool, network: Bool
  ) -> String {
    func list(_ key: String) -> [String] { page[key] as? [String] ?? [] }
    let errors = list("errors"), messages = list("messages"), failed = list("failed")
    var lines = [
      "Preview of \(file) in a \(Int(size.width))×\(Int(size.height)) window: "
        + "title \"\(page["title"] as? String ?? "")\", \(page["elements"] as? Int ?? 0) elements"
        + ((page["canvases"] as? [String]).map { $0.isEmpty ? "" : ", canvas \($0.joined(separator: ", "))" } ?? "") + "."
        + (loaded ? "" : " The page had not finished loading when the steps began.")
    ]
    if !log.isEmpty { lines.append("Steps (time since the page loaded):\n" + log.map { "- " + $0 }.joined(separator: "\n")) }
    let storage = list("storage"), uncaughtStorage = page["uncaughtStorage"] as? Int ?? 0
    if errors.isEmpty && messages.filter({ $0.hasPrefix("error:") }).isEmpty && failed.isEmpty && uncaughtStorage == 0 {
      lines.append("No JavaScript error.")
    }
    if !errors.isEmpty { lines.append("Uncaught errors:\n" + errors.map { "- " + $0 }.joined(separator: "\n")) }
    if !storage.isEmpty {
      lines.append(
        "Storage is unavailable in the Trellis preview (the page is sandboxed): each access throws SecurityError"
          + (uncaughtStorage == 0
            ? ", and every access was caught"
            : uncaughtStorage == 1
              ? ", and 1 was not caught, which stops the script that made it"
              : ", and \(uncaughtStorage) were not caught, which stops the scripts that made them")
          + ":\n" + storage.map { "- " + $0 }.joined(separator: "\n"))
    }
    if !messages.isEmpty { lines.append("Console:\n" + messages.map { "- " + $0 }.joined(separator: "\n")) }
    if !failed.isEmpty {
      lines.append(
        "Resources that did not load:\n" + failed.map { "- " + $0 }.joined(separator: "\n")
          + (network ? "" : "\n(Internet is off for this task: remote scripts are blocked.)"))
    }
    let frames = page["frames"] as? Int ?? 0
    if (page["canvases"] as? [String])?.isEmpty == false || frames > 0 {
      lines.append(
        frames > 0 ? "\(frames) animation frames ran." : "No animation frame ran: a scene drawn in requestAnimationFrame shows nothing.")
    }
    if let text = page["text"] as? String, !text.isEmpty { lines.append("Visible text at the end: " + text) }
    // One picture: the full grid; several: narrower grids, each compared with the one before.
    let columns = snapshots.count > 1 ? 32 : 48
    for (index, shot) in snapshots.enumerated() {
      var title = snapshots.count > 1 ? "Snapshot \(index + 1)" + (shot.label.isEmpty ? "" : " \"\(shot.label)\"") : "Rendered page"
      title += " at \(AgentPreviewSteps.text(shot.seconds)) s"
      if shot.frames >= 0 { title += ", \(shot.frames) frames so far" }
      if index > 0, let share = AgentImage.change(snapshots[index - 1].picture, shot.picture) {
        title +=
          share == 0
          ? "; nothing changed since the previous snapshot"
          : "; \(max(1, Int((share * 100).rounded())))% of the picture changed since the previous snapshot"
      }
      if shot.file != nil {
        let number = snapshots[...index].filter { $0.file != nil }.count
        lines.append(title + ": image \(number) below.")
      } else if let picture = shot.picture {
        lines.append(title + ":\n" + AgentImage.describe(picture, size: (Int(size.width), Int(size.height)), columns: columns))
      } else {
        lines.append(title + ": the page could not be captured.")
      }
    }
    if snapshots.isEmpty { lines.append("No snapshot was taken.") }
    return lines.joined(separator: "\n")
  }
}
