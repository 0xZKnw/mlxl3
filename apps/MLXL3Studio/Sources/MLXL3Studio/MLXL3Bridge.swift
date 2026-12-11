import Darwin
@preconcurrency import Foundation
import Synchronization

enum MLXL3BridgeError: LocalizedError {
    case executableNotFound
    case commandFailed(String)
    case invalidResponse

    var errorDescription: String? {
        switch self {
        case .executableNotFound:
            L("Runtime Trellis introuvable. Réinstalle Trellis Desktop depuis le DMG.", "Trellis runtime not found. Reinstall Trellis Desktop from the DMG.")
        case let .commandFailed(message):
            message
        case .invalidResponse:
            L("La commande mlxl3 a renvoyé une réponse illisible.", "The mlxl3 command returned an unreadable response.")
        }
    }
}

enum QwenRuntimeProfile: String, CaseIterable, Sendable {
    case reference, optimized
    static let preferenceKey = "studio.nativeQwenProfile"
    static let environmentKey = "MLXL3_NATIVE_QWEN_PROFILE"

    static func requested(_ value: String?) -> Self { Self(rawValue: value ?? "") ?? .reference }

    static func environment(_ original: [String: String], requested value: String?) -> [String: String] {
        var environment = original
        // Preserve explicit process-level profile and every individual engine override.
        if environment[environmentKey] == nil { environment[environmentKey] = requested(value).rawValue }
        return environment
    }
}

enum CLIResolver {
    static func executable(
        appVersion: String = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "1.2.0",
        managedRoot: URL = EngineRuntimeStore.root
    ) -> URL? {
        let environment = ProcessInfo.processInfo.environment
        var candidates: [String] = []
        if let override = environment["MLXL3_EXECUTABLE"], !override.isEmpty {
            candidates.append((override as NSString).expandingTildeInPath)
        }

        if let managed = EngineRuntimeStore.resolve(appVersion: appVersion, root: managedRoot) {
            candidates.append(managed.path)
        }

        if let resources = Bundle.main.resourceURL {
            candidates.append(resources.appending(path: "runtime/mlxl3").path)
        }

        var sourceProbe = URL(fileURLWithPath: #filePath)
        for _ in 0..<8 {
            sourceProbe.deleteLastPathComponent()
            candidates.append(sourceProbe.appending(path: "target/release/mlxl3-rs").path)
            candidates.append(sourceProbe.appending(path: "target/debug/mlxl3-rs").path)
        }
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0) }
            .map { URL(fileURLWithPath: $0) }
    }

    static func workingDirectory(for executable: URL) -> URL {
        let bin = executable.deletingLastPathComponent()
        let environment = bin.deletingLastPathComponent()
        if environment.lastPathComponent == ".venv" {
            return environment.deletingLastPathComponent()
        }
        return FileManager.default.homeDirectoryForCurrentUser
    }
}

private struct PendingDelta {
    let generationID: UUID
    let requestID: String?
    let phase: String?
    var text: String
}

final class MLXL3Bridge: @unchecked Sendable {
    private let runtimeRoot: URL
    private let appVersion: String

    init(runtimeRoot: URL = EngineRuntimeStore.root,
         appVersion: String = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "1.2.0") {
        self.runtimeRoot = runtimeRoot
        self.appVersion = appVersion
    }

    var onEvent: (@MainActor (BridgeEvent) -> Void)?
    var onExit: (@MainActor (String?) -> Void)?
    var onRuntimeFallback: (@MainActor () -> Void)?

    private let ioQueue = DispatchQueue(label: "com.mlxl3.studio.bridge.io")
    private var process: Process?
    private var inputPipe: Pipe?
    private var outputBuffer = Data()
    // A single JSON frame can contain a large tool result, but a broken engine
    // must not retain an unlimited unterminated frame in the Desktop process.
    private static let maximumOutputFrameBytes = 8_000_000
    private var outputFailed = false
    private var stderrBuffer = Data()
    private var pendingDelta: PendingDelta?
    private var receivedReady = false
    private var protocolMismatch = false
    private var deltaFlushWorkItem: DispatchWorkItem?
    private let displayFlushInterval = 0.05
    private let generationID = Mutex(UUID())
    private let retiringProcesses = Mutex<[Process]>([])

    var isRunning: Bool { process?.isRunning == true }

    func interfaceMemoryFootprintBytes() -> UInt64? {
        Self.memoryFootprintBytes(for: getpid())
    }

    func engineMemoryFootprintBytes() -> UInt64? {
        guard let process, process.isRunning else { return 0 }
        return Self.memoryFootprintBytes(for: process.processIdentifier)
    }

    static func listModels(
        completion: @escaping @MainActor @Sendable (Result<[LocalModel], Error>) -> Void
    ) {
        execute(["list", "--json"]) { result in
            completion(
                result.flatMap { data in
                    do {
                        return .success(try JSONDecoder().decode([LocalModel].self, from: data))
                    } catch {
                        return .failure(error)
                    }
                }
            )
        }
    }

    static func registerModel(
        name: String,
        path: URL,
        completion: @escaping @MainActor @Sendable (Result<Void, Error>) -> Void
    ) {
        execute(["register", name, path.path, "--force"]) { result in
            completion(result.map { _ in () })
        }
    }

    private static func execute(
        _ arguments: [String],
        completion: @escaping @MainActor @Sendable (Result<Data, Error>) -> Void
    ) {
        Task {
            do { await completion(.success(try await CLICommand().output(arguments))) }
            catch { await completion(.failure(error)) }
        }
    }

    func start(model: String, contextLength: Int = 0, registry: URL? = nil, allowRuntimeFallback: Bool = true) async throws {
        try Task.checkCancellation()
        stop()
        let ticket = generationID.withLock { $0 }
        await waitForRetiringProcesses()
        try Task.checkCancellation()
        guard generationID.withLock({ $0 == ticket }) else { throw CancellationError() }
        let version = appVersion, root = runtimeRoot
        let resolved = await Task.detached(priority: .userInitiated) {
            CLIResolver.executable(appVersion: version, managedRoot: root)
        }.value
        try Task.checkCancellation()
        guard generationID.withLock({ $0 == ticket }) else { throw CancellationError() }
        guard let executable = resolved else {
            throw MLXL3BridgeError.executableNotFound
        }

        let process = Process()
        let input = Pipe()
        let output = Pipe()
        let error = Pipe()
        ioQueue.sync {
            outputBuffer.removeAll(keepingCapacity: true)
            outputFailed = false
            stderrBuffer.removeAll(keepingCapacity: true)
            pendingDelta = nil
            receivedReady = false
            protocolMismatch = false
            deltaFlushWorkItem?.cancel()
            deltaFlushWorkItem = nil
        }
        process.executableURL = executable
        process.arguments = (registry.map { ["--registry", $0.path] } ?? []) + ["bridge", model, "--context-length", String(contextLength)]
        process.environment = QwenRuntimeProfile.environment(ProcessInfo.processInfo.environment,
            requested: UserDefaults.standard.string(forKey: QwenRuntimeProfile.preferenceKey))
        process.currentDirectoryURL = CLIResolver.workingDirectory(for: executable)
        process.standardInput = input
        process.standardOutput = output
        process.standardError = error

        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let bridge = self else { return }
            bridge.ioQueue.async {
                guard bridge.generationID.withLock({ $0 == ticket }) else { return }
                bridge.consumeOutput(data, ticket: ticket)
            }
        }
        error.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let bridge = self else { return }
            bridge.ioQueue.async {
                guard bridge.generationID.withLock({ $0 == ticket }) else { return }
                bridge.stderrBuffer.append(data)
                if bridge.stderrBuffer.count > 64_000 { bridge.stderrBuffer = bridge.stderrBuffer.suffix(64_000) }
            }
        }
        process.terminationHandler = { [weak self] terminatedProcess in
            output.fileHandleForReading.readabilityHandler = nil
            error.fileHandleForReading.readabilityHandler = nil
            guard let self else { return }
            self.ioQueue.async {
                guard let currentProcess = self.process,
                      currentProcess === terminatedProcess
                else { return }
                guard self.generationID.withLock({ $0 == ticket }) else { return }
                output.fileHandleForReading.readabilityHandler = nil
                error.fileHandleForReading.readabilityHandler = nil
                self.flushPendingDelta()
                let details = String(data: self.stderrBuffer, encoding: .utf8)?
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let message = details?.isEmpty == false
                    ? details
                    : L("Le moteur Trellis s’est arrêté de façon inattendue.", "The Trellis engine stopped unexpectedly.")
                self.process = nil
                self.inputPipe = nil
                let recovered = EngineRuntimeStore.shouldQuarantine(receivedReady: self.receivedReady, protocolMismatch: self.protocolMismatch) && terminatedProcess.executableURL.map {
                    EngineRuntimeStore.reject($0, root: self.runtimeRoot)
                } == true
                DispatchQueue.main.async {
                    guard self.generationID.withLock({ $0 == ticket }) else { return }
                    if recovered, let fallback = self.onRuntimeFallback { fallback() }
                    else { self.onExit?(message) }
                }
            }
        }

        self.process = process
        inputPipe = input
        do { try process.run() }
        catch let failure {
            self.process = nil
            inputPipe = nil
            output.fileHandleForReading.readabilityHandler = nil
            error.fileHandleForReading.readabilityHandler = nil
            if allowRuntimeFallback, EngineRuntimeStore.isExecutableLaunchFailure(failure), EngineRuntimeStore.reject(executable, root: runtimeRoot) {
                return try await start(model: model, contextLength: contextLength, registry: registry, allowRuntimeFallback: false)
            }
            throw failure
        }
    }

    func generate(_ request: GenerationRequest, onWriteFailure: (@Sendable (String) -> Void)? = nil) throws {
        guard let process, process.isRunning, let inputPipe else {
            throw MLXL3BridgeError.commandFailed(L("Le moteur Trellis n’est pas prêt.", "The Trellis engine is not ready."))
        }
        var data = try JSONEncoder().encode(request)
        data.append(0x0A)
        let input = inputPipe.fileHandleForWriting
        guard let onWriteFailure else { try input.write(contentsOf: data); return }
        // A ready worker can stall before reading stdin. Leave the UI watchdog free to
        // terminate it, and give the writer its own descriptor so stop() can close ours.
        let descriptor = fcntl(input.fileDescriptor, F_DUPFD_CLOEXEC, 0)
        guard descriptor >= 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
        let writer = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        guard fcntl(descriptor, F_SETNOSIGPIPE, 1) == 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
        let frame = data
        DispatchQueue.global(qos: .userInitiated).async {
            do { try writer.write(contentsOf: frame) }
            catch { onWriteFailure(error.localizedDescription) }
        }
    }

    func setMCPEnabled(_ enabled: Bool, requestID: String? = nil) throws {
        guard let process, process.isRunning, let inputPipe else {
            throw MLXL3BridgeError.commandFailed(L("Le moteur Trellis n’est pas prêt.", "The Trellis engine is not ready."))
        }
        var request: [String: Any] = ["type": "set_mcp", "enabled": enabled]
        if let requestID { request["request_id"] = requestID }
        var data = try JSONSerialization.data(withJSONObject: request)
        data.append(0x0A)
        try inputPipe.fileHandleForWriting.write(contentsOf: data)
    }

    func setMTP(requestID: String, enabled: Bool, headPath: String) throws {
        guard let process, process.isRunning, let inputPipe else { throw MLXL3BridgeError.invalidResponse }
        var data = try JSONSerialization.data(withJSONObject: ["type": "set_mtp", "request_id": requestID,
            "enabled": enabled, "mtp_head_path": headPath])
        data.append(0x0A)
        try inputPipe.fileHandleForWriting.write(contentsOf: data)
    }

    func tuneMTP(requestID: String, headPath: String, memorySaver: Bool = false, sampling: TuneSampling = .greedy) throws {
        guard let process, process.isRunning, let inputPipe else { throw MLXL3BridgeError.invalidResponse }
        var data = try JSONSerialization.data(withJSONObject: (["type": "tune_mtp", "request_id": requestID, "mtp_head_path": headPath, "memory_saver": memorySaver] as [String: Any])
            .merging(sampling.fields) { current, _ in current })
        data.append(0x0A)
        try inputPipe.fileHandleForWriting.write(contentsOf: data)
    }

    func setDFlash(requestID: String, enabled: Bool, draftPath: String) throws {
        guard let process, process.isRunning, let inputPipe else { throw MLXL3BridgeError.invalidResponse }
        var data = try JSONSerialization.data(withJSONObject: ["type": "set_dflash", "request_id": requestID,
            "enabled": enabled, "dflash_draft_path": draftPath])
        data.append(0x0A)
        try inputPipe.fileHandleForWriting.write(contentsOf: data)
    }

    func tuneDFlash(requestID: String, draftPath: String, memorySaver: Bool = false, sampling: TuneSampling = .greedy) throws {
        guard let process, process.isRunning, let inputPipe else { throw MLXL3BridgeError.invalidResponse }
        var data = try JSONSerialization.data(withJSONObject: (["type": "tune_dflash", "request_id": requestID,
            "dflash_draft_path": draftPath, "memory_saver": memorySaver] as [String: Any]).merging(sampling.fields) { current, _ in current })
        data.append(0x0A)
        try inputPipe.fileHandleForWriting.write(contentsOf: data)
    }

    /// The sampling settings a Tune measures with; the engine treats the defaults as greedy.
    struct TuneSampling: Equatable, Sendable {
        var temperature: Double
        var topK: Int
        var topP: Double
        var repetitionPenalty: Double
        var presencePenalty: Double
        static let greedy = TuneSampling(temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, presencePenalty: 0)
        var fields: [String: Any] {
            ["temperature": temperature, "top_k": topK, "top_p": topP,
             "repetition_penalty": repetitionPenalty, "presence_penalty": presencePenalty]
        }
    }

    /// Call only after this process announced support and acknowledged the current generation.
    func yieldAfterAgentTool() -> Bool {
        guard let process, process.isRunning else { return false }
        return Darwin.kill(process.processIdentifier, SIGUSR2) == 0
    }

    func cancelGeneration() -> Bool {
        guard let process, process.isRunning else { return false }
        return Darwin.kill(process.processIdentifier, SIGUSR1) == 0
    }

    func stopAndWait() async {
        stop()
        await waitForRetiringProcesses()
    }

    func waitForRetiringProcesses() async {
        let pending = retiringProcesses.withLock { $0 }
        await Task.detached {
            for process in pending where process.isRunning { process.waitUntilExit() }
        }.value
        retiringProcesses.withLock { $0.removeAll { !$0.isRunning } }
    }

    func stop() {
        // Invalidate before waiting for IO; decoded events keep their process's original ticket.
        let replacement = UUID()
        generationID.withLock { $0 = replacement }
        ioQueue.sync {
            deltaFlushWorkItem?.cancel()
            deltaFlushWorkItem = nil
            pendingDelta = nil
        }
        inputPipe?.fileHandleForWriting.closeFile()
        if let process, process.isRunning {
            retiringProcesses.withLock {
                $0.removeAll { !$0.isRunning }
                $0.append(process)
            }
            process.terminate()
            DispatchQueue.global().asyncAfter(deadline: .now() + 2) {
                if process.isRunning { Darwin.kill(process.processIdentifier, SIGKILL) }
            }
        }
        inputPipe = nil
        process = nil
    }

    private func consumeOutput(_ data: Data, ticket: UUID) {
        guard !outputFailed, generationID.withLock({ $0 == ticket }) else { return }
        var remaining = data[...]
        while let end = remaining.firstIndex(of: 0x0A) {
            let prefix = remaining[..<end]
            guard prefix.count <= Self.maximumOutputFrameBytes - outputBuffer.count else {
                rejectOutputFrame(ticket: ticket)
                return
            }
            outputBuffer.append(prefix)
            let line = outputBuffer
            outputBuffer = Data()
            remaining = remaining[remaining.index(after: end)...]
            guard !line.isEmpty else { continue }
            do {
                let event = try JSONDecoder().decode(BridgeEvent.self, from: line)
                if event.type == "ready" {
                    if let protocolVersion = event.bridgeProtocol, protocolVersion != EngineRuntimeStore.protocolVersion {
                        protocolMismatch = true
                        process?.terminate()
                        continue
                    }
                    receivedReady = true
                }
                queueForDisplay(event, ticket: ticket)
            } catch {
                let raw = String(data: line, encoding: .utf8) ?? ""
                let event = BridgeEvent(
                    type: "error",
                    model: nil,
                    modules: nil,
                    loadSeconds: nil,
                    residentGB: nil,
                    requestID: nil,
                    phase: nil,
                    text: nil,
                    assistantContext: nil,
                    cacheContext: nil,
                    stats: nil,
                    message: L("Réponse moteur invalide: \(raw)", "Invalid engine response: \(raw)"),
                    mcpServers: nil,
                    mcpTools: nil,
                    mcpErrors: nil,
                    toolCallID: nil,
                    toolName: nil,
                    serverName: nil,
                    isError: nil
                )
                queueForDisplay(event, ticket: ticket)
            }
        }
        guard remaining.count <= Self.maximumOutputFrameBytes - outputBuffer.count else {
            rejectOutputFrame(ticket: ticket)
            return
        }
        outputBuffer.append(remaining)
    }

    private func rejectOutputFrame(ticket: UUID) {
        outputFailed = true
        outputBuffer = Data()
        // stop() synchronizes with ioQueue; call it from MainActor, and keep the
        // original ticket so a delayed failure cannot stop a replacement engine.
        DispatchQueue.main.async { [weak self] in
            guard let self, self.generationID.withLock({ $0 == ticket }) else { return }
            self.stop()
            self.onExit?(L("Réponse moteur trop longue. Le moteur a été arrêté.",
                           "Engine response too long. The engine was stopped."))
        }
    }

    private func queueForDisplay(_ event: BridgeEvent, ticket: UUID) {
        guard event.type == "delta", let text = event.text else {
            flushPendingDelta()
            dispatchToMain(event, ticket: ticket)
            return
        }

        if pendingDelta?.generationID == ticket,
           pendingDelta?.requestID == event.requestID, pendingDelta?.phase == event.phase {
            pendingDelta?.text += text
        } else {
            flushPendingDelta()
            pendingDelta = PendingDelta(
                generationID: ticket,
                requestID: event.requestID,
                phase: event.phase,
                text: text
            )
        }
        scheduleDeltaFlush()
    }

    private func scheduleDeltaFlush() {
        guard deltaFlushWorkItem == nil else { return }
        let workItem = DispatchWorkItem { [weak self] in
            self?.flushPendingDelta()
        }
        deltaFlushWorkItem = workItem
        ioQueue.asyncAfter(
            deadline: .now() + displayFlushInterval,
            execute: workItem
        )
    }

    private func flushPendingDelta() {
        deltaFlushWorkItem?.cancel()
        deltaFlushWorkItem = nil
        guard let pendingDelta else { return }
        self.pendingDelta = nil
        dispatchToMain(
            BridgeEvent(
                type: "delta",
                model: nil,
                modules: nil,
                loadSeconds: nil,
                residentGB: nil,
                requestID: pendingDelta.requestID,
                phase: pendingDelta.phase,
                text: pendingDelta.text,
                assistantContext: nil,
                cacheContext: nil,
                stats: nil,
                message: nil,
                mcpServers: nil,
                mcpTools: nil,
                mcpErrors: nil,
                toolCallID: nil,
                toolName: nil,
                serverName: nil,
                isError: nil
            ),
            ticket: pendingDelta.generationID
        )
    }

    private func dispatchToMain(_ event: BridgeEvent, ticket: UUID) {
        DispatchQueue.main.async { [weak self] in
            guard let self, self.generationID.withLock({ $0 == ticket }) else { return }
            self.onEvent?(event)
        }
    }

    /// A process and its descendants (`mlxl3 serve` keeps the model in a child bridge).
    static func treeMemoryFootprintBytes(for pid: pid_t, depth: Int = 3) -> UInt64? {
        guard let own = memoryFootprintBytes(for: pid) else { return nil }
        guard depth > 0 else { return own }
        let capacity = proc_listchildpids(pid, nil, 0)
        guard capacity > 0 else { return own }
        var children = [pid_t](repeating: 0, count: Int(capacity) + 8)
        let count = children.withUnsafeMutableBytes { buffer in
            proc_listchildpids(pid, buffer.baseAddress, Int32(buffer.count))
        }
        return children.prefix(Int(max(0, min(count, Int32(children.count))))).reduce(own) { total, child in
            guard child > 0, let bytes = treeMemoryFootprintBytes(for: child, depth: depth - 1) else { return total }
            return total.addingReportingOverflow(bytes).overflow ? UInt64.max : total + bytes
        }
    }

    static func memoryFootprintBytes(for pid: pid_t) -> UInt64? {
        var info = rusage_info_v0()
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(pid, RUSAGE_INFO_V0, $0)
            }
        }
        // RSS omits most Metal driver allocations. Use the kernel's footprint ledger.
        return result == 0 ? info.ri_phys_footprint : nil
    }
}
