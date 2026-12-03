@preconcurrency import Foundation
import Darwin

/// Cancellable short-lived catalogue/download commands; never touches the model bridge.
final class CLICommand: @unchecked Sendable {
    private let process = Process()
    private let lock = NSLock()
    private var cancelled = false
    private let executableOverride: URL?
    /// Extra variables for an overridden executable (a Keychain token, never an argument).
    private let environment: [String: String]

    init(executable: URL? = nil, environment: [String: String] = [:]) {
        executableOverride = executable
        self.environment = environment
    }

    func cancel() {
        lock.lock()
        defer { lock.unlock() }
        cancelled = true
        if process.isRunning {
            process.terminate()
            DispatchQueue.global().asyncAfter(deadline: .now() + 2) { [process] in
                if process.isRunning { Darwin.kill(process.processIdentifier, SIGKILL) }
            }
        }
    }

    private func launch() throws {
        lock.lock()
        defer { lock.unlock() }
        if cancelled { throw CancellationError() }
        try process.run()
    }

    func output(_ arguments: [String], input: Data? = nil, onLine: (@MainActor @Sendable (Data) -> Void)? = nil) async throws -> Data {
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            return try await withCheckedThrowingContinuation { continuation in
                DispatchQueue.global(qos: .userInitiated).async { [self] in
                    let errors = FileManager.default.temporaryDirectory.appendingPathComponent("mlxl3-command-\(UUID()).log")
                    FileManager.default.createFile(atPath: errors.path, contents: nil)
                    defer { try? FileManager.default.removeItem(at: errors) }
                    do {
                        guard let executable = executableOverride ?? CLIResolver.executable() else { throw MLXL3BridgeError.executableNotFound }
                        let errorHandle = try FileHandle(forWritingTo: errors)
                        defer { try? errorHandle.close() }
                        let pipe = Pipe()
                        process.executableURL = executable
                        if executableOverride != nil {
                            process.environment = ProcessInfo.processInfo.environment
                                .merging(environment) { _, extra in extra }
                                .merging(["MLXL3_OWNER_PID": String(ProcessInfo.processInfo.processIdentifier)]) { _, owner in owner }
                        }
                        process.arguments = arguments
                        process.currentDirectoryURL = CLIResolver.workingDirectory(for: executable)
                        process.standardOutput = pipe
                        process.standardError = errorHandle
                        let stdin = Pipe()
                        process.standardInput = stdin
                        try launch()
                        if let input { try stdin.fileHandleForWriting.write(contentsOf: input) }
                        try stdin.fileHandleForWriting.close()
                        var result = Data()
                        var pending = Data()
                        // Drain before waiting: README responses can exceed a pipe's capacity.
                        // A fixed-length FileHandle read waits to fill its buffer on macOS.
                        // Deliver progress immediately, even when only one short line is ready.
                        while true {
                            let chunk = pipe.fileHandleForReading.availableData
                            if chunk.isEmpty { break }
                            if let onLine {
                                pending.append(chunk)
                                while let newline = pending.firstIndex(of: 10) {
                                    let line = Data(pending[..<newline])
                                    pending.removeSubrange(...newline)
                                    result = line
                                    // Backpressure keeps a fast worker from queueing unbounded progress events.
                                    DispatchQueue.main.sync { onLine(line) }
                                }
                            } else {
                                result.append(chunk)
                            }
                            if result.count + pending.count > 8_000_000 {
                                cancel()
                                throw MLXL3BridgeError.invalidResponse
                            }
                        }
                        process.waitUntilExit()
                        lock.lock()
                        let stopped = cancelled
                        lock.unlock()
                        if stopped { throw CancellationError() }
                        if process.terminationStatus != 0 {
                            let reader = try FileHandle(forReadingFrom: errors)
                            defer { try? reader.close() }
                            let length = try reader.seekToEnd()
                            try reader.seek(toOffset: length - min(length, 8000))
                            let data = try reader.readToEnd() ?? Data()
                            let fallback = pending.isEmpty ? result : pending
                            throw MLXL3BridgeError.commandFailed(String(decoding: (data.isEmpty ? fallback : data).suffix(8000), as: UTF8.self))
                        }
                        if let onLine, !pending.isEmpty {
                            let tail = pending
                            DispatchQueue.main.sync { onLine(tail) }
                            result = tail
                        }
                        continuation.resume(returning: result)
                    } catch {
                        cancel()
                        if process.isRunning { process.waitUntilExit() }
                        continuation.resume(throwing: error)
                    }
                }
            }
        } onCancel: { self.cancel() }
    }
}
