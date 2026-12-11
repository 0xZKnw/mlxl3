// On-device speech for the Rune port: the parts of `AudioFileTranscription.recognize` and
// `VoiceController` that only exist in Swift (SpeechAnalyzer, DictationTranscriber), exported
// to Rust with C names. Formatting and the dictation draft stay in Rust (`src/speech.rs`).

import AVFoundation
import Foundation
import Speech

private func copy(_ text: String) -> UnsafeMutablePointer<CChar> { strdup(text)! }

/// The result codes of `mlxl3_transcribe_file`.
private enum Code: Int32 { case ok = 0, invalidAudio = 1, languageUnavailable = 2, assetsUnavailable = 3, cancelled = 4, other = 5 }

private struct Failure: Error { let code: Code; var message = "" }

private final class Flag: @unchecked Sendable {
    let pointer: UnsafePointer<UInt8>
    init(_ pointer: UnsafePointer<UInt8>) { self.pointer = pointer }
    var set: Bool { pointer.withMemoryRebound(to: UInt8.self, capacity: 1) { $0.pointee != 0 } }
}

private struct Final: Sendable { let seconds: Double; let text: String }

private final class Box<T>: @unchecked Sendable { var value: T; init(_ value: T) { self.value = value } }

/// `AudioFileTranscription.recognize`, run to the end from a background thread: the final
/// results as a JSON array of `[seconds, text]` in `out` (code 0), or a message (code 5).
@_cdecl("mlxl3_transcribe_file")
public func mlxl3_transcribe_file(
    _ path: UnsafePointer<CChar>, _ locale: UnsafePointer<CChar>, _ cancel: UnsafePointer<UInt8>,
    _ out: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>
) -> Int32 {
    let url = URL(fileURLWithPath: String(cString: path))
    let identifier = String(cString: locale)
    let flag = Flag(cancel)
    let result = Box<Result<String, Failure>>(.failure(Failure(code: .other)))
    let done = DispatchSemaphore(value: 0)
    let task = Task.detached {
        do { result.value = .success(try await recognize(url, locale: Locale(identifier: identifier))) }
        catch let failure as Failure { result.value = .failure(failure) }
        catch is CancellationError { result.value = .failure(Failure(code: .cancelled)) }
        catch { result.value = .failure(Failure(code: .other, message: error.localizedDescription)) }
        done.signal()
    }
    while done.wait(timeout: .now() + .milliseconds(100)) == .timedOut {
        if flag.set { task.cancel() }
    }
    switch result.value {
    case .success(let json): out.pointee = copy(json); return Code.ok.rawValue
    case .failure(let failure):
        if failure.code == .other { out.pointee = copy(failure.message) }
        return (flag.set ? Code.cancelled : failure.code).rawValue
    }
}

private func recognize(_ url: URL, locale: Locale) async throws -> String {
    let file: AVAudioFile
    do { file = try AVAudioFile(forReading: url) } catch { throw Failure(code: .invalidAudio) }
    guard let supported = await DictationTranscriber.supportedLocale(equivalentTo: locale)
    else { throw Failure(code: .languageUnavailable) }
    try Task.checkCancellation()
    let transcriber = DictationTranscriber(locale: supported, preset: .longDictation)
    do {
        if let installation = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
            try Task.checkCancellation()
            try await installation.downloadAndInstall()
        }
    } catch {
        try Task.checkCancellation()
        throw Failure(code: .assetsUnavailable)
    }
    try Task.checkCancellation()
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    return try await withTaskCancellationHandler {
        try await withThrowingTaskGroup(of: [Final]?.self) { group in
            group.addTask {
                var results: [Final] = []
                for try await result in transcriber.results {
                    try Task.checkCancellation()
                    guard result.isFinal else { continue }
                    results.append(Final(seconds: result.range.start.seconds, text: String(result.text.characters)))
                }
                return results
            }
            group.addTask {
                guard let last = try await analyzer.analyzeSequence(from: file) else { throw Failure(code: .invalidAudio) }
                try await analyzer.finalizeAndFinish(through: last)
                return nil
            }
            do {
                var results: [Final] = []
                for try await r in group { if let r { results = r } }
                // NaN and infinite starts become null (JSON has neither); Rust drops their stamp.
                let safe: [[Any]] = results.map { [$0.seconds.isFinite ? $0.seconds : NSNull(), $0.text] }
                let data = try JSONSerialization.data(withJSONObject: safe)
                return String(decoding: data, as: UTF8.self)
            } catch {
                group.cancelAll()
                await analyzer.cancelAndFinishNow()
                throw error
            }
        }
    } onCancel: {
        Task { await analyzer.cancelAndFinishNow() }
    }
}

// MARK: dictation (`VoiceController.start` / `stop`)

/// Events to Rust: 0 a phrase, 1 a final phrase, 2 recording (text "fr" when French spacing
/// applies), 3 stopped by itself, 4 an error (its message).
public typealias DictationCallback = @convention(c) (UInt64, Int32, UnsafePointer<CChar>) -> Void

private final class SpeechAudioSink: @unchecked Sendable {
    private let lock = NSLock()
    private let converter: AVAudioConverter
    private var pendingInput: AVAudioPCMBuffer?
    private var output: AsyncThrowingStream<AnalyzerInput, Error>.Continuation?

    init(converter: AVAudioConverter, output: AsyncThrowingStream<AnalyzerInput, Error>.Continuation) {
        self.converter = converter
        self.output = output
        converter.primeMethod = .none
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        lock.lock()
        defer { lock.unlock() }
        guard let output else { return }
        let format = converter.outputFormat
        let frames = ceil(Double(buffer.frameLength) * format.sampleRate / converter.inputFormat.sampleRate)
        guard frames > 0 else { return }
        guard buffer.format == converter.inputFormat, frames < Double(UInt32.max),
            let converted = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(frames))
        else {
            output.finish(throwing: CocoaError(.formatting))
            self.output = nil
            return
        }
        pendingInput = buffer
        defer { pendingInput = nil }
        var error: NSError?
        let status = converter.convert(to: converted, error: &error) { _, inputStatus in
            guard let input = self.pendingInput else {
                inputStatus.pointee = .noDataNow
                return nil
            }
            self.pendingInput = nil
            inputStatus.pointee = .haveData
            return input
        }
        if status == .error {
            output.finish(throwing: error ?? CocoaError(.formatting))
            self.output = nil
        } else if converted.frameLength > 0 {
            output.yield(AnalyzerInput(buffer: converted))
        }
    }

    func finish() {
        lock.lock()
        defer { lock.unlock() }
        output?.finish()
        output = nil
    }
}

nonisolated private func requestSpeechAuthorization() async -> SFSpeechRecognizerAuthorizationStatus {
    await withCheckedContinuation { continuation in
        SFSpeechRecognizer.requestAuthorization { @Sendable status in continuation.resume(returning: status) }
    }
}

@MainActor
private final class Dictation {
    static let shared = Dictation()
    private let engine = AVAudioEngine()
    private var sink: SpeechAudioSink?
    private var analyzer: SpeechAnalyzer?
    private var recognition: Task<Void, Never>?
    private var timeout: Task<Void, Never>?
    private var session: UInt64 = 0
    private var hasTap = false
    private var running = false
    private var callback: DictationCallback?

    private func send(_ token: UInt64, _ kind: Int32, _ text: String) {
        guard session == token, let callback else { return }
        text.withCString { callback(token, kind, $0) }
    }

    private func fail(_ token: UInt64, _ message: String) {
        guard session == token else { return }
        let callback = self.callback
        stop()
        message.withCString { callback?(token, 4, $0) }
    }

    func start(_ token: UInt64, locale: String, callback: @escaping DictationCallback) async {
        guard !running else { return }
        running = true
        session = token
        self.callback = callback
        let microphone = await AVCaptureDevice.requestAccess(for: .audio)
        guard session == token else { return }
        guard microphone else {
            return fail(token, locale.hasPrefix("fr")
                ? "Accès au microphone refusé dans Réglages Système." : "Microphone access denied in System Settings.")
        }
        let authorization = await requestSpeechAuthorization()
        guard session == token else { return }
        guard authorization == .authorized else {
            return fail(token, locale.hasPrefix("fr") ? "Reconnaissance vocale non autorisée." : "Speech recognition is not authorized.")
        }
        let supported = await DictationTranscriber.supportedLocale(equivalentTo: Locale(identifier: locale))
        guard session == token else { return }
        guard let supported else {
            return fail(token, locale.hasPrefix("fr") ? "La dictée locale n’est pas disponible pour cette langue sur ce Mac."
                : "On-device dictation is unavailable for this language on this Mac.")
        }
        let transcriber = DictationTranscriber(locale: supported, preset: .progressiveLongDictation)
        do {
            if let install = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                guard session == token else { return }
                try await install.downloadAndInstall()
            }
        } catch {
            return fail(token, error.localizedDescription)
        }
        guard session == token else { return }
        let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
        guard session == token else { return }
        let input = engine.inputNode
        let hardwareFormat = input.outputFormat(forBus: 0)
        guard hardwareFormat.sampleRate > 0, hardwareFormat.channelCount > 0,
            let format, let converter = AVAudioConverter(from: hardwareFormat, to: format)
        else { return fail(token, locale.hasPrefix("fr") ? "Microphone indisponible." : "Microphone unavailable.") }
        let (audio, output) = AsyncThrowingStream<AnalyzerInput, Error>.makeStream()
        let sink = SpeechAudioSink(converter: converter, output: output)
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        self.sink = sink
        self.analyzer = analyzer
        let frenchSpacing = supported.language.languageCode?.identifier == "fr"
        recognition = Task { [weak self] in
            do {
                for try await result in transcriber.results {
                    guard self?.session == token else { return }
                    self?.send(token, result.isFinal ? 1 : 0, String(result.text.characters))
                }
                if self?.session == token { self?.send(token, 3, ""); self?.stop() }
            } catch {
                self?.fail(token, error.localizedDescription)
            }
        }
        do {
            try await analyzer.start(inputSequence: audio)
            guard session == token else { return }
            input.installTap(onBus: 0, bufferSize: 1024, format: hardwareFormat) { @Sendable buffer, _ in
                sink.append(buffer)
            }
            hasTap = true
            try engine.start()
            send(token, 2, frenchSpacing ? "fr" : "")
        } catch {
            return fail(token, error.localizedDescription)
        }
        timeout = Task { [weak self] in
            try? await Task.sleep(for: .seconds(55))
            guard !Task.isCancelled, self?.session == token else { return }
            self?.send(token, 3, "")
            self?.stop()
        }
    }

    func stop() {
        session &+= 1
        running = false
        callback = nil
        timeout?.cancel()
        timeout = nil
        engine.stop()
        if hasTap {
            engine.inputNode.removeTap(onBus: 0)
            hasTap = false
        }
        sink?.finish()
        sink = nil
        recognition?.cancel()
        recognition = nil
        if let analyzer { Task { await analyzer.cancelAndFinishNow() } }
        analyzer = nil
    }
}

/// Starts dictation for `token` (from the main thread); events arrive through `callback`.
@_cdecl("mlxl3_dictation_start")
public func mlxl3_dictation_start(_ token: UInt64, _ locale: UnsafePointer<CChar>, _ callback: DictationCallback) {
    let identifier = String(cString: locale)
    // A C function pointer holds no state: sharing it across isolation is safe.
    nonisolated(unsafe) let callback = callback
    MainActor.assumeIsolated {
        Task { @MainActor in await Dictation.shared.start(token, locale: identifier, callback: callback) }
    }
}

@_cdecl("mlxl3_dictation_stop")
public func mlxl3_dictation_stop() {
    MainActor.assumeIsolated { Dictation.shared.stop() }
}

@_cdecl("mlxl3_string_free")
public func mlxl3_string_free(_ text: UnsafeMutablePointer<CChar>?) { free(text) }
