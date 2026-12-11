import Foundation

// AGENT-2026-12-05-PI-HARNESS: Agent mode runs the pi coding agent
// (https://github.com/earendil-works/pi, MIT) over its RPC protocol. The model is the app's own
// engine, served by `mlxl3 serve` on the loopback interface with a private key. pi owns the agent
// loop, its tools, compaction and sessions; the app shows its events in the usual timeline.

/// Where pi is: the pinned release the app ships (`scripts/fetch-pi.sh`). pi is not updated on
/// its own: the engine accepts only the request fields it knows and the app reads pi's RPC events,
/// so a new pi release is adopted by changing the pin, re-running the checks and shipping the app.
enum PiRuntime {
  /// The release `scripts/fetch-pi.sh` puts in the app.
  static let bundledVersion = "1.8.0"

  static var root: URL {
    FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("io.mlxl3.desktop/pi", isDirectory: true)
  }

  /// The private pi configuration folder (`--agent-dir`), never the user's `~/.pi`.
  static var agentDirectory: URL { root.appendingPathComponent("agent", isDirectory: true) }

  static func executable(fileManager: FileManager = .default) -> (url: URL, version: String)? {
    guard let resources = Bundle.main.resourceURL else { return nil }
    let url = resources.appendingPathComponent("pi/pi")
    return fileManager.isExecutableFile(atPath: url.path) ? (url, bundledVersion) : nil
  }

  /// A port the system just gave out on 127.0.0.1, for the Agent model server.
  static func freeLoopbackPort() -> Int? {
    let socket = Darwin.socket(AF_INET, SOCK_STREAM, 0)
    guard socket >= 0 else { return nil }
    defer { close(socket) }
    var address = sockaddr_in()
    address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    address.sin_family = sa_family_t(AF_INET)
    address.sin_port = 0
    address.sin_addr.s_addr = inet_addr("127.0.0.1")
    var length = socklen_t(MemoryLayout<sockaddr_in>.size)
    let bound = withUnsafeMutablePointer(to: &address) {
      $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
        bind(socket, $0, length) == 0 && getsockname(socket, $0, &length) == 0
      }
    }
    guard bound else { return nil }
    let port = Int(UInt16(bigEndian: address.sin_port))
    return (1024...65535).contains(port) ? port : nil
  }
}

/// The settings of one Agent session, written into pi's private configuration folder.
struct PiModelConfiguration: Equatable {
  var port: Int
  var modelName: String
  var contextWindow: Int
  var images: Bool
  /// Levels the model's chat template accepts as `reasoning_effort` (app names: none, low…).
  var reasoningLevels: [String]
  var temperature: Double?
  var topK: Int?
  var topP: Double?
  var presencePenalty: Double?
  var repetitionPenalty: Double?

  static let provider = "mlxl3"
  static let modelID = "local"
  /// pi thinking level for each app reasoning level.
  static let piLevels: [String: String] = [
    "none": "off", "minimal": "minimal", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max",
  ]

  /// A reply may use half the window: reasoning plus a whole file in one `write` call went past
  /// the former 32k cap, and pi refuses a call cut by the limit. The engine stops anyway when
  /// the context is full.
  var maxTokens: Int { max(1024, contextWindow / 2) }

  func modelsJSON() -> [String: Any] {
    var levelMap: [String: Any] = [:]
    for (app, pi) in Self.piLevels { levelMap[pi] = reasoningLevels.contains(app) ? app : NSNull() }
    var sampling: [String: Any] = [:]
    if let temperature { sampling["temperature"] = temperature }
    if let topK, topK > 0 { sampling["top_k"] = topK }
    if let topP { sampling["top_p"] = topP }
    if let presencePenalty { sampling["presence_penalty"] = presencePenalty }
    if let repetitionPenalty { sampling["repetition_penalty"] = repetitionPenalty }
    var model: [String: Any] = [
      "id": Self.modelID, "name": modelName, "contextWindow": contextWindow, "maxTokens": maxTokens,
      "input": images ? ["text", "image"] : ["text"],
      "cost": ["input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0],
      "compat": ["supportsDeveloperRole": false, "supportsStore": false, "maxTokensField": "max_completion_tokens",
        "supportsReasoningEffort": !reasoningLevels.isEmpty, "thinkingFormat": "openai"],
    ]
    if !reasoningLevels.isEmpty {
      model["reasoning"] = true
      model["thinkingLevelMap"] = levelMap
    }
    if !sampling.isEmpty { model["samplingParams"] = sampling }
    return ["providers": [Self.provider: [
      "name": "Trellis", "baseUrl": "http://127.0.0.1:\(port)/v1", "api": "openai-completions",
      "apiKey": "$MLXL3_PI_KEY", "authHeader": true, "models": [model],
    ]]]
  }

  func settingsJSON() -> [String: Any] {
    // Compaction leaves room for one answer; small windows keep proportionally less.
    let reserve = min(16_384, max(2_048, contextWindow / 4))
    return [
      "defaultProvider": Self.provider, "defaultModel": Self.modelID,
      "defaultTools": ["+grep", "+find", "+ls"],
      // A local model is slow to read long prompts: no idle request, no time limit on a reply.
      "cacheWarming": "off", "httpIdleTimeoutMs": "disabled",
      "retry": ["enabled": true, "maxRetries": 1],
      "compaction": ["enabled": true, "reserveTokens": reserve, "keepRecentTokens": min(20_000, max(4_096, contextWindow / 4))],
      "quietStartup": true, "enableAnalytics": false, "defaultProjectTrust": "never",
    ]
  }

  func write(to directory: URL) throws {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    for (name, value) in [("models.json", modelsJSON()), ("settings.json", settingsJSON())] {
      let data = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
      try data.write(to: directory.appendingPathComponent(name), options: .atomic)
    }
  }
}

/// Turns pi RPC events into the bridge events the chat already shows (`delta`, `tool_start`,
/// `tool_result`, `generation_status`, `complete`, `cancelled`, `error`). Pure: the clock comes in.
/// Joins pi's per-token text the way the bridge does before display (`MLXL3Bridge`'s
/// 50 ms flush): consecutive `delta` events of one request and phase become one, and any
/// other event first releases the text held before it, so order is kept. Showing every
/// token on its own restarts the response view's fade and makes the text stutter.
struct PiDeltaBuffer {
  static let interval: Duration = .milliseconds(50)
  private(set) var pending: [String: Any]?

  /// The events to hand to the app now, in order; text may stay held for `flush()`.
  mutating func add(_ event: [String: Any]) -> [[String: Any]] {
    guard event["type"] as? String == "delta", let text = event["text"] as? String else {
      return flush().map { [$0, event] } ?? [event]
    }
    if text.isEmpty { return [] }
    if var held = pending, held["request_id"] as? String == event["request_id"] as? String,
       held["phase"] as? String == event["phase"] as? String {
      held["text"] = (held["text"] as? String ?? "") + text
      pending = held
      return []
    }
    let released = flush()
    pending = event
    return released.map { [$0] } ?? []
  }

  mutating func flush() -> [String: Any]? {
    defer { pending = nil }
    return pending
  }
}

struct PiEventTranslator {
  let requestID: String
  let startedAt: Date
  var contextLimit: Int?
  private(set) var finished = false
  private var answer = ""
  private var firstOutput: Date?
  /// The current model request: sent at `turn_start`, first streamed piece at `requestFirstPiece`.
  private var requestStart: Date?
  private var requestFirstPiece: Date?
  /// The request streamed thinking or text first: its read and generation times are known. A tool
  /// call arrives whole once generated, so a request that starts with one is left out of the rates.
  private var requestTimed = false
  private var outputTokens = 0
  /// The last request's whole prompt; evaluated and cached tokens add up over the turn's requests.
  private var promptTokens = 0
  private var evaluatedTokens = 0
  private var cachedTokens = 0
  private var prefillSeconds: Double = 0
  private var decodeSeconds: Double = 0
  /// Tokens of the requests whose read and generation times are known (rates only).
  private var timedPromptTokens = 0
  private var timedOutputTokens = 0
  private var timedRequests = 0
  private var lastError: String?
  private var toolCalls = 0
  /// AGENT-2026-12-05-PI-TOOLCALL-TIMEOUT: calls shown while the model writes them (the engine
  /// announces a call by its name), not yet run by pi.
  private var announcedCalls: [String] = []

  init(requestID: String, startedAt: Date, contextLimit: Int? = nil) {
    self.requestID = requestID
    self.startedAt = startedAt
    self.contextLimit = contextLimit
  }

  private func event(_ type: String, _ fields: [String: Any] = [:]) -> [String: Any] {
    var value = fields
    value["type"] = type
    value["request_id"] = requestID
    return value
  }

  private func status(_ text: String, _ phase: String) -> [String: Any] {
    event("generation_status", ["text": text, "phase": phase])
  }

  static func text(of content: Any?) -> String {
    if let text = content as? String { return text }
    guard let blocks = content as? [[String: Any]] else { return "" }
    return blocks.compactMap { block -> String? in
      switch block["type"] as? String {
      case "text": block["text"] as? String
      case "image": "[image]"
      default: nil
      }
    }.joined(separator: "\n")
  }

  private static func arguments(_ value: Any?) -> Any {
    guard let value, JSONSerialization.isValidJSONObject(value) || value is String else { return NSNull() }
    return value
  }

  mutating func translate(_ record: [String: Any], now: Date) -> [[String: Any]] {
    guard !finished, let type = record["type"] as? String else { return [] }
    switch type {
    case "turn_start":
      requestStart = now
      requestFirstPiece = nil
      return [status(L("Lecture du contexte", "Reading context"), "prefill")]
    case "message_update":
      guard let update = record["assistantMessageEvent"] as? [String: Any],
        let kind = update["type"] as? String else { return [] }
      // Any streamed piece (thinking, text or a tool call) ends the prompt read of this request.
      if ["thinking_delta", "text_delta", "toolcall_start", "toolcall_delta"].contains(kind), requestFirstPiece == nil {
        requestFirstPiece = now
        requestTimed = kind == "thinking_delta" || kind == "text_delta"
        if firstOutput == nil { firstOutput = now }
      }
      switch kind {
      case "thinking_delta", "text_delta":
        guard let delta = update["delta"] as? String, !delta.isEmpty else { return [] }
        if kind == "text_delta" { answer += delta }
        return [event("delta", ["text": delta, "phase": kind == "thinking_delta" ? "thinking" : "answer"])]
      case "toolcall_start":
        // The call's row appears while the model writes it ("Writing…", "Editing…"); pi runs it
        // later under the same id, which then fills its arguments.
        if let call = Self.streamedCall(record, update), let id = call["id"] as? String, !id.isEmpty,
          let name = call["name"] as? String, !name.isEmpty {
          if announcedCalls.contains(id) { return [] }
          announcedCalls.append(id)
          return [event("tool_start", ["tool_call_id": id, "tool_name": name, "server_name": "pi",
            "arguments": NSNull()])]
        }
        return [status(L("Préparation de l’appel d’outil", "Preparing tool call"), "tool_preparation")]
      default:
        return []
      }
    case "message_end":
      guard let message = record["message"] as? [String: Any], message["role"] as? String == "assistant" else { return [] }
      let measured = requestStart != nil && requestFirstPiece != nil && requestTimed
      if measured, let start = requestStart, let first = requestFirstPiece {
        prefillSeconds += first.timeIntervalSince(start)
        decodeSeconds += now.timeIntervalSince(first)
      }
      requestStart = nil
      requestFirstPiece = nil
      var unfinished: [[String: Any]] = []
      if message["stopReason"] as? String == "error" || message["stopReason"] as? String == "aborted" {
        lastError = (message["errorMessage"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? lastError
        // A call cut off while written never runs: its row ends as failed.
        unfinished = closeAnnouncedCalls(lastError)
      }
      guard let usage = message["usage"] as? [String: Any] else { return unfinished }
      let input = usage["input"] as? Int ?? 0, cached = usage["cacheRead"] as? Int ?? 0
      let output = usage["output"] as? Int ?? 0
      outputTokens += output
      evaluatedTokens += input
      if measured { timedOutputTokens += output; timedPromptTokens += input; timedRequests += 1 }
      promptTokens = input + cached
      cachedTokens += cached
      guard let contextLimit, contextLimit > 0, promptTokens + output > 0 else { return unfinished }
      return unfinished + [event("context_usage", ["used_tokens": promptTokens + output, "context_limit": contextLimit])]
    case "tool_execution_start":
      guard let id = record["toolCallId"] as? String, let name = record["toolName"] as? String else { return [] }
      announcedCalls.removeAll { $0 == id }
      toolCalls += 1
      return [event("tool_start", ["tool_call_id": id, "tool_name": name, "server_name": "pi",
        "arguments": Self.arguments(record["args"])])]
    case "tool_execution_end":
      guard let id = record["toolCallId"] as? String else { return [] }
      let result = record["result"] as? [String: Any]
      let text = Self.text(of: result?["content"])
      return [event("tool_result", ["tool_call_id": id, "text": String(text.prefix(20_000)),
        "is_error": record["isError"] as? Bool ?? false])]
    case "compaction_start":
      return [status(L("Résumé du contexte", "Compacting context"), "compaction")]
    case "auto_retry_start":
      let reason = record["errorMessage"] as? String ?? ""
      return [status(L("Nouvel essai", "Retrying") + (reason.isEmpty ? "" : " · " + reason), "retry")]
    case "agent_settled":
      finished = true
      let unfinished = closeAnnouncedCalls(record["aborted"] as? Bool == true ? nil : lastError)
      if record["aborted"] as? Bool == true { return unfinished + [event("cancelled")] }
      if !unfinished.isEmpty {
        return unfinished + (answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && lastError != nil
          ? [event("error", ["message": lastError!])] : [event("complete", completion(now: now))])
      }
      if answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, let lastError {
        return [event("error", ["message": lastError])]
      }
      return [event("complete", completion(now: now))]
    default:
      return []
    }
  }

  /// The call pi is streaming (`toolcall_start`): its id and name, which pi's RPC mode puts in the
  /// event (`id`, `toolName`), else its block in the message being written.
  private static func streamedCall(_ record: [String: Any], _ update: [String: Any]) -> [String: Any]? {
    if let id = update["id"] as? String, let name = update["toolName"] as? String { return ["id": id, "name": name] }
    guard let index = update["contentIndex"] as? Int, index >= 0 else { return nil }
    for message in [record["message"], update["partial"]] {
      if let content = (message as? [String: Any])?["content"] as? [[String: Any]], index < content.count,
        content[index]["type"] as? String == "toolCall" {
        return content[index]
      }
    }
    return nil
  }

  /// Rows of announced calls that will not run end as failed, with `reason`.
  private mutating func closeAnnouncedCalls(_ reason: String?) -> [[String: Any]] {
    defer { announcedCalls.removeAll() }
    let text = L("L’appel d’outil n’a pas abouti", "The tool call did not finish") + (reason.map { " · " + $0 } ?? "")
    return announcedCalls.map { event("tool_result", ["tool_call_id": $0, "text": text, "is_error": true]) }
  }

  func completion(now: Date) -> [String: Any] {
    // The first token of each request is counted in its read time, the rest in its generation time.
    let decodeTokens = max(0, timedOutputTokens - timedRequests)
    var stats: [String: Any] = [
      "ttft_seconds": firstOutput.map { $0.timeIntervalSince(startedAt) } ?? 0,
      "prefill_tps": prefillSeconds > 0 ? Double(timedPromptTokens) / prefillSeconds : 0,
      "decode_tps": decodeSeconds > 0 && decodeTokens > 0 ? Double(decodeTokens) / decodeSeconds : 0,
      "prompt_tokens": promptTokens, "generated_tokens": outputTokens,
      "cached_prompt_tokens": cachedTokens, "evaluated_prompt_tokens": evaluatedTokens,
      "elapsed_seconds": now.timeIntervalSince(startedAt), "tool_rounds": toolCalls,
      "context_used": promptTokens + outputTokens,
    ]
    if let contextLimit { stats["context_limit"] = contextLimit }
    return ["stats": stats, "stop_reason": "eos", "assistant_context": answer]
  }
}

/// One `pi --mode rpc` process: JSONL commands in, JSONL records out (split on LF only, as the
/// protocol requires). Records reach `onRecord` on the main actor in order.
@MainActor
final class PiProcess {
  private let process = Process()
  private let input = Pipe()
  private let output = Pipe()
  private let errors = Pipe()
  private(set) var stderrTail = ""
  var onRecord: (([String: Any]) -> Void)?
  var onExit: ((Int32, String) -> Void)?
  let workingDirectory: URL
  let sessionID: String

  init(executable: URL, workingDirectory: URL, sessionID: String, key: String,
       agentDirectory: URL, sessionDirectory: URL, thinking: String?, appendSystemPrompt: String?,
       extensions: [URL] = []) {
    self.workingDirectory = workingDirectory
    self.sessionID = sessionID
    process.executableURL = executable
    var arguments = ["--mode", "rpc", "--agent-dir", agentDirectory.path, "--session-dir", sessionDirectory.path,
      "--session-id", sessionID, "--provider", PiModelConfiguration.provider, "--model", PiModelConfiguration.modelID,
      "--no-approve", "--offline"]
    if let thinking { arguments += ["--thinking", thinking] }
    if let appendSystemPrompt, !appendSystemPrompt.isEmpty { arguments += ["--append-system-prompt", appendSystemPrompt] }
    for url in extensions { arguments += ["--extension", url.path] }
    process.arguments = arguments
    process.currentDirectoryURL = workingDirectory
    var environment = ProcessInfo.processInfo.environment
    environment["PI_OFFLINE"] = "1"
    environment["PI_SKIP_VERSION_CHECK"] = "1"
    environment["MLXL3_PI_KEY"] = key
    // The `screenshot` extension runs the app itself as its helper.
    if let helper = Bundle.main.executablePath { environment[PiScreenshot.executableVariable] = helper }
    // Commands find the user's toolchains as in a terminal.
    environment["PATH"] = PiProcess.searchPath(environment["PATH"])
    process.environment = environment
    process.standardInput = input
    process.standardOutput = output
    process.standardError = errors
  }

  static func searchPath(_ inherited: String?) -> String {
    let home = FileManager.default.homeDirectoryForCurrentUser.path
    var folders = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin",
      home + "/.cargo/bin", home + "/.local/bin", home + "/.bun/bin"]
    let nvm = home + "/.nvm/versions/node"
    if let versions = try? FileManager.default.contentsOfDirectory(atPath: nvm),
      let newest = versions.filter({ $0.hasPrefix("v") }).sorted(by: { $0.compare($1, options: .numeric) == .orderedDescending }).first {
      folders.append(nvm + "/" + newest + "/bin")
    }
    for folder in (inherited ?? "").split(separator: ":").map(String.init) where !folders.contains(folder) { folders.append(folder) }
    return folders.joined(separator: ":")
  }

  var isRunning: Bool { process.isRunning }

  func start() throws {
    try process.run()
    let handle = output.fileHandleForReading
    let errorHandle = errors.fileHandleForReading
    let process = self.process
    // AGENT-2026-12-08-PI-THREADS: the two pipe reads and the exit wait block until pi
    // writes or leaves, so they run on threads of their own. As detached tasks they held
    // three threads of Swift's cooperative pool (as wide as the CPU count) for the whole
    // life of pi: on a 3-core runner one pi starved every other task, including the one
    // that kills a pi ignoring SIGTERM. The main queue keeps records and the exit in order.
    Thread.detachNewThread { [weak self] in
      var pending = Data()
      while true {
        let chunk = handle.availableData
        if chunk.isEmpty { break }
        pending.append(chunk)
        while let end = pending.firstIndex(of: 10) {
          var line = Data(pending[pending.startIndex..<end])
          pending.removeSubrange(pending.startIndex...end)
          if line.last == 13 { line.removeLast() }
          guard !line.isEmpty, let record = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else { continue }
          nonisolated(unsafe) let sendable = record
          DispatchQueue.main.async { MainActor.assumeIsolated { self?.onRecord?(sendable) } }
        }
        // A record larger than 64 MiB is not a record pi sends; drop it rather than grow.
        if pending.count > 64 << 20 { pending.removeAll() }
      }
    }
    Thread.detachNewThread { [weak self] in
      while true {
        let chunk = errorHandle.availableData
        if chunk.isEmpty { break }
        let text = String(decoding: chunk, as: UTF8.self)
        DispatchQueue.main.async {
          MainActor.assumeIsolated {
            guard let self else { return }
            self.stderrTail = String((self.stderrTail + text).suffix(4000))
          }
        }
      }
    }
    Thread.detachNewThread { [weak self] in
      process.waitUntilExit()
      let status = process.terminationStatus
      // Records read just before the exit are queued first; let the last ones arrive.
      DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) {
        MainActor.assumeIsolated { self?.onExit?(status, self?.stderrTail ?? "") }
      }
    }
  }

  func send(_ command: [String: Any]) -> Bool {
    guard process.isRunning, let data = try? JSONSerialization.data(withJSONObject: command) else { return false }
    do {
      try input.fileHandleForWriting.write(contentsOf: data + Data([10]))
      return true
    } catch { return false }
  }

  /// Closing stdin asks pi to shut down; a process that does not leave is killed.
  func stop() {
    try? input.fileHandleForWriting.close()
    let process = self.process
    guard process.isRunning else { return }
    process.terminate()
    DispatchQueue.global().asyncAfter(deadline: .now() + 3) {
      if process.isRunning { kill(process.processIdentifier, SIGKILL) }
    }
  }
}
