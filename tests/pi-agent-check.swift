import Combine
import Foundation

// AGENT-2026-12-05-PI-HARNESS: Agent mode through pi. Pure parts (the configuration pi reads,
// the event translation into the chat's bridge events), the RPC process client against a
// scripted fake pi, and, when the pinned pi binary is given (MLXL3_PI), one real pi turn against
// a fake OpenAI-compatible server that asks for a bash tool call.

@main struct PiAgentCheck {
  nonisolated(unsafe) static var count = 0
  nonisolated(unsafe) static var failures: [String] = []

  static func check(_ result: Bool, _ message: String) {
    count += 1
    if !result { failures.append(message) }
  }

  static func decode(_ value: [String: Any]) -> BridgeEvent? {
    guard let data = try? JSONSerialization.data(withJSONObject: value) else { return nil }
    return try? JSONDecoder().decode(BridgeEvent.self, from: data)
  }

  static func checkConfiguration() throws {
    let configuration = PiModelConfiguration(
      port: 43210, modelName: "Qwen4", contextWindow: 65_536, images: true, reasoningLevels: ["high", "low", "medium", "none"],
      temperature: 0.6, topK: 20, topP: 0.95, presencePenalty: 0, repetitionPenalty: 1)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("pi-config-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    try configuration.write(to: root)
    let models = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("models.json"))) as? [String: Any]
    let provider = ((models?["providers"] as? [String: Any])?["mlxl3"]) as? [String: Any]
    check(provider?["baseUrl"] as? String == "http://127.0.0.1:43210/v1", "provider points at the loopback server")
    check(provider?["apiKey"] as? String == "$MLXL3_PI_KEY", "key comes from the environment, never the file")
    check(provider?["api"] as? String == "openai-completions", "OpenAI chat completions")
    let model = (provider?["models"] as? [[String: Any]])?.first
    check(model?["id"] as? String == "local" && model?["contextWindow"] as? Int == 65_536, "model id and window")
    check(model?["maxTokens"] as? Int == 32_768, "answer budget is half the window")
    check(model?["input"] as? [String] == ["text", "image"], "images when the model takes them")
    check(model?["reasoning"] as? Bool == true, "reasoning model")
    let map = model?["thinkingLevelMap"] as? [String: Any]
    check(map?["off"] as? String == "none" && map?["high"] as? String == "high", "pi levels mapped to template levels")
    check(map?["minimal"] is NSNull && map?["xhigh"] is NSNull && map?["max"] is NSNull, "unsupported levels hidden")
    let sampling = model?["samplingParams"] as? [String: Any]
    check(sampling?["temperature"] as? Double == 0.6 && sampling?["top_k"] as? Int == 20 && sampling?["top_p"] as? Double == 0.95,
          "app sampling sent with each request")
    let settings = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("settings.json"))) as? [String: Any]
    check(settings?["cacheWarming"] as? String == "off", "no idle cache-warming request reaches the GPU")
    check(settings?["httpIdleTimeoutMs"] as? String == "disabled", "a long prefill is not cut")
    check(settings?["enableAnalytics"] as? Bool == false, "no analytics")
    let compaction = settings?["compaction"] as? [String: Any]
    check(compaction?["reserveTokens"] as? Int == 16_384, "compaction leaves a full answer")
    let small = PiModelConfiguration(port: 1024, modelName: "m", contextWindow: 4096, images: false, reasoningLevels: [],
      temperature: nil, topK: 0, topP: nil, presencePenalty: nil, repetitionPenalty: nil)
    let smallModel = (((small.modelsJSON()["providers"] as? [String: Any])?["mlxl3"] as? [String: Any])?["models"] as? [[String: Any]])?.first
    check(smallModel?["reasoning"] == nil && smallModel?["thinkingLevelMap"] == nil, "no reasoning without template levels")
    check(smallModel?["samplingParams"] == nil, "top_k 0 and missing values are not sent")
    check(smallModel?["input"] as? [String] == ["text"] && smallModel?["maxTokens"] as? Int == 2048, "text only, small budget")
    check(((small.settingsJSON()["compaction"] as? [String: Any])?["reserveTokens"]) as? Int == 2048, "small window reserve")
  }

  /// pi's per-token text is joined for display like the bridge's; order and every byte are kept.
  static func checkDeltaBuffer() {
    func delta(_ text: String, _ phase: String = "answer", _ request: String = "r") -> [String: Any] {
      ["type": "delta", "request_id": request, "phase": phase, "text": text]
    }
    func describe(_ events: [[String: Any]]) -> [String] {
      events.map { "\($0["type"] as? String ?? "?"):\($0["phase"] as? String ?? ""):\($0["text"] as? String ?? "")" }
    }
    var buffer = PiDeltaBuffer()
    check(buffer.add(delta("Hel")).isEmpty && buffer.add(delta("lo")).isEmpty, "text of one phase is held")
    check(describe(buffer.add(delta("Hmm", "thinking"))) == ["delta:answer:Hello"], "a new phase releases the joined text")
    check(describe(buffer.add(["type": "tool_start", "tool_call_id": "t"])) == ["delta:thinking:Hmm", "tool_start::"],
          "any other event comes after the text held before it")
    check(buffer.pending == nil && buffer.flush() == nil, "nothing is held after another event")
    check(buffer.add(delta("")).isEmpty && buffer.pending == nil, "empty text is dropped")
    _ = buffer.add(delta("a", "answer", "r1"))
    check(describe(buffer.add(delta("b", "answer", "r2"))) == ["delta:answer:a"], "another request releases the text")
    check(describe(buffer.flush().map { [$0] } ?? []) == ["delta:answer:b"], "flush releases the last text")

    // Deterministic random streams: the joined output carries the same text, in the same
    // order, and never two adjacent deltas of one request and phase.
    var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
    func next(_ bound: Int) -> Int {
      seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
      return Int((seed >> 33) % UInt64(bound))
    }
    var ok = true
    for _ in 0..<300 {
      var buffer = PiDeltaBuffer()
      var input: [[String: Any]] = [], output: [[String: Any]] = []
      for _ in 0..<(1 + next(40)) {
        let event: [String: Any]
        switch next(10) {
        case 0: event = ["type": "tool_result", "tool_call_id": "t\(next(3))"]
        case 1: event = ["type": "generation_status", "phase": "prefill"]
        default:
          let text = ["", "a", "é", "🙂", "word ", "\n", "```"][next(7)]
          event = delta(text, next(3) == 0 ? "thinking" : "answer", next(5) == 0 ? "r2" : "r1")
        }
        input.append(event)
        output += buffer.add(event)
      }
      output += buffer.flush().map { [$0] } ?? []
      func flat(_ events: [[String: Any]]) -> [String] {
        events.flatMap { event -> [String] in
          guard event["type"] as? String == "delta" else { return ["<\(event["type"] as? String ?? "")>"] }
          let key = "\(event["request_id"] as? String ?? "")/\(event["phase"] as? String ?? "")"
          return (event["text"] as? String ?? "").map { "\(key):\($0)" }
        }
      }
      if flat(input) != flat(output) { ok = false }
      for (a, b) in zip(output, output.dropFirst()) where a["type"] as? String == "delta" && b["type"] as? String == "delta"
        && a["request_id"] as? String == b["request_id"] as? String && a["phase"] as? String == b["phase"] as? String {
        ok = false
      }
      if output.contains(where: { $0["type"] as? String == "delta" && ($0["text"] as? String ?? "").isEmpty }) { ok = false }
    }
    check(ok, "300 random streams keep every character, its order and the other events")
  }

  /// The menu bar's engine memory under pi: `mlxl3 serve` keeps the model in a child bridge,
  /// so the memory of the server's whole process tree is counted, not the server alone.
  static func checkTreeMemory(python: String) async throws {
    let child = Process()
    child.executableURL = URL(fileURLWithPath: "/bin/sh")
    // The child leaves as soon as the shell is gone (and after 60 s at most).
    let script = "import os, time\nb = bytearray(300 << 20)\nend = time.time() + 60\n"
      + "while os.getppid() != 1 and time.time() < end: time.sleep(0.1)"
    child.arguments = ["-c", "'\(python)' -c '\(script)' & wait"]
    try child.run()
    defer { kill(child.processIdentifier, SIGKILL) }
    var tree: UInt64 = 0
    let deadline = Date().addingTimeInterval(20)
    while Date() < deadline {
      tree = MLXL3Bridge.treeMemoryFootprintBytes(for: child.processIdentifier) ?? 0
      if tree >= 280 << 20 { break }
      try await Task.sleep(for: .milliseconds(100))
    }
    let own = MLXL3Bridge.memoryFootprintBytes(for: child.processIdentifier) ?? .max
    check(tree >= 280 << 20 && own < 64 << 20,
          "a process tree's memory includes its child: tree \(tree >> 20) MiB, parent \(own >> 20) MiB")
    check(MLXL3Bridge.treeMemoryFootprintBytes(for: child.processIdentifier, depth: 0) == own,
          "depth 0 counts only the process itself")
  }

  static func checkTranslator() {
    let start = Date(timeIntervalSince1970: 1000)
    var translator = PiEventTranslator(requestID: "r1", startedAt: start, contextLimit: 65_536)
    var events: [[String: Any]] = []
    func feed(_ record: [String: Any], _ at: Double) { events += translator.translate(record, now: start.addingTimeInterval(at)) }
    feed(["type": "agent_start"], 0)
    feed(["type": "turn_start"], 0.01)
    feed(["type": "message_update", "assistantMessageEvent": ["type": "thinking_delta", "delta": "Let me look."]], 2)
    feed(["type": "message_update", "assistantMessageEvent": ["type": "toolcall_start"]], 2.5)
    feed(["type": "message_end", "message": ["role": "assistant", "usage": ["input": 900, "cacheRead": 100, "output": 40]]], 3)
    feed(["type": "tool_execution_start", "toolCallId": "call_1", "toolName": "bash", "args": ["command": "ls"]], 3.1)
    feed(["type": "tool_execution_end", "toolCallId": "call_1", "isError": false,
          "result": ["content": [["type": "text", "text": "a.txt"], ["type": "image", "data": "x"]]]], 3.2)
    feed(["type": "turn_start"], 3.3)
    feed(["type": "message_update", "assistantMessageEvent": ["type": "text_delta", "delta": "Done."]], 4)
    feed(["type": "message_end", "message": ["role": "assistant", "usage": ["input": 60, "cacheRead": 1000, "output": 10]]], 4.5)
    // A request that starts with a tool call (sent whole once generated) is left out of the rates.
    feed(["type": "turn_start"], 4.55)
    feed(["type": "message_update", "assistantMessageEvent": ["type": "toolcall_start"]], 4.58)
    feed(["type": "message_end", "message": ["role": "assistant", "usage": ["input": 5, "cacheRead": 1060, "output": 30]]], 4.59)
    feed(["type": "agent_settled", "aborted": false], 4.6)
    let decoded = events.compactMap(decode)
    check(decoded.count == events.count, "every translated event decodes as a bridge event (\(decoded.count)/\(events.count))")
    check(decoded.allSatisfy { $0.requestID == "r1" }, "every event carries the request id")
    let types = decoded.map(\.type)
    check(types == ["generation_status", "delta", "generation_status", "context_usage", "tool_start", "tool_result",
                    "generation_status", "delta", "context_usage", "generation_status", "generation_status", "context_usage", "complete"],
          "event order: \(types)")
    check(decoded[0].phase == "prefill" && decoded[2].phase == "tool_preparation", "prefill and tool preparation phases")
    check(decoded[1].phase == "thinking" && decoded[1].text == "Let me look.", "thinking delta")
    check(decoded[7].phase == "answer" && decoded[7].text == "Done.", "answer delta")
    check(decoded[3].usedTokens == 1040 && decoded[3].contextLimit == 65_536, "context use after a model reply")
    check(decoded[4].toolCallID == "call_1" && decoded[4].toolName == "bash" && decoded[4].serverName == "pi", "tool start")
    check(decoded[5].text == "a.txt\n[image]" && decoded[5].isError == false, "tool result text")
    let complete = decoded.last
    check(complete?.assistantContext == "Done.", "final answer")
    check(complete?.stats?.generatedTokens == 80 && complete?.stats?.promptTokens == 1065, "token counts")
    check(complete?.stats?.cachedPromptTokens == 2160 && complete?.stats?.evaluatedPromptTokens == 965
          && complete?.stats?.toolRounds == 1, "cached and evaluated tokens add up over the requests, tool count")
    // Read: 0.01 → 2 and 3.3 → 4 (2.69 s, 960 tokens); generation: 2 → 3 and 4 → 4.5 (1.5 s, 50 − 2 tokens).
    check(abs((complete?.stats?.prefillTps ?? 0) - 960 / 2.69) < 1e-3, "prompt read rate per request")
    check(abs((complete?.stats?.decodeTps ?? 0) - 48 / 1.5) < 1e-3, "generation rate per request: \(complete?.stats?.decodeTps ?? 0)")
    check(abs((complete?.stats?.ttftSeconds ?? 0) - 2) < 1e-9, "time to first output")
    check(abs((complete?.stats?.elapsedSeconds ?? 0) - 4.6) < 1e-6, "elapsed")
    check(translator.finished && translator.translate(["type": "turn_start"], now: start).isEmpty, "nothing after the end")

    var aborted = PiEventTranslator(requestID: "r2", startedAt: start)
    _ = aborted.translate(["type": "message_update", "assistantMessageEvent": ["type": "text_delta", "delta": "par"]], now: start)
    check(aborted.translate(["type": "agent_settled", "aborted": true], now: start).compactMap(decode).map(\.type) == ["cancelled"], "abort → cancelled")

    var failed = PiEventTranslator(requestID: "r3", startedAt: start)
    _ = failed.translate(["type": "message_end", "message": ["role": "assistant", "stopReason": "error", "errorMessage": "Connection refused"]], now: start)
    let failure = failed.translate(["type": "agent_settled"], now: start).compactMap(decode)
    check(failure.map(\.type) == ["error"] && failure.first?.message == "Connection refused", "provider error without an answer → error")

    var empty = PiEventTranslator(requestID: "r4", startedAt: start)
    check(empty.translate(["type": "message_update", "assistantMessageEvent": ["type": "text_delta", "delta": ""]], now: start).isEmpty, "empty delta dropped")
    check(empty.translate(["type": "tool_execution_start", "toolName": "bash"], now: start).isEmpty, "tool start without id dropped")
    check(empty.translate(["no": "type"], now: start).isEmpty, "record without type dropped")
    let odd = empty.translate(["type": "tool_execution_start", "toolCallId": "c", "toolName": "t", "args": "not json object"], now: start)
    check(odd.compactMap(decode).first?.type == "tool_start", "string arguments still decode")
    let long = empty.translate(["type": "tool_execution_end", "toolCallId": "c", "result": ["content": [["type": "text", "text": String(repeating: "x", count: 50_000)]]]], now: start)
    check((long.first?["text"] as? String)?.count == 20_000, "tool output shown up to 20 000 characters")
    let user = empty.translate(["type": "message_end", "message": ["role": "user", "usage": ["output": 99]]], now: start)
    check(user.isEmpty, "user messages do not count as output")
    check(empty.translate(["type": "agent_settled"], now: start).compactMap(decode).first?.type == "complete", "a turn without text still completes")
  }

  /// AGENT-2026-12-05-PI-TOOLCALL-TIMEOUT: a call the engine announces while the model writes it
  /// shows as a running row at once, and becomes the same row when pi runs it; a call cut off
  /// while written ends as failed instead of staying "Writing…".
  @MainActor static func checkAnnouncedCalls() {
    let start = Date(timeIntervalSince1970: 1000)
    // As pi 1.8.0's RPC mode writes it (recorded): the call's id and name in the event itself.
    func streaming(_ index: Int, _ id: String, _ name: String) -> [String: Any] {
      ["type": "message_update", "usage": [String: Any](),
       "assistantMessageEvent": ["type": "toolcall_start", "contentIndex": index, "id": id, "toolName": name]]
    }
    var translator = PiEventTranslator(requestID: "r", startedAt: start)
    var events: [[String: Any]] = []
    func feed(_ record: [String: Any]) { events += translator.translate(record, now: start) }
    feed(["type": "turn_start"])
    feed(["type": "message_update", "assistantMessageEvent": ["type": "text_delta", "delta": "Je l'écris."]])
    feed(streaming(1, "call_c_0", "write"))
    feed(streaming(1, "call_c_0", "write"))
    feed(["type": "message_update", "assistantMessageEvent": ["type": "toolcall_delta", "contentIndex": 1, "delta": ""]])
    feed(["type": "message_end", "message": ["role": "assistant", "stopReason": "toolUse"]])
    feed(["type": "tool_execution_start", "toolCallId": "call_c_0", "toolName": "write", "args": ["path": "a.py", "content": "x"]])
    feed(["type": "tool_execution_end", "toolCallId": "call_c_0", "isError": false, "result": ["content": [["type": "text", "text": "ok"]]]])
    feed(["type": "agent_settled", "aborted": false])
    let decoded = events.compactMap(decode)
    check(decoded.count == events.count, "announced call events decode")
    check(decoded.map(\.type) == ["generation_status", "delta", "tool_start", "tool_start", "tool_result", "complete"],
          "announced call: one start while written, one when run: \(decoded.map(\.type))")
    check(decoded[2].toolCallID == "call_c_0" && decoded[2].toolName == "write" && decoded[2].arguments == nil,
          "the row appears by name, before its arguments")
    check(decoded[3].toolCallID == "call_c_0" && decoded[3].arguments?.text.contains("a.py") == true, "the run fills the arguments")
    check(decoded.last?.stats?.toolRounds == 1, "an announced call counts once")

    // The timeline: one row, "Writing" while written and run, then done.
    let message = ChatMessage(role: .assistant, content: "", isStreaming: true)
    message.startTool(id: "call_c_0", serverName: "pi", toolName: "write")
    let writing = ToolCallPresentation(message.toolActivities[0])
    message.startTool(id: "call_c_0", serverName: "pi", toolName: "write", arguments: #"{"path":"a.py"}"#)
    check(message.toolActivities.count == 1 && message.parts.filter { $0.kind == .tool }.count == 1,
          "running an announced call keeps one row (\(message.toolActivities.count) activities)")
    check(message.toolActivities[0].arguments == #"{"path":"a.py"}"#, "the row gets the run's arguments")
    check(writing.title == L("Écriture", "Writing") && message.toolActivities[0].state == .running, "an announced write shows as Writing")
    message.finishTool(id: "call_c_0", result: "ok", isError: false)
    check(message.toolActivities[0].state == .complete, "then completes")

    // Cut off while written (the request timed out): the row fails, the turn reports the error.
    var cut = PiEventTranslator(requestID: "r", startedAt: start)
    var cutEvents: [[String: Any]] = []
    for record in [streaming(0, "call_d_0", "edit"),
                   ["type": "message_end", "message": ["role": "assistant", "stopReason": "error",
                    "errorMessage": "The operation timed out."]] as [String: Any],
                   ["type": "agent_settled", "aborted": false]] {
      cutEvents += cut.translate(record, now: start)
    }
    let cutDecoded = cutEvents.compactMap(decode)
    check(cutDecoded.map(\.type) == ["tool_start", "tool_result", "error"], "cut-off call: \(cutDecoded.map(\.type))")
    check(cutDecoded[1].toolCallID == "call_d_0" && cutDecoded[1].isError == true
          && cutDecoded[1].text?.contains("The operation timed out.") == true, "the cut-off row fails with the reason")

    // Stopped while written: the row fails, the turn is cancelled.
    var stopped = PiEventTranslator(requestID: "r", startedAt: start)
    _ = stopped.translate(streaming(0, "call_e_0", "bash"), now: start)
    let stop = stopped.translate(["type": "agent_settled", "aborted": true], now: start).compactMap(decode)
    check(stop.map(\.type) == ["tool_result", "cancelled"] && stop.first?.isError == true, "stopped call: \(stop.map(\.type))")

    // The same call found in the message being written (pi's in-process event form).
    var inline = PiEventTranslator(requestID: "r", startedAt: start)
    let found = inline.translate(["type": "message_update", "assistantMessageEvent": ["type": "toolcall_start", "contentIndex": 1],
      "message": ["content": [["type": "text", "text": "a"], ["type": "toolCall", "id": "call_f_0", "name": "read"]]]], now: start).compactMap(decode)
    check(found.first?.type == "tool_start" && found.first?.toolCallID == "call_f_0", "call found in the partial message")
    // A call without its name or id yet: the old "Preparing tool call" status.
    var bare = PiEventTranslator(requestID: "r", startedAt: start)
    let status = bare.translate(["type": "message_update", "assistantMessageEvent": ["type": "toolcall_start", "contentIndex": 0],
      "message": ["content": [["type": "toolCall", "id": "", "name": ""]]]], now: start).compactMap(decode)
    check(status.first?.phase == "tool_preparation", "no name: preparing status")
  }

  /// A fake pi: answers each command line with records, in chunks, with CRLF and U+2028.
  @MainActor static func checkProcess(root: URL) async throws {
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    let script = root.appendingPathComponent("fake-pi")
    let body = #"""
      #!/bin/sh
      printf '%s\n' "$@" > "$(dirname "$0")/arguments.txt"
      printf '%s' "$MLXL3_PI_KEY|$PI_OFFLINE" > "$(dirname "$0")/environment.txt"
      pwd > "$(dirname "$0")/cwd.txt"
      read line
      printf '%s\n' "$line" > "$(dirname "$0")/command.txt"
      printf '{"type":"agent_start"}\r\n{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"a\xe2\x80\xa8b"}}\n'
      printf '{"type":"agent_'
      sleep 0.2
      printf 'settled","aborted":false}\n'
      printf 'not json\n{"type":"tail"}'
      exit 3
      """#
    try Data(body.utf8).write(to: script)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
    let work = root.appendingPathComponent("work", isDirectory: true)
    try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
    let process = PiProcess(executable: script, workingDirectory: work, sessionID: "abc", key: "secret-key",
      agentDirectory: root.appendingPathComponent("agent"), sessionDirectory: root.appendingPathComponent("sessions"),
      thinking: "high", appendSystemPrompt: "/tmp/instructions.md")
    var records: [[String: Any]] = []
    var exit: (Int32, String)?
    process.onRecord = { records.append($0) }
    process.onExit = { exit = ($0, $1) }
    try process.start()
    check(process.send(["type": "prompt", "message": "hi"]), "command written")
    let deadline = Date().addingTimeInterval(15)
    while exit == nil && Date() < deadline { try await Task.sleep(for: .milliseconds(20)) }
    check(exit?.0 == 3, "exit status reported (\(String(describing: exit?.0)))")
    let types = records.compactMap { $0["type"] as? String }
    check(types == ["agent_start", "message_update", "agent_settled"], "records in order, split on LF only, partial tail dropped: \(types)")
    let delta = (records.dropFirst().first?["assistantMessageEvent"] as? [String: Any])?["delta"] as? String
    check(delta == "a\u{2028}b", "U+2028 stays inside a record")
    let arguments = (try? String(contentsOf: root.appendingPathComponent("arguments.txt"), encoding: .utf8)) ?? ""
    let expected = ["--mode", "rpc", "--agent-dir", root.appendingPathComponent("agent").path, "--session-dir",
      root.appendingPathComponent("sessions").path, "--session-id", "abc", "--provider", "mlxl3", "--model", "local",
      "--no-approve", "--offline", "--thinking", "high", "--append-system-prompt", "/tmp/instructions.md"]
    check(arguments.split(separator: "\n").map(String.init) == expected, "pi arguments: \(arguments)")
    check((try? String(contentsOf: root.appendingPathComponent("environment.txt"), encoding: .utf8)) == "secret-key|1", "key and offline mode in the environment")
    let cwd = (try? String(contentsOf: root.appendingPathComponent("cwd.txt"), encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines)
    check(cwd.map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().path } == work.resolvingSymlinksInPath().path, "pi runs in the task folder")
    let command = (try? Data(contentsOf: root.appendingPathComponent("command.txt"))).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
    check(command?["message"] as? String == "hi", "one JSON line per command")
    check(!process.send(["type": "abort"]), "no write after exit")

    // A pi that never leaves on its own is ended by stop().
    let stubborn = root.appendingPathComponent("stubborn-pi")
    try Data("#!/bin/sh\ntrap '' TERM\nwhile true; do sleep 1; done\n".utf8).write(to: stubborn)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: stubborn.path)
    let hung = PiProcess(executable: stubborn, workingDirectory: work, sessionID: "x", key: "k",
      agentDirectory: root, sessionDirectory: root, thinking: nil, appendSystemPrompt: nil)
    var hungExit: Int32?
    hung.onExit = { status, _ in hungExit = status }
    try hung.start()
    try await Task.sleep(for: .milliseconds(200))
    hung.stop()
    let hungDeadline = Date().addingTimeInterval(10)
    while hungExit == nil && Date() < hungDeadline { try await Task.sleep(for: .milliseconds(50)) }
    check(hungExit != nil && !hung.isRunning, "a pi ignoring SIGTERM is killed")
  }

  /// One real pi turn: the fake server asks for `bash`, then answers. Returns false when skipped.
  @MainActor static func checkRealPi(root: URL, pi: URL, python: String, server: URL) async throws -> Bool {
    let portFile = root.appendingPathComponent("port")
    let log = root.appendingPathComponent("requests.jsonl")
    let serverProcess = Process()
    serverProcess.executableURL = URL(fileURLWithPath: python)
    serverProcess.arguments = ["-I", server.path, portFile.path, log.path]
    serverProcess.standardOutput = FileHandle.nullDevice
    let serverErrors = root.appendingPathComponent("server.err")
    FileManager.default.createFile(atPath: serverErrors.path, contents: nil)
    serverProcess.standardError = try FileHandle(forWritingTo: serverErrors)
    try serverProcess.run()
    defer { if serverProcess.isRunning { serverProcess.terminate(); serverProcess.waitUntilExit() } }
    var port: Int?
    let portStarted = Date()
    let portDeadline = portStarted.addingTimeInterval(20)
    while port == nil && serverProcess.isRunning && Date() < portDeadline {
      port = (try? String(contentsOf: portFile, encoding: .utf8)).flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
      if port == nil { try await Task.sleep(for: .milliseconds(50)) }
    }
    guard let port else {
      // Say why: still starting, exited, or written somewhere else.
      let running = serverProcess.isRunning
      let errors = (try? String(contentsOf: serverErrors, encoding: .utf8)) ?? ""
      let files = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
      check(false, "fake server started: \(python) after \(Int(Date().timeIntervalSince(portStarted))) s, "
        + (running ? "still running" : "exit \(serverProcess.terminationStatus)")
        + ", files \(files.sorted()), stderr: \(errors.suffix(1500))")
      return true
    }
    let agent = root.appendingPathComponent("agent")
    let sessions = root.appendingPathComponent("sessions")
    let work = root.appendingPathComponent("task", isDirectory: true)
    try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
    let configuration = PiModelConfiguration(port: port, modelName: "Fake", contextWindow: 32_768, images: false,
      reasoningLevels: ["none", "low", "medium", "high"], temperature: 0.6, topK: 20, topP: 0.95, presencePenalty: nil, repetitionPenalty: nil)
    try configuration.write(to: agent)
    let instructions = root.appendingPathComponent("instructions.md")
    try Data("Always answer in one sentence.".utf8).write(to: instructions)
    let process = PiProcess(executable: pi, workingDirectory: work, sessionID: "11111111-2222-3333-4444-555555555555",
      key: "fake-key", agentDirectory: agent, sessionDirectory: sessions, thinking: "low", appendSystemPrompt: instructions.path)
    var translator = PiEventTranslator(requestID: "real", startedAt: Date(), contextLimit: 32_768)
    var events: [BridgeEvent] = []
    var exited = false
    process.onRecord = { record in
      events += translator.translate(record, now: Date()).compactMap(decode)
    }
    process.onExit = { _, _ in exited = true }
    try process.start()
    check(process.send(["id": "real", "type": "prompt", "message": "Write hello into a.txt"]), "prompt sent to pi")
    let deadline = Date().addingTimeInterval(90)
    while !translator.finished && !exited && Date() < deadline { try await Task.sleep(for: .milliseconds(50)) }
    check(translator.finished, "pi settled the turn (exited: \(exited)): \(process.stderrTail.suffix(800))")
    let types = events.map(\.type)
    check(types.contains("tool_start") && types.contains("tool_result") && types.last == "complete", "timeline: \(types)")
    check(events.first { $0.type == "tool_start" }?.toolName == "bash", "bash tool call shown")
    // The call streamed as the engine announces it: its row while written, then the same row run.
    let starts = events.filter { $0.type == "tool_start" }
    check(starts.count == 2 && starts.allSatisfy { $0.toolCallID == "call_1" } && starts[0].arguments == nil
          && starts[1].arguments?.text.contains("echo hello") == true,
          "announced call: row by name, then the same row with its arguments: \(starts.map { ($0.toolCallID ?? "", $0.arguments?.text ?? "nil") })")
    check((events.firstIndex { $0.type == "tool_start" } ?? .max) < (events.firstIndex { $0.type == "context_usage" } ?? .max),
          "the row appears before the model's reply ends")
    check(events.first { $0.type == "tool_result" }?.text?.contains("a.txt") == true, "tool output shown")
    check(events.last?.assistantContext == "Done: a.txt written.", "final answer")
    // The server's cached prompt tokens (OpenAI `prompt_tokens_details.cached_tokens`) reach the stats.
    check(events.last?.stats?.promptTokens == 1300 && events.last?.stats?.cachedPromptTokens == 1200,
          "cached prompt tokens: \(String(describing: events.last?.stats?.promptTokens)) / \(String(describing: events.last?.stats?.cachedPromptTokens))")
    check((try? String(contentsOf: work.appendingPathComponent("a.txt"), encoding: .utf8)) == "hello\n", "the command ran in the task folder")
    check(events.contains { $0.type == "delta" && $0.phase == "thinking" }, "reasoning shown as thinking")
    process.stop()
    let lines = ((try? String(contentsOf: log, encoding: .utf8)) ?? "").split(separator: "\n")
    let requests = lines.compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
    let posts = requests.filter { $0["POST"] != nil }
    check(posts.count == 2, "exactly two model requests, no warming or title request: \(posts.count)")
    check(requests.allSatisfy { $0["auth"] as? String == "Bearer fake-key" }, "every request carries the private key")
    let body = posts.first?["body"] as? [String: Any]
    check(body?["model"] as? String == "local" && body?["stream"] as? Bool == true, "streamed request for the local model")
    check(body?["temperature"] as? Double == 0.6 && body?["top_k"] as? Int == 20 && body?["top_p"] as? Double == 0.95, "app sampling in the request")
    check(body?["reasoning_effort"] as? String == "low", "thinking level sent as the template level")
    check(body?["max_completion_tokens"] as? Int == 16_384, "answer budget")
    let system = ((body?["messages"] as? [[String: Any]])?.first?["content"] as? String) ?? ""
    check(system.contains("Always answer in one sentence."), "app instructions appended to pi's prompt")
    let allowed: Set<String> = ["messages", "model", "max_completion_tokens", "reasoning_effort", "store", "stream", "stream_options",
      "tools", "temperature", "top_k", "top_p", "presence_penalty", "repetition_penalty", "tool_choice"]
    let unexpected = Set(body?.keys.map { $0 } ?? []).subtracting(allowed)
    check(unexpected.isEmpty, "only fields the engine accepts: \(unexpected.sorted())")
    let tools = (body?["tools"] as? [[String: Any]])?.compactMap { ($0["function"] as? [String: Any])?["name"] as? String } ?? []
    check(Set(["read", "bash", "edit", "write", "grep", "find", "ls"]).isSubset(of: Set(tools)), "pi tools offered: \(tools)")
    let saved = (try? FileManager.default.subpathsOfDirectory(atPath: sessions.path)) ?? []
    check(saved.contains { $0.hasSuffix(".jsonl") }, "session saved in the task's folder: \(saved)")
    return true
  }


  /// Opt-in GPU trial (MLXL3_PI_GPU_MODEL, MLXL3_PI_GPU_ENGINE): the real engine in `serve`, the
  /// real pi, the app's configuration and translation, on real tasks; writes a JSON report.
  @MainActor static func checkGPU(server: LocalServer, root: URL, pi: URL, model: String, engine: URL, report: URL?) async throws {
    guard let port = PiRuntime.freeLoopbackPort() else { check(false, "free port"); return }
    let context = Int(ProcessInfo.processInfo.environment["MLXL3_PI_GPU_CONTEXT"] ?? "") ?? 65_536
    let loadStart = Date()
    // As the app does when MTP is on for the model: the head path follows the serve options.
    let mtp = ProcessInfo.processInfo.environment["MLXL3_PI_GPU_MTP_HEAD"].map { ["--mtp-head", $0] } ?? []
    server.start(model: model, port: port, context: context, executable: engine, arguments: mtp, readiness: .seconds(900))
    while server.active && !server.running { try await Task.sleep(for: .milliseconds(100)) }
    guard server.running, let key = server.apiKey else { check(false, "model server ready: \(server.error ?? "") \(server.log.suffix(800))"); return }
    let loadSeconds = Date().timeIntervalSince(loadStart)
    let capabilities = try await StudioModel.piCapabilities(port: port, key: key)
    let bridgeInfo = capabilities["bridge"] as? [String: Any] ?? [:]
    let api = capabilities["api"] as? [String: Any] ?? [:]
    let levels = (bridgeInfo["reasoning_effort_template_levels"] as? [String]) ?? []
    let window = bridgeInfo["context_limit"] as? Int ?? context
    check(window > 0, "server reports its context limit")
    let configuration = PiModelConfiguration(port: port, modelName: model, contextWindow: window,
      images: api["images"] as? Bool == true, reasoningLevels: api["reasoning_effort"] as? Bool == true ? levels : [],
      temperature: 0.6, topK: 20, topP: 0.95, presencePenalty: 0, repetitionPenalty: 1)
    let agent = root.appendingPathComponent("agent")
    let sessions = root.appendingPathComponent("sessions")
    let work = root.appendingPathComponent("task", isDirectory: true)
    try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
    try configuration.write(to: agent)
    let thinking = levels.contains("low") ? "low" : nil
    let process = PiProcess(executable: pi, workingDirectory: work, sessionID: UUID().uuidString.lowercased(), key: key,
      agentDirectory: agent, sessionDirectory: sessions, thinking: thinking, appendSystemPrompt: nil)
    var translator: PiEventTranslator?
    var events: [BridgeEvent] = []
    var exited = false
    process.onRecord = { record in
      guard var current = translator else { return }
      events += current.translate(record, now: Date()).compactMap(decode)
      translator = current
    }
    process.onExit = { _, _ in exited = true }
    try process.start()
    var turns: [[String: Any]] = []

    func turn(_ name: String, _ prompt: String, abortAfterFirstOutput: Bool = false, limit: TimeInterval = 600) async throws -> [BridgeEvent] {
      events = []
      let started = Date()
      translator = PiEventTranslator(requestID: name, startedAt: started, contextLimit: window)
      check(process.send(["id": name, "type": "prompt", "message": prompt]), "\(name): prompt sent")
      var abortedAt: Date?
      let deadline = started.addingTimeInterval(limit)
      while translator?.finished != true && !exited && Date() < deadline {
        try await Task.sleep(for: .milliseconds(50))
        if abortAfterFirstOutput, abortedAt == nil, events.contains(where: { $0.type == "delta" }) {
          abortedAt = Date()
          _ = process.send(["type": "abort"])
        }
      }
      let last = events.last
      var row: [String: Any] = ["turn": name, "seconds": Date().timeIntervalSince(started), "events": events.map(\.type).joined(separator: ","),
        "tools": events.filter { $0.type == "tool_start" }.compactMap(\.toolName), "finished": translator?.finished == true]
      if let abortedAt { row["settle_after_abort_seconds"] = Date().timeIntervalSince(abortedAt) }
      if let stats = last?.stats {
        row["ttft"] = stats.ttftSeconds; row["decode_tps"] = stats.decodeTps; row["prefill_tps"] = stats.prefillTps
        row["prompt_tokens"] = stats.promptTokens; row["generated_tokens"] = stats.generatedTokens
        row["cached_prompt_tokens"] = stats.cachedPromptTokens ?? 0
      }
      if last?.type == "error" { row["error"] = last?.message ?? "" }
      row["answer"] = String((last?.assistantContext ?? "").prefix(400))
      turns.append(row)
      print("GPU turn \(name): \(row)")
      return events
    }

    let first = try await turn("create", "Create a file hello.py that prints exactly: hello from pi. Then run it with python3 and tell me what it printed.")
    check(first.last?.type == "complete", "create: turn completes")
    check(first.contains { $0.type == "tool_start" }, "create: the model used tools")
    let script = (try? String(contentsOf: work.appendingPathComponent("hello.py"), encoding: .utf8)) ?? ""
    check(script.contains("hello from pi"), "create: hello.py written in the task folder")
    let second = try await turn("edit", "Change hello.py so it prints exactly: bonjour. Run it again and tell me the output.")
    check(second.last?.type == "complete", "edit: turn completes")
    let edited = (try? String(contentsOf: work.appendingPathComponent("hello.py"), encoding: .utf8)) ?? ""
    check(edited.contains("bonjour") && !edited.contains("hello from pi"), "edit: hello.py changed")
    let stopped = try await turn("abort", "Write a very long essay (at least 3000 words) about the history of computing. Do not use tools.",
      abortAfterFirstOutput: true, limit: 120)
    check(stopped.last?.type == "cancelled", "abort: turn cancelled (\(stopped.last?.type ?? "none"))")
    check(((turns.last?["settle_after_abort_seconds"] as? Double) ?? 99) < 5, "abort: settled within 5 s")
    let after = try await turn("after-abort", "Reply with exactly the word: ready", limit: 300)
    check(after.last?.type == "complete", "after abort: the model answers again")
    process.stop()
    if let report {
      let value: [String: Any] = ["model": model, "engine": engine.path, "pi": pi.path, "context": window, "load_seconds": loadSeconds,
        "mtp": api["mtp"] as? Bool ?? false,
        "reasoning_levels": levels, "thinking": thinking ?? "none", "turns": turns, "failures": failures]
      try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys]).write(to: report)
    }
  }


  /// Opt-in GPU end to end through the app model itself (MLXL3_PI_APP_MODEL: a registered model
  /// name; MLXL3_EXECUTABLE: the engine; pi beside this binary in `pi/pi`, as in the app's
  /// Resources). Agent mode, two turns of one task, Stop, a task switch without a reload, eject.
  @MainActor static func checkApp(root: URL, model: String, path: String, modelType: String) async throws {
    func wait(_ seconds: Double, _ condition: () -> Bool) async throws -> Bool {
      let deadline = Date().addingTimeInterval(seconds)
      while !condition() && Date() < deadline { try await Task.sleep(for: .milliseconds(100)) }
      return condition()
    }
    let suite = "mlxl3.pi-app.\(UUID())"
    let preferences = UserDefaults(suiteName: suite)!
    defer { preferences.removePersistentDomain(forName: suite) }
    // No saved MTP choice: the check turns MTP on from the app, as a user does after an install.
    let studio = StudioModel(conversationFileURL: root.appendingPathComponent("history.json"),
                             updateManager: UpdateManager(releasesURL: root.appendingPathComponent("no-network.json")),
                             preferences: preferences, applicationIsActive: { true })
    check(PiRuntime.executable() != nil, "pi found beside the program, as in the app")
    do { try await appTurns(studio, model: model, path: path, modelType: modelType) } catch { check(false, "app turns: \(error)") }
    // The model always leaves memory before the check ends.
    studio.ejectModel()
    check(try await wait(60) { !studio.piServer.active }, "eject stops the model server")
    check(!studio.piAgentActive, "eject leaves Agent server mode")
  }

  @MainActor static func appTurns(_ studio: StudioModel, model: String, path: String, modelType: String) async throws {
    func wait(_ seconds: Double, _ condition: () -> Bool) async throws -> Bool {
      let deadline = Date().addingTimeInterval(seconds)
      while !condition() && Date() < deadline { try await Task.sleep(for: .milliseconds(100)) }
      return condition()
    }
    studio.models = [LocalModel(name: model, path: path, modelType: modelType, format: "EXL3", bits: 2.65,
                                sizeBytes: 1, modules: 1, addedAt: "", size: "1 B")]
    studio.selectMode(.agent)
    studio.selectModel(model)
    let ready = try await wait(900) { studio.engineState.isReady && studio.piModelRunning }
    check(ready, "Agent model ready through the server: \(studio.engineState) \(studio.piServer.error ?? "")")
    guard ready else { return }
    check(studio.piAgentActive && studio.piServer.running, "Agent mode runs the model server")
    var port = studio.piServer.port
    print("App identity: \(studio.runtimeIdentity ?? "")")
    let engineBytes = studio.engineMemoryFootprintBytes ?? 0
    print("Engine memory: \(engineBytes) bytes")
    check(engineBytes > 1 << 30, "the model server's memory is shown: \(engineBytes) bytes")
    if modelType == "qwen4_moe" {
      check(studio.runtimeIdentity?.contains("MTP") == false && !studio.mtpEnabled, "no saved choice: the server starts without MTP")
      check(studio.mtpAvailable && studio.mtpBuiltIn, "the MTP control is usable in Agent mode")
      studio.setMTPEnabled(true)
      check(studio.mtpRememberedEnabled, "the MTP choice is remembered")
      let reloaded = try await wait(900) { studio.engineState.isReady && studio.piModelRunning }
      check(reloaded, "turning MTP on restarts the model server: \(studio.engineState) \(studio.piServer.error ?? "")")
      guard reloaded else { return }
      check(studio.piServer.port != nil, "the restarted server has a port")
      port = studio.piServer.port
      print("App identity with MTP: \(studio.runtimeIdentity ?? "")")
      check(studio.mtpEnabled && studio.mtpActive == true && studio.mtpError == nil, "MTP is on after the restart: \(studio.mtpError ?? "")")
    }
    check(studio.runtimeIdentity?.contains("MTP") == true, "the server runs with the model's MTP head")

    func send(_ text: String, stopAfterFirstText: Bool = false) async throws -> ChatMessage? {
      studio.draft = text
      // After a turn the app saves the task's files; the composer waits for it, so does this.
      _ = try await wait(120) { studio.canSend }
      check(studio.canSend, "can send: \(studio.sendBlockReason ?? "")")
      let before = studio.currentConversation?.messages.count ?? 0
      studio.send()
      var stopped = false
      let finished = try await wait(600) {
        guard (studio.currentConversation?.messages.count ?? 0) >= before + 2,
              studio.currentConversation?.messages.last?.role == .assistant else { return false }
        if stopAfterFirstText, !stopped, let last = studio.currentConversation?.messages.last,
           !(last.content.isEmpty && last.thinking.isEmpty) {
          stopped = true
          studio.stopGeneration()
        }
        return !studio.isGenerating && studio.currentConversation?.messages.last?.isStreaming == false
      }
      check(finished, "turn finished: \(text.prefix(30))")
      return studio.currentConversation?.messages.last
    }
    guard let workspace = studio.agentWorkspaceURL else { check(false, "task folder"); return }
    let first = try await send("Create a file hello.py that prints exactly: hello from pi. Run it with python3 and tell me the output.")
    check(first?.error == nil && first?.content.isEmpty == false, "first answer: \(first?.error ?? "") \(first?.content.prefix(200) ?? "")")
    check(first?.toolActivities.isEmpty == false, "tool rows in the timeline")
    check(first?.stats?.generatedTokens ?? 0 > 0, "statistics kept: \(String(describing: first?.stats))")
    check(((try? String(contentsOf: workspace.appendingPathComponent("hello.py"), encoding: .utf8)) ?? "").contains("hello from pi"),
          "hello.py written in the task's folder \(workspace.path)")
    // Streaming text reaches the view joined like the bridge's (about every 50 ms), not token
    // by token: token-sized updates restart the response view's fade and make it stutter.
    final class Times { var values: [Double] = [] }
    let times = Times()
    studio.draft = "Write about 250 words about rivers, in plain prose. Do not use any tool."
    _ = try await wait(120) { studio.canSend }
    let count = studio.currentConversation?.messages.count ?? 0
    studio.send()
    _ = try await wait(30) { (studio.currentConversation?.messages.count ?? 0) >= count + 2 }
    let subscription = studio.currentConversation?.messages.last?.revisionChanged.sink {
      times.values.append(ProcessInfo.processInfo.systemUptime)
    }
    let prose = try await wait(600) { !studio.isGenerating && studio.currentConversation?.messages.last?.isStreaming == false }
    subscription?.cancel()
    let gaps = zip(times.values.dropFirst(), times.values).map { $0 - $1 }
    let quick = gaps.filter { $0 < 0.03 }.count
    print("Streaming updates: \(times.values.count), under 30 ms apart: \(quick)")
    check(prose && times.values.count > 20 && Double(quick) <= 0.2 * Double(gaps.count),
          "streamed text arrives in joined batches: \(times.values.count) updates, \(quick) under 30 ms apart")
    let second = try await send("Change that file so it prints exactly: bonjour. Run it again.")
    check(second?.error == nil, "second answer: \(second?.error ?? "")")
    check(((try? String(contentsOf: workspace.appendingPathComponent("hello.py"), encoding: .utf8)) ?? "").contains("bonjour"),
          "the same pi session remembered the file")
    check(studio.currentConversation?.contextUsage != nil, "context use shown")
    let stopped = try await send("Write a very long essay (at least 3000 words) about the history of computing. Do not use tools.",
                                 stopAfterFirstText: true)
    check(stopped?.error != nil, "stopped turn marked: \(stopped?.error ?? "none")")
    check(studio.engineState.isReady && studio.piServer.port == port, "the model stays loaded after Stop")
    let after = try await send("Reply with exactly the word: ready")
    check(after?.error == nil && after?.content.isEmpty == false, "answers after Stop: \(after?.error ?? "")")
    studio.newConversation()
    try await Task.sleep(for: .seconds(1))
    check(studio.engineState.isReady && studio.piServer.port == port, "a new task keeps the loaded model")
    let other = try await send("Reply with exactly the word: other")
    check(other?.error == nil && other?.content.isEmpty == false, "a second task answers: \(other?.error ?? "")")
  }

  @MainActor static func main() async {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("pi-agent-check-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    do {
      try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
      try checkConfiguration()
      checkTranslator()
      checkAnnouncedCalls()
      checkDeltaBuffer()
      try await checkProcess(root: root.appendingPathComponent("process"))
      let environment = ProcessInfo.processInfo.environment
      if let piPath = environment["MLXL3_PI"], let python = environment["MLXL3_TEST_PYTHON"], let server = environment["MLXL3_PI_FAKE_SERVER"],
         FileManager.default.isExecutableFile(atPath: piPath) {
        let real = root.appendingPathComponent("real")
        try FileManager.default.createDirectory(at: real, withIntermediateDirectories: true)
        try await checkTreeMemory(python: python)
        _ = try await checkRealPi(root: real, pi: URL(fileURLWithPath: piPath), python: python, server: URL(fileURLWithPath: server))
        print("Real pi turn checked with \(piPath)")
      } else {
        print("Real pi turn NOT run: set MLXL3_PI, MLXL3_TEST_PYTHON and MLXL3_PI_FAKE_SERVER")
      }
      if let model = environment["MLXL3_PI_GPU_MODEL"], let engine = environment["MLXL3_PI_GPU_ENGINE"], let piPath = environment["MLXL3_PI"] {
        let gpu = root.appendingPathComponent("gpu")
        try FileManager.default.createDirectory(at: gpu, withIntermediateDirectories: true)
        let server = LocalServer()
        do {
          try await checkGPU(server: server, root: gpu, pi: URL(fileURLWithPath: piPath), model: model, engine: URL(fileURLWithPath: engine),
                             report: environment["MLXL3_PI_GPU_REPORT"].map { URL(fileURLWithPath: $0) })
        } catch { failures.append("GPU trial: \(error)") }
        // The model leaves memory before the check ends.
        server.stop()
        while server.active { try await Task.sleep(for: .milliseconds(100)) }
        print("GPU trial run with \(model)")
      }
      if let model = environment["MLXL3_PI_APP_MODEL"], let path = environment["MLXL3_PI_APP_MODEL_PATH"] {
        let app = root.appendingPathComponent("app")
        try FileManager.default.createDirectory(at: app, withIntermediateDirectories: true)
        try await checkApp(root: app, model: model, path: path, modelType: environment["MLXL3_PI_APP_MODEL_TYPE"] ?? "qwen4_moe")
        print("App end to end run with \(model)")
      }
    } catch {
      failures.append("unexpected error: \(error)")
    }
    if failures.isEmpty {
      print("pi agent check passed (\(count) checks)")
    } else {
      for failure in failures { FileHandle.standardError.write(Data("FAIL: \(failure)\n".utf8)) }
      exit(1)
    }
  }
}
