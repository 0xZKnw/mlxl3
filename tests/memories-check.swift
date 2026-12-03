import Foundation

/// Memories (Settings › Conversations): limits, persistence, and what the engine receives.
/// The production path is driven end to end: `send()` builds the prompt and the bridge
/// starts the fixture engine, whose `file-import` model answers with the messages it got.
@main struct MemoriesCheck {
    @MainActor static func main() async throws {
        var checks = 0
        func check(_ value: Bool, _ label: String) {
            precondition(value, label)
            checks += 1
        }
        func wait(_ predicate: @MainActor () -> Bool) async throws {
            for _ in 0..<500 { if predicate() { return }; try await Task.sleep(for: .milliseconds(20)) }
            preconditionFailure("Fixture timed out")
        }

        // ----- Pure rules -----
        check(Memories.normalized("  Alex \n\n  aime  le Rust \n") == "Alex aime  le Rust", "trimmed, lines folded")
        check(Memories.normalized(" \n\t ") == nil && Memories.normalized("") == nil, "empty refused")
        let longest = String(repeating: "é", count: Memories.maxEntryCharacters)
        check(Memories.normalized(longest) == longest, "the limit itself is accepted")
        check(Memories.normalized(longest + "x") == nil, "one character over is refused")

        let a = MemoryEntry(text: "A"), b = MemoryEntry(text: "B"), c = MemoryEntry(text: "C")
        check(Memories.block([a, b], ids: []) == "", "no frozen ids, no block")
        check(Memories.block([], ids: [a.id]) == "", "deleted memories leave no block")
        let block = Memories.block([a, b, c], ids: [c.id, a.id, UUID()])
        check(block == Memories.instruction + "\n- A\n- C", "frozen subset, in the user's order, unknown ids ignored")

        let duplicate = MemoryEntry(id: a.id, text: "A again")
        let multiline = MemoryEntry(text: "two\nlines")
        let restored = Memories.restored([a, duplicate, multiline, b])
        check(restored == [a, b], "restore drops duplicates and unnormalized text")
        let big = (0..<9).map { _ in MemoryEntry(text: String(repeating: "x", count: 500)) }
        check(Memories.totalCharacters(Memories.restored(big)) == 4000 && Memories.restored(big).count == 8, "restore stops at the total limit")
        let many = (0..<70).map { MemoryEntry(text: "m\($0)") }
        check(Memories.restored(many).count == Memories.maxEntries, "restore stops at the count limit")
        check(Memories.restored(nil).isEmpty, "absent memories restore empty")
        check(Memories.valid([a, b]) && !Memories.valid([a, duplicate]) && !Memories.valid(big) && !Memories.valid([multiline]), "valid")

        // ----- Snapshots: new fields round-trip, old files still load -----
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("mlxl3-memories-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var conversation = Conversation()
        conversation.memoryIDs = [a.id]
        var snapshot = WorkspaceSnapshot(selectedConversationID: nil, selectedModelName: nil, conversations: [conversation.snapshot],
                                         temperature: 0, topK: 0, repetitionPenalty: 1, systemPrompt: "")
        snapshot.memories = [a, b]
        let file = root.appendingPathComponent("round-trip.json")
        try ConversationStore.write(snapshot, to: file)
        let loaded = try ConversationStore.load(from: file)!
        // Workspace dates are ISO 8601 to the second: compare what the feature uses.
        check(loaded.memories?.map(\.id) == [a.id, b.id] && loaded.memories?.map(\.text) == ["A", "B"], "memories persist")
        check(Conversation(snapshot: loaded.conversations[0]).memoryIDs == [a.id], "frozen ids persist")
        var legacy = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as! [String: Any]
        legacy.removeValue(forKey: "memories")
        legacy["conversations"] = (legacy["conversations"] as! [[String: Any]]).map { row in
            var row = row; row.removeValue(forKey: "memoryIDs"); return row
        }
        try JSONSerialization.data(withJSONObject: legacy).write(to: file)
        let old = try ConversationStore.load(from: file)!
        check(old.memories == nil && Conversation(snapshot: old.conversations[0]).memoryIDs == nil, "files without memories load")

        // ----- StudioModel: editing, limits, persistence -----
        setenv("MLXL3_EXECUTABLE", CommandLine.arguments[1], 1)
        setenv("MLXL3_HOME", root.path, 1)
        let suite = "mlxl3.memories.\(UUID())"
        let preferences = UserDefaults(suiteName: suite)!
        defer { preferences.removePersistentDomain(forName: suite) }

        let history = root.appendingPathComponent("history.json")
        let studio = StudioModel(conversationFileURL: history, preferences: preferences)
        check(!studio.memoriesEnabled && studio.memories.isEmpty, "off and empty by default")
        check(studio.addMemory("  \n ") != nil && studio.addMemory(longest + "x") != nil && studio.memories.isEmpty, "invalid text refused")
        check(studio.addMemory("Je m’appelle Alex.") == nil, "add")
        check(studio.addMemory("Réponds\nen français.") == nil && studio.memories[1].text == "Réponds en français.", "added text normalized")
        for index in 0..<7 { check(studio.addMemory(String(repeating: "\(index)", count: 500)) == nil, "fill up to 3538 characters") }
        check(Memories.totalCharacters(studio.memories) <= Memories.maxTotalCharacters, "total limit kept")
        let full = studio.memories
        check(studio.addMemory(String(repeating: "z", count: 500)) != nil && studio.memories == full, "over the total: refused, unchanged")
        for entry in full.dropFirst(2) { studio.deleteMemory(entry.id) }
        check(studio.memories.map(\.text) == ["Je m’appelle Alex.", "Réponds en français."], "delete")
        let alex = studio.memories[0].id
        check(studio.updateMemory(alex, text: "") != nil && studio.memories[0].text == "Je m’appelle Alex.", "empty edit refused")
        studio.setMemoriesEnabled(true)
        check(preferences.bool(forKey: Memories.preferenceKey), "switch saved")

        // ----- End to end through the bridge -----
        studio.models = [LocalModel(name: "file-import", path: root.path, modelType: "fixture", format: "EXL3", bits: 3,
                                    sizeBytes: 1, modules: 1, addedAt: "", size: "1 B")]
        studio.selectModel("file-import")
        try await wait { studio.engineState.isReady }
        func send(_ text: String) async throws -> [[String: Any]] {
            studio.draft = text
            studio.send()
            try await wait { !studio.isGenerating && studio.currentConversation?.messages.last?.isStreaming == false }
            let answer = studio.currentConversation!.messages.last!.content
            return try JSONSerialization.jsonObject(with: Data(answer.utf8)) as! [[String: Any]]
        }
        func system(_ messages: [[String: Any]]) -> String? {
            messages.first?["role"] as? String == "system" ? messages.first?["content"] as? String : nil
        }

        studio.systemPrompt = "Be brief."
        let first = try await send("Bonjour")
        let firstSystem = system(first)
        check(firstSystem == "Be brief.\n\n" + Memories.instruction + "\n- Je m’appelle Alex.\n- Réponds en français.",
              "the engine receives the memories after the system prompt")
        let original = studio.currentConversation!.id
        check(studio.currentConversation!.memoryIDs == studio.memories.map(\.id), "first message freezes the memories")

        check(studio.addMemory("J’utilise un Mac M5.") == nil, "add later")
        let second = try await send("Et ensuite ?")
        check(system(second) == firstSystem, "a later memory leaves the conversation's prompt (and cache) unchanged")

        check(studio.branchConversation(at: studio.currentConversation!.messages[1].id), "branch")
        check(studio.currentConversation!.memoryIDs == studio.conversations.first { $0.id == original }!.memoryIDs, "a branch keeps the original's memories")

        studio.newConversation()
        let fresh = try await send("Nouvelle question")
        check(system(fresh)?.hasSuffix("- J’utilise un Mac M5.") == true, "a new conversation gets every memory")

        check(studio.updateMemory(alex, text: "Je m’appelle Sam.") == nil, "edit")
        studio.selectConversation(original)
        let edited = try await send("Comment je m’appelle ?")
        check(system(edited) == "Be brief.\n\n" + Memories.instruction + "\n- Je m’appelle Sam.\n- Réponds en français.",
              "an edit reaches older conversations")

        studio.clearMemories()
        let cleared = try await send("Encore ?")
        check(system(cleared) == "Be brief.", "deleted memories leave every prompt")

        check(studio.addMemory("Préfère les tableaux.") == nil, "add again")
        studio.setMemoriesEnabled(false)
        studio.newConversation()
        studio.systemPrompt = ""
        let off = try await send("Sans mémoire")
        check(system(off) == nil && off.first?["role"] as? String == "user", "switched off: nothing is added")
        studio.setMemoriesEnabled(true)
        let on = try await send("Avec mémoire")
        check(system(on) == Memories.instruction + "\n- Préfère les tableaux.", "switched back on: the conversation's memories return")

        studio.ejectModel()
        check(studio.persistNow(), "save")
        let reopened = StudioModel(conversationFileURL: history, isPreview: true, preferences: preferences)
        check(reopened.memoriesEnabled && reopened.memories.map(\.text) == ["Préfère les tableaux."], "memories and switch survive a restart")
        check(reopened.conversations.first { $0.id == original }?.memoryIDs?.count == 2, "conversation ids survive a restart")

        // A backup's memories are imported after the current ones.
        var backup = WorkspaceSnapshot(selectedConversationID: nil, selectedModelName: nil, conversations: [],
                                       temperature: 0, topK: 0, repetitionPenalty: 1, systemPrompt: "")
        backup.memories = [MemoryEntry(text: "Vient d’une sauvegarde."), reopened.memories[0]]
        let backupURL = root.appendingPathComponent("backup.json")
        try ConversationStore.write(backup, to: backupURL)
        reopened.importWorkspace(from: backupURL)
        check(reopened.memories.map(\.text) == ["Préfère les tableaux.", "Vient d’une sauvegarde."], "import adds unknown memories")

        print("Memories checks passed: \(checks)")
    }
}
