import Foundation

/// `ConversationStore.save` rewrites the whole workspace file; it must not multiply the disk
/// writes (macOS flagged 2 GB in 20 to 100 minutes: each save copied the history to `.backup`
/// and rewrote it, every second while typing) while keeping its safety: the previous version
/// stays in `.backup` and unreadable history is never overwritten.
@main struct ConversationStoreCheck {
    static func main() throws {
        var checks = 0
        func check(_ value: Bool, _ label: String) {
            precondition(value, label)
            checks += 1
        }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("mlxl3-store-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("conversations.json")
        let backup = file.appendingPathExtension("backup")
        func snapshot(_ model: String, prompt: String = "") -> WorkspaceSnapshot {
            WorkspaceSnapshot(selectedConversationID: nil, selectedModelName: model, conversations: [],
                              temperature: 0, topK: 0, repetitionPenalty: 1, systemPrompt: prompt)
        }
        func inode(_ url: URL) throws -> UInt64 {
            (try FileManager.default.attributesOfItem(atPath: url.path)[.systemFileNumber] as! NSNumber).uint64Value
        }
        func size(_ url: URL) throws -> Int {
            (try FileManager.default.attributesOfItem(atPath: url.path)[.size] as! NSNumber).intValue
        }
        // A history of about 1 MB, so copies would show in the byte count.
        let large = String(repeating: "history ", count: 128 * 1024)

        let store = ConversationStore(fileURL: file)
        try store.save(snapshot("a", prompt: large), revision: 1)
        let first = try size(file)
        check(store.bytesWritten == first, "the first save writes the file once")
        check(!FileManager.default.fileExists(atPath: backup.path), "no backup before a previous file exists")

        try store.save(snapshot("a", prompt: large), revision: 2)
        check(store.bytesWritten == first, "unchanged content is not rewritten")

        let previousInode = try inode(file)
        try store.save(snapshot("b", prompt: large), revision: 3)
        check(store.bytesWritten == first + (try size(file)), "a change writes the new file once, not a backup copy")
        check(try ConversationStore.load(from: file)?.selectedModelName == "b", "the new history is saved")
        check(try ConversationStore.load(from: backup)?.selectedModelName == "a", "the backup holds the previous history")
        check(try inode(backup) == previousInode && (try inode(file)) != previousInode, "the backup is the previous file, linked")

        // Typing: many saves with a growing draft-like change, each written once.
        let before = store.bytesWritten
        for revision in 4..<14 { try store.save(snapshot("typing \(revision)", prompt: large), revision: revision) }
        check(store.bytesWritten - before < 11 * first, "ten changes write about ten files, not twenty")
        check(try ConversationStore.load(from: backup)?.selectedModelName == "typing 12", "backup follows each save")

        // Revision order still wins over arrival order.
        try store.save(snapshot("stale", prompt: large), revision: 5)
        check(try ConversationStore.load(from: file)?.selectedModelName == "typing 13", "older revisions are ignored")

        // Another writer replaced the file with valid history: it is read, kept as backup, then replaced.
        try ConversationStore.write(snapshot("external"), to: file)
        try store.save(snapshot("after external", prompt: large), revision: 20)
        check(try ConversationStore.load(from: backup)?.selectedModelName == "external", "an external history is backed up")

        // Unreadable history on disk is never overwritten, even right after this store wrote.
        let unreadable = Data("{broken".utf8)
        try unreadable.write(to: file, options: .atomic)
        do {
            try store.save(snapshot("must not land"), revision: 21)
            preconditionFailure("unreadable history was overwritten")
        } catch {}
        check(try Data(contentsOf: file) == unreadable, "unreadable history kept as is")
        // Same size and date tricks cannot pass for this store's file: the inode differs.
        let fake = try JSONEncoder().encode(["x": 1])
        try fake.write(to: file, options: .atomic)
        do { try store.save(snapshot("must not land"), revision: 22); preconditionFailure("foreign JSON overwritten") } catch {}
        check(try Data(contentsOf: file) == fake, "foreign content kept as is")

        // Scheduling rules of StudioModel.schedulePersistence.
        check(PersistenceDelay.delay(generating: false, typing: false) == .seconds(1), "edits save after 1 s")
        check(PersistenceDelay.delay(generating: false, typing: true) == .seconds(2), "typing saves after a 2 s pause")
        check(PersistenceDelay.delay(generating: true, typing: true) == .seconds(30), "streaming saves every 30 s")
        check(PersistenceDelay.typingRestarts(pendingFor: .zero), "a keystroke restarts a fresh pause")
        check(PersistenceDelay.typingRestarts(pendingFor: .seconds(12.9)), "until 13 s")
        check(!PersistenceDelay.typingRestarts(pendingFor: .seconds(13)), "never past 15 s in all")
        print("Conversation store checks passed: \(checks)")
    }
}
