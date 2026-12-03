import Foundation

/// One fact the user asked the app to remember across conversations. Memories stay in the
/// workspace file on this Mac; the user adds, edits and deletes them in Settings.
struct MemoryEntry: Codable, Identifiable, Equatable, Sendable {
    let id: UUID
    var text: String
    let createdAt: Date

    init(id: UUID = UUID(), text: String, createdAt: Date = Date()) {
        self.id = id
        self.text = text
        self.createdAt = createdAt
    }
}

/// Limits and prompt text of the memory feature.
///
/// A conversation keeps the ids of the memories that existed when its first message was sent
/// (`Conversation.memoryIDs`). Its system prompt then holds those memories only: one added
/// later does not change the start of an existing conversation, so the engine keeps reusing
/// its prompt cache. An edit or a deletion applies everywhere, because the user asked for it.
enum Memories {
    static let preferenceKey = "studio.memoriesEnabled"
    /// Characters of one memory.
    static let maxEntryCharacters = 500
    /// Characters of all memories together, so the block stays a small part of the context.
    static let maxTotalCharacters = 4000
    static let maxEntries = 64

    /// The text to store for `text`: trimmed, line breaks folded to spaces (one memory is one
    /// bullet of the prompt), nil when empty or over the per-memory limit.
    static func normalized(_ text: String) -> String? {
        let folded = text.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !folded.isEmpty, folded.count <= maxEntryCharacters else { return nil }
        return folded
    }

    static func totalCharacters(_ entries: [MemoryEntry]) -> Int {
        entries.reduce(0) { $0 + $1.text.count }
    }

    /// Whether `entries` respect every limit (used on load and before each change).
    static func valid(_ entries: [MemoryEntry]) -> Bool {
        entries.count <= maxEntries
            && totalCharacters(entries) <= maxTotalCharacters
            && Set(entries.map(\.id)).count == entries.count
            && entries.allSatisfy { normalized($0.text) == $0.text }
    }

    /// The memories a saved workspace may restore: the valid ones, in order, within the limits.
    static func restored(_ entries: [MemoryEntry]?) -> [MemoryEntry] {
        var kept: [MemoryEntry] = []
        var seen = Set<UUID>()
        var total = 0
        for entry in entries ?? [] {
            guard kept.count < maxEntries, normalized(entry.text) == entry.text,
                  seen.insert(entry.id).inserted, total + entry.text.count <= maxTotalCharacters else { continue }
            kept.append(entry)
            total += entry.text.count
        }
        return kept
    }

    static let instruction = """
        Memory: facts the user asked you to remember across conversations. Use them only when they \
        are relevant to the request, and do not mention this list unless the user asks about it. \
        You cannot add, change or delete memories yourself: the user manages them in the app's \
        Settings, so never claim you saved or forgot something.
        """

    /// The system prompt block for the memories of `entries` whose ids are in `ids`, in the
    /// user's order; empty when there are none.
    static func block(_ entries: [MemoryEntry], ids: [UUID]) -> String {
        let frozen = Set(ids)
        let lines = entries.filter { frozen.contains($0.id) }.map { "- " + $0.text }
        return lines.isEmpty ? "" : instruction + "\n" + lines.joined(separator: "\n")
    }
}
