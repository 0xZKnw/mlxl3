import CryptoKit
import Darwin
import Foundation

struct WorkspaceSnapshot: Codable, Sendable {
    static let currentVersion = 2

    let version: Int
    let selectedConversationID: UUID?
    let selectedModelName: String?
    var conversations: [ConversationSnapshot]
    let temperature: Double
    let topK: Int
    let repetitionPenalty: Double
    let systemPrompt: String
    var projects: [WorkspaceProject]? = nil
    var profiles: [GenerationProfile]? = nil
    var documents: [LibraryDocument]? = nil
    var responseSchema: String? = nil
    var labSamples: [LabSample]? = nil
    var labUsage: LabUsageLedger? = nil
    var drafts: [ConversationDraft]? = nil
    var topP: Double? = nil
    var presencePenalty: Double? = nil
    /// What the user asked the app to remember across conversations (see `Memories`).
    var memories: [MemoryEntry]? = nil

    init(
        selectedConversationID: UUID?,
        selectedModelName: String?,
        conversations: [ConversationSnapshot],
        temperature: Double,
        topK: Int,
        repetitionPenalty: Double,
        systemPrompt: String,
        projects: [WorkspaceProject] = [],
        profiles: [GenerationProfile] = [],
        documents: [LibraryDocument] = [],
        responseSchema: String = ""
    ) {
        version = Self.currentVersion
        self.selectedConversationID = selectedConversationID
        self.selectedModelName = selectedModelName
        self.conversations = conversations
        self.temperature = temperature
        self.topK = topK
        self.repetitionPenalty = repetitionPenalty
        self.systemPrompt = systemPrompt
        self.projects = projects
        self.profiles = profiles
        self.documents = documents
        self.responseSchema = responseSchema
    }
}

struct ConversationSnapshot: Codable, Sendable {
    let id: UUID
    let title: String
    let messages: [ChatMessageSnapshot]
    let createdAt: Date
    var contextUsage: ContextUsage? = nil
    var isPinned: Bool? = nil
    var projectID: UUID? = nil
    var parentConversationID: UUID? = nil
    var agent: Bool? = nil
    var updatedAt: Date? = nil
    /// Agent: the user's folder the task works in directly (canonical path); nil: its own copy.
    var agentFolder: String? = nil
    var contextSummary: ConversationSummary? = nil
    /// The memories this conversation was started with (see `Memories`); nil: none.
    var memoryIDs: [UUID]? = nil
}

/// The model's own summary of the oldest turns of a conversation (written by the engine
/// when they filled the context). The messages stay in the history the user reads.
struct ConversationSummary: Codable, Equatable, Sendable {
    /// Head of the first kept message, exactly as the engine wrote it (same text, same cache).
    let prefix: String
    /// The user message the model's view of the conversation now starts at.
    let firstKept: UUID
}

struct ConversationDraft: Codable, Sendable {
    let conversationID: UUID
    let text: String
    let attachments: [ChatAttachment]

    // Text is embedded, so restoring a draft never rereads a missing source file.
    var valid: Bool {
        text.utf8.count <= 64 * 1024 && attachments.count <= 8
            && attachments.allSatisfy { $0.text.utf8.count <= ChatAttachmentImporter.maxTextBytes && ($0.image?.withinLimits ?? true) }
            && attachments.reduce(0, { $0 + ($1.image?.data.count ?? 0) }) <= ChatAttachmentImporter.maxTotalImageBytes
    }
    var byteCount: Int { text.utf8.count + attachments.reduce(0) { $0 + $1.text.utf8.count + ($1.image?.data.count ?? 0) } }
}

struct ChatMessageSnapshot: Codable, Sendable {
    let id: UUID
    let role: String
    let content: String
    let thinking: String
    let wasStreaming: Bool
    let stats: GenerationStats?
    let error: String?
    let toolActivities: [ToolActivity]?
    let cacheContext: String?
    var parts: [AssistantPart]? = nil
    var turnContext: String? = nil
    var attachments: [ChatAttachment]? = nil
    var sources: [DocumentExcerpt]? = nil
}

final class ConversationStore: @unchecked Sendable {
    let fileURL: URL
    private let queue = DispatchQueue(label: "io.mlxl3.conversation-writer")
    private var latestRevision = -1
    /// The file this store last wrote, identified on disk so a later save knows the history
    /// there is its own (readable, already backed up) and was not replaced by someone else.
    private var written: WrittenFile?
    private var savedBytes = 0
    /// Bytes `save` put on disk, for tests and diagnostics. Not callable from `queue`.
    var bytesWritten: Int { queue.sync { savedBytes } }

    struct WrittenFile: Equatable {
        let digest: SHA256.Digest
        let inode: UInt64
        let size: Int
        let modified: Date
    }

    init(fileURL: URL = ConversationStore.defaultFileURL()) {
        self.fileURL = fileURL
    }

    static func defaultFileURL() -> URL {
        if let override = ProcessInfo.processInfo.environment["MLXL3_CONVERSATIONS_PATH"],
           !override.isEmpty {
            return URL(fileURLWithPath: (override as NSString).expandingTildeInPath)
        }
        let root = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first ?? FileManager.default.homeDirectoryForCurrentUser
        return root
            .appending(path: "io.mlxl3.desktop", directoryHint: .isDirectory)
            .appending(path: "conversations.json")
    }

    static func load(from fileURL: URL = defaultFileURL()) throws -> WorkspaceSnapshot? {
        guard FileManager.default.fileExists(atPath: fileURL.path) else { return nil }
        let data = try Data(contentsOf: fileURL)
        return try decode(data)
    }

    private static func decode(_ data: Data) throws -> WorkspaceSnapshot {
        let snapshot = try JSONDecoder.mlxl3.decode(WorkspaceSnapshot.self, from: data)
        guard (1...WorkspaceSnapshot.currentVersion).contains(snapshot.version) else {
            throw CocoaError(.fileReadCorruptFile)
        }
        try validate(snapshot)
        return snapshot
    }

    static func validate(_ snapshot: WorkspaceSnapshot) throws {
        guard snapshot.labUsage?.valid != false else { throw CocoaError(.fileReadCorruptFile) }
        let conversationIDs = Set(snapshot.conversations.map(\.id))
        guard conversationIDs.count == snapshot.conversations.count,
              snapshot.conversations.allSatisfy({ conversation in
                  // Branches share message IDs with their parent, but each row in one chat must be distinct.
                  Set(conversation.messages.map(\.id)).count == conversation.messages.count
                      && conversation.messages.allSatisfy { ChatMessage.Role(rawValue: $0.role) != nil }
              }) else { throw CocoaError(.fileReadCorruptFile) }
        let drafts = snapshot.drafts ?? []
        guard drafts.count <= 128, Set(drafts.map(\.conversationID)).count == drafts.count,
              drafts.allSatisfy({ $0.valid && conversationIDs.contains($0.conversationID) }),
              drafts.reduce(0, { $0 + $1.byteCount }) <= 16 * 1024 * 1024 else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let projects = snapshot.projects ?? []
        let profiles = snapshot.profiles ?? []
        let documents = snapshot.documents ?? []
        let projectIDs = Set(projects.map(\.id))
        guard projects.count <= 256, projectIDs.count == projects.count,
            projects.allSatisfy({ !$0.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && $0.name.count <= 100 }),
            snapshot.conversations.allSatisfy({ $0.projectID == nil || projectIDs.contains($0.projectID!) }),
            profiles.count <= 128, Set(profiles.map(\.id)).count == profiles.count,
            documents.count <= DocumentSearch.maximumDocuments, Set(documents.map(\.id)).count == documents.count,
            documents.allSatisfy({ projectIDs.contains($0.projectID) && $0.text.utf8.count <= ChatAttachmentImporter.maxTextBytes }),
            documents.reduce(0, { $0 + $1.text.utf8.count }) <= DocumentSearch.maximumLibraryBytes else {
            throw CocoaError(.fileReadCorruptFile)
        }
    }

    /// The whole workspace is one file (10 MB and more with long histories), saved after
    /// edits and during generation: unchanged content is not rewritten, history this store
    /// wrote itself is not read back, and the backup links the previous file instead of
    /// copying it (macOS flagged 2 GB of writes in 20 to 100 minutes with copies).
    func save(_ snapshot: WorkspaceSnapshot, revision: Int) throws {
        try queue.sync {
            guard revision > latestRevision else { return }
            try Self.validate(snapshot)
            let data = try JSONEncoder.mlxl3.encode(snapshot)
            let digest = SHA256.hash(data: data)
            let ours = written.map { Self.matches(fileURL, $0) } ?? false
            if ours, written?.digest == digest {
                latestRevision = revision
                return
            }
            try Self.replace(fileURL, with: data, previousIsReadable: ours)
            savedBytes += data.count
            written = Self.identity(of: fileURL, digest: digest)
            latestRevision = revision
        }
    }

    static func write(_ snapshot: WorkspaceSnapshot, to fileURL: URL) throws {
        try validate(snapshot)
        try replace(fileURL, with: try JSONEncoder.mlxl3.encode(snapshot), previousIsReadable: false)
    }

    /// Writes `data` atomically and keeps the previous file as `.backup`. A previous file not
    /// known to be readable is decoded first: unreadable history, including a future schema,
    /// is never overwritten.
    private static func replace(_ fileURL: URL, with data: Data, previousIsReadable: Bool) throws {
        try FileManager.default.createDirectory(
            at: fileURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        if FileManager.default.fileExists(atPath: fileURL.path) {
            if !previousIsReadable { _ = try decode(try Data(contentsOf: fileURL)) }
            try keepBackup(of: fileURL)
        }
        try data.write(to: fileURL, options: [.atomic])
    }

    /// `.backup` becomes a second name of the current file (no copy): the atomic write that
    /// follows gives the history a new file and leaves this one to the backup. A volume
    /// without hard links falls back to a copy.
    private static func keepBackup(of fileURL: URL) throws {
        let backup = fileURL.appendingPathExtension("backup")
        let staged = fileURL.appendingPathExtension("backup-" + UUID().uuidString)
        if Darwin.link(fileURL.path, staged.path) == 0 {
            guard Darwin.rename(staged.path, backup.path) == 0 else {
                let error = POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                _ = Darwin.unlink(staged.path)
                throw error
            }
        } else {
            try Data(contentsOf: fileURL).write(to: backup, options: .atomic)
        }
    }

    private static func identity(of fileURL: URL, digest: SHA256.Digest) -> WrittenFile? {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: fileURL.path),
              let inode = (attributes[.systemFileNumber] as? NSNumber)?.uint64Value,
              let size = (attributes[.size] as? NSNumber)?.intValue,
              let modified = attributes[.modificationDate] as? Date else { return nil }
        return WrittenFile(digest: digest, inode: inode, size: size, modified: modified)
    }

    /// The file at `fileURL` is still the one recorded in `written` (same inode, size, date).
    private static func matches(_ fileURL: URL, _ written: WrittenFile) -> Bool {
        identity(of: fileURL, digest: written.digest) == written
    }
}

private extension JSONEncoder {
    static var mlxl3: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        // Stable bytes: an unchanged workspace must hash the same to skip its rewrite.
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }
}

private extension JSONDecoder {
    static var mlxl3: JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }
}
