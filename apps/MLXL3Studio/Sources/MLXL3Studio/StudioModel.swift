import AppKit
import Combine
import Darwin
import SwiftUI

private struct DFlashInstallEvent: Decodable {
    let type: String
    let completed: Double?
    let total: Double?
    let path: String?
}

@MainActor
final class StudioModel: ObservableObject {
    @Published private(set) var selectedMode: StudioMode = .chat
    @Published private(set) var labSamples: [LabSample] = []
    @Published private(set) var labUsage = LabUsageLedger()
    let labComparison = LabComparison()
    private var comparisonObservation: AnyCancellable?
    private var comparisonDestination: StudioMode?
    private var labModelToRestore: String?
    private var modeBeforeLab: StudioMode = .chat
    /// One conversation mode (the app since 2.1): every conversation is an Agent task, Chat
    /// is never selected, and conversations saved as chats become tasks without a folder.
    /// False keeps the two modes (the checks written for them construct the model that way).
    let unified: Bool
    /// `list` as this model keeps conversations: all of them Agent tasks when `unified`.
    private func adopted(_ list: [Conversation]) -> [Conversation] {
        guard unified else { return list }
        return list.map { conversation in
            var task = conversation
            task.agent = true
            return task
        }
    }
    let localServer = LocalServer()
    /// Agent mode (AGENT-2026-12-05-PI-HARNESS): the model served over HTTP for the pi agent.
    let piServer = LocalServer()
    private var piProcess: PiProcess?
    private var piProcessSignature: String?
    private var piTranslator: PiEventTranslator?
    private var piDeltas = PiDeltaBuffer()
    private var piDeltaFlush: Task<Void, Never>?
    /// The loaded model runs behind `piServer` for pi rather than in the bridge.
    @Published private(set) var piAgentActive = false
    private var piObservations: [AnyCancellable] = []
    let decision = DecisionStudio()
    let quantizer = QuantizationModel()
    private var quantizationObservation: AnyCancellable?
    private var labConfiguration: ((GenerationStats) -> LabSample)?
    private var modeTransition: Task<Void, Never>?
    private var serverObservation: AnyCancellable?
    private var decisionObservation: AnyCancellable?
    private var bridgeUsesAgentRegistry = false
    @Published var models: [LocalModel] = [] { didSet { installedComparisonModels = nil } }
    private var installedComparisonModels: [LocalModel]?
    @Published var selectedModelName: String? {
        didSet { if oldValue != selectedModelName { agentThinkingTarget = .automatic } }
    }
    @Published var conversations: [Conversation] = [Conversation()] {
        didSet { observeSidebarChanges() }
    }
    private var sidebarObservations: [AnyCancellable]?
    private var sidebarCache: (query: String, agent: Bool, project: UUID?, rows: [Conversation])?

    private func observeSidebarChanges() {
        sidebarCache = nil
        sidebarObservations = conversations.map { conversation in
            let agent = conversation.agent, project = conversation.projectID
            return conversation.messageChanges.sink { [weak self] in
                guard let self, let cached = self.sidebarCache, !cached.query.isEmpty,
                      cached.agent == agent, cached.project == project else { return }
                self.sidebarCache = nil
                // Rows excluded by the filter do not observe their message views.
                // Publish once until the next render, only for the active search.
                if cached.agent == (self.selectedMode == .agent),
                   cached.project == self.selectedProjectID {
                    self.objectWillChange.send()
                }
            }
        }
    }
    @Published var selectedConversationID: UUID? {
        didSet {
            if oldValue != selectedConversationID {
                cancelDocumentPreparation()
                attemptedSendWithoutModel = false
                agentThinkingTarget = .automatic
            }
        }
    }
    @Published var projects: [WorkspaceProject] = []
    @Published var profiles: [GenerationProfile] = []
    @Published var documents: [LibraryDocument] = [] { didSet { documentRevision &+= 1 } }
    private var documentRevision = 0
    private let documentSearchWorker = DocumentSearchWorker()
    @Published private(set) var preparingDocuments = false
    private var documentSearchTask: Task<Void, Never>?
    private var documentSearchTicket: UUID?
    private weak var activeMessageReference: ChatMessage?
    @Published var selectedProjectID: UUID?
    let imageGeneration: ImageGeneration
    let svgVectorizer = SVGVectorizer()
    @Published var showImages = false
    @Published var showWorkspace = false
    @Published var showMCPManager = false
    @Published var responseSchema = ""
    @Published var featureError: String?
    @Published var libraryImporting = false
    @Published var mcpTools: [MCPToolDescriptor] = []
    @Published private(set) var workspaceFeaturesAvailable = false
    @Published private(set) var imagesSupported = false
    let voice = VoiceController()
    @Published var draft = "" { didSet { schedulePersistence(typing: true); if !hasDraftContent { attemptedSendWithoutModel = false } } }
    @Published private(set) var attemptedSendWithoutModel = false
    @Published private(set) var attachmentDrafts: [UUID: [ChatAttachment]] = [:] { didSet { schedulePersistence(); if !hasDraftContent { attemptedSendWithoutModel = false } } }
    @Published private(set) var attachmentImportErrors: [UUID: String] = [:]
    @Published private(set) var isImportingFiles = false
    @Published private(set) var isTranscribingFiles = false
    private var attachmentImportID: UUID?
    private var attachmentImportConversationID: UUID?
    private var attachmentImportTask: Task<ChatAttachmentImporter.Batch, Never>?
    @Published var storageError: String?
    private var persistenceBlocked = false
    private var persistenceRevision = 0
    private var drafts: [UUID: String] = [:]
    private var deletedConversation: (conversation: Conversation, draft: ConversationDraft, replacementID: UUID?)?
    @Published var engineState: EngineState = .idle {
        didSet { if engineState.isReady { attemptedSendWithoutModel = false }; updateModelIdleUnload() }
    }
    @Published var showInspector = false
    @Published var showModelManager = false
    /// Set to open the model manager on its Hugging Face page (a recommended model's details).
    @Published var modelManagerShowsHub = false
    @Published var showAppSettings = false
    @Published var appSettingsPage: SettingsPage = .general
    @Published private(set) var modelInstallState: ModelInstallState = .idle
    @Published var temperature = 0.2
    @Published var topK = 80
    @Published var repetitionPenalty = 1.05
    @Published var topP = 1.0
    @Published var presencePenalty = 0.0
    @Published private(set) var dflash2Enabled = false
    @Published private(set) var dflashDraftPath = ""
    @Published private(set) var dflashDownloading = false {
        didSet { updateModelIdleUnload() }
    }
    @Published private(set) var dflashDownloadCompleted = 0.0
    @Published private(set) var dflashDownloadTotal = 0.0
    @Published private(set) var dflashDownloadError: String?
    @Published private(set) var dflashActive: Bool?
    @Published private(set) var dflashSupported: Bool?
    @Published private(set) var dflashMode = 1
    @Published private(set) var dflashTuneRows: [MTPTuningRow] = []
    @Published private(set) var dflashTuneSupported = false
    private var dflashTunedAt: Date?
    private var dflashTuningKey: String?
    private var dflashConfigureSupported = false
    private var dflashOperationID = UUID()
    private var dflashConfigurationPending = false {
        didSet { updateModelIdleUnload() }
    }
    private var dflashLegacyModelName: String?
    private var tuneIsDFlash = false
    var isTuningDFlash: Bool { isTuningMTP && tuneIsDFlash }
    /// An MTP depth Tune; the shared `isTuningMTP` flag is also set while DFlash2 tunes.
    var isTuningMTPDepth: Bool { isTuningMTP && !tuneIsDFlash }
    var dflashTuneProgress: Double { mtpTuneProgress }
    var dflashTuneStatus: String { mtpTuneStatus }
    @Published private(set) var mtpEnabled = false
    @Published private(set) var mtpHeadPath = ""
    @Published private(set) var mtpDownloading = false {
        didSet { updateModelIdleUnload() }
    }
    @Published private(set) var mtpDownloadCompleted = 0.0
    @Published private(set) var mtpDownloadTotal = 0.0
    @Published private(set) var mtpError: String?
    @Published private(set) var mtpSupported: Bool?
    /// The loaded model ships a DSpark drafter (Inkling 2); nil until the engine reports it.
    @Published private(set) var dsparkSupported: Bool?
    /// The speculative drafter on or off. A choice made with the switch is kept across launches; until then it
    /// follows the engine (`dsparkDefault`: on once Inkling 2 Mini's DFlash2 drafter is installed).
    @Published private(set) var dsparkEnabled = false
    /// The engine found a DFlash2 drafter for the loaded model; nil until it reports it (older engines never do).
    @Published private(set) var dsparkDefault: Bool?
    /// Inkling 2 Mini's DFlash2 drafter (not shipped with the model) is being downloaded in the background.
    @Published private(set) var dsparkDrafterDownloading = false {
        didSet { updateModelIdleUnload() }
    }
    @Published private(set) var dsparkDrafterCompleted = 0.0
    @Published private(set) var dsparkDrafterTotal = 0.0
    @Published private(set) var dsparkDrafterError: String?
    private var dsparkDrafterTask: Task<Void, Never>?
    private var dsparkDrafterOperation = UUID()
    /// Reasoning levels the selected model's chat template accepts; nil when it has none.
    @Published private(set) var reasoningSupport: ReasoningSupport?
    /// Level chosen for the selected model (kept per model); nil = the template default.
    @Published private(set) var reasoningChoice: ReasoningEffort?
    /// A one-send override, independent of the model's saved native effort.
    @Published private(set) var agentThinkingTarget: AgentThinkingTarget = .automatic
    /// The running engine passes `reasoning_effort` to the template (reported at ready).
    @Published private(set) var engineReasoningSupported = false
    @Published private(set) var engineReasoningLevels = ReasoningEffort.legacyLevels
    /// Older engines only: output tokens of one Agent turn, all tool rounds and reasoning
    /// included. A long task ran out of it mid-work (AGENT-2026-11-23-BOUCLE).
    static let agentTokenBudget = 32_768
    /// Older engines only: tool rounds of one Agent turn (chat keeps the engine's 5).
    static let agentToolRounds = 24
    /// Engines with `agent_loop_supported`: no total budget (each step may use the rest of the
    /// context) and tool rounds as in Unharnessed and opencode. In Auto the model decides
    /// when to finish thinking. A user may request a thinking target for one message.
    static let agentLoopToolRounds = 256
    /// The engine accepts `tool_rounds` and a per-server MCP deadline (reported at ready):
    /// Agent calls may then last as long as their commands. Kept across model loads.
    private(set) var engineLongToolCalls = false
    /// The running engine announces `agent_loop_supported` (reported at ready).
    private(set) var engineAgentLoop = false
    /// The running engine announces `live_prompt_cache_supported` for the loaded model.
    private(set) var engineLivePromptCache = false
    /// The running engine announces `agent_status_supported` (AGENT-2026-12-03-STATUS-LINE).
    private(set) var engineAgentStatus = false
    private var engineFlashDFlashLivePromptCache = false
    private var engineCanYieldAgentTurn = false
    private var activeEngineAcknowledged = false
    private var didRequestAgentYield = false
    @Published private(set) var queuedAgentGuidance: String?
    /// Engines announcing this verify MTP drafts by exact speculative sampling.
    @Published private(set) var mtpSamplingSupported: Bool?
    /// The engine verifies DFlash2 with exact speculative sampling (engine 2.0.19+).
    @Published private(set) var dflashSamplingSupported: Bool?
    @Published private(set) var mtpAutoDownloadSupported: Bool?
    @Published private(set) var mtpActive: Bool?
    @Published private(set) var mtpDepth = 1
    @Published private(set) var mtpMaxDepth = 1
    /// The engine said the loaded model carries its own MTP head (Qwen4 35B).
    @Published private(set) var mtpBuiltInReported = false
    @Published private(set) var mtpTuneSupported = false
    @Published private(set) var isTuningMTP = false {
        didSet { updateModelIdleUnload() }
    }
    @Published private(set) var mtpTuneProgress = 0.0
    @Published private(set) var mtpTuneStatus = ""
    @Published private(set) var mtpTuneRows: [MTPTuningRow] = []
    @Published private(set) var mtpTunedAt: Date?
    private var mtpTuningKey: String?
    private var tuneCancellationFallback: Task<Void, Never>?
    private var tuneRequestID: String?
    private var tuneConfiguration: MTPConfigurationKey?
    private var tuneCancellationRequested = false
    /// The running Tune was started by the app (MTP-AUTOTUNE-20261115); chat can preempt it.
    @Published private(set) var mtpAutoTuneActive = false
    private var mtpAutoTuneInterrupting = false
    private var mtpAutoTuneLedger = MTPAutoTuneLedger()
    private var mtpAutoTuneTask: Task<Void, Never>?
    private var mtpAutoTuneDelay: Duration = .seconds(3)
    private var mtpAutoTuneIdleDelay: Duration = .seconds(20)
    private var pendingSendAfterAutoTune: (conversation: UUID?, draft: String)?
    static let mtpAutoTunePreferenceKey = "studio.mtpAutoTune"
    @Published private(set) var runtimeIdentity: String?
    @Published private(set) var runtimeQwenProfile: String?
    @Published var systemPrompt = ""
    @Published private(set) var mcpServerCount = 0
    @Published private(set) var mcpToolCount = 0
    @Published private(set) var mcpErrors: [String: String] = [:]
    @Published private(set) var mcpEnabled = false
    private var regenerationTask: Task<Void, Never>?
    private var regenerationTicket: UUID?
    private var mcpUpdateID: String?
    private var mcpPendingWorkspace: URL?
    private var mcpAcknowledgedWorkspace: URL?
    @Published private(set) var mcpUpdating = false {
        didSet { updateModelIdleUnload() }
    }
    @Published var contextLengthDraft = 0
    @Published private(set) var activeContextLimit: Int?
    @Published private(set) var modelContextLimit: Int?
    @Published private(set) var contextMemory: ContextMemoryProfile?
    @Published private(set) var modelResidentBytes: Double?
    @Published private(set) var readingWidth: ConversationReadingWidth = .centered
    @Published private(set) var responseTextSize = ResponseTextSize.defaultValue
    @Published private(set) var mtpRememberedEnabled = false
    private var mtpLegacyPreferenceClaimed = false
    @Published private(set) var theme: AppTheme = .dark
    @Published private(set) var accent: AppAccent = .violet
    @Published private(set) var style: AppStyle = .graphite
    @Published private(set) var customAccentHex = CustomAccent.defaultHex
    var customAccentColor: Color { CustomAccent.color(customAccentHex) }
    var accentColor: Color { accent == .custom ? customAccentColor : accent.color }
    @Published private(set) var conversationDensity: ConversationDensity = .comfortable
    @Published private(set) var sidebarWidth: SidebarWidth = .standard
    @Published private(set) var conversationFont: ConversationFont = .standard
    @Published private(set) var messageBubbleStyle: MessageBubbleStyle = .subtle
    @Published private(set) var loadModelOnStartup = true
    @Published private(set) var startupModelPath = ""
    @Published private(set) var completionNotificationsEnabled = false
    @Published private(set) var notificationStatus: String?
    private var notificationPermissionID = UUID()
    private var cancelledGenerationID: String?
    private let notificationClient: CompletionNotificationClient
    private let applicationIsActive: () -> Bool
    @Published private(set) var language: AppLanguage = .fr
    @Published private(set) var modelIdleUnloadDelay = ModelIdleUnloadDelay.defaultValue
    @Published private(set) var memorySaverEnabled = false
    /// Memories reach the system prompt only while this is on (Settings › Conversations).
    @Published private(set) var memoriesEnabled = false
    @Published private(set) var memories: [MemoryEntry] = []
    @Published private(set) var memorySaverSupported = false

    let updateManager: UpdateManager
    let modelLibrary = ModelLibrary()
    let isPreview: Bool
    private let bridge = MLXL3Bridge()
    private let conversationStore: ConversationStore
    private let conversationFileURL: URL
    private var persistenceTask: Task<Void, Never>?
    /// When the changes waiting for `persistenceTask` began; typing defers a save, never
    /// past `PersistenceDelay.typingLimit` from here.
    private var persistencePendingSince: ContinuousClock.Instant?
    /// The wait `persistenceTask` was started with.
    private var persistencePendingDelay: Duration?
    private var dflashDownloadTask: Task<Void, Never>?
    private var mtpDownloadTask: Task<Void, Never>?
    private var mtpOperationID = UUID()
    private var mtpConfigureSupported = false
    private var mtpLegacyModelName: String?
    private var didStart = false
    private var modelLoadTask: Task<Void, Never>?
    private var modelLoadID = UUID()
    private var activeRequestID: String? {
        didSet {
            if activeRequestID != oldValue {
                activeEngineAcknowledged = false
                didRequestAgentYield = false
                if queuedAgentGuidance != nil { queuedAgentGuidance = nil }
            }
            if activeRequestID == nil {
                // The turn ended: its server no longer waits for an answer.
                agentApprovalWatch?.cancel(); agentApprovalWatch = nil
                if agentApproval != nil { agentApproval = nil }
                cancellationFallback?.cancel(); cancellationFallback = nil
                cancellationReason = nil
                generationStartedAt = nil
            }
        }
    }
    private var attachedFolderCache: (id: UUID, url: URL?)?
    @Published var agentStudioBusy = false
    /// Folder groups collapsed in the Agent sidebar ("" is the group without a folder).
    @Published private(set) var collapsedAgentFolders: Set<String> = []

    @Published var studioDocument: StudioDocument?
    /// A command the Agent wants to run in the user's folder and that cannot be taken back:
    /// the sandbox server waits for the answer (`AgentApproval`).
    @Published private(set) var agentApproval: AgentApproval.Request?
    private var agentApprovalMetadata: URL?
    private var agentApprovalWatch: Task<Void, Never>?
    /// For each message of the active request, the conversation message it carries (nil: the
    /// system prompt). The engine names a message by its index (`history_summary`).
    private var activeRequestMessageIDs: [UUID?] = []
    private var cancellationFallback: Task<Void, Never>?
    private var cancellationReason: String?
    /// Set while an Agent turn runs. The app has no time limit on a turn, total or silent
    /// (a long context can be read for many minutes without an event): only Stop, the end
    /// of the turn or the end of the engine process finish it.
    private var generationStartedAt: ContinuousClock.Instant?
    private var activeResponseID: UUID?
    private var readyInfo: (model: String, modules: Int, residentGB: Double)?
    private let preferences: UserDefaults
    private var updateObservation: AnyCancellable?
    private let idleUnloadNow: () -> ContinuousClock.Instant
    private var mtpConfigurationPending = false {
        didSet { updateModelIdleUnload() }
    }
    private lazy var modelIdleUnloader = ModelIdleUnloader(now: idleUnloadNow) { [weak self] in
        guard let self, self.canAutomaticallyUnloadModel else { return }
        self.ejectModel()
    }

    init(
        conversationFileURL: URL = ConversationStore.defaultFileURL(),
        updateManager: UpdateManager = UpdateManager(
            installFailureRecord: UpdateManager.defaultInstallFailureRecord),
        isPreview: Bool = false,
        preferences: UserDefaults = .standard,
        idleUnloadNow: @escaping () -> ContinuousClock.Instant = { .now },
        notificationClient: CompletionNotificationClient = .system,
        applicationIsActive: @escaping () -> Bool = { NSApplication.shared.isActive },
        unified: Bool = false
    ) {
        self.unified = unified
        self.conversationFileURL = conversationFileURL
        self.updateManager = updateManager
        self.isPreview = isPreview
        self.preferences = preferences
        let imageHistory = isPreview
            ? conversationFileURL.deletingLastPathComponent().appendingPathComponent("Preview Images", isDirectory: true)
            : GeneratedImageHistory.defaultDirectory
        self.imageGeneration = ImageGeneration(historyDirectory: imageHistory, preferences: preferences)
        self.idleUnloadNow = idleUnloadNow
        self.notificationClient = notificationClient
        self.applicationIsActive = applicationIsActive
        self.startupModelPath = preferences.string(forKey: "studio.startupModelPath") ?? ""
        self.completionNotificationsEnabled = preferences.bool(forKey: "studio.completionNotificationsEnabled")
        self.readingWidth = ConversationReadingWidth.load(from: preferences)
        self.responseTextSize = ResponseTextSize.load(from: preferences)
        self.theme = AppTheme.load(from: preferences)
        let savedStyle = AppStyle.load(from: preferences)
        self.style = savedStyle
        // Never chosen: the accent the style is designed around.
        self.accent = preferences.string(forKey: AppAccent.preferenceKey) == nil
            ? savedStyle.accent : AppAccent.load(from: preferences)
        StudioTheme.style = savedStyle
        self.customAccentHex = CustomAccent.normalized(preferences.string(forKey: CustomAccent.preferenceKey))
        self.conversationDensity = ConversationDensity.load(from: preferences)
        self.sidebarWidth = SidebarWidth.load(from: preferences)
        self.conversationFont = ConversationFont.load(from: preferences)
        self.messageBubbleStyle = MessageBubbleStyle.load(from: preferences)
        self.loadModelOnStartup = StartupModelPreference.load(from: preferences)
        self.modelIdleUnloadDelay = ModelIdleUnloadDelay.load(from: preferences)
        self.memorySaverEnabled = preferences.bool(forKey: "studio.memorySaverEnabled")
        self.memoriesEnabled = preferences.bool(forKey: Memories.preferenceKey)
        // DECISION-2026-11-22-INK2M-DSPARK-OFF: plain decoding unless the user turns DSpark on
        self.dsparkEnabled = (preferences.object(forKey: "studio.inklingDFlash2Enabled") as? Bool) ?? false
        self.language = AppLanguage(rawValue: preferences.string(forKey: "studio.language") ?? "fr") ?? .fr
        self.mcpEnabled = preferences.bool(forKey: "studio.mcpEnabled")
        self.collapsedAgentFolders = Set(preferences.stringArray(forKey: "studio.agentFolders.collapsed") ?? [])
        self.dflash2Enabled = preferences.bool(forKey: "studio.dflash2Enabled")
        self.dflashDraftPath = preferences.string(forKey: "studio.dflashDraftPath") ?? ""
        self.mtpHeadPath = preferences.string(forKey: "studio.mtpHeadPath") ?? ""
        self.mtpEnabled = false // Restored for the selected target when its metadata is available.
        conversationStore = ConversationStore(fileURL: conversationFileURL)
        AppLocalization.set(language)
        quantizationObservation = quantizer.objectWillChange.sink { [weak self] in self?.objectWillChange.send() }
        do {
            if let snapshot = try ConversationStore.load(from: conversationFileURL) {
                restoreWorkspace(from: snapshot)
            } else {
                selectedConversationID = conversations.first?.id
            }
        } catch {
            persistenceBlocked = true
            storageError = L("Historique illisible : aucune donnée ne sera écrasée. ", "History could not be read: no data will be overwritten. ") + error.localizedDescription
            selectedConversationID = conversations.first?.id
        }
        if dflash2Enabled && mtpEnabled {
            mtpEnabled = false; preferences.set(false, forKey: "studio.mtpEnabled")
        }
        if dflash2Enabled {
            if dflashDraftPath.isEmpty {
                dflash2Enabled = false
                preferences.set(false, forKey: "studio.dflash2Enabled")
            }
        }
        mtpLegacyModelName = selectedModelName
        dflashLegacyModelName = selectedModelName
        bridge.onEvent = { [weak self] event in self?.handle(event) }
        comparisonObservation = labComparison.$isRunning.dropFirst().sink { [weak self] _ in self?.objectWillChange.send() }
        serverObservation = localServer.objectWillChange.sink { [weak self] in self?.objectWillChange.send() }
        piObservations = [
            piServer.objectWillChange.sink { [weak self] in self?.objectWillChange.send() },
            piServer.$error.compactMap { $0 }.sink { [weak self] error in self?.piServerFailed(error) },
        ]
        decisionObservation = decision.server.objectWillChange.sink { [weak self] in self?.objectWillChange.send() }
        decision.prepareForLoad = { [weak self] in await self?.releaseChatModelForDecision() }
        bridge.onRuntimeFallback = { [weak self] in
            guard let self else { return }
            self.readyInfo = nil
            self.cancelMTPPreparation()
            self.cancelDFlashPreparation()
            self.finishMTPTuning(error: nil)
            self.loadSelectedModel()
            self.featureError = L("Le moteur installé est incompatible. Le moteur intégré est utilisé.", "The managed engine is incompatible. Using the bundled engine.")
            Task { await self.updateManager.refreshEngineIdentity() }
        }
        bridge.onExit = { [weak self] message in
            guard let self, let message, !message.isEmpty else { return }
            self.readyInfo = nil
            self.cancelMTPPreparation()
            self.cancelDFlashPreparation()
            self.finishMTPTuning(error: message)
            self.mtpTuneSupported = false; self.mtpTuningKey = nil
            self.dflashActive = nil
            self.dflashSupported = nil
            self.mtpActive = nil; self.mtpSupported = nil; self.dsparkSupported = nil; self.mtpSamplingSupported = nil; self.dflashSamplingSupported = nil; self.mtpAutoDownloadSupported = nil
            self.runtimeIdentity = nil
            self.runtimeQwenProfile = nil
            if self.activeRequestID != nil {
                self.failActiveTurn(message)
            } else {
                self.engineState = .failed(message)
            }
        }
        updateObservation = updateManager.objectWillChange.sink { [weak self] in
            self?.objectWillChange.send()
        }
        if unified {
            selectedMode = .agent
            modeBeforeLab = .agent
            conversations = adopted(conversations)
        }
        if !isPreview { prepareMCPConfiguration() }
    }

    var selectedModel: LocalModel? {
        models.first { $0.name == selectedModelName }
    }

    /// Library models the chat engine can load: decision models only run in the Decision mode.
    var chatModels: [LocalModel] { models.filter { !decision.isDecisionModel($0) } }

    func isDecisionModel(_ model: LocalModel) -> Bool { decision.isDecisionModel(model) }

    /// Opens a decision model from the library in the Decision mode and loads it.
    func openInDecision(_ model: LocalModel) {
        guard isDecisionModel(model) else { return }
        showModelManager = false
        if selectedMode != .decision { selectMode(.decision) }
        guard selectedMode == .decision else { return }
        decision.refresh(registered: models)
        if let entry = decision.models.first(where: { !$0.custom && $0.name == model.name }) {
            decision.open(path: entry.path)
        }
    }

    /// Set when a `trellis://` link arrives during a Lab comparison: Models opens once it ends.
    private var hubLinkWaitsForLab = false

    /// `trellis://models/download?repo=…`: opens that repository in Models → Hugging Face, ready
    /// for the user to click Download. A refused link explains why on the same page.
    func handleOpenURL(_ url: URL) {
        guard !isPreview, HubDeepLink.accepts(url.scheme) else { return }
        switch HubDeepLink.parse(url) {
        case .success(let link): modelLibrary.openFromLink(link)
        case .failure(let failure): modelLibrary.refuseLink(failure.message)
        }
        modelManagerShowsHub = true
        // Pages drawn above Models would hide it; none of them holds unsaved work.
        showAppSettings = false
        showMCPManager = false
        showWorkspace = false
        if !imageGeneration.running { showImages = false }
        if labComparison.isRunning {
            hubLinkWaitsForLab = true
        } else {
            openModelManager()
        }
    }

    /// Shows a recommended model's Hugging Face details, ready to download.
    func openRecommendedModel(_ model: RecommendedHubModel) {
        modelLibrary.open(model.id, revision: model.revision, preferredVariant: model.preferredVariant)
        modelManagerShowsHub = true
        openModelManager()
    }

    var dflash2Available: Bool {
        if let dflashSupported { return dflashSupported }
        guard let model = selectedModel, model.modelType == "qwen3_5_moe" else { return false }
        return (model.name + model.path).lowercased().contains("qwen3.6-35b-a3b")
    }

    /// Model types that take an MTP head, used until the engine reports the capability itself.
    nonisolated static func mtpExpected(modelType: String) -> Bool {
        ["qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4_moe"].contains(modelType)
    }
    var mtpAvailable: Bool {
        mtpSupported ?? Self.mtpExpected(modelType: selectedModel?.modelType ?? "")
    }
    /// A model with a DSpark drafter (Inkling 2) shows a DSpark toolbar control; when it has no MTP head either,
    /// the DSpark control replaces the disabled MTP one.
    var dsparkToolbarVisible: Bool { dsparkSupported == true }
    var mtpToolbarVisible: Bool { !(dsparkToolbarVisible && !mtpAvailable && !isTuningMTPDepth) }
    /// DSpark acceptance of the latest answer in the open conversation that used DSpark.
    var latestDSparkAcceptance: (accepted: Int, proposed: Int, tokensPerBlock: Double)? {
        currentConversation?.messages
            .last { $0.role == .assistant && $0.stats?.dsparkAcceptance != nil }?
            .stats?.dsparkAcceptance
    }
    /// The head lives in the checkpoint. The Agent model server reports no such flag, so a Qwen4
    /// 35B checkpoint counts as built in there and until the bridge has reported.
    var mtpBuiltIn: Bool {
        let type = selectedModel?.modelType
        return type == "qwen4_exp" || mtpBuiltInReported || (type == "qwen4_moe" && (piAgentActive || mtpSupported == nil))
    }
    var mtpEffectiveHeadPath: String { mtpBuiltIn ? selectedModel?.path ?? "" : mtpHeadPath }
    // Saved intent can survive an incompatible model; applicability is not engine activity.
    var mtpApplicable: Bool { mtpEnabled && mtpAvailable }
    var dflash2Applicable: Bool { dflash2Enabled && dflash2Available }
    // DFlash2 and MTP sample when the running engine says so; otherwise they stay greedy.
    var samplingLocked: Bool {
        (dflash2Applicable && dflashSamplingSupported != true) || (mtpApplicable && mtpSamplingSupported != true)
    }
    /// What a Tune measures with: the effective chat settings.
    var tuneSampling: MLXL3Bridge.TuneSampling {
        .init(temperature: samplingTemperature, topK: samplingTopK, topP: samplingTopP,
              repetitionPenalty: samplingRepetitionPenalty, presencePenalty: samplingPresencePenalty)
    }
    var samplingTemperature: Double { samplingLocked ? 0 : temperature }
    var samplingTopK: Int { samplingLocked ? 1 : topK }
    var samplingRepetitionPenalty: Double { samplingLocked ? 1 : repetitionPenalty }
    var samplingTopP: Double { samplingLocked ? 1 : topP }
    var samplingPresencePenalty: Double { samplingLocked ? 0 : presencePenalty }

    /// Official settings of the selected catalog model; empty for other models.
    var recommendedSamplingPresets: [SamplingPreset] { SamplingPresets.presets(for: selectedModel) }

    func isSamplingPresetActive(_ preset: SamplingPreset) -> Bool {
        abs(temperature - preset.temperature) < 1e-9 && topK == preset.topK && abs(topP - preset.topP) < 1e-9
            && abs(repetitionPenalty - preset.repetitionPenalty) < 1e-9
            && abs(presencePenalty - preset.presencePenalty) < 1e-9
    }

    func applySamplingPreset(_ preset: SamplingPreset) {
        guard !isGenerating, preset.valid, recommendedSamplingPresets.contains(preset) else { return }
        temperature = preset.temperature; topK = preset.topK; topP = preset.topP
        repetitionPenalty = preset.repetitionPenalty; presencePenalty = preset.presencePenalty
        settingsDidChange()
    }

    var mtpAutomaticDownloadAvailable: Bool {
        mtpAutoDownloadSupported ?? false
    }

    var savedContextLength: Int {
        guard let name = selectedModelName else { return 0 }
        return (preferences.dictionary(forKey: "studio.contextLengths")?[name] as? Int) ?? 0
    }

    func setReadingWidth(_ value: ConversationReadingWidth) {
        readingWidth = value
        preferences.set(value.rawValue, forKey: ConversationReadingWidth.preferenceKey)
    }

    func setResponseTextSize(_ value: Double) {
        responseTextSize = ResponseTextSize.normalized(value)
        preferences.set(responseTextSize, forKey: ResponseTextSize.preferenceKey)
    }

    func setConversationPinned(_ id: UUID, _ pinned: Bool) {
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        conversations[index].isPinned = pinned
        schedulePersistence()
    }

    func sidebarConversations(matching query: String) -> [Conversation] {
        let query = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if sidebarObservations == nil { observeSidebarChanges() }
        if let cached = sidebarCache, cached.query == query,
           cached.agent == (selectedMode == .agent), cached.project == selectedProjectID {
            return cached.rows
        }
        let rows = conversations.enumerated().filter {
            $0.element.agent == (selectedMode == .agent) && $0.element.projectID == selectedProjectID
                && (query.isEmpty || $0.element.title.localizedCaseInsensitiveContains(query)
                    || $0.element.messages.contains { $0.content.localizedCaseInsensitiveContains(query) })
        }.sorted {
            if $0.element.isPinned != $1.element.isPinned { return $0.element.isPinned }
            if !$0.element.isPinned {
                let left = $0.element.updatedAt ?? $0.element.createdAt
                let right = $1.element.updatedAt ?? $1.element.createdAt
                if left != right { return left > right }
            }
            return $0.offset < $1.offset
        }.map(\.element)
        sidebarCache = (query, selectedMode == .agent, selectedProjectID, rows)
        return rows
    }

    var mtpUsesModelCheckpoint: Bool { mtpBuiltIn && mtpConfigureSupported }

    private func rememberMTP(_ enabled: Bool) {
        mtpRememberedEnabled = enabled
        preferences.set(enabled, forKey: "studio.mtpEnabled") // legacy compatibility only
        if let model = selectedModel {
            ModelMTPPreference.save(enabled, modelPath: model.path, preferences: preferences)
        }
    }

    private func restoreMTPPreference() {
        guard let model = selectedModel else { mtpEnabled = false; mtpRememberedEnabled = false; return }
        let saved = ModelMTPPreference.load(modelPath: model.path, preferences: preferences)
        let legacy = preferences.object(forKey: ModelMTPPreference.key) == nil
            && !mtpLegacyPreferenceClaimed
            && (mtpLegacyModelName == nil || mtpLegacyModelName == selectedModelName)
            && preferences.bool(forKey: "studio.mtpEnabled")
        mtpLegacyPreferenceClaimed = true
        mtpRememberedEnabled = saved ?? legacy
        mtpEnabled = mtpRememberedEnabled
        ModelMTPPreference.save(mtpRememberedEnabled, modelPath: model.path, preferences: preferences)
    }

    func setTheme(_ value: AppTheme) {
        theme = value
        preferences.set(value.rawValue, forKey: AppTheme.preferenceKey)
    }

    func setAccent(_ value: AppAccent) {
        accent = value
        preferences.set(value.rawValue, forKey: AppAccent.preferenceKey)
    }

    /// A style brings its accent; a different accent can still be picked afterwards.
    func setStyle(_ value: AppStyle) {
        StudioTheme.style = value
        style = value
        preferences.set(value.rawValue, forKey: AppStyle.preferenceKey)
        if accent != .custom { setAccent(value.accent) }
    }

    func setCustomAccent(_ value: Color) {
        guard let hex = CustomAccent.hex(value) else { return }
        customAccentHex = hex
        preferences.set(hex, forKey: CustomAccent.preferenceKey)
        setAccent(.custom)
    }

    func setConversationDensity(_ value: ConversationDensity) {
        conversationDensity = value
        preferences.set(value.rawValue, forKey: ConversationDensity.preferenceKey)
    }

    func setSidebarWidth(_ value: SidebarWidth) {
        sidebarWidth = value
        preferences.set(value.rawValue, forKey: SidebarWidth.preferenceKey)
    }

    func setConversationFont(_ value: ConversationFont) {
        conversationFont = value
        preferences.set(value.rawValue, forKey: ConversationFont.preferenceKey)
    }

    func setMessageBubbleStyle(_ value: MessageBubbleStyle) {
        messageBubbleStyle = value
        preferences.set(value.rawValue, forKey: MessageBubbleStyle.preferenceKey)
    }

    func resetAppearance() {
        setTheme(.dark)
        setStyle(.graphite)
        setAccent(AppStyle.graphite.accent)
        customAccentHex = CustomAccent.defaultHex
        preferences.set(customAccentHex, forKey: CustomAccent.preferenceKey)
        setConversationDensity(.comfortable)
        setSidebarWidth(.standard)
        setConversationFont(.standard)
        setMessageBubbleStyle(.subtle)
        setReadingWidth(.centered)
        setResponseTextSize(ResponseTextSize.defaultValue)
    }

    func setLoadModelOnStartup(_ value: Bool) {
        loadModelOnStartup = value
        preferences.set(value, forKey: StartupModelPreference.key)
    }

    func setStartupModelPath(_ path: String) {
        startupModelPath = path
        preferences.set(path, forKey: "studio.startupModelPath")
    }

    func setCompletionNotificationsEnabled(_ enabled: Bool) {
        let ticket = UUID()
        notificationPermissionID = ticket
        notificationStatus = nil
        if !enabled {
            completionNotificationsEnabled = false
            preferences.set(false, forKey: "studio.completionNotificationsEnabled")
            return
        }
        guard !isPreview else { return }
        Task { [weak self] in
            guard let self else { return }
            do {
                let allowed = try await notificationClient.requestAuthorization()
                guard notificationPermissionID == ticket else { return }
                completionNotificationsEnabled = allowed
                preferences.set(allowed, forKey: "studio.completionNotificationsEnabled")
                if !allowed {
                    notificationStatus = L("Autorise les notifications de Trellis dans les Réglages Système de macOS.", "Allow Trellis notifications in macOS System Settings.")
                }
            } catch {
                guard notificationPermissionID == ticket else { return }
                completionNotificationsEnabled = false
                preferences.set(false, forKey: "studio.completionNotificationsEnabled")
                notificationStatus = error.localizedDescription
            }
        }
    }

    private func notifyGenerationFinished(requestID: String) {
        guard completionNotificationsEnabled, !isPreview, !applicationIsActive(),
              cancelledGenerationID != requestID else { return }
        Task { [weak self] in
            guard let self, completionNotificationsEnabled else { return }
            do { try await notificationClient.deliver(requestID) }
            catch { notificationStatus = error.localizedDescription }
        }
    }

    func setLanguage(_ value: AppLanguage) {
        AppLocalization.set(value)
        language = value
        preferences.set(value.rawValue, forKey: "studio.language")
    }

    func setModelIdleUnloadDelay(_ delay: ModelIdleUnloadDelay) {
        modelIdleUnloadDelay = delay
        preferences.set(delay.rawValue, forKey: ModelIdleUnloadDelay.preferenceKey)
        updateModelIdleUnload()
    }

    func setMemorySaverEnabled(_ enabled: Bool) {
        guard !isGenerating && !isTuningMTP else { return }
        memorySaverEnabled = enabled
        preferences.set(enabled, forKey: "studio.memorySaverEnabled")
    }

    // MARK: Memories

    func setMemoriesEnabled(_ enabled: Bool) {
        memoriesEnabled = enabled
        preferences.set(enabled, forKey: Memories.preferenceKey)
    }

    /// Adds a memory; returns why it was refused, or nil once saved.
    @discardableResult
    func addMemory(_ text: String) -> String? {
        guard let text = Memories.normalized(text) else { return Self.memoryTextError(text) }
        var updated = memories
        updated.append(MemoryEntry(text: text))
        return commitMemories(updated)
    }

    /// Replaces a memory's text; every conversation that uses it gets the new text.
    @discardableResult
    func updateMemory(_ id: UUID, text: String) -> String? {
        guard let index = memories.firstIndex(where: { $0.id == id }) else { return nil }
        guard let text = Memories.normalized(text) else { return Self.memoryTextError(text) }
        var updated = memories
        updated[index].text = text
        return commitMemories(updated)
    }

    /// Deletes a memory; it leaves every conversation's prompt, older ones included.
    func deleteMemory(_ id: UUID) {
        _ = commitMemories(memories.filter { $0.id != id })
    }

    func clearMemories() {
        _ = commitMemories([])
    }

    private func commitMemories(_ updated: [MemoryEntry]) -> String? {
        guard updated.count <= Memories.maxEntries else {
            return L("Limite de \(Memories.maxEntries) souvenirs atteinte.", "Limit of \(Memories.maxEntries) memories reached.")
        }
        guard Memories.valid(updated) else {
            return L("Les souvenirs dépasseraient \(Memories.maxTotalCharacters) caractères au total.",
                     "Memories would exceed \(Memories.maxTotalCharacters) characters in total.")
        }
        memories = updated
        schedulePersistence()
        return nil
    }

    private static func memoryTextError(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? L("Le souvenir est vide.", "The memory is empty.")
            : L("Un souvenir fait au plus \(Memories.maxEntryCharacters) caractères.",
                "A memory is at most \(Memories.maxEntryCharacters) characters.")
    }

    /// The reasoning selector shows only when both the model and the engine support it.
    var reasoningControlAvailable: Bool { engineReasoningSupported && !reasoningLevels.isEmpty }

    var reasoningLevels: [ReasoningEffort] {
        reasoningSupport?.choices(acceptedByEngine: engineReasoningLevels) ?? []
    }

    var effectiveReasoningChoice: ReasoningEffort? {
        guard let choice = reasoningChoice, let support = reasoningSupport else { return nil }
        if reasoningLevels.contains(choice) { return choice }
        if let level = support.nativeAliases[choice], reasoningLevels.contains(level) { return level }
        // Obsolete budget-only preferences revert to the template default.
        return nil
    }

    var reasoningLevel: ReasoningEffort? { effectiveReasoningChoice ?? reasoningSupport?.defaultLevel }

    var requestReasoningEffort: String? {
        guard reasoningControlAvailable, let choice = effectiveReasoningChoice else { return nil }
        return choice.rawValue
    }

    var agentThinkingTargets: [AgentThinkingTarget] {
        guard selectedMode == .agent, engineAgentLoop, reasoningControlAvailable,
              reasoningLevel != ReasoningEffort.none || reasoningSupport?.noneIsZeroEffort == true else { return [] }
        return AgentThinkingTarget.allCases.filter { $0.fitsContext(activeContextLimit) }
    }

    var agentThinkingTargetAvailable: Bool { agentThinkingTargets.count > 1 }

    func setAgentThinkingTarget(_ target: AgentThinkingTarget) {
        guard !composerBusy, !preparingDocuments, agentThinkingTargets.contains(target) else { return }
        agentThinkingTarget = target
    }

    func setReasoningLevel(_ level: ReasoningEffort) {
        guard let model = selectedModel, reasoningLevels.contains(level) else { return }
        reasoningChoice = level
        if !agentThinkingTargetAvailable { agentThinkingTarget = .automatic }
        preferences.set(level.rawValue, forKey: "studio.reasoning.\(model.path)")
    }

    func resetReasoningLevel() {
        guard let model = selectedModel else { return }
        reasoningChoice = nil
        preferences.removeObject(forKey: "studio.reasoning.\(model.path)")
    }

    private func restoreReasoningPreference() {
        reasoningSupport = selectedModel.flatMap { ReasoningSupport.detect(modelPath: $0.path) }
        reasoningChoice = selectedModel
            .flatMap { preferences.string(forKey: "studio.reasoning.\($0.path)") }
            .flatMap(ReasoningEffort.init(rawValue:))
    }

    /// Turns the speculative drafter on or off for the next requests and remembers the choice. Turning it off
    /// cancels the drafter download; turning it on starts it when the drafter is missing.
    func setDSparkEnabled(_ enabled: Bool) {
        dsparkEnabled = enabled
        preferences.set(enabled, forKey: "studio.inklingDFlash2Enabled")
        if enabled {
            prepareDSparkDrafter()
        } else {
            cancelDSparkDrafter()
            dsparkDrafterError = nil
        }
    }

    /// The user's own choice of the switch; nil while it was never touched.
    private var dsparkPreference: Bool? { preferences.object(forKey: "studio.inklingDFlash2Enabled") as? Bool }

    /// What the switch shows and the next request sends, from the user's choice (`preference`) and the engine's
    /// default (`engineDefault`: a DFlash2 drafter is installed): the choice when there is one, else the default.
    nonisolated static func dsparkSwitch(preference: Bool?, engineDefault: Bool?) -> Bool {
        preference ?? (engineDefault == true)
    }

    /// Whether the drafter download starts: an Inkling 2 Mini model whose engine reports no DFlash2 drafter
    /// (`engineDefault == false`; older engines report nothing and cannot use one), unless the user turned
    /// the acceleration off.
    nonisolated static func dsparkDrafterWanted(modelType: String?, supported: Bool?, engineDefault: Bool?,
                                                preference: Bool?) -> Bool {
        modelType == "inkling2_loop" && supported == true && engineDefault == false && preference != false
    }

    /// Inkling 2 Mini's DFlash2 drafter is not shipped with the model: unless the user turned the acceleration
    /// off it is downloaded once in the background (pinned files, `dflash-draft --target`); the engine finds it
    /// at the next request and the switch then follows the engine default. Answers decode normally meanwhile.
    private func prepareDSparkDrafter() {
        guard !isPreview, engineState.isReady, !dsparkDrafterDownloading, let model = selectedModel,
              Self.dsparkDrafterWanted(modelType: model.modelType, supported: dsparkSupported,
                                       engineDefault: dsparkDefault, preference: dsparkPreference) else { return }
        cancelDSparkDrafter()
        let operation = dsparkDrafterOperation
        dsparkDrafterError = nil; dsparkDrafterCompleted = 0; dsparkDrafterTotal = 0
        dsparkDrafterDownloading = true
        dsparkDrafterTask = Task { [self] in
            do {
                let data = try await CLICommand().output(["dflash-draft", "--target", model.path]) { [weak self] line in
                    guard let self, operation == self.dsparkDrafterOperation,
                          let event = try? JSONDecoder().decode(DFlashInstallEvent.self, from: line), event.type == "progress" else { return }
                    self.dsparkDrafterCompleted = event.completed ?? self.dsparkDrafterCompleted
                    self.dsparkDrafterTotal = event.total ?? self.dsparkDrafterTotal
                }
                try Task.checkCancellation()
                guard operation == dsparkDrafterOperation, selectedModel?.path == model.path else { return }
                guard let event = try? JSONDecoder().decode(DFlashInstallEvent.self, from: data),
                      event.type == "installed", event.path?.isEmpty == false else { throw MLXL3BridgeError.invalidResponse }
                dsparkDrafterDownloading = false
                dsparkDefault = true
                dsparkEnabled = Self.dsparkSwitch(preference: dsparkPreference, engineDefault: true)
            } catch is CancellationError { }
            catch {
                if operation == dsparkDrafterOperation {
                    dsparkDrafterDownloading = false
                    dsparkDrafterError = error.localizedDescription
                }
            }
        }
    }

    /// Forgets what the previous engine/model reported about MTP, DFlash and DSpark.
    private func clearSpeculativeCapabilities() {
        dflashActive = nil
        dflashSupported = nil
        mtpActive = nil
        mtpSupported = nil
        dsparkSupported = nil
        dsparkDefault = nil
        cancelDSparkDrafter()
        mtpSamplingSupported = nil
        dflashSamplingSupported = nil
        mtpAutoDownloadSupported = nil
        mtpConfigureSupported = false
        mtpBuiltInReported = false
    }

    private func cancelDSparkDrafter() {
        dsparkDrafterOperation = UUID()
        dsparkDrafterTask?.cancel(); dsparkDrafterTask = nil
        dsparkDrafterDownloading = false
    }

    /// Starts the drafter download again after an error.
    func retryDSparkDrafter() {
        dsparkDrafterError = nil
        prepareDSparkDrafter()
    }

    private var canAutomaticallyUnloadModel: Bool {
        !isPreview && engineState.isReady && readyInfo != nil && (bridge.isRunning || piModelRunning)
            && !isGenerating && !mcpUpdating && !mtpDownloading
            && !dflashDownloading && !dflashConfigurationPending && !mtpConfigurationPending
            && !dsparkDrafterDownloading
    }

    private func updateModelIdleUnload() {
        modelIdleUnloader.update(isIdle: canAutomaticallyUnloadModel, after: modelIdleUnloadDelay.duration)
    }

    var contextLabel: String {
        let used = contextUsed.map { $0.formatted() } ?? "—"
        let usage = currentConversation?.contextUsage
        let limit = activeContextLimit ?? (usage?.model == selectedModelName ? usage?.limit : nil)
        return "\(used) / \(limit.map { $0.formatted() } ?? "—")"
    }

    var contextUsed: Int? {
        guard let conversation = currentConversation else { return nil }
        if conversation.messages.isEmpty { return 0 }
        guard let usage = conversation.contextUsage, usage.model == selectedModelName else { return nil }
        if let stats = conversation.messages.last?.stats,
           let finalized = usage.finalized(with: stats) { return finalized.used }
        return usage.used
    }

    var canSaveContext: Bool {
        !isGenerating && selectedModel != nil && modelContextLimit != nil
            && contextLengthDraft >= 0 && contextLengthDraft <= (modelContextLimit ?? 0)
            && contextLengthDraft != savedContextLength
    }

    var draftContextBytes: Double? {
        guard contextLengthDraft >= 0, let maximum = modelContextLimit,
              contextLengthDraft <= maximum else { return nil }
        return contextMemory?.bytes(tokens: contextLengthDraft == 0 ? maximum : contextLengthDraft)
    }

    var recommendedContextLength: Int? {
        guard let profile = contextMemory, let maximum = modelContextLimit,
              let resident = modelResidentBytes else { return nil }
        let observed = engineMemoryFootprintBytes.map(Double.init) ?? 0
        return profile.recommendedTokens(maximum: maximum,
            physicalBytes: Double(ProcessInfo.processInfo.physicalMemory),
            residentBytes: max(resident, observed))
    }

    func saveContextAndReload() {
        guard canSaveContext, let name = selectedModelName else { return }
        var lengths = preferences.dictionary(forKey: "studio.contextLengths") ?? [:]
        lengths[name] = contextLengthDraft
        preferences.set(lengths, forKey: "studio.contextLengths")
        loadSelectedModel()
    }

    var currentConversation: Conversation? {
        guard let selectedConversationID else { return nil }
        return conversations.first { $0.id == selectedConversationID }
    }

    var hasDraftContent: Bool {
        !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !pendingAttachments.isEmpty
    }

    /// The sandbox answered; web search (Exa) is optional and its absence never blocks Agent.
    var agentToolsReady: Bool {
        // The user's own servers (added to the registry when MCP is on) are optional too.
        bridgeUsesAgentRegistry && mcpToolCount > 0
            && mcpErrors.keys.allSatisfy { $0 == "exa" || (unified && !["sandbox", "configuration", "connexion"].contains($0)) }
    }

    var canSteerActiveAgent: Bool {
        guard let request = activeRequestID, let response = activeResponseID else { return false }
        return selectedMode == .agent && currentConversation?.agent == true
            && currentConversation?.messages.last?.id == response && composerBusy
            && cancelledGenerationID != request && queuedAgentGuidance == nil
    }

    var canQueueAgentGuidance: Bool {
        canSteerActiveAgent && pendingAttachments.isEmpty
            && !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private func requestAgentYieldIfReady() {
        guard engineCanYieldAgentTurn, activeEngineAcknowledged, !didRequestAgentYield,
              queuedAgentGuidance != nil, cancelledGenerationID != activeRequestID else { return }
        if bridge.yieldAfterAgentTool() { didRequestAgentYield = true }
        else { engineCanYieldAgentTurn = false; objectWillChange.send() }
    }

    var canAttemptSend: Bool { canSend || (!engineState.isReady && !isGenerating && hasDraftContent) }

    var canSend: Bool {
        !preparingDocuments && !quantizer.converting && !agentStudioBusy && !localServer.active && modeTransition == nil && (selectedMode == .chat || selectedMode == .agent)
            && (selectedMode != .agent || (piAgentActive ? piServer.running : agentToolsReady))
            && engineState.isReady && (!isTuningMTP || mtpAutoTuneActive) && !mcpUpdating && !dflashDownloading && !dflashConfigurationPending && !mtpDownloading && !mtpConfigurationPending && !modelInstallState.isWorking && !updateManager.isInstalling
            && !isImportingFiles && (conversationImages.isEmpty || canImportImages) && imageInputWithinLimits
            && hasDraftContent
    }

    var sendBlockReason: String? {
        if preparingDocuments { return L("Recherche dans les documents…", "Searching documents…") }
        if queuedAgentGuidance != nil, cancellationReason == nil {
            return engineCanYieldAgentTurn
                ? L("Précision en attente de la fin de l’action en cours.", "Instruction queued until the current action finishes.")
                : L("Ce moteur transmettra la précision à la fin du tour.", "This engine will send the instruction when the turn ends.")
        }
        if composerBusy { return cancellationReason ?? L("Génération en cours", "Generating") }
        guard !canSend else { return nil }
        if isImportingFiles || libraryImporting { return L("Import de fichiers en cours", "Importing files") }
        if isTuningMTP && !mtpAutoTuneActive { return L("Réglage du moteur en cours", "Tuning engine") }
        if mcpUpdating { return L("Connexion aux outils en cours", "Connecting tools") }
        if dflashDownloading || mtpDownloading || modelInstallState.isWorking || updateManager.isInstalling {
            return L("Installation en cours", "Installation in progress")
        }
        if quantizer.converting { return L("Conversion en cours", "Conversion in progress") }
        if agentStudioBusy { return L("Préparation du projet en cours", "Preparing project") }
        if modeTransition != nil || dflashConfigurationPending || mtpConfigurationPending {
            return L("Configuration du moteur en cours", "Configuring engine")
        }
        if !engineState.isReady {
            return attemptedSendWithoutModel && hasDraftContent
                ? L("Chargez un modèle et attendez qu’il soit prêt", "Load a model and wait until it is ready") : nil
        }
        if !conversationImages.isEmpty && !canImportImages {
            if selectedModel?.modelType == "lfm3_vl" {
                return L("Mettez le moteur à jour pour envoyer des images avec LFM3-VL.", "Update the engine to send images with LFM3-VL.")
            }
            if selectedModel?.modelType == "inkling2_loop" {
                return L("Cette version d’Inkling 2 Mini n’a pas son encodeur vision. Téléchargez la dernière révision et mettez le moteur à jour.", "This Inkling 2 Mini download has no vision encoder. Download the latest revision and update the engine.")
            }
            return L("Cette conversation contient des images. Chargez LFM3-VL ou Inkling 2 Mini pour continuer.", "This conversation contains images. Load LFM3-VL or Inkling 2 Mini to continue.")
        }
        if !imageInputWithinLimits {
            return L("Limite de 8 images et 8 Mio par conversation. Retirez des images ou ouvrez une nouvelle conversation.", "Limit of 8 images and 8 MiB per conversation. Remove images or start a new conversation.")
        }
        if localServer.active || (selectedMode != .chat && selectedMode != .agent) { return L("Choisissez Chat ou Agent pour envoyer", "Choose Chat or Agent to send") }
        if selectedMode == .agent && piAgentActive && !piServer.running { return L("Le modèle de l’Agent n’est pas prêt", "The Agent model is not ready") }
        if selectedMode == .agent && !piAgentActive && !agentToolsReady { return L("Les outils Agent ne sont pas prêts", "Agent tools are not ready") }
        return nil
    }

    var pendingAttachments: [ChatAttachment] {
        selectedConversationID.flatMap { attachmentDrafts[$0] } ?? []
    }

    var attachmentImportError: String? {
        selectedConversationID.flatMap { attachmentImportErrors[$0] }
    }

    var canImportFiles: Bool {
        !isGenerating && !isImportingFiles && currentConversation != nil
    }

    /// Model types whose engine path reads images (the engine still confirms it per checkpoint with
    /// `images_supported`: an Inkling 2 revision without its vision encoder stays text only).
    static let visionModelTypes: Set<String> = ["lfm3_vl", "inkling2_loop", "qwen4_moe"]

    var canImportImages: Bool {
        readyInfo != nil && Self.visionModelTypes.contains(selectedModel?.modelType ?? "") && imagesSupported
    }

    private var conversationImages: [ChatImage] {
        (pendingAttachments + (currentConversation?.messages.flatMap(\.attachments) ?? [])).compactMap(\.image)
    }

    private var imageInputWithinLimits: Bool {
        let images = conversationImages
        return images.count <= ChatAttachmentImporter.maxFiles
            && images.allSatisfy(\.withinLimits)
            && images.reduce(0, { $0 + $1.data.count }) <= ChatAttachmentImporter.maxTotalImageBytes
    }

    func chooseChatFiles() {
        guard canImportFiles else { return }
        let panel = NSOpenPanel()
        panel.title = L("Joindre des fichiers", "Attach files")
        panel.message = canImportImages
            ? L("PDF, texte, images PNG/JPEG/WebP et audio M4A/WAV/MP3 · 8 fichiers",
                "PDF, text, PNG/JPEG/WebP images and M4A/WAV/MP3 audio · 8 files")
            : L("PDF, texte et audio M4A/WAV/MP3 · 8 fichiers",
                "PDF, text and M4A/WAV/MP3 audio · 8 files")
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = ChatAttachmentImporter.contentTypes + AudioFileTranscription.contentTypes
            + (canImportImages ? ChatAttachmentImporter.imageContentTypes : [])
        // Extensionless text files are valid too; unsupported formats get an explicit error.
        panel.allowsOtherFileTypes = true
        guard panel.runModal() == .OK else { return }
        let urls = panel.urls
        Task { await importChatFiles(urls) }
    }

    func importChatFiles(
        _ urls: [URL], recognize: @escaping AudioFileTranscription.Recognize = AudioFileTranscription.recognize
    ) async {
        guard !urls.isEmpty else { return }
        let locale = Locale(identifier: voiceLocale)
        await importChatAttachments(includesAudio: urls.contains(where: AudioFileTranscription.supports)) { existing, allowImages in
            await ChatAttachmentImporter.loadChatFiles(
                urls, existing: existing, allowImages: allowImages, locale: locale, recognize: recognize)
        }
    }

    func importPastedImage(_ data: Data) async {
        guard canImportFiles, let id = selectedConversationID else { return }
        guard canImportImages else {
            attachmentImportErrors[id] = L("Chargez un modèle compatible avec les images.", "Load a model that supports images.")
            return
        }
        await importChatAttachments { existing, _ in
            do {
                let image = try ChatAttachmentImporter.readPastedImage(data)
                return .init(attachments: try ChatAttachmentImporter.adding(image, to: existing), errors: [])
            } catch {
                return .init(attachments: existing, errors: [error.localizedDescription])
            }
        }
    }

    private func importChatAttachments(
        includesAudio: Bool = false,
        _ load: @escaping @Sendable ([ChatAttachment], Bool) async -> ChatAttachmentImporter.Batch
    ) async {
        guard canImportFiles, let id = selectedConversationID else { return }
        let token = UUID()
        attachmentImportID = token
        attachmentImportConversationID = id
        isImportingFiles = true
        isTranscribingFiles = includesAudio
        attachmentImportErrors[id] = nil
        let existing = pendingAttachments
        let allowImages = canImportImages
        let task = Task.detached(priority: .userInitiated) {
            await load(existing, allowImages)
        }
        attachmentImportTask = task
        let result = await withTaskCancellationHandler {
            await task.value
        } onCancel: {
            task.cancel()
        }
        guard attachmentImportID == token else { return }
        finishChatFileImport()
        guard !Task.isCancelled, conversations.contains(where: { $0.id == id }) else { return }
        attachmentDrafts[id] = result.attachments
        attachmentImportErrors[id] = result.errors.isEmpty ? nil : result.errors.joined(separator: "\n")
    }

    func removeChatAttachment(_ attachmentID: UUID) {
        guard !isGenerating, !isImportingFiles, let id = selectedConversationID else { return }
        attachmentDrafts[id]?.removeAll { $0.id == attachmentID }
    }

    func dismissAttachmentImportError() {
        guard let id = selectedConversationID else { return }
        attachmentImportErrors[id] = nil
    }

    func cancelChatFileImport() {
        attachmentImportTask?.cancel()
        finishChatFileImport()
    }

    private func finishChatFileImport() {
        attachmentImportTask = nil
        attachmentImportID = nil
        attachmentImportConversationID = nil
        isImportingFiles = false
        isTranscribingFiles = false
    }

    private func clearAttachmentDraft(_ id: UUID) {
        attachmentDrafts[id] = nil
        attachmentImportErrors[id] = nil
        if attachmentImportConversationID == id { cancelChatFileImport() }
    }

    var isGenerating: Bool {
        if isTuningMTP { return true }
        if case .generating = engineState { return true }
        return false
    }

    /// The composer stays usable during an automatic Tune; sending preempts it.
    var composerBusy: Bool { isGenerating && !mtpAutoTuneActive }

    var canEject: Bool {
        switch engineState {
        case .loading, .ready, .generating: true
        case .idle, .failed: false
        }
    }

    /// The unload button attached to the model selector. A reply, MTP/DFlash
    /// tuning, document preparation, the local server or a mode switch owns the
    /// engine; the user stops that work first instead of losing it silently.
    /// An automatic Tune does not block it: `ejectModel` interrupts that Tune
    /// without counting it as a failure, as choosing another model does.
    var modelUnloadControl: ModelUnloadControl {
        ModelUnloadControl(
            canEject: canEject,
            busy: composerBusy || preparingDocuments || localServer.active || modeTransition != nil)
    }

    /// Same release path as the menu and the idle timer, behind the button's state.
    func unloadModelFromToolbar() {
        guard modelUnloadControl == .enabled else { return }
        ejectModel()
    }

    var loadedModel: LocalModel? {
        guard canEject, let name = readyInfo?.model else { return nil }
        return models.first { $0.name == name }
    }

    var latestGenerationStats: GenerationStats? {
        guard currentConversation?.contextUsage?.model == readyInfo?.model else { return nil }
        return currentConversation?.messages.reversed().compactMap(\.stats).first
    }

    /// The process holding the model: the bridge, or in Agent mode the model server with the
    /// bridge it starts for the model.
    var engineMemoryFootprintBytes: UInt64? {
        if piAgentActive {
            guard let pid = piServer.processIdentifier else { return 0 }
            return MLXL3Bridge.treeMemoryFootprintBytes(for: pid)
        }
        return bridge.engineMemoryFootprintBytes()
    }

    var interfaceMemoryFootprintBytes: UInt64? {
        bridge.interfaceMemoryFootprintBytes()
    }

    var mcpConfigurationURL: URL {
        if isPreview { return conversationFileURL.deletingLastPathComponent().appending(path: "mcp.json") }
        let environment = ProcessInfo.processInfo.environment
        let root: URL
        if let override = environment["MLXL3_HOME"], !override.isEmpty {
            root = URL(fileURLWithPath: (override as NSString).expandingTildeInPath)
        } else {
            root = FileManager.default.homeDirectoryForCurrentUser
                .appending(path: ".config/mlxl3", directoryHint: .isDirectory)
        }
        return root.appending(path: "mcp.json")
    }

    func start() {
        guard !isPreview else { return }
        guard !didStart else { return }
        didStart = true
        // An update that failed after the app had quit is explained once, where it can be retried.
        if updateManager.loadInstallFailure() { openUpdateSettings() }
        updateManager.startAutomaticCheck()
        refreshModels(autoLoad: loadModelOnStartup, isStartup: true)
    }

    func refreshModels(autoLoad: Bool = true, isStartup: Bool = false) {
        guard !isPreview else { return }
        MLXL3Bridge.listModels { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(all):
                self.models = all
                // Decision models stay out of the chat selection and its automatic loading.
                self.decision.refresh(registered: all)
                let models = self.chatModels
                guard !models.isEmpty else {
                    self.ejectModel()
                    self.selectedModelName = nil
                    self.engineState = .idle
                    return
                }
                if isStartup, !self.startupModelPath.isEmpty {
                    guard let preferred = models.first(where: { $0.path == self.startupModelPath }) else {
                        // Never silently load a different large model when the chosen one is missing.
                        self.engineState = .idle
                        return
                    }
                    self.selectedModelName = preferred.name
                }
                if !models.contains(where: { $0.name == self.selectedModelName }) {
                    self.ejectModel()
                    self.selectedModelName = models[0].name
                }
                if autoLoad && (!isStartup || self.loadModelOnStartup) && !self.isGenerating {
                    self.loadSelectedModel()
                }
            case let .failure(error):
                self.engineState = .failed(error.localizedDescription)
            }
        }
    }

    func openModelManager() {
        guard !labComparison.isRunning else { return }
        if !modelInstallState.isWorking { modelInstallState = .idle }
        showModelManager = true
        refreshModels(autoLoad: false)
    }

    var storageImageModelPath: String? { preferences.string(forKey: "image21ModelDirectory") }

    var storageHasActiveWork: Bool {
        isGenerating || localServer.active || decision.active || decision.server.active || imageGeneration.running
            || svgVectorizer.running || quantizer.converting || labComparison.isRunning || modeTransition != nil || modelLibrary.downloading != nil
    }

    func removeLocalModel(_ model: LocalModel, trashFiles: Bool, storagePreview: ModelStorageItem) {
        guard !storageHasActiveWork, !modelInstallState.isWorking, modelLibrary.discardingStorageID == nil else { return }
        if isPreview {
            models.removeAll { $0.id == model.id }
            return
        }
        modelInstallState = .working(L("Suppression…", "Removing…"))
        Task {
            let source = URL(fileURLWithPath: model.path).standardizedFileURL.resolvingSymlinksInPath()
            var trashed: NSURL?
            do {
                let fresh = try JSONDecoder().decode([LocalModel].self, from: await CLICommand().output(["list", "--json"]))
                guard fresh.contains(where: { $0.name == model.name && $0.path == model.path }) else {
                    throw MLXL3BridgeError.commandFailed(L("Le modèle a changé. Actualise la bibliothèque.", "The model changed. Refresh the library."))
                }
                if trashFiles {
                    guard storagePreview.registryName == model.name else { throw MLXL3BridgeError.invalidResponse }
                    let pending = try JSONDecoder().decode([PendingDownload].self, from: await CLICommand().output(["hub", "pending", ""]))
                    let image = storageImageModelPath
                    let inventory = try await Task.detached(priority: .utility) {
                        try ModelStorageInventory.scan(models: fresh, pending: pending, imageModelPath: image)
                    }.value
                    try inventory.validateRemoval(storagePreview)
                }
                if trashFiles {
                    let home = FileManager.default.homeDirectoryForCurrentUser
                    let protected = [home.path, "/", "/Applications", "/Users", FileManager.default.currentDirectoryPath]
                        + ["Documents", "Desktop", "Downloads", "Library", "Applications"].map { home.appendingPathComponent($0).path }
                    let shared = fresh.contains { $0.name != model.name && ($0.path == source.path || $0.path.hasPrefix(source.path + "/")) }
                    guard !protected.contains(source.path), !home.path.hasPrefix(source.path + "/"), !shared,
                          !FileManager.default.fileExists(atPath: source.appendingPathComponent(".git").path),
                          ModelStorageInventory.isCheckpoint(source, isFile: FileManager.default.fileExists(atPath:)) else {
                        throw MLXL3BridgeError.commandFailed(L("Ce dossier ne peut pas être supprimé depuis l’app. Retire seulement l’entrée de la bibliothèque.", "This folder cannot be deleted from the app. Remove only its library entry."))
                    }
                }
                guard !storageHasActiveWork else {
                    throw MLXL3BridgeError.commandFailed(L("Une opération utilise les modèles. Réessaie après sa fin.", "Models are in use. Try again when the operation finishes."))
                }
                if selectedModelName == model.name { ejectModel() }
                if trashFiles { try FileManager.default.trashItem(at: source, resultingItemURL: &trashed) }
                _ = try await CLICommand().output(["remove", model.name, "--expected-path", model.path])
                modelInstallState = .succeeded(trashFiles
                    ? L("Dossier placé dans la Corbeille. Récupérable depuis Finder.", "Folder moved to Trash. Recoverable in Finder.")
                    : L("Entrée retirée ; fichiers conservés.", "Entry removed; files kept."))
                refreshModels(autoLoad: false)
            } catch {
                if let trashed, !FileManager.default.fileExists(atPath: source.path) {
                    do { try FileManager.default.moveItem(at: trashed as URL, to: source) }
                    catch {
                        modelInstallState = .failed(L("Échec du retrait. Le dossier reste récupérable dans la Corbeille : ", "Removal failed. The folder can still be recovered from Trash: ") + trashed.path!)
                        return
                    }
                }
                modelInstallState = .failed(error.localizedDescription)
            }
        }
    }

    func openAppSettings() {
        appSettingsPage = .general
        showAppSettings = true
    }

    func openUpdateSettings() {
        appSettingsPage = .updates
        showAppSettings = true
    }

    func installUpdateAndRestart() {
        guard !isPreview else { return }
        guard !isGenerating else { return }
        guard persistNow() else { return }
        Task {
        guard let installation = await updateManager.beginInstallation() else { return }
        if installation == .reloadEngine {
            loadSelectedModel()
            return
        }
        bridge.stop()
        persistNow()
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
            Darwin.exit(EXIT_SUCCESS)
        }
        DispatchQueue.main.async {
            NSApplication.shared.terminate(nil)
        }
        }
    }

    func prepareForQuantization() async {
        ejectModel()
        await bridge.stopAndWait()
    }

    func addQuantizedModel(_ url: URL) {
        guard !quantizer.converting, !isGenerating else { return }
        registerModelFolder(url)
    }

    func importModelFolder() {
        chooseModelFolder(replacing: nil)
    }

    func relocateModel(_ model: LocalModel) {
        chooseModelFolder(replacing: model.name)
    }

    private func chooseModelFolder(replacing name: String?) {
        guard !isPreview else { return }
        guard !modelInstallState.isWorking, !isGenerating else { return }
        let panel = NSOpenPanel()
        panel.title = L("Importer un modèle", "Import a model")
        panel.message = L("Choisis le dossier contenant config.json et les poids du modèle.", "Choose the folder containing config.json and the model weights.")
        panel.prompt = L("Importer", "Import")
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.begin { [weak self] response in
            guard response == .OK, let url = panel.url else { return }
            Task { @MainActor [weak self] in
                self?.registerModelFolder(url, replacing: name)
            }
        }
    }

    func selectModel(_ name: String) {
        guard !quantizer.converting, !isGenerating || mtpAutoTuneActive, !localServer.active, modeTransition == nil else { return }
        if let model = models.first(where: { $0.name == name }), isDecisionModel(model) {
            openInDecision(model)
            return
        }
        if name == selectedModelName, bridge.isRunning || piModelRunning {
            switch engineState {
            case .loading, .ready, .generating: return
            case .idle, .failed: break
            }
        }
        selectedModelName = name
        schedulePersistence()
        loadSelectedModel()
    }

    func retrySelectedModel() {
        guard let name = selectedModelName else { return }
        selectModel(name)
    }

    func ejectModel() {
        guard canEject || bridge.isRunning || piServer.active || modelLoadTask != nil else { return }
        modelLoadID = UUID()
        modelLoadTask?.cancel(); modelLoadTask = nil
        modelIdleUnloader.cancel()
        cancelDFlashPreparation()
        activeMessage()?.fail(L("Modèle éjecté", "Model unloaded"))
        activeRequestID = nil
        activeResponseID = nil
        readyInfo = nil
        runtimeIdentity = nil
        runtimeQwenProfile = nil
        clearSpeculativeCapabilities()
        memorySaverSupported = false
        // Unloading interrupts an automatic Tune without counting as a failure.
        pendingSendAfterAutoTune = nil
        mtpAutoTuneTask?.cancel(); mtpAutoTuneTask = nil
        finishMTPTuning(error: nil)
        mtpMaxDepth = 1; mtpTuneSupported = false; mtpTuningKey = nil
        mtpTuneRows = []; mtpTunedAt = nil; mtpDepth = 1
        cancelMTPPreparation()
        activeContextLimit = nil
        modelContextLimit = nil
        contextMemory = nil
        modelResidentBytes = nil
        bridge.stop()
        stopPiAgent()
        bridgeUsesAgentRegistry = false
        engineState = .idle
        mcpUpdating = false
        mcpServerCount = 0
        mcpToolCount = 0
        mcpErrors = [:]
        schedulePersistence()
    }

    func newConversation() {
        guard !labComparison.isRunning, modeTransition == nil else { return }
        guard !isGenerating || currentConversation?.agent != true else { return }
        voice.stop()
        if let id = selectedConversationID { drafts[id] = draft }
        var conversation = Conversation()
        conversation.projectID = selectedProjectID
        conversation.agent = unified || selectedMode == .agent
        // A new task continues in the folder of the one it was started from.
        if conversation.agent, currentConversation?.agent == true { conversation.agentFolder = currentConversation?.agentFolder }
        if selectedMode.standalone {
            let count = conversations.count
            selectMode(unified ? .agent : .chat)
            // Changing modes already creates a Chat when that history is empty.
            if conversations.count > count { return }
        }
        conversations.insert(conversation, at: 0)
        selectedConversationID = conversation.id
        draft = ""
        schedulePersistence()
        if conversation.agent { refreshAgentWorkspace() }
    }

    func deleteConversation(_ id: UUID) {
        guard !isTuningMTP, !localServer.active, modeTransition == nil,
              let removed = conversations.first(where: { $0.id == id }) else { return }
        let removedDraft = ConversationDraft(conversationID: id, text: selectedConversationID == id ? draft : (drafts[id] ?? ""),
                                             attachments: attachmentDrafts[id] ?? [])
        clearAttachmentDraft(id)
        if removed.messages.contains(where: { $0.id == activeResponseID }) {
            forceStopGeneration(L("Conversation supprimée", "Conversation deleted"))
        }
        conversations.removeAll { $0.id == id }
        var replacementID: UUID?
        if conversations.isEmpty {
            var replacement = Conversation()
            replacement.projectID = removed.projectID
            replacement.agent = removed.agent
            replacementID = replacement.id
            conversations = [replacement]
        }
        deletedConversation = (removed, removedDraft, replacementID)
        if selectedConversationID == id,
           let next = (isGenerating ? conversations.first { !$0.agent } : conversations.first) {
            selectConversation(next.id)
        }
        drafts[id] = nil
        schedulePersistence()
    }

    private(set) var lastSubmittedMessageID: UUID?

    func send() {
        if composerBusy {
            guard canQueueAgentGuidance else { return }
            // Keep the text in the persisted draft until the next turn actually starts.
            queuedAgentGuidance = draft
            requestAgentYieldIfReady()
            return
        }
        if !engineState.isReady && !isGenerating && hasDraftContent { attemptedSendWithoutModel = true }
        guard canSend, let conversation = currentConversation else { return }
        // Chat wins over automatic tuning: stop it, then send once the engine acknowledges.
        if mtpAutoTuneActive {
            pendingSendAfterAutoTune = (selectedConversationID, draft)
            preemptMTPAutoTune()
            return
        }
        let projectDocuments = documents.filter { $0.projectID == conversation.projectID }
        guard !projectDocuments.isEmpty else { sendPrepared(sources: []); return }
        let ticket = UUID()
        documentSearchTicket = ticket
        preparingDocuments = true
        let revision = documentRevision, selectedDraft = draft
        let attachments = pendingAttachments, model = selectedModelName, mode = selectedMode
        let load = modelLoadID
        let trimmed = selectedDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        let text = trimmed.isEmpty ? L("Analyse les fichiers joints.", "Analyze the attached files.") : trimmed
        documentSearchTask = Task { [weak self, documentSearchWorker] in
            let sources = await documentSearchWorker.search(text, documents: projectDocuments)
            guard let self, documentSearchTicket == ticket else { return }
            preparingDocuments = false
            documentSearchTask = nil
            documentSearchTicket = nil
            guard !Task.isCancelled, selectedConversationID == conversation.id,
                currentConversation?.projectID == conversation.projectID,
                documentRevision == revision, draft == selectedDraft,
                pendingAttachments == attachments, selectedModelName == model, modelLoadID == load,
                selectedMode == mode, canSend else { return }
            sendPrepared(sources: sources)
        }
    }

    private func sendPrepared(sources: [DocumentExcerpt]) {
        guard canSend, !agentStudioBusy, let conversationIndex else { return }
        cancelPendingRegeneration()
        if selectedMode != .agent && !responseSchema.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            guard workspaceFeaturesAvailable else { featureError = L("Ce moteur ne prend pas en charge le JSON validé. Mettez le moteur à jour.", "This engine does not support validated JSON. Update the engine."); return }
            do {
                guard try JSONSerialization.jsonObject(with: Data(responseSchema.utf8)) is [String: Any] else { throw MCPSettingsError.invalid }
            } catch { featureError = L("Le schéma doit être un objet JSON valide.", "The schema must be a valid JSON object."); return }
        }
        if mcpEnabled && currentProject != nil && !workspaceFeaturesAvailable {
            featureError = L("Ce moteur ne prend pas en charge les permissions par projet. Mettez le moteur à jour.", "This engine does not support per-project permissions. Update the engine."); return
        }
        let userID = UUID()
        if currentConversation?.agent == true, let workspace = agentWorkspaceURL {
            do {
                if let unversioned = try agentStore(for: workspace).checkpoint(messageID: userID, startingTurn: true) {
                    featureError = AgentProjectStore.unversionedNotice(unversioned)
                }
            } catch { featureError = error.localizedDescription; return }
        }
        voice.stop()
        let trimmed = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        let text = trimmed.isEmpty ? L("Analyse les fichiers joints.", "Analyze the attached files.") : trimmed
        let attachments = pendingAttachments
        let reasoningBudget = agentThinkingTargets.contains(agentThinkingTarget) ? agentThinkingTarget.tokens : nil
        agentThinkingTarget = .automatic

        draft = ""
        drafts[conversations[conversationIndex].id] = nil
        clearAttachmentDraft(conversations[conversationIndex].id)
        if conversations[conversationIndex].messages.isEmpty {
            conversations[conversationIndex].title = title(for: trimmed.isEmpty ? attachments.first?.fileName ?? text : text)
        }
        // The conversation keeps the memories it starts with, so later ones never change its prompt cache.
        if conversations[conversationIndex].memoryIDs == nil, conversations[conversationIndex].messages.isEmpty {
            conversations[conversationIndex].memoryIDs = memories.map(\.id)
        }
        let user = ChatMessage(id: userID, role: .user, content: text, attachments: attachments)
        user.sources = sources
        lastSubmittedMessageID = user.id
        conversations[conversationIndex].messages.append(user)
        let assistant = ChatMessage(role: .assistant, content: "", isStreaming: true)
        assistant.sources = sources
        conversations[conversationIndex].messages.append(assistant)
        schedulePersistence()

        let requestID = UUID().uuidString
        activeRequestID = requestID
        cancelledGenerationID = nil
        activeResponseID = assistant.id
        activeMessageReference = assistant
        if selectedMode == .agent { generationStartedAt = .now }
        if selectedMode == .agent, let store = agentStore, store.direct { watchAgentApprovals(store.metadata, request: requestID) }
        let useDFlash = dflash2Applicable
        labConfiguration = nil
        if let model = selectedModel {
            let mode = selectedMode.rawValue, runtime = runtimeIdentity ?? "unknown"
            let system = ProcessInfo.processInfo.operatingSystemVersionString, hardware = LabHardware.identity
            let context = activeContextLimit ?? 0, temperature = samplingTemperature, topK = samplingTopK
            let mtp = mtpApplicable
            let sampleID = assistant.id
            labConfiguration = { stats in LabSample(id: sampleID, model: model.name, modelPath: model.path, bits: model.bits, mode: mode,
                runtime: runtime, system: system, hardware: hardware, context: context, temperature: temperature,
                topK: topK, mtp: mtp, dflash: useDFlash, stats: stats) }
        }
        dflashActive = nil
        engineState = .generating

        var messages: [PromptMessage] = []
        let memoryBlock = memoriesEnabled ? Memories.block(memories, ids: conversations[conversationIndex].memoryIDs ?? []) : ""
        let system = [systemPrompt, memoryBlock, currentProject?.instructions ?? "", sources.isEmpty ? "" : DocumentSearch.instruction,
            selectedMode == .agent ? AgentSandbox.instructions(for: agentPermissions, direct: agentFolder != nil, folder: agentWorkspaceURL?.path) : ""]
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }.joined(separator: "\n\n")
        if !system.isEmpty {
            messages.append(PromptMessage(role: "system", content: system))
        }
        var history = conversations[conversationIndex].messages.filter { !$0.isStreaming }
        // Turns the engine summarized are no longer sent: the summary heads the first kept one.
        var summaryPrefix = ""
        if let summary = conversations[conversationIndex].contextSummary,
           let start = history.firstIndex(where: { $0.id == summary.firstKept }), history[start].role == .user {
            history = Array(history[start...])
            summaryPrefix = summary.prefix
        }
        activeRequestMessageIDs = Array(repeating: nil, count: messages.count) + history.map(\.id)
        messages += history.enumerated().map { index, message in
            let context = message.role == .assistant
                ? (message.cacheContext ?? message.content)
                : message.promptContent
            let images = message.role == .user ? message.attachments.compactMap { $0.image?.dataURL } : []
            return PromptMessage(role: message.role.rawValue, content: (index == 0 ? summaryPrefix : "") + context,
                                 turnContext: message.turnContext, images: images.isEmpty ? nil : images)
        }

        if selectedMode == .agent && piAgentActive {
            let images = user.attachments.compactMap(\.image)
            let extra = [systemPrompt, memoryBlock, currentProject?.instructions ?? ""]
                .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }.joined(separator: "\n\n")
            sendToPi(requestID: requestID, conversationID: conversations[conversationIndex].id,
                     prompt: user.promptContent, images: images, instructions: extra)
            return
        }
        do {
            let flashLiveCache = engineFlashDFlashLivePromptCache
                && selectedModel?.modelType == "qwen4_exp" && useDFlash
            try bridge.generate(
                GenerationRequest(
                    requestID: requestID,
                    conversationID: conversations[conversationIndex].id.uuidString,
                    messages: messages,
                    maxTokens: selectedMode == .agent && !engineAgentLoop ? Self.agentTokenBudget : -1,
                    temperature: samplingTemperature,
                    topK: samplingTopK,
                    repetitionPenalty: samplingRepetitionPenalty,
                    topP: samplingTopP,
                    presencePenalty: samplingPresencePenalty,
                    mcpEnabled: selectedMode == .agent || (mcpEnabled && responseSchema.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty),
                    dflash2: useDFlash,
                    dflashDraftPath: dflashDraftPath,
                    dflashMode: dflashMode,
                    mtp: mtpApplicable,
                    mtpHeadPath: mtpEffectiveHeadPath,
                    mtpDepth: mtpDepth,
                    memorySaver: memorySaverEnabled && memorySaverSupported,
                    // Only the DFlash2 drafter: the official DSpark drafter is never used by the app.
                    dspark: dsparkEnabled && dsparkDefault == true,
                    allowedTools: selectedMode == .agent ? nil : currentProject?.allowedTools,
                    responseSchema: selectedMode == .agent || responseSchema.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : responseSchema,
                    reasoningEffort: requestReasoningEffort,
                    reasoningBudget: reasoningBudget,
                    toolRounds: selectedMode == .agent
                        ? (engineAgentLoop ? Self.agentLoopToolRounds : Self.agentToolRounds) : nil,
                    livePromptCache: selectedMode == .agent && (engineLivePromptCache || flashLiveCache) ? true : nil,
                    agentStatus: selectedMode == .agent && engineAgentStatus ? true : nil
                )
            )
        } catch {
            failActiveTurn(error.localizedDescription)
        }
    }

    /// While a turn runs in a user's folder: shows the request its sandbox server writes
    /// before a command that cannot be taken back, and drops it when the server gave up.
    private func watchAgentApprovals(_ metadata: URL, request: String) {
        agentApprovalWatch?.cancel()
        agentApprovalMetadata = metadata
        agentApprovalWatch = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(150))
                guard !Task.isCancelled, let self, self.activeRequestID == request else { return }
                let pending = await Task.detached { AgentApproval.pending(metadata: metadata) }.value
                guard !Task.isCancelled, self.activeRequestID == request else { return }
                if pending != self.agentApproval {
                    self.agentApproval = pending
                    if pending != nil, !self.isPreview, !self.applicationIsActive() { NSApp?.requestUserAttention(.informationalRequest) }
                }
            }
        }
    }

    /// The user's answer to `shown` (the request they read; `agentApproval` when nil).
    /// `always`: this task stops asking. An answer to a request the server no longer waits
    /// for is ignored: agreeing to a command never agrees to the one asked after it.
    func answerAgentApproval(_ approved: Bool, always: Bool = false, for shown: AgentApproval.Request? = nil) {
        guard let request = shown ?? agentApproval, let metadata = agentApprovalMetadata else { return }
        if agentApproval == request { agentApproval = nil }
        do {
            if always, approved, let store = agentStore, store.metadata.path == metadata.path {
                var permissions = try store.state().permissions
                permissions.confirmDestructive = false
                try store.setPermissions(permissions)
            }
            try AgentApproval.answer(metadata: metadata, request: request, approved: approved)
        } catch { featureError = error.localizedDescription }
    }

    private func cancelDocumentPreparation() {
        documentSearchTask?.cancel()
        documentSearchTask = nil
        documentSearchTicket = nil
        preparingDocuments = false
    }

    func stopGeneration() {
        cancelDocumentPreparation()
        cancelPendingRegeneration()
        // The composer's stop never targets a background automatic Tune.
        if isTuningMTP { if !mtpAutoTuneActive { cancelMTPTuning() }; return }
        guard isGenerating else { return }
        requestGenerationStop(L("Génération arrêtée", "Generation stopped"))
    }

    private func requestGenerationStop(_ reason: String) {
        guard let request = activeRequestID else { return }
        cancelledGenerationID = request
        cancellationReason = reason
        if piAgentActive, let process = piProcess, piTranslator != nil {
            stopPiTurn(process, request: request)
            return
        }
        guard cancellationFallback == nil, bridge.cancelGeneration() else {
            forceStopGeneration(reason); return
        }
        activeMessage()?.processing(L("Arrêt de la génération…", "Stopping generation…"), phase: "stopping", interrupting: true)
        cancellationFallback = Task { [weak self] in
            try? await Task.sleep(for: .seconds(3))
            guard !Task.isCancelled, self?.activeRequestID == request else { return }
            self?.forceStopGeneration(reason)
        }
    }

    private func forceStopGeneration(_ reason: String) {
        activeMessage()?.fail(reason)
        // Capture the interrupted message before ejectModel clears its ID. The snapshot
        // waits for the retiring engine below; tools may still be finishing a write.
        finishAgentTurn(afterEngineStop: true)
        labConfiguration = nil
        activeRequestID = nil; activeResponseID = nil
        ejectModel()
        schedulePersistence()
    }

    func reloadMCPServers() {
        guard !isGenerating, !mcpUpdating else { return }
        rewriteAgentServers()
        updateMCPConnection()
    }

    /// The Agent registry lists the user's servers: it is written again when they change.
    private func rewriteAgentServers() {
        guard unified, bridgeUsesAgentRegistry, engineState.isReady else { return }
        do { _ = try prepareAgentRegistry() } catch { featureError = error.localizedDescription }
    }

    func setMCPEnabled(_ enabled: Bool) {
        guard !isGenerating, !mcpUpdating, enabled != mcpEnabled else { return }
        mcpEnabled = enabled
        preferences.set(enabled, forKey: "studio.mcpEnabled")
        mcpErrors = [:]
        // In Agent the sandbox stays connected whatever the user's switch says.
        if !enabled && !bridgeUsesAgentRegistry { mcpServerCount = 0; mcpToolCount = 0 }
        rewriteAgentServers()
        if engineState.isReady { updateMCPConnection() }
    }

    private func updateMCPConnection() {
        guard !isPreview, bridge.isRunning else { return }
        let request = UUID().uuidString
        mcpUpdateID = request
        mcpPendingWorkspace = bridgeUsesAgentRegistry ? agentWorkspaceURL : nil
        mcpAcknowledgedWorkspace = nil
        mcpUpdating = true
        do {
            try bridge.setMCPEnabled(bridgeUsesAgentRegistry || mcpEnabled, requestID: request)
        } catch {
            mcpUpdating = false
            mcpErrors = ["connexion": error.localizedDescription]
        }
    }

    private func prepareMCPConfiguration() {
        do { try MCPConfiguration.ensureExa(at: mcpConfigurationURL) }
        catch { mcpErrors["configuration"] = error.localizedDescription }
    }

    func settingsDidChange() {
        schedulePersistence()
    }

    private func cancelDFlashPreparation() {
        dflashOperationID = UUID()
        dflashDownloadTask?.cancel(); dflashDownloadTask = nil
        dflashDownloading = false; dflashConfigurationPending = false
    }

    func setDFlash2Enabled(_ enabled: Bool, downloadCompatible: Bool = false) {
        guard !isGenerating else { return }
        if !enabled {
            cancelDFlashPreparation()
            dflash2Enabled = false
            preferences.set(false, forKey: "studio.dflash2Enabled")
            saveDFlashSelection()
            if dflashConfigureSupported && bridge.isRunning {
                do {
                    dflashConfigurationPending = true
                    try bridge.setDFlash(requestID: dflashOperationID.uuidString, enabled: false, draftPath: "")
                    let operation = dflashOperationID
                    dflashDownloadTask = Task { [weak self] in
                        do { try await Task.sleep(for: .seconds(30)) }
                        catch { return }
                        guard let self, operation == self.dflashOperationID, self.dflashConfigurationPending else { return }
                        self.dflashDownloadError = L("La configuration DFlash ne répond pas.", "DFlash configuration did not respond.")
                        self.dflashActive = nil
                        self.cancelDFlashPreparation()
                    }
                }
                catch { dflashDownloadError = error.localizedDescription; dflashActive = nil; cancelDFlashPreparation() }
            }
            return
        }
        guard dflash2Available, engineState.isReady, !dflashDownloading, let model = selectedModel else { return }
        cancelDFlashPreparation()
        let operation = dflashOperationID
        dflashDownloadError = nil; dflashDownloadCompleted = 0; dflashDownloadTotal = 0
        let flashDraft = model.modelType == "qwen4_exp"
        if flashDraft && (!dflashConfigureSupported || (!downloadCompatible && dflashDraftPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)) {
            dflash2Enabled = false
            preferences.set(false, forKey: "studio.dflash2Enabled")
            dflashDownloadError = !dflashConfigureSupported
                ? L("Mets le moteur à jour pour charger un draft Flash Next.", "Update the engine to load a Flash Next draft.")
                : L("Télécharge le draft compatible avec le bouton ci-dessous, ou choisis son dossier local.", "Download the compatible draft with the button below, or choose its local folder.")
            return
        }
        dflashDownloading = true
        dflashDownloadTask = Task { [self] in
            do {
                var data: Data?
                if !flashDraft || downloadCompatible {
                    if !downloadCompatible && !dflashDraftPath.isEmpty {
                        data = try? await CLICommand().output(["dflash-draft", "--target", model.path, "--inspect", dflashDraftPath])
                    }
                    try Task.checkCancellation()
                    if data == nil {
                        data = try await CLICommand().output(["dflash-draft", "--target", model.path]) { [weak self] line in
                            guard let self, operation == self.dflashOperationID,
                                  let event = try? JSONDecoder().decode(DFlashInstallEvent.self, from: line), event.type == "progress" else { return }
                            self.dflashDownloadCompleted = event.completed ?? self.dflashDownloadCompleted
                            self.dflashDownloadTotal = event.total ?? self.dflashDownloadTotal
                        }
                    }
                }
                try Task.checkCancellation()
                guard operation == dflashOperationID, selectedModel?.path == model.path else { return }
                let path: String
                if flashDraft && !downloadCompatible {
                    // Raw Flash drafts are validated by the resident loader and its acknowledgement.
                    path = dflashDraftPath
                } else {
                    guard let data, let event = try? JSONDecoder().decode(DFlashInstallEvent.self, from: data),
                          event.type == "installed", let installedPath = event.path, !installedPath.isEmpty else { throw MLXL3BridgeError.invalidResponse }
                    path = installedPath
                }
                if !downloadCompatible { commitDFlashDraft(path, modelPath: model.path) }
                cancelMTPPreparation(); mtpEnabled = false
                rememberMTP(false)
                if dflashConfigureSupported {
                    dflashConfigurationPending = true
                    try bridge.setDFlash(requestID: operation.uuidString, enabled: true, draftPath: path)
                    // Bound an unresponsive resident engine; stale tasks never enable a new model.
                    for _ in 0..<300 where dflashConfigurationPending {
                        try await Task.sleep(for: .milliseconds(100))
                        try Task.checkCancellation()
                    }
                    guard !dflashConfigurationPending else { throw MLXL3BridgeError.commandFailed(L("Le draft ne répond pas.", "Draft loading did not respond.")) }
                    guard dflashActive == true else { throw MLXL3BridgeError.commandFailed(dflashDownloadError ?? "DFlash loading failed") }
                }
                if downloadCompatible { commitDFlashDraft(path, modelPath: model.path) }
                enableDFlashGreedy()
                saveDFlashSelection()
            } catch is CancellationError { }
            catch {
                if operation == dflashOperationID {
                    dflashDownloadError = (downloadCompatible
                        ? (flashDraft
                            ? L("Impossible de préparer le draft Flash Next : ", "Unable to prepare the Flash Next draft: ")
                            : L("Impossible de préparer le draft DFlash2 : ", "Unable to prepare the DFlash2 draft: ")) : "") + error.localizedDescription
                    dflash2Enabled = false
                }
            }
            if operation == dflashOperationID {
                dflashDownloading = false; dflashConfigurationPending = false; dflashDownloadTask = nil
            }
        }
    }

    private var currentDFlashConfiguration: MTPConfigurationKey? {
        guard let model = selectedModel, let runtime = dflashTuningKey, !dflashDraftPath.isEmpty else { return nil }
        return MTPConfigurationKey(modelPath: model.path, headPath: dflashDraftPath, runtime: runtime, packedDraft: true)
    }
    var canTuneDFlash: Bool {
        dflash2Available && dflashTuneSupported && engineState.isReady && !isGenerating
            && !dflashDownloading && !dflashConfigurationPending && !mtpDownloading && !mtpConfigurationPending
            && !mcpUpdating && !updateManager.isInstalling && !modelInstallState.isWorking && currentDFlashConfiguration != nil
    }
    func setDFlashMode(_ mode: Int) {
        guard !isGenerating, (1...3).contains(mode) else { return }
        dflashMode = mode; saveDFlashSelection()
    }
    private func saveDFlashSelection() {
        guard let key = currentDFlashConfiguration else { return }
        MTPTuning.save(MTPSelection(key: key, depth: dflashMode,
            rows: dflashTuneRows, tunedAt: dflashTunedAt), preferences: preferences, storageKey: "studio.dflashSelections")
    }
    private func restoreDFlashSelection() {
        dflashMode = 1; dflashTuneRows = []; dflashTunedAt = nil
        guard let key = currentDFlashConfiguration,
              let saved = MTPTuning.load(key: key, preferences: preferences, storageKey: "studio.dflashSelections") else { return }
        dflashMode = max(1, saved.depth); dflashTuneRows = saved.rows; dflashTunedAt = saved.tunedAt
    }
    func tuneDFlash() {
        guard canTuneDFlash, let key = currentDFlashConfiguration else { return }
        let request = UUID().uuidString
        tuneIsDFlash = true; tuneRequestID = request; tuneConfiguration = key; tuneCancellationRequested = false
        isTuningMTP = true; mtpTuneProgress = 0; dflashDownloadError = nil
        mtpTuneStatus = L("Préparation du test…", "Preparing test…")
        do { try bridge.tuneDFlash(requestID: request, draftPath: dflashDraftPath,
                                  memorySaver: memorySaverEnabled && memorySaverSupported, sampling: tuneSampling) }
        catch { finishMTPTuning(error: error.localizedDescription) }
    }
    func cancelDFlashTuning() { cancelMTPTuning() }

    private func requestMTPOff() {
        cancelMTPPreparation()
        mtpEnabled = false
        rememberMTP(false)
        saveMTPSelection()
        // The Agent model server takes its MTP head at start only.
        if piAgentActive { loadSelectedModel(); return }
        if mtpConfigureSupported && bridge.isRunning {
            do { try configureMTP(requestID: mtpOperationID.uuidString, enabled: false, headPath: "") }
            catch { mtpError = error.localizedDescription }
        }
    }

    private func cancelMTPPreparation() {
        mtpOperationID = UUID()
        mtpDownloadTask?.cancel()
        mtpDownloadTask = nil
        mtpDownloading = false
        mtpConfigurationPending = false
    }

    private func configureMTP(requestID: String, enabled: Bool, headPath: String) throws {
        mtpConfigurationPending = true
        do { try bridge.setMTP(requestID: requestID, enabled: enabled, headPath: headPath) }
        catch { mtpConfigurationPending = false; throw error }
        // ON already has the preparation task's timeout; OFF must also recover
        // if a live engine never acknowledges the request.
        if !enabled {
            let operation = mtpOperationID
            mtpDownloadTask = Task { [weak self] in
                do { try await Task.sleep(for: .seconds(30)) }
                catch { return }
                guard let self, operation == self.mtpOperationID, self.mtpConfigurationPending else { return }
                self.mtpError = L("La configuration MTP ne répond pas.", "MTP configuration did not respond.")
                self.mtpActive = nil
                self.cancelMTPPreparation()
            }
        }
    }

    func setMTPEnabled(_ enabled: Bool) {
        guard !isGenerating else { return }
        if !enabled {
            requestMTPOff()
            return
        }
        guard mtpAvailable, engineState.isReady, !mtpDownloading, let model = selectedModel else { return }
        cancelDFlashPreparation()
        dflash2Enabled = false; preferences.set(false, forKey: "studio.dflash2Enabled")
        cancelMTPPreparation()
        let operation = mtpOperationID
        rememberMTP(true)
        if mtpBuiltIn {
            mtpError = nil
            // Flash Next drafts one token; Qwen4 35B keeps the depth chosen for it (1 to 3).
            mtpDepth = min(max(1, mtpDepth), mtpMaxDepth)
            mtpHeadPath = model.path
            preferences.set(model.path, forKey: "studio.mtpHeadPath")
            preferences.set(model.path, forKey: "studio.mtpHead.\(model.path)")
            activateMTP()
            if piAgentActive { loadSelectedModel(); return }
            if !mtpConfigureSupported { return }
        }
        mtpError = nil; mtpDownloadCompleted = 0; mtpDownloadTotal = 0
        mtpDownloading = true
        mtpDownloadTask = Task { [weak self] in
            guard let self else { return }
            do {
                try Task.checkCancellation()
                guard operation == mtpOperationID, model == selectedModel, mtpAvailable else { throw CancellationError() }
                let path: String
                if mtpBuiltIn {
                    path = model.path
                } else {
                    var data: Data?
                    let target = mtpConfigureSupported ? ["--target", model.path] : []
                    if !mtpHeadPath.isEmpty {
                        do { data = try await CLICommand().output(["mtp-head", "--inspect", mtpHeadPath] + target) }
                        catch is CancellationError { throw CancellationError() }
                        catch { if !mtpAutomaticDownloadAvailable { throw error } }
                    }
                    if data == nil {
                        guard mtpAutomaticDownloadAvailable else {
                            throw MLXL3BridgeError.commandFailed(L("Choisis la tête MTP de ce modèle.", "Choose this model’s MTP head."))
                        }
                        data = try await CLICommand().output(["mtp-head"] + target) { [weak self] line in
                            guard let self, operation == self.mtpOperationID,
                                  let event = try? JSONDecoder().decode(DFlashInstallEvent.self, from: line), event.type == "progress" else { return }
                            self.mtpDownloadCompleted = event.completed ?? self.mtpDownloadCompleted
                            self.mtpDownloadTotal = event.total ?? self.mtpDownloadTotal
                        }
                    }
                    try Task.checkCancellation()
                    guard operation == mtpOperationID, model == selectedModel, mtpAvailable else { throw CancellationError() }
                    guard let data, let event = try? JSONDecoder().decode(DFlashInstallEvent.self, from: data),
                          event.type == "installed", let installedPath = event.path, !installedPath.isEmpty else { throw MLXL3BridgeError.invalidResponse }
                    path = installedPath
                    mtpHeadPath = path
                    preferences.set(path, forKey: "studio.mtpHeadPath")
                    preferences.set(path, forKey: "studio.mtpHead.\(model.path)")
                }
                activateMTP()
                if mtpConfigureSupported {
                    try configureMTP(requestID: operation.uuidString, enabled: true, headPath: path)
                    try await Task.sleep(for: .seconds(30))
                    throw MLXL3BridgeError.commandFailed(L("Le chargement MTP ne répond pas.", "MTP loading did not respond."))
                }
            } catch is CancellationError { }
            catch {
                guard operation == mtpOperationID else { return }
                mtpEnabled = false; mtpActive = false
                mtpError = error.localizedDescription
                cancelMTPPreparation()
                if mtpConfigureSupported && bridge.isRunning {
                    try? configureMTP(requestID: mtpOperationID.uuidString, enabled: false, headPath: "")
                }
                return
            }
            guard operation == mtpOperationID else { return }
            mtpDownloading = false
            mtpDownloadTask = nil
            if piAgentActive { loadSelectedModel(); return }
            scheduleMTPAutoTune()
        }
    }

    private func activateMTP() {
        dflash2Enabled = false
        mtpEnabled = true
        // Greedy request values are derived without changing saved ordinary sampling.
        rememberMTP(true)
        saveMTPSelection()
        schedulePersistence()
    }

    func chooseMTPHead() {
        guard !isGenerating, !mtpDownloading, !mtpBuiltIn else { return }
        let picker = NSOpenPanel()
        picker.canChooseDirectories = true; picker.canChooseFiles = false; picker.allowsMultipleSelection = false
        picker.prompt = L("Utiliser cette tête MTP", "Use this MTP head")
        guard picker.runModal() == .OK, let path = picker.url?.path else { return }
        mtpEnabled = false
        mtpHeadPath = path; preferences.set(path, forKey: "studio.mtpHeadPath")
        mtpDepth = 1; mtpTuneRows = []; mtpTunedAt = nil
        setMTPEnabled(true)
    }

    private var currentMTPConfiguration: MTPConfigurationKey? {
        guard let model = selectedModel, let runtime = mtpTuningKey, !mtpEffectiveHeadPath.isEmpty else { return nil }
        return MTPConfigurationKey(modelPath: model.path, headPath: mtpEffectiveHeadPath, runtime: runtime)
    }

    var canTuneMTP: Bool {
        mtpAvailable && mtpTuneSupported && engineState.isReady && !isGenerating
            && !mtpDownloading && !dflashDownloading && !dflashConfigurationPending && !mcpUpdating && !updateManager.isInstalling && !modelInstallState.isWorking
            && currentMTPConfiguration != nil
    }

    func setMTPDepth(_ depth: Int) {
        guard !isGenerating, (1...mtpMaxDepth).contains(depth) else { return }
        mtpDepth = depth
        saveMTPSelection()
    }

    private func saveMTPSelection() {
        guard let key = currentMTPConfiguration else { return }
        MTPTuning.save(MTPSelection(key: key, depth: mtpEnabled ? mtpDepth : 0,
            rows: mtpTuneRows, tunedAt: mtpTunedAt), preferences: preferences)
    }

    private func restoreMTPSelection() {
        mtpDepth = 1; mtpTuneRows = []; mtpTunedAt = nil
        guard let key = currentMTPConfiguration,
              let saved = MTPTuning.load(key: key, preferences: preferences), saved.depth <= mtpMaxDepth else { return }
        mtpDepth = max(1, saved.depth)
        // Integrated heads retain their per-model choice; external heads use the global switch.
        if mtpBuiltIn { mtpEnabled = saved.depth > 0 }
        mtpTuneRows = saved.rows; mtpTunedAt = saved.tunedAt
    }

    func tuneMTP() { startMTPTuning(automatic: false) }

    private func startMTPTuning(automatic: Bool) {
        guard canTuneMTP, let key = currentMTPConfiguration else { return }
        mtpAutoTuneTask?.cancel(); mtpAutoTuneTask = nil
        let request = UUID().uuidString
        tuneIsDFlash = false; tuneRequestID = request; tuneConfiguration = key; tuneCancellationRequested = false
        mtpAutoTuneActive = automatic; mtpAutoTuneInterrupting = false
        isTuningMTP = true; mtpTuneProgress = 0
        if !automatic { mtpError = nil }
        mtpTuneStatus = automatic ? L("Réglage automatique…", "Automatic tuning…") : L("Préparation du test…", "Preparing test…")
        do { try bridge.tuneMTP(requestID: request, headPath: mtpHeadPath, memorySaver: memorySaverEnabled && memorySaverSupported,
                                sampling: tuneSampling) }
        catch { finishMTPTuning(error: error.localizedDescription, outcome: .failed) }
    }

    var mtpAutoTuneEnabled: Bool { preferences.object(forKey: Self.mtpAutoTunePreferenceKey) as? Bool ?? true }

    /// Every condition a manual Tune needs, plus an idle chat: automatic tuning never queues behind a request.
    private var mtpAutoTuneEligible: Bool {
        mtpAutoTuneEnabled && !isPreview && mtpEnabled && mtpAvailable && canTuneMTP
            && !dflash2Enabled && !mtpConfigurationPending && activeRequestID == nil
            && !preparingDocuments && regenerationTask == nil && !localServer.active
            && modeTransition == nil && !agentStudioBusy && !quantizer.converting
    }

    var mtpAutoTuneDecision: MTPAutoTuneLedger.Decision {
        let key = currentMTPConfiguration
        let saved = key.flatMap { MTPTuning.load(key: $0, preferences: preferences) }
        return mtpAutoTuneLedger.decide(key: key, saved: saved, eligible: mtpAutoTuneEligible)
    }

    /// Debounced: the latest trigger wins and the decision is re-evaluated when it fires.
    private func scheduleMTPAutoTune(after delay: Duration? = nil) {
        mtpAutoTuneTask?.cancel(); mtpAutoTuneTask = nil
        guard mtpAutoTuneEnabled, !isPreview, !mtpAutoTuneActive else { return }
        let load = modelLoadID
        let wait = delay ?? mtpAutoTuneDelay
        mtpAutoTuneTask = Task { [weak self] in
            do { try await Task.sleep(for: wait) } catch { return }
            guard let self, !Task.isCancelled, self.modelLoadID == load else { return }
            self.mtpAutoTuneTask = nil
            if self.mtpAutoTuneDecision == .tune { self.startMTPTuning(automatic: true) }
        }
    }

    /// Ask the engine to stop an automatic Tune; `finishMTPTuning` resumes a pending send.
    private func preemptMTPAutoTune() {
        guard mtpAutoTuneActive, !tuneCancellationRequested else { return }
        mtpAutoTuneInterrupting = true
        tuneCancellationRequested = true
        mtpTuneStatus = L("Réglage automatique suspendu…", "Pausing automatic tuning…")
        let request = tuneRequestID
        let load = modelLoadID
        guard bridge.cancelGeneration() else { finishMTPTuning(error: nil, outcome: .interrupted); return }
        tuneCancellationFallback?.cancel()
        tuneCancellationFallback = Task { [weak self] in
            try? await Task.sleep(for: .seconds(3))
            guard !Task.isCancelled, let self, self.isTuningMTP, self.tuneCancellationRequested,
                  self.tuneRequestID == request, self.modelLoadID == load else { return }
            // Same recovery as a manual cancel: an unresponsive engine is replaced.
            self.pendingSendAfterAutoTune = nil
            await self.bridge.stopAndWait()
            guard self.tuneRequestID == request, self.modelLoadID == load else { return }
            self.finishMTPTuning(error: nil, outcome: .interrupted)
            self.ejectModel()
        }
    }

    /// For paths that replace the bridge process: the Tune dies with it.
    private func interruptMTPAutoTune() {
        guard mtpAutoTuneActive else { return }
        pendingSendAfterAutoTune = nil
        _ = bridge.cancelGeneration()
        finishMTPTuning(error: nil, outcome: .interrupted)
    }

    func cancelMTPTuning() {
        guard isTuningMTP, !tuneCancellationRequested else { return }
        tuneCancellationRequested = true
        mtpTuneStatus = L("Arrêt du test…", "Stopping test…")
        let request = tuneRequestID
        let load = modelLoadID
        if !bridge.cancelGeneration() {
            finishMTPTuning(error: L("Test arrêté. Réglage conservé.", "Test stopped. Setting preserved."))
            return
        }
        tuneCancellationFallback?.cancel()
        tuneCancellationFallback = Task { [weak self] in
            try? await Task.sleep(for: .seconds(3))
            guard !Task.isCancelled, let self, self.isTuningMTP, self.tuneCancellationRequested,
                  self.tuneRequestID == request, self.modelLoadID == load else { return }
            await self.bridge.stopAndWait()
            guard self.tuneRequestID == request, self.modelLoadID == load else { return }
            self.finishMTPTuning(error: L("Test arrêté. Réglage conservé.", "Test stopped. Setting preserved."))
            self.ejectModel()
        }
    }

    /// `outcome` defaults to interrupted without an error and failed with one.
    private func finishMTPTuning(error: String?, outcome: MTPAutoTuneLedger.Outcome? = nil) {
        let automatic = mtpAutoTuneActive
        let key = tuneConfiguration
        let resolved = outcome ?? (error == nil ? .interrupted : .failed)
        tuneCancellationFallback?.cancel(); tuneCancellationFallback = nil
        isTuningMTP = false; tuneRequestID = nil; tuneConfiguration = nil
        mtpAutoTuneActive = false; mtpAutoTuneInterrupting = false
        if automatic, let key { mtpAutoTuneLedger.record(resolved, for: key) }
        // Fail closed: the current depth stays; an automatic interruption is not an error.
        if let error, !(automatic && resolved == .interrupted) {
            if tuneIsDFlash { dflashDownloadError = error }
            else { mtpError = automatic ? L("Réglage automatique impossible. Réglage conservé. ", "Automatic tuning failed. Setting preserved. ") + error : error }
        }
        tuneIsDFlash = false
        if let pending = pendingSendAfterAutoTune {
            pendingSendAfterAutoTune = nil
            Task { [weak self] in
                guard let self, self.selectedConversationID == pending.conversation,
                      self.draft == pending.draft, self.engineState.isReady else { return }
                self.send()
            }
        }
    }

    private func handleMTPTuning(_ event: BridgeEvent) {
        switch event.type {
        case "mtp_tune_progress", "dflash_tune_progress":
            guard !tuneCancellationRequested else { return }
            if let completed = event.completed, let total = event.total, total > 0 {
                mtpTuneProgress = min(1, max(0, Double(completed) / Double(total)))
            }
            let mode = event.depth.map { tuneIsDFlash ? ["Baseline", "Auto", "2 tokens", "7 tokens"][min(3, max(0, $0))] : $0 == 0 ? "Baseline" : "MTP\($0)" } ?? "Tune"
            mtpTuneStatus = (mtpAutoTuneActive ? L("Auto · ", "Auto · ") : "") + (event.phase == "warmup"
                ? L("Échauffement · ", "Warmup · ") + mode
                : event.phase == "loading_head" ? L("Chargement de la tête MTP…", "Loading MTP head…")
                : L("Mesure · ", "Measuring · ") + mode)
        case "mtp_tune_complete", "dflash_tune_complete":
            guard !tuneCancellationRequested, let key = tuneConfiguration,
                  key == (tuneIsDFlash ? currentDFlashConfiguration : currentMTPConfiguration), event.tuningKey == key.runtime,
                  let rows = event.rows, let best = MTPTuning.winner(rows), best == event.bestDepth else {
                finishMTPTuning(error: L("Test incomplet ou annulé. Réglage conservé.", "Incomplete or cancelled test. Setting preserved."),
                    outcome: mtpAutoTuneInterrupting ? .interrupted : .failed); return
            }
            if tuneIsDFlash {
                dflashMode = max(1, best); dflash2Enabled = best > 0
                dflashTuneRows = rows.sorted { $0.depth < $1.depth }; dflashTunedAt = Date()
                mtpEnabled = false; rememberMTP(false)
                preferences.set(dflash2Enabled, forKey: "studio.dflash2Enabled")
                saveDFlashSelection()
                if best == 0 { try? bridge.setDFlash(requestID: UUID().uuidString, enabled: false, draftPath: "") }
            } else {
                mtpDepth = max(1, best); mtpEnabled = best > 0; mtpTuneRows = rows.sorted { $0.depth < $1.depth }
                mtpTunedAt = Date()
                dflash2Enabled = false; preferences.set(false, forKey: "studio.dflash2Enabled")
                rememberMTP(mtpEnabled); saveMTPSelection()
            }
            mtpTuneProgress = 1
            // Tuning uses greedy internally; retain the user's ordinary sampling settings.
            schedulePersistence(); finishMTPTuning(error: nil, outcome: .succeeded)
        case "cancelled":
            // A chat preemption is retried later; an explicit stop is not retried this run.
            finishMTPTuning(error: L("Test arrêté. Réglage conservé.", "Test stopped. Setting preserved."),
                outcome: mtpAutoTuneInterrupting ? .interrupted : .failed)
        case "error":
            finishMTPTuning(error: event.message ?? L("Le test MTP a échoué. Réglage conservé.", "MTP test failed. Setting preserved."))
        default: break
        }
    }

    private func commitDFlashDraft(_ path: String, modelPath: String) {
        dflashDraftPath = path
        preferences.set(path, forKey: "studio.dflashDraftPath")
        preferences.set(path, forKey: "studio.dflashDraft.\(modelPath)")
        restoreDFlashSelection()
    }

    /// Downloads the pinned draft matching the active model (Flash Next, Qwen3.6-35B or Qwen3.8-27B),
    /// ignoring any local draft chosen before, then enables DFlash2 with it.
    func downloadCompatibleDFlashDraft() {
        guard selectedModel?.modelType == "qwen4_exp" || dflash2Available else { return }
        setDFlash2Enabled(true, downloadCompatible: true)
    }

    /// The active model takes the dense Qwen3.8-27B DFlash2 draft.
    var dflashDraftIsQwen38Dense: Bool {
        guard let model = selectedModel, model.modelType == "qwen3_5" else { return false }
        let name = (model.name + " " + model.path).lowercased()
        return name.contains("qwen3.8-27b") || name.contains("qwen3.8_27b") || name.contains("qwen38-27b")
    }

    func chooseDFlashDraft() {
        let picker = NSOpenPanel()
        picker.canChooseDirectories = true
        picker.canChooseFiles = false
        picker.allowsMultipleSelection = false
        picker.prompt = L("Utiliser ce draft", "Use this draft")
        guard picker.runModal() == .OK, let path = picker.url?.path else { return }
        dflashDraftPath = path
        if let model = selectedModel { preferences.set(path, forKey: "studio.dflashDraft.\(model.path)") }
        preferences.set(path, forKey: "studio.dflashDraftPath")
        setDFlash2Enabled(true)
    }

    func enableDFlashGreedy() {
        mtpEnabled = false; rememberMTP(false)
        dflash2Enabled = true
        preferences.set(true, forKey: "studio.dflash2Enabled")
        settingsDidChange()
    }

    func selectConversation(_ id: UUID) {
        guard let conversation = conversations.first(where: { $0.id == id }) else { return }
        guard !localServer.active, modeTransition == nil else { return }
        if isGenerating && (currentConversation?.agent == true || conversation.agent) && selectedConversationID != id { return }
        let previousID = selectedConversationID
        cancelPendingRegeneration()
        let previousAgent = bridgeUsesAgentRegistry || piAgentActive
        if let previous = selectedConversationID { drafts[previous] = draft }
        voice.stop()
        selectedConversationID = id
        selectedProjectID = currentConversation?.projectID
        draft = drafts[id] ?? ""
        selectedMode = conversation.agent ? .agent : .chat
        if previousAgent != conversation.agent && canEject { loadSelectedModel() }
        else if conversation.agent && previousID != id { refreshAgentWorkspace() }
        schedulePersistence()
    }

    @discardableResult func persistNow() -> Bool {
        persistenceTask?.cancel()
        persistenceTask = nil
        persistencePendingSince = nil
        persistencePendingDelay = nil
        guard !persistenceBlocked else { return false }
        persistenceRevision += 1
        do {
            try conversationStore.save(workspaceSnapshot, revision: persistenceRevision)
            return true
        } catch {
            storageError = L("Échec de sauvegarde : ", "Save failed: ") + error.localizedDescription
            return false
        }
    }

    func revealConversations() {
        NSWorkspace.shared.activateFileViewerSelecting([conversationFileURL])
    }

    func recoverConversations() {
        do {
            if FileManager.default.fileExists(atPath: conversationFileURL.path) {
                try FileManager.default.moveItem(at: conversationFileURL, to: conversationFileURL.appendingPathExtension("unreadable-" + UUID().uuidString))
            }
            let backupURL = conversationFileURL.appendingPathExtension("backup")
            if let backup = try? ConversationStore.load(from: backupURL) {
                let hadLoadedModel = canEject
                ejectModel()
                cancelPendingRegeneration()
                cancelDocumentPreparation()
                voice.stop()
                if let importing = attachmentImportConversationID { clearAttachmentDraft(importing) }
                attachmentImportErrors = [:]
                restoreWorkspace(from: backup)
                deletedConversation = nil
                if hadLoadedModel, selectedModel != nil { loadSelectedModel() }
            } else if FileManager.default.fileExists(atPath: backupURL.path) {
                try FileManager.default.moveItem(at: backupURL, to: backupURL.appendingPathExtension("unreadable-" + UUID().uuidString))
            }
            persistenceBlocked = false
            storageError = nil
            persistNow()
        } catch { storageError = error.localizedDescription }
    }

    func undoDeleteConversation() {
        guard let deleted = deletedConversation, !isGenerating, !localServer.active, modeTransition == nil else { return }
        var restored = deleted.conversation
        guard !conversations.contains(where: { $0.id == restored.id }) else { return }
        if let projectID = restored.projectID, !projects.contains(where: { $0.id == projectID }) {
            restored.projectID = nil
        }
        let replacement = deleted.replacementID.flatMap { id in conversations.first { $0.id == id } }
        let discardReplacement = replacement.map {
            // An Agent task may already have files even if its transcript is empty.
            !$0.agent && $0.messages.isEmpty && !$0.isPinned && $0.projectID == restored.projectID
                && ($0.id == selectedConversationID ? draft : (drafts[$0.id] ?? "")).isEmpty
                && (attachmentDrafts[$0.id] ?? []).isEmpty && attachmentImportConversationID != $0.id
        } ?? false
        drafts[restored.id] = deleted.draft.text
        attachmentDrafts[restored.id] = deleted.draft.attachments
        conversations.insert(restored, at: 0)
        selectConversation(restored.id)
        if let replacement, discardReplacement {
            conversations.removeAll { $0.id == replacement.id }
            drafts[replacement.id] = nil
            clearAttachmentDraft(replacement.id)
        }
        deletedConversation = nil
        schedulePersistence()
    }

    func exportConversations() {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Trellis-conversations.json"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            try encoder.encode(workspaceSnapshot).write(to: url, options: .atomic)
        } catch { storageError = error.localizedDescription }
    }

    func importConversations() {
        guard !isGenerating else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        importWorkspace(from: url)
    }

    func importWorkspace(from url: URL) {
        guard !isGenerating else { return }
        do {
            guard let snapshot = try ConversationStore.load(from: url) else { return }
            let known = Set(conversations.map(\.id))
            let newConversations = snapshot.conversations.filter { !known.contains($0.id) }
            let newDrafts = (snapshot.drafts ?? []).filter { !known.contains($0.conversationID) }
            var merged = workspaceSnapshot
            merged.conversations.insert(contentsOf: newConversations, at: 0)
            merged.drafts = (merged.drafts ?? []) + newDrafts
            let knownProjects = Set(projects.map(\.id))
            merged.projects = projects + (snapshot.projects ?? []).filter { !knownProjects.contains($0.id) }
            let knownProfiles = Set(profiles.map(\.id))
            merged.profiles = profiles + (snapshot.profiles ?? []).filter { !knownProfiles.contains($0.id) }
            let knownDocuments = Set(documents.map(\.id))
            merged.documents = documents + (snapshot.documents ?? []).filter { !knownDocuments.contains($0.id) }
            let knownMemories = Set(memories.map(\.id))
            // Imported memories follow the current ones, as many as the limits allow.
            merged.memories = Memories.restored(memories + (snapshot.memories ?? []).filter { !knownMemories.contains($0.id) })
            try ConversationStore.validate(merged)
            projects = merged.projects ?? []
            profiles = merged.profiles ?? []
            documents = merged.documents ?? []
            memories = merged.memories ?? []
            conversations.insert(contentsOf: adopted(newConversations.map(Conversation.init(snapshot:))), at: 0)
            for saved in newDrafts {
                drafts[saved.conversationID] = saved.text
                attachmentDrafts[saved.conversationID] = saved.attachments
            }
            persistNow()
        } catch { storageError = error.localizedDescription }
    }

    private var conversationIndex: Int? {
        guard let selectedConversationID else { return nil }
        return conversations.firstIndex { $0.id == selectedConversationID }
    }

    private func loadSelectedModel() {
        guard !labComparison.isRunning, !quantizer.converting, !isGenerating || mtpAutoTuneActive,
              !localServer.active, modeTransition == nil else { return }
        // The bridge restarts below; an automatic Tune is interrupted, not failed.
        interruptMTPAutoTune()
        modelLoadTask?.cancel()
        let operation = UUID()
        modelLoadID = operation
        modelIdleUnloader.cancel()
        cancelDFlashPreparation()
        dflashTuneSupported = false; dflashTuningKey = nil; dflashConfigureSupported = false
        dflash2Enabled = preferences.bool(forKey: "studio.dflash2Enabled")
        dflashDraftPath = selectedModel.flatMap { preferences.string(forKey: "studio.dflashDraft.\($0.path)") }
            ?? (selectedModelName == dflashLegacyModelName ? preferences.string(forKey: "studio.dflashDraftPath") ?? "" : "")
        dflashTuneRows = []; dflashMode = 1
        engineFlashDFlashLivePromptCache = false
        clearSpeculativeCapabilities()
        cancelMTPPreparation()
        restoreMTPPreference()
        restoreReasoningPreference()
        engineReasoningSupported = false
        engineReasoningLevels = ReasoningEffort.legacyLevels
        mtpHeadPath = selectedModel.flatMap { preferences.string(forKey: "studio.mtpHead.\($0.path)") }
            ?? (selectedModelName == mtpLegacyModelName ? preferences.string(forKey: "studio.mtpHeadPath") ?? "" : "")
        mtpError = nil
        runtimeIdentity = nil
        runtimeQwenProfile = nil
        contextLengthDraft = savedContextLength
        if isPreview {
            modelContextLimit = 262144
            activeContextLimit = savedContextLength == 0 ? modelContextLimit : savedContextLength
            modelResidentBytes = 12_000_000_000
            contextMemory = ContextMemoryProfile(layers: [.init(bytesPerToken: 32768, maxTokens: nil, step: 256)], fixedBytes: 4_000_000)
            return
        }
        activeContextLimit = nil
        modelContextLimit = nil
        contextMemory = nil
        modelResidentBytes = nil
        guard let selectedModelName, selectedModel != nil else { return }
        engineState = .loading(selectedModelName)
        mcpUpdating = false
        readyInfo = nil
        mcpServerCount = 0
        mcpToolCount = 0
        mcpErrors = [:]
        activeRequestID = nil
        activeResponseID = nil
        let agentMode = selectedMode == .agent || (selectedMode == .lab && modeBeforeLab == .agent)
        let contextLength = savedContextLength
        // Agent tasks run in pi; its model is served over HTTP instead of the bridge.
        let usePi = agentMode && PiRuntime.executable() != nil
        modelLoadTask = Task { [weak self] in
            guard let self, modelLoadID == operation, !Task.isCancelled else { return }
            defer { if modelLoadID == operation { modelLoadTask = nil } }
            do {
                if usePi {
                    try await startPiModel(selectedModelName, contextLength: contextLength, operation: operation)
                    return
                }
                // One model at a time: the Agent server leaves memory before the bridge loads.
                await stopPiAgentAndWait()
                try Task.checkCancellation()
                let registry = try agentMode ? prepareAgentRegistry() : nil
                bridgeUsesAgentRegistry = agentMode
                try await bridge.start(model: selectedModelName, contextLength: contextLength, registry: registry)
            } catch is CancellationError { }
            catch {
                guard modelLoadID == operation, !Task.isCancelled else { return }
                engineState = .failed(error.localizedDescription)
            }
        }
    }

    private func registerModelFolder(_ url: URL, replacing existingName: String? = nil) {
        guard !isGenerating else { return }
        let rawName = url.lastPathComponent
        let name = existingName ?? rawName.replacingOccurrences(
            of: "[^A-Za-z0-9._-]+",
            with: "-",
            options: .regularExpression
        ).trimmingCharacters(in: CharacterSet(charactersIn: ".-"))
        guard !name.isEmpty else {
            modelInstallState = .failed(L("Le dossier n’a pas de nom utilisable.", "The folder has no usable name."))
            return
        }
        modelInstallState = .working(L("Validation de \(rawName)…", "Validating \(rawName)…"))
        MLXL3Bridge.registerModel(name: name, path: url) { [weak self] result in
            guard let self else { return }
            switch result {
            case .success:
                self.selectedModelName = name
                self.modelInstallState = .succeeded(L("\(name) est prêt.", "\(name) is ready."))
                self.refreshModels()
            case let .failure(error):
                self.modelInstallState = .failed(error.localizedDescription)
            }
        }
    }

    private func handle(_ event: BridgeEvent) {
        if let activeRequestID, event.requestID == activeRequestID,
           !activeEngineAcknowledged, generationStartedAt != nil,
           ["generation_status", "delta", "tool_start", "tool_result"].contains(event.type) {
            activeEngineAcknowledged = true
            requestAgentYieldIfReady()
        }
        if dflashConfigurationPending && event.type == "error" && (event.requestID == nil || event.requestID == "") {
            dflashDownloadError = event.message ?? L("La configuration DFlash a échoué.", "DFlash configuration failed.")
            dflash2Enabled = false; dflashActive = nil
            cancelDFlashPreparation()
        }
        if event.requestID == dflashOperationID.uuidString && ["dflash_status", "error"].contains(event.type) {
            dflashConfigurationPending = false
            dflashActive = event.type == "dflash_status" ? event.dflashActive : false
            if event.type == "error" { dflashDownloadError = event.message }
            else if event.dflashActive != dflashDownloading {
                dflashDownloadError = L("Réponse de configuration DFlash invalide.", "Invalid DFlash configuration response.")
            }
            if !dflashDownloading { dflashDownloadTask?.cancel(); dflashDownloadTask = nil }
            return
        }
        if mtpConfigurationPending && event.type == "error" && (event.requestID == nil || event.requestID == "") {
            mtpError = event.message ?? L("La configuration MTP a échoué.", "MTP configuration failed.")
            mtpEnabled = false; mtpActive = nil
            cancelMTPPreparation()
            // Keep dispatching: an uncorrelated error may also fail an active
            // generation or tuning request, whose existing cleanup must run.
        }
        if event.requestID == mtpOperationID.uuidString && ["mtp_status", "error"].contains(event.type) {
            mtpConfigurationPending = false
            mtpDownloadTask?.cancel(); mtpDownloadTask = nil; mtpDownloading = false
            if event.type == "mtp_status" {
                mtpActive = event.mtpActive
                if mtpActive == true { scheduleMTPAutoTune() }
            }
            else { mtpEnabled = false; mtpActive = false; mtpError = event.message }
            return
        }
        if isTuningMTP && event.type == "error" && (event.requestID == nil || event.requestID == "") {
            _ = bridge.cancelGeneration()
            finishMTPTuning(error: event.message ?? L("Réponse du moteur illisible. Réglage conservé.", "Unreadable engine response. Setting preserved."))
            return
        }
        if event.requestID == tuneRequestID, tuneRequestID != nil {
            handleMTPTuning(event)
            return
        }
        switch event.type {
        case "loading":
            engineState = .loading(event.model ?? selectedModelName ?? "modèle")
        case "ready":
            engineCanYieldAgentTurn = event.agentYieldSupported == true
            memorySaverSupported = event.memorySaverSupported == true
            engineReasoningSupported = event.reasoningEffortSupported == true
            engineReasoningLevels = event.reasoningEffortLevels.map { Set($0.compactMap(ReasoningEffort.init(rawValue:))) }
                ?? ReasoningEffort.legacyLevels
            let longCalls = event.mcpCallTimeoutSupported == true && event.toolRoundsSupported == true
            let rewriteAgentRegistry = longCalls != engineLongToolCalls
            engineLongToolCalls = longCalls
            engineAgentLoop = event.agentLoopSupported == true
            engineLivePromptCache = event.livePromptCacheSupported == true
            engineAgentStatus = event.agentStatusSupported == true
            engineFlashDFlashLivePromptCache = event.flashDFlashLivePromptCacheSupported == true
            workspaceFeaturesAvailable = event.workspaceFeatures == true
            imagesSupported = event.imagesSupported == true
            if let tools = event.mcpToolCatalog { mcpTools = tools }
            dflashSupported = event.dflashSupported
            dflashTuneSupported = event.dflashTuneSupported == true
            dflashConfigureSupported = event.dflashConfigureSupported == true
            dflashTuningKey = event.dflashTuningKey
            mtpSupported = event.mtpSupported
            dsparkSupported = event.dsparkSupported
            dsparkDefault = event.dsparkDefault
            dsparkEnabled = Self.dsparkSwitch(preference: dsparkPreference, engineDefault: event.dsparkDefault)
            mtpSamplingSupported = event.mtpSamplingSupported
            dflashSamplingSupported = event.dflashSamplingSupported
            mtpAutoDownloadSupported = event.mtpAutoDownloadSupported
            mtpConfigureSupported = event.mtpConfigureSupported == true
            mtpBuiltInReported = event.mtpBuiltin == true
            mtpMaxDepth = min(3, max(1, event.mtpMaxDepth ?? 1))
            mtpTuneSupported = event.mtpTuneSupported == true && mtpMaxDepth == 3
            mtpTuningKey = event.mtpTuningKey
            runtimeQwenProfile = event.qwenProfile
            runtimeIdentity = [event.backend, event.version, event.qwenProfile.map { "Qwen profile \($0)" }, event.effectiveOptions.isEmpty ? nil : event.effectiveOptions, event.runtimeCommit, event.runtimeProfile, event.mlxVersion.map { "MLX \($0)" }]
                .compactMap { $0 }.joined(separator: " · ")
            activeContextLimit = event.contextLimit
            modelContextLimit = event.modelContextLimit
            if agentThinkingTarget != .automatic && !agentThinkingTargets.contains(agentThinkingTarget) {
                agentThinkingTarget = .automatic
            }
            contextMemory = event.contextMemory ?? event.nativeContextMemory
            modelResidentBytes = event.residentGB.map { $0 * 1e9 }
            let info = (
                model: event.model ?? selectedModelName ?? "modèle",
                modules: event.modules ?? 0,
                residentGB: event.residentGB ?? 0
            )
            readyInfo = info
            if mtpBuiltIn { mtpEnabled = false }
            restoreMTPSelection()
            restoreDFlashSelection()
            mcpServerCount = event.mcpServers ?? 0
            mcpToolCount = event.mcpTools ?? 0
            mcpErrors = event.mcpErrors ?? [:]
            engineState = .ready(
                model: info.model,
                modules: info.modules,
                residentGB: info.residentGB
            )
            // A sandbox entry written for another engine gets this one's deadline before the
            // reconnection below reads it.
            if rewriteAgentRegistry && bridgeUsesAgentRegistry {
                do { _ = try prepareAgentRegistry() } catch { featureError = error.localizedDescription }
            }
            if mcpEnabled || bridgeUsesAgentRegistry { updateMCPConnection() }
            if dflash2Enabled && dflash2Available { setDFlash2Enabled(true) }
            else if mtpRememberedEnabled && mtpAvailable { setMTPEnabled(true) }
            else if !mtpAvailable { mtpEnabled = false }
            scheduleMTPAutoTune()
            prepareDSparkDrafter()
        case "mcp_status":
            // Ignore delayed replies for a different workspace/handshake. Older engines
            // may still enable manual Send, but cannot auto-send a regeneration ticket.
            if let request = event.requestID, request != mcpUpdateID { return }
            mcpAcknowledgedWorkspace = event.requestID != nil ? mcpPendingWorkspace : nil
            if let tools = event.mcpToolCatalog { mcpTools = tools }
            mcpUpdating = false
            mcpServerCount = event.mcpServers ?? 0
            mcpToolCount = event.mcpTools ?? 0
            mcpErrors = event.mcpErrors ?? [:]
        case "context_usage":
            guard event.requestID == activeRequestID,
                  let used = event.usedTokens, let limit = event.contextLimit,
                  let name = selectedModelName,
                  let index = conversations.firstIndex(where: { conversation in
                      conversation.messages.contains { $0.id == activeResponseID }
                  }) else { return }
            conversations[index].contextUsage = ContextUsage(used: max(0, used), limit: limit, model: name)
        case "history_summary":
            // The engine summarized the oldest turns to free context. Kept with the
            // conversation at once: a stopped turn must not make the next one summarize again.
            guard event.requestID == activeRequestID, let kept = event.keptFrom, let prefix = event.prefix,
                  !prefix.isEmpty, activeRequestMessageIDs.indices.contains(kept),
                  let first = activeRequestMessageIDs[kept],
                  let index = conversations.firstIndex(where: { $0.messages.contains { $0.id == activeResponseID } }),
                  conversations[index].messages.contains(where: { $0.id == first && $0.role == .user }) else { return }
            conversations[index].contextSummary = ConversationSummary(prefix: prefix, firstKept: first)
            schedulePersistence()
        case "generation_status":
            guard event.requestID == activeRequestID,
                  let message = activeMessage() else { return }
            message.processing(event.text ?? L("Préparation de la réponse", "Preparing response"), phase: event.phase)
            schedulePersistence()
        case "generation_mode":
            guard event.requestID == activeRequestID else { return }
            dflashActive = event.dflashActive
            mtpActive = event.mtpActive
            if let reason = event.mtpReason { mtpError = reason }
        case "delta":
            guard event.requestID == activeRequestID,
                  let text = event.text,
                  let message = activeMessage()
            else { return }
            message.append(text, phase: event.phase)
            schedulePersistence()
        case "tool_start":
            guard event.requestID == activeRequestID,
                  let callID = event.toolCallID,
                  let toolName = event.toolName,
                  let message = activeMessage()
            else { return }
            message.startTool(
                id: callID,
                serverName: event.serverName,
                toolName: toolName,
                arguments: event.arguments?.text
            )
            schedulePersistence()
        case "tool_result":
            guard event.requestID == activeRequestID,
                  let callID = event.toolCallID,
                  let message = activeMessage()
            else { return }
            message.finishTool(
                id: callID,
                result: event.text,
                isError: event.isError ?? false
            )
            schedulePersistence()
        case "complete":
            guard let requestID = activeRequestID, event.requestID == requestID else { return }
            let sample = event.stats.flatMap { labConfiguration?($0) }
            labConfiguration = nil
            if var sample {
                sample.localDay = LabUsagePeriod.day(sample.date, calendar: .current)
                labUsage.record(sample)
                if event.contextFull != true && sample.valid {
                    labSamples.append(sample)
                    labSamples = Array(labSamples.suffix(1000))
                }
            }
            if let stats = event.stats, let name = selectedModelName,
               let index = conversations.firstIndex(where: { $0.messages.contains { $0.id == activeResponseID } }),
               let limit = stats.contextLimit ?? conversations[index].contextUsage?.limit ?? activeContextLimit,
               let finalUsage = ContextUsage(used: 0, limit: limit, model: name).finalized(with: stats) {
                conversations[index].contextUsage = finalUsage
            }
            let message = activeMessage()
            message?.turnContext = event.turnContext
            message?.finish(
                stats: event.stats,
                fallbackAnswer: event.stopReason == "agent_yield" && (event.assistantContext ?? "").isEmpty
                    ? L("Tâche mise en pause.", "Task paused.") : event.assistantContext,
                cacheContext: event.cacheContext
            )
            if event.contextFull == true {
                message?.fail(L("Limite de contexte atteinte. Augmente la limite dans les paramètres du modèle ou ouvre une nouvelle conversation.", "Context limit reached. Increase the limit in model settings or start a new conversation."))
            } else if generationStartedAt != nil && event.stopReason == "max_tokens" {
                if engineAgentLoop {
                    message?.fail(L("Limite de sortie atteinte. La réponse partielle est conservée ; continue dans un nouveau tour.", "Output limit reached. Partial output was kept; continue in another turn."))
                } else {
                    message?.fail(L("Limite de 32 768 tokens atteinte. La réponse partielle est conservée ; continue dans un nouveau tour.", "32,768-token Agent limit reached. Partial output was kept; continue in another turn."))
                }
            }
            if queuedAgentGuidance == nil, message?.error == nil, event.contextFull != true, message?.content.isEmpty == false {
                notifyGenerationFinished(requestID: requestID)
            }
            if let index = conversations.firstIndex(where: { $0.messages.contains { $0.id == activeResponseID } }) {
                conversations[index].updatedAt = .now
            }
            let guidance = queuedAgentGuidance
            let threadID = selectedConversationID
            let responseID = activeResponseID
            let resume = guidance != nil && message?.error == nil && cancelledGenerationID != requestID
            finishAgentTurn { [weak self] in
                guard resume, let self, let guidance, draft == guidance, selectedMode == .agent,
                      selectedConversationID == threadID, currentConversation?.messages.last?.id == responseID,
                      activeRequestID == nil, canSend else { return }
                send()
            }
            activeRequestID = nil
            activeResponseID = nil
            restoreReadyState()
            // After the ready state: the finished turn is saved now, not at the streaming interval.
            schedulePersistence()
        case "cancelled":
            guard event.requestID == activeRequestID else { return }
            labConfiguration = nil
            keepInterruptedTurn(event)
            activeMessage()?.fail(cancellationReason ?? L("Génération arrêtée", "Generation stopped"))
            finishAgentTurn()
            activeRequestID = nil
            activeResponseID = nil
            restoreReadyState()
            // After the ready state: the finished turn is saved now, not at the streaming interval.
            schedulePersistence()
        case "error":
            guard event.requestID == nil || event.requestID == activeRequestID else { return }
            keepInterruptedTurn(event)
            failActiveTurn(event.message ?? L("Erreur inconnue du moteur", "Unknown engine error"))
        default:
            break
        }
    }

    /// A turn stopped after tools ran (Stop, an engine error) reports the calls that had
    /// finished. Kept on the interrupted answer, they go back to the model with the next
    /// message: it still knows which files it wrote and what its commands returned.
    private func keepInterruptedTurn(_ event: BridgeEvent) {
        guard let request = activeRequestID, event.requestID == request,
              let history = event.turnContext, !history.isEmpty else { return }
        activeMessage()?.turnContext = history
    }

    private func restoreReadyState() {
        if let readyInfo, bridge.isRunning || piModelRunning {
            engineState = .ready(
                model: readyInfo.model,
                modules: readyInfo.modules,
                residentGB: readyInfo.residentGB
            )
            // Retry an interrupted automatic Tune only after the chat has been idle for a while.
            scheduleMTPAutoTune(after: mtpAutoTuneIdleDelay)
        } else {
            engineState = .idle
        }
    }

    private func failActiveTurn(_ message: String) {
        cancelPendingRegeneration()
        labConfiguration = nil
        mcpUpdating = false
        let detail = message.hasPrefix("Context full (")
            ? L("Contexte plein. Augmente la limite dans les paramètres du modèle ou ouvre une nouvelle conversation.", message)
            : message
        activeMessage()?.fail(detail)
        // A failed Agent turn may have changed files: checkpoint them like a finished one.
        finishAgentTurn()
        activeRequestID = nil
        activeResponseID = nil
        if readyInfo == nil || !(bridge.isRunning || piModelRunning) {
            engineState = .failed(message)
        } else {
            restoreReadyState()
        }
        schedulePersistence()
    }

    private func activeMessage() -> ChatMessage? {
        guard let activeResponseID else { activeMessageReference = nil; return nil }
        if let message = activeMessageReference, message.id == activeResponseID { return message }
        for conversation in conversations.indices {
            if let message = conversations[conversation].messages.first(
                where: { $0.id == activeResponseID }
            ) {
                activeMessageReference = message
                return message
            }
        }
        return nil
    }

    private func title(for prompt: String) -> String {
        let words = prompt.split(whereSeparator: \.isWhitespace)
        let title = words.prefix(7).joined(separator: " ")
        return title.count > 46 ? String(title.prefix(46)) + "…" : title
    }

    private func restoreWorkspace(from snapshot: WorkspaceSnapshot) {
        restoreLab(from: snapshot)
        conversations = adopted(snapshot.conversations.isEmpty ? [Conversation()] : snapshot.conversations.map(Conversation.init(snapshot:)))
        selectedConversationID = conversations.first { $0.id == snapshot.selectedConversationID }?.id ?? conversations.first?.id
        selectedProjectID = currentConversation?.projectID
        selectedMode = currentConversation?.agent == true ? .agent : .chat
        selectedModelName = snapshot.selectedModelName
        temperature = snapshot.temperature
        topK = snapshot.topK
        repetitionPenalty = snapshot.repetitionPenalty
        topP = snapshot.topP.flatMap { $0.isFinite && $0 > 0 && $0 <= 1 ? $0 : nil } ?? 1
        presencePenalty = snapshot.presencePenalty.flatMap { $0.isFinite && (-2...2).contains($0) ? $0 : nil } ?? 0
        systemPrompt = snapshot.systemPrompt
        projects = snapshot.projects ?? []
        profiles = snapshot.profiles ?? []
        documents = snapshot.documents ?? []
        responseSchema = snapshot.responseSchema ?? ""
        memories = Memories.restored(snapshot.memories)
        let saved = snapshot.drafts ?? []
        drafts = Dictionary(uniqueKeysWithValues: saved.map { ($0.conversationID, $0.text) })
        attachmentDrafts = Dictionary(uniqueKeysWithValues: saved.map { ($0.conversationID, $0.attachments) })
        draft = selectedConversationID.flatMap { drafts[$0] } ?? ""
    }

    private func restoreLab(from snapshot: WorkspaceSnapshot) {
        let saved = snapshot.labSamples ?? []
        if var ledger = snapshot.labUsage {
            ledger.backfillDecodeIfNeeded(from: saved)
            labUsage = ledger
        } else {
            labUsage = LabUsageLedger(samples: saved)
        }
        var seen = Set<UUID>()
        labSamples = saved.filter { $0.valid && seen.insert($0.id).inserted }.suffix(1000).map { sample in
            var dated = sample
            dated.localDay = sample.localDay ?? LabUsagePeriod.day(sample.date, calendar: .current)
            return dated
        }
    }

    private var workspaceSnapshot: WorkspaceSnapshot {
        var snapshot = WorkspaceSnapshot(
            selectedConversationID: selectedConversationID,
            selectedModelName: selectedModelName,
            conversations: conversations.map(\.snapshot),
            temperature: temperature,
            topK: topK,
            repetitionPenalty: repetitionPenalty,
            systemPrompt: systemPrompt,
            projects: projects,
            profiles: profiles,
            documents: documents,
            responseSchema: responseSchema
        )
        snapshot.topP = topP
        snapshot.presencePenalty = presencePenalty
        snapshot.labSamples = labSamples
        snapshot.labUsage = labUsage
        snapshot.memories = memories
        var savedDrafts: [ConversationDraft] = []
        var bytes = 0
        var omitted = false
        // Current draft first; older drafts retain conversation ordering. Bounds
        // exclude only oversized drafts, never truncate text or block history saves.
        let ordered = conversations.sorted { $0.id == selectedConversationID && $1.id != selectedConversationID }
        for conversation in ordered {
            let text = conversation.id == selectedConversationID ? draft : (drafts[conversation.id] ?? "")
            let attachments = attachmentDrafts[conversation.id] ?? []
            guard !text.isEmpty || !attachments.isEmpty else { continue }
            let saved = ConversationDraft(conversationID: conversation.id, text: text, attachments: attachments)
            guard saved.valid, savedDrafts.count < 128, saved.byteCount <= 16 * 1024 * 1024 - bytes else { omitted = true; continue }
            savedDrafts.append(saved)
            bytes += saved.byteCount
        }
        snapshot.drafts = savedDrafts
        if omitted { storageError = L("Certains brouillons dépassent la limite de sauvegarde (64 Kio de texte par conversation, 128 brouillons, 16 Mio au total). Ils restent ouverts mais ne seront pas restaurés.", "Some drafts exceed the save limit (64 KiB text per conversation, 128 drafts, 16 MiB total). They remain open but will not be restored.") }
        return snapshot
    }

    /// Each save rewrites the whole workspace file (10 MB and more with long histories), so
    /// typing waits for a pause and streaming saves rarely; the end of a turn saves at once.
    private func schedulePersistence(typing: Bool = false) {
        guard !persistenceBlocked else { return }
        let now = ContinuousClock.now
        if typing, persistenceTask != nil, let since = persistencePendingSince,
           PersistenceDelay.typingRestarts(pendingFor: now - since) {
            // Still typing: start the pause over instead of saving every second.
            persistenceTask?.cancel()
            persistenceTask = nil
        }
        if persistenceTask != nil, persistencePendingDelay == PersistenceDelay.generating, !isGenerating {
            // The turn ended: save it now rather than at the end of the streaming interval.
            persistenceTask?.cancel()
            persistenceTask = nil
        }
        guard persistenceTask == nil else { return }
        if persistencePendingSince == nil { persistencePendingSince = now }
        let delay = PersistenceDelay.delay(generating: isGenerating, typing: typing)
        persistencePendingDelay = delay
        persistenceTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: delay)
            guard !Task.isCancelled, let self else { return }
            persistenceTask = nil
            persistencePendingSince = nil
            persistencePendingDelay = nil
            let snapshot = workspaceSnapshot
            persistenceRevision += 1
            let revision = persistenceRevision
            let store = conversationStore
            do {
                try await Task.detached(priority: .utility) { try store.save(snapshot, revision: revision) }.value
            } catch { storageError = L("Échec de sauvegarde : ", "Save failed: ") + error.localizedDescription }
        }
    }
}

extension StudioModel {
    var canOpenLab: Bool {
        !isGenerating && modeTransition == nil && !showImages && !showAppSettings && !showModelManager
            && !showWorkspace && !showMCPManager && studioDocument == nil
    }

    var comparisonModels: [LocalModel] {
        if let installedComparisonModels { return installedComparisonModels.filter { !decision.isDecisionModel($0) } }
        // NativeChatModel.from_checkpoint's supported text families; decision models use a separate engine.
        let families: Set<String> = ["llama", "qwen3", "qwen4_exp", "gemma4", "bailing_hybrid", "inkling2_loop",
                                     "lfm3", "lfm3_vl", "lfm2", "lfm2_moe", "qwen3_5", "qwen3_5_moe", "minicpm5_moe"]
        let formats: Set<String> = ["EXL3", "QTIP", "GLQ", "EXLR8", "FITQ"]
        var seen = Set<String>()
        let candidates = models.filter { model in
            guard families.contains(model.modelType), formats.contains(model.format.uppercased()), !model.path.isEmpty else { return false }
            let folder = URL(fileURLWithPath: model.path).standardizedFileURL.resolvingSymlinksInPath()
            var directory: ObjCBool = false
            return FileManager.default.fileExists(atPath: folder.path, isDirectory: &directory)
                && directory.boolValue && seen.insert(folder.path).inserted
        }
        installedComparisonModels = candidates
        return candidates.filter { !decision.isDecisionModel($0) }
    }

    var comparisonUnavailability: String? {
        if localServer.active || decision.server.active {
            return L("Arrête le serveur pour comparer deux modèles.", "Stop the server to compare two models.")
        }
        if modelLibrary.discardingStorageID != nil || modelLibrary.downloading != nil || modelInstallState.isWorking
            || decision.active || imageGeneration.running || quantizer.converting || preparingDocuments || isGenerating
            || agentStudioBusy || mtpDownloading || dflashDownloading {
            return L("Attends la fin de l’opération en cours.", "Wait for the current operation to finish.")
        }
        if case .loading = engineState {
            return L("Le modèle est en cours de chargement.", "The model is loading.")
        }
        if modeTransition != nil && !labComparison.isRunning {
            return L("Le moteur change de mode.", "The engine is switching modes.")
        }
        return nil
    }

    func startLabComparison(left: String, right: String, prompt: String, budget: Int,
                            thinkingTargets: (AgentThinkingTarget, AgentThinkingTarget)? = nil) {
        guard selectedMode == .lab, modeTransition == nil, !labComparison.isRunning else { return }
        if let reason = comparisonUnavailability { featureError = reason; return }
        guard !showImages, !showModelManager else { return }
        installedComparisonModels = nil // A volume may have been disconnected since the picker opened.
        let installed = comparisonModels
        guard let first = installed.first(where: { $0.name == left }),
              let second = installed.first(where: { $0.name == right }),
              LabComparison.validPrompt(prompt) else {
            featureError = L("Vérifie les deux modèles, le prompt (64 Kio maximum) et la limite de sortie.",
                             "Check the two models, the prompt (64 KiB maximum), and the output limit.")
            return
        }
        if let (leftTarget, rightTarget) = thinkingTargets {
            guard left == right, leftTarget != rightTarget, budget == LabComparison.thinkingOutputLimit,
                  ReasoningSupport.detect(modelPath: first.path) != nil else {
                featureError = L("Choisis un modèle avec réflexion et deux cibles différentes.",
                                 "Choose a model with thinking and two different targets.")
                return
            }
        } else {
            guard left != right, LabComparison.validBudget(budget) else {
                featureError = L("Choisis deux modèles et une limite de sortie valide.",
                                 "Choose two models and a valid output limit.")
                return
            }
        }
        // Keep the conversation model unloaded while viewing results or running another comparison.
        if engineState.isReady { labModelToRestore = selectedModelName }
        ejectModel()
        labComparison.start(first, second, prompt: prompt, budget: budget, thinkingTargets: thinkingTargets) { [weak self] in
            await self?.bridge.stopAndWait()
        }
        modeTransition = Task {
            await labComparison.waitUntilStopped()
            guard !Task.isCancelled else { return }
            objectWillChange.send()
            modeTransition = nil
            if hubLinkWaitsForLab {
                hubLinkWaitsForLab = false
                openModelManager()
            }
            if let next = comparisonDestination {
                comparisonDestination = nil
                selectMode(next)
            }
        }
    }

    func leaveLab() {
        guard selectedMode == .lab else { return }
        if labComparison.isRunning || modeTransition != nil {
            comparisonDestination = modeBeforeLab
            labComparison.cancel()
            return
        }
        // Opening Lab keeps the running workspace and its selected conversation alive.
        selectedMode = modeBeforeLab
        restoreModelAfterLab()
    }

    private func restoreModelAfterLab() {
        guard selectedMode == .chat || selectedMode == .agent, let previous = labModelToRestore else { return }
        labModelToRestore = nil
        if selectedModelName == previous, !canEject, !decision.active, !localServer.active {
            loadSelectedModel()
        }
    }

    func selectMode(_ mode: StudioMode) {
        // One conversation mode: whatever still asks for Chat gets Agent.
        let mode = unified && mode == .chat ? StudioMode.agent : mode
        if selectedMode == .lab, mode != .lab, labComparison.isRunning || modeTransition != nil {
            comparisonDestination = mode
            labComparison.cancel()
            return
        }
        guard !isGenerating, modeTransition == nil, mode != selectedMode else { return }
        if mode == .lab && !canOpenLab { return }
        if selectedMode == .lab && mode == modeBeforeLab {
            leaveLab()
            return
        }
        voice.stop()
        if mode == .decision {
            decision.refresh(registered: models)
            selectedMode = mode
            return
        }
        if mode == .lab {
            modeBeforeLab = selectedMode
            installedComparisonModels = nil
        }
        if mode == .server || mode == .lab { selectedMode = mode; return }
        if selectedMode == .decision || decision.active || decision.server.active {
            // The decision model leaves memory to the chat model.
            decision.shutdown()
        }
        if localServer.active {
            localServer.stop()
            modeTransition = Task {
                while localServer.active && !Task.isCancelled { try? await Task.sleep(for: .milliseconds(50)) }
                modeTransition = nil
                guard !Task.isCancelled else { return }
                selectMode(mode)
                loadSelectedModel()
            }
            return
        }
        selectedMode = mode
        if let conversation = conversations.first(where: { $0.agent == (mode == .agent) && $0.projectID == selectedProjectID }) {
            selectConversation(conversation.id)
        } else {
            newConversation()
            if mode != .agent && canEject { loadSelectedModel() }
        }
        restoreModelAfterLab()
    }

    /// What the app keeps for one Agent task: `files` (its private copy, unless it works in
    /// a user's folder), `studio` (history, permissions, command receipts) and its commands'
    /// private home.
    private func agentTaskDirectory(_ id: UUID) -> URL {
        conversationFileURL.deletingLastPathComponent().resolvingSymlinksInPath()
            .appending(path: "agent-workspaces/\(id.uuidString)", directoryHint: .isDirectory)
    }

    /// Where the selected task's files are: the user's folder it works in, else its own copy.
    var agentWorkspaceURL: URL? {
        guard let id = selectedConversationID else { return nil }
        if let folder = agentFolder { return folder }
        return agentTaskDirectory(id).appending(path: "files", directoryHint: .isDirectory)
    }

    /// The user's folder the selected Agent task works in directly, when it has one.
    var agentFolder: URL? {
        guard let conversation = currentConversation, conversation.agent,
              let path = conversation.agentFolder else { return nil }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    /// The selected task's files and history. In a user's folder the history stays in the
    /// app's data, never beside the folder.
    var agentStore: AgentProjectStore? {
        guard let id = selectedConversationID, let workspace = agentWorkspaceURL else { return nil }
        return AgentProjectStore(workspace: workspace,
            metadata: agentFolder == nil ? nil : agentTaskDirectory(id).appending(path: "studio", directoryHint: .isDirectory))
    }

    /// The store of `workspace`: the selected task's when it is its folder (views are handed
    /// the folder alone), else a task's own copy with its history beside it.
    func agentStore(for workspace: URL) -> AgentProjectStore {
        if let store = agentStore, store.workspace.path == workspace.standardizedFileURL.path { return store }
        return AgentProjectStore(workspace: workspace)
    }

    /// The folder shown for the selected task: the one it works in, or the one its copy came from.
    var agentDisplayFolder: URL? { agentFolder ?? attachedAgentFolder }

    /// Folders Agent tasks work in, most recently used first (the header's quick choices).
    var agentFolderChoices: [URL] {
        var seen = Set<String>()
        return conversations.filter { $0.agent && $0.agentFolder != nil }
            .sorted { ($0.updatedAt ?? $0.createdAt) > ($1.updatedAt ?? $1.createdAt) }
            .compactMap(\.agentFolder).filter { seen.insert($0).inserted }
            .prefix(8).map { URL(fileURLWithPath: $0, isDirectory: true) }
    }

    func setAgentFolderCollapsed(_ folder: String?, _ collapsed: Bool) {
        if collapsed { collapsedAgentFolders.insert(folder ?? "") } else { collapsedAgentFolders.remove(folder ?? "") }
        preferences.set(collapsedAgentFolders.sorted(), forKey: "studio.agentFolders.collapsed")
    }

    func chooseAgentFolder() {
        guard selectedMode == .agent, !isGenerating, !agentStudioBusy else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = agentFolder
        panel.prompt = L("Travailler ici", "Work here")
        panel.message = L("L’agent lira et modifiera directement les fichiers de ce dossier. Ses commandes ne peuvent écrire que dans ce dossier et dans /tmp.",
                          "The Agent will read and change the files of this folder directly. Its commands can only write to this folder and to /tmp.")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        workInAgentFolder(url)
    }

    /// Makes `url` the folder of the Agent task: of the selected one while it is still empty
    /// (no message, no copy of its own), else of a new task. Nil gives a task its own copy.
    @discardableResult func workInAgentFolder(_ url: URL?) -> Bool {
        guard selectedMode == .agent, !isGenerating, !agentStudioBusy, modeTransition == nil else { return false }
        var folder: String?
        if let url {
            do {
                folder = try AgentProjectStore.workingFolder(
                    url, reserved: [conversationFileURL.deletingLastPathComponent()]).path
            } catch { featureError = error.localizedDescription; return false }
        }
        if let index = conversationIndex, conversations[index].agent, conversations[index].agentFolder == folder { return true }
        if let index = conversationIndex, conversations[index].agent, conversations[index].messages.isEmpty,
           agentTaskIsUntouched(conversations[index].id) {
            conversations[index].agentFolder = folder
        } else {
            if let id = selectedConversationID { drafts[id] = draft }
            var conversation = Conversation()
            conversation.projectID = selectedProjectID
            conversation.agent = true
            conversation.agentFolder = folder
            conversations.insert(conversation, at: 0)
            selectedConversationID = conversation.id
            draft = ""
        }
        attachedFolderCache = nil
        if folder != nil { setAgentFolderCollapsed(folder, false) }
        schedulePersistence()
        refreshAgentWorkspace()
        return true
    }

    /// A new task in `folder` (the "+" of a sidebar group); nil: a task with its own copy.
    func newAgentTask(in folder: String?) {
        guard selectedMode == .agent, !isGenerating, !agentStudioBusy, modeTransition == nil else { return }
        // An empty task already in that folder is reused, as ⌘N does not stack drafts.
        if let existing = conversations.first(where: { $0.agent && $0.projectID == selectedProjectID
            && $0.agentFolder == folder && $0.messages.isEmpty }) {
            selectConversation(existing.id)
            return
        }
        if let id = selectedConversationID { drafts[id] = draft }
        var conversation = Conversation()
        conversation.projectID = selectedProjectID
        conversation.agent = true
        conversation.agentFolder = folder
        conversations.insert(conversation, at: 0)
        selectedConversationID = conversation.id
        draft = ""
        attachedFolderCache = nil
        schedulePersistence()
        refreshAgentWorkspace()
    }

    /// The task has no copy of its own yet: nothing was imported into it and it holds no file.
    private func agentTaskIsUntouched(_ id: UUID) -> Bool {
        let directory = agentTaskDirectory(id)
        let files = (try? FileManager.default.contentsOfDirectory(atPath: directory.appending(path: "files").path)) ?? []
        let store = AgentProjectStore(workspace: directory.appending(path: "files", directoryHint: .isDirectory))
        return files.isEmpty && (try? store.state().source) == nil
    }

    var attachedAgentFolder: URL? {
        guard selectedMode == .agent, agentFolder == nil, let id = selectedConversationID, let workspace = agentWorkspaceURL else { return nil }
        if let cached = attachedFolderCache, cached.id == id { return cached.url }
        guard let state = try? AgentProjectStore(workspace: workspace).state() else { return nil }
        let folder = state.source.map { URL(fileURLWithPath: $0, isDirectory: true) }
        attachedFolderCache = (id, folder)
        return folder
    }

    func openAgentProject(_ source: URL) async {
        guard selectedMode == .agent, currentConversation?.agent == true, let id = selectedConversationID,
              agentFolder == nil, let workspace = agentWorkspaceURL, !isGenerating, !agentStudioBusy else { return }
        agentStudioBusy = true
        defer { agentStudioBusy = false }
        do {
            try await Task.detached { try AgentProjectStore(workspace: workspace).importProject(source) }.value
            attachedFolderCache = nil
            guard selectedMode == .agent, selectedConversationID == id else { return }
            // The registry already points at this thread's copy. The picker in the
            // conversation stays there; an open editor reloads its imported files.
            if studioDocument?.workspace == workspace { studioDocument = StudioDocument(workspace: workspace) }
        } catch {
            if selectedMode == .agent, selectedConversationID == id { featureError = error.localizedDescription }
        }
    }

    func openAgentWorkspace() {
        guard let url = agentWorkspaceURL else { return }
        do {
            // A user's folder is never created or re-permissioned by the app.
            if agentFolder == nil {
                try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            }
            NSWorkspace.shared.open(url)
        } catch { featureError = error.localizedDescription }
    }

    private func prepareAgentRegistry() throws -> URL {
        guard let root = agentWorkspaceURL, let store = agentStore, let task = selectedConversationID, let model = selectedModel,
              FileManager.default.isExecutableFile(atPath: "/usr/bin/sandbox-exec") else { throw MLXL3BridgeError.invalidResponse }
        if store.direct {
            // The user's folder is used as it is: never created, and checked again at every
            // connection (it can have been moved, or its volume ejected, since it was chosen).
            guard (try? AgentProjectStore.workingFolder(root, reserved: [conversationFileURL.deletingLastPathComponent()]).path) == root.path else {
                throw NSError(domain: "MLXL3.Project", code: 7, userInfo: [NSLocalizedDescriptionKey:
                    L("Le dossier de cette tâche est introuvable : ", "This task’s folder cannot be found: ") + root.path])
            }
        } else {
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        }
        guard root.standardizedFileURL.path == root.resolvingSymlinksInPath().path else { throw CocoaError(.fileReadNoPermission) }
        try store.ensureState()
        // A task's copy gets its first version now; a user's folder gets it when a turn starts
        // (versioning a large project here would hold up the model load).
        if !store.direct, try store.versions().isEmpty { _ = try store.checkpoint("Initial workspace") }
        _ = try AgentSandbox.profile(root: root)
        let home = store.direct ? agentTaskDirectory(task).appending(path: "home", directoryHint: .isDirectory) : nil
        let metadata = conversationFileURL.deletingLastPathComponent().appending(path: "agent-runtime", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: metadata, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let entry = try JSONSerialization.jsonObject(with: JSONEncoder().encode(model))
        let registry = metadata.appending(path: "models.json")
        try JSONSerialization.data(withJSONObject: ["version": 1, "models": [model.name: entry]])
            .write(to: registry, options: .atomic)
        var servers: [String: Any] = [:]
        // One mode: the servers the user configured for Chat serve the Agent too, when MCP is
        // on. The task's own two entries below always win over a server of the same name.
        if unified, mcpEnabled, !isPreview,
           let saved = try? JSONSerialization.jsonObject(with: Data(contentsOf: mcpConfigurationURL)) as? [String: Any],
           let own = saved["mcpServers"] as? [String: Any] {
            servers = own.filter { $0.value is [String: Any] }
        }
        // Web search only when this task allows Internet (Sandbox panel).
        servers["exa"] = ["enabled": (try? store.state().permissions.internet) == true, "url": "https://mcp.exa.ai/mcp"]
        servers["sandbox"] = AgentSandbox.serverEntry(
            executable: Bundle.main.executableURL?.path ?? CommandLine.arguments[0], root: root,
            project: store.metadata.appendingPathComponent("project.json"), longCalls: engineLongToolCalls, home: home)
        let config: [String: Any] = ["version": 1, "mcpServers": servers]
        try JSONSerialization.data(withJSONObject: config).write(to: metadata.appending(path: "mcp.json"), options: .atomic)
        return registry
    }

    private func refreshAgentWorkspace() {
        guard canEject else { return }
        // pi follows the selected task at its next turn: the model stays where it is.
        if piAgentActive && piServer.active { return }
        if engineState.isReady && bridge.isRunning && bridgeUsesAgentRegistry {
            do { _ = try prepareAgentRegistry(); updateMCPConnection() }
            catch { mcpToolCount = 0; mcpErrors = ["sandbox": error.localizedDescription] }
        } else { loadSelectedModel() }
    }

    /// Permissions (and harness) of the current Agent workspace; defaults when none is saved.
    var agentPermissions: AgentPermissions {
        (try? agentStore?.state().permissions) ?? AgentPermissions()
    }

    /// The Internet switch of the Agent bar: saved in the task's permissions (Agent Studio's
    /// Sandbox panel shows the same value), then the sandbox registry is refreshed.
    func setAgentInternet(_ enabled: Bool) {
        guard !isGenerating, !agentStudioBusy, let url = agentWorkspaceURL, let store = agentStore else { return }
        do {
            if !store.direct {
                try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            }
            try store.ensureState()
            var permissions = try store.state().permissions
            guard permissions.internet != enabled else { return }
            permissions.internet = enabled
            objectWillChange.send()
            try store.setPermissions(permissions)
            refreshAgentPermissions()
        } catch { featureError = error.localizedDescription }
    }

    func refreshAgentPermissions() {
        objectWillChange.send()  // the Agent bar reads the saved permissions
        guard !isGenerating, engineState.isReady, bridgeUsesAgentRegistry else { return }
        do { _ = try prepareAgentRegistry(); updateMCPConnection() }
        catch { featureError = error.localizedDescription }
    }

    private func finishAgentTurn(afterEngineStop: Bool = false, onSaved: (@MainActor () -> Void)? = nil) {
        guard currentConversation?.agent == true, let store = agentStore,
            let messageID = activeResponseID else { return }
        agentStudioBusy = true
        Task {
            if afterEngineStop { await bridge.waitForRetiringProcesses() }
            do {
                let unversioned = try await Task.detached { try store.checkpoint(messageID: messageID) }.value
                agentStudioBusy = false
                if let unversioned { featureError = AgentProjectStore.unversionedNotice(unversioned) }
                onSaved?()
            } catch {
                agentStudioBusy = false
                featureError = error.localizedDescription
            }
        }
    }

    /// Frees the GPU for a decision model: the chat server and the chat model stop first.
    func releaseChatModelForDecision() async {
        if isGenerating { stopGeneration() }
        if localServer.active {
            localServer.stop()
            while localServer.active { try? await Task.sleep(for: .milliseconds(50)) }
        }
        await bridge.stopAndWait()
        ejectModel()
    }

    func startServer(port: Int, host: String = "127.0.0.1", context: Int? = nil) {
        guard !quantizer.converting, !isGenerating, modeTransition == nil, !localServer.active, let name = selectedModelName,
              (1024...65535).contains(port), ["127.0.0.1", "0.0.0.0"].contains(host),
              (0...(modelContextLimit ?? Int(Int32.max))).contains(context ?? savedContextLength) else { featureError = L("Vérifiez le modèle et les réglages du serveur.", "Check the model and server settings."); return }
        selectedMode = .server
        modeTransition = Task {
            await bridge.stopAndWait()
            ejectModel()
            modeTransition = nil
            guard !Task.isCancelled else { return }
            localServer.start(model: name, port: port, context: context ?? savedContextLength, host: host)
        }
    }

    func stopServices() {
        cancelChatFileImport()
        labComparison.cancel()
        comparisonDestination = nil
        labModelToRestore = nil
        cancelPendingRegeneration()
        modelLoadID = UUID()
        modelLoadTask?.cancel(); modelLoadTask = nil
        quantizer.cancel()
        cancellationFallback?.cancel(); cancellationFallback = nil
        modeTransition?.cancel(); modeTransition = nil
        localServer.stop()
        stopPiAgent()
        bridge.stop()
    }

    /// Visual QA only: replaces the Lab measurements of the isolated preview model.
    func seedLabPreview(_ samples: [LabSample]) {
        guard isPreview else { return }
        labSamples = samples.filter(\.valid)
        labUsage = LabUsageLedger(samples: samples)
    }

    func exportLab() {
        let panel = NSSavePanel(); panel.nameFieldStringValue = "Trellis-Lab.json"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]; encoder.dateEncodingStrategy = .iso8601
            try encoder.encode(labSamples).write(to: url, options: .atomic)
        } catch { featureError = error.localizedDescription }
    }

    var currentProject: WorkspaceProject? { projects.first { $0.id == selectedProjectID } }
    var voiceLocale: String { language == .fr ? "fr-FR" : "en-US" }

    func chooseProject(_ id: UUID?) {
        guard !isGenerating else { return }
        voice.stop()
        selectedProjectID = id
        if let conversation = conversations.first(where: { $0.projectID == id && $0.agent == (selectedMode == .agent) }) { selectConversation(conversation.id) }
        else { newConversation() }
        if let profileID = currentProject?.profileID, let profile = profiles.first(where: { $0.id == profileID }) { applyProfile(profile) }
    }

    func addProject(_ name: String) {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty, name.count <= 100, projects.count < 256, !isGenerating else { return }
        let project = WorkspaceProject(name: name)
        projects.append(project)
        chooseProject(project.id)
        schedulePersistence()
    }

    func deleteProject(_ id: UUID) {
        guard !isGenerating else { return }
        projects.removeAll { $0.id == id }
        documents.removeAll { $0.projectID == id }
        for index in conversations.indices where conversations[index].projectID == id { conversations[index].projectID = nil }
        if selectedProjectID == id { chooseProject(nil) }
        schedulePersistence()
    }

    func updateProject(_ project: WorkspaceProject) {
        guard !isGenerating, let index = projects.firstIndex(where: { $0.id == project.id }),
            !project.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, project.name.count <= 100 else { return }
        projects[index] = project
        schedulePersistence()
    }

    func saveProfile(_ name: String) {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !isGenerating, !name.isEmpty, name.count <= 100, profiles.count < 128 else { return }
        profiles.append(GenerationProfile(name: name, model: selectedModelName, systemPrompt: systemPrompt,
            temperature: temperature, topK: topK, repetitionPenalty: repetitionPenalty,
            contextLength: savedContextLength, responseSchema: responseSchema, topP: topP, presencePenalty: presencePenalty))
        schedulePersistence()
    }

    func applyProfile(_ profile: GenerationProfile) {
        guard !isGenerating, profile.temperature.isFinite, (0...2).contains(profile.temperature),
            (0...10000).contains(profile.topK), profile.repetitionPenalty.isFinite, (0.1...4).contains(profile.repetitionPenalty), profile.contextLength >= 0,
            (profile.topP ?? 1).isFinite, (profile.topP ?? 1) > 0, (profile.topP ?? 1) <= 1,
            (profile.presencePenalty ?? 0).isFinite, (-2...2).contains(profile.presencePenalty ?? 0) else {
            featureError = L("Profil invalide ou génération en cours.", "Invalid profile or generation in progress."); return
        }
        systemPrompt = profile.systemPrompt
        responseSchema = profile.responseSchema
        temperature = profile.temperature; topK = profile.topK; repetitionPenalty = profile.repetitionPenalty
        topP = profile.topP ?? 1; presencePenalty = profile.presencePenalty ?? 0
        if let name = profile.model, models.contains(where: { $0.name == name }) {
            let previousContext = savedContextLength
            var lengths = preferences.dictionary(forKey: "studio.contextLengths") ?? [:]
            lengths[name] = profile.contextLength
            preferences.set(lengths, forKey: "studio.contextLengths")
            if name != selectedModelName { selectModel(name) }
            else if previousContext != profile.contextLength { contextLengthDraft = profile.contextLength; loadSelectedModel() }
        }
        if mtpEnabled { setMTPEnabled(false) }
        if dflash2Enabled { setDFlash2Enabled(false) }
        schedulePersistence()
    }

    func deleteProfile(_ id: UUID) {
        guard !isGenerating else { return }
        profiles.removeAll { $0.id == id }
        for index in projects.indices where projects[index].profileID == id { projects[index].profileID = nil }
        schedulePersistence()
    }

    @discardableResult
    func branchConversation(at messageID: UUID, includeMessage: Bool = true) -> Bool {
        guard !isGenerating, !agentStudioBusy, let original = currentConversation,
            let index = original.messages.firstIndex(where: { $0.id == messageID }) else { return false }
        var branch = Conversation(title: original.title + L(" · branche", " · branch"))
        branch.agent = original.agent
        branch.projectID = original.projectID
        branch.parentConversationID = original.id
        // Same memories as the original, so the branch keeps its prompt (and the engine's cache).
        branch.memoryIDs = original.memoryIDs
        branch.messages = original.messages.prefix(index + (includeMessage ? 1 : 0)).compactMap { ChatMessage(snapshot: $0.snapshot) }
        // The branch keeps the summary only while it still holds the message it starts at.
        branch.contextSummary = original.contextSummary.flatMap { summary in
            branch.messages.contains { $0.id == summary.firstKept } ? summary : nil
        }
        if original.agent, original.agentFolder != nil {
            // Same folder, as it is now: a user's folder is never put back to an earlier state.
            branch.agentFolder = original.agentFolder
        } else if original.agent, let workspace = agentWorkspaceURL {
            // User checkpoints are before the request; assistant checkpoints are after its tools.
            let boundary = !includeMessage && original.messages[index].role == .assistant
                ? original.messages[..<index].last(where: { $0.role == .user })?.id : messageID
            guard let boundary else { return false }
            let destination = workspace.deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("\(branch.id.uuidString)/files")
            do { try AgentProjectStore(workspace: workspace).fork(to: destination, at: boundary,
                retaining: branch.messages.map(\.id)) }
            catch { featureError = error.localizedDescription; return false }
        }
        conversations.insert(branch, at: 0)
        selectConversation(branch.id)
        schedulePersistence()
        return true
    }

    func editMessage(_ id: UUID) {
        guard let message = currentConversation?.messages.first(where: { $0.id == id }), message.role == .user,
            branchConversation(at: id, includeMessage: false), let conversation = selectedConversationID else { return }
        draft = message.content
        attachmentDrafts[conversation] = message.attachments
        drafts[conversation] = draft
    }

    func regenerate(_ id: UUID) {
        guard !isGenerating, !agentStudioBusy, let messages = currentConversation?.messages,
            let index = messages.firstIndex(where: { $0.id == id }), messages[index].role == .assistant,
            let user = messages[..<index].last(where: { $0.role == .user }) else { return }
        let previous = selectedConversationID
        editMessage(user.id)
        guard let conversation = selectedConversationID, conversation != previous else { return }
        let ticket = UUID(), load = modelLoadID, model = selectedModelName, text = draft
        let attachments = pendingAttachments.map(\.id)
        regenerationTicket = ticket
        regenerationTask = Task { [weak self] in
            for _ in 0..<600 {
                guard !Task.isCancelled, let self, regenerationTicket == ticket else { return }
                guard selectedConversationID == conversation, selectedModelName == model,
                    modelLoadID == load, draft == text, pendingAttachments.map(\.id) == attachments else {
                    cancelPendingRegeneration(); return
                }
                if case .failed = engineState { cancelPendingRegeneration(); return }
                if !mcpUpdating && !mcpErrors.isEmpty {
                    featureError = L("Échec de connexion aux outils. Réessayez la régénération.", "Tool connection failed. Retry regeneration.")
                    cancelPendingRegeneration(); return
                }
                if canSend && !agentStudioBusy {
                    if currentConversation?.agent == true && mcpAcknowledgedWorkspace != agentWorkspaceURL {
                        featureError = L("Mettez le moteur à jour pour régénérer automatiquement avec les outils. Le brouillon est conservé.", "Update the engine for automatic tool regeneration. Your draft is preserved.")
                        cancelPendingRegeneration(); return
                    }
                    // Consume before send: another ready/status event cannot duplicate the request.
                    regenerationTicket = nil
                    regenerationTask = nil
                    send(); return
                }
                try? await Task.sleep(for: .milliseconds(50))
            }
            guard let self, regenerationTicket == ticket else { return }
            featureError = L("La régénération attendait le moteur ou les outils. Réessayez.", "Regeneration timed out waiting for the engine or tools. Retry.")
            cancelPendingRegeneration()
        }
    }

    private func cancelPendingRegeneration() {
        regenerationTicket = nil
        regenerationTask?.cancel()
        regenerationTask = nil
    }

    func exportMarkdown() {
        guard let conversation = currentConversation else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Trellis-conversation.md"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try Data(MarkdownExport.render(conversation.snapshot).utf8).write(to: url, options: .atomic) }
        catch { featureError = error.localizedDescription }
    }

    func chooseLibraryFiles(folder: Bool) {
        guard currentProject != nil, !libraryImporting else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = folder; panel.canChooseFiles = !folder
        panel.allowsMultipleSelection = !folder
        if !folder { panel.allowedContentTypes = ChatAttachmentImporter.contentTypes }
        guard panel.runModal() == .OK else { return }
        Task { await importLibraryFiles(panel.urls) }
    }

    func importLibraryFiles(_ urls: [URL]) async {
        guard let projectID = selectedProjectID, !libraryImporting else { return }
        libraryImporting = true
        defer { libraryImporting = false }
        let existing = documents
        let result = await Task.detached(priority: .userInitiated) {
            var imported: [LibraryDocument] = []
            var failures: [String] = []
            var paths: [URL] = []
            for url in urls {
                let accessed = url.startAccessingSecurityScopedResource()
                defer { if accessed { url.stopAccessingSecurityScopedResource() } }
                if (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                    let enumerator = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey], options: [.skipsHiddenFiles, .skipsPackageDescendants])
                    guard enumerator != nil else { failures.append(url.lastPathComponent + L(" : dossier illisible.", ": folder could not be read.")); continue }
                    var visited = 0
                    while let file = enumerator?.nextObject() as? URL {
                        visited += 1
                        if visited > 4000 { failures.append(L("Dossier limité à 4000 entrées.", "Folder limited to 4000 entries.")); break }
                        let values = try? file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
                        if values?.isSymbolicLink == true { enumerator?.skipDescendants(); continue }
                        if values?.isRegularFile == true { paths.append(file) }
                    }
                } else { paths.append(url) }
                var total = existing.reduce(0) { $0 + $1.text.utf8.count } + imported.reduce(0) { $0 + $1.text.utf8.count }
                for file in paths.sorted(by: { $0.path < $1.path }) {
                    guard existing.count + imported.count < DocumentSearch.maximumDocuments else { failures.append(L("Limite de 128 documents atteinte.", "128 document limit reached.")); break }
                    let result = ChatAttachmentImporter.load([file], existing: [])
                    if let attachment = result.attachments.first {
                        if existing.contains(where: { $0.projectID == projectID && $0.originalPath == file.path && $0.text == attachment.text }) || imported.contains(where: { $0.originalPath == file.path }) { continue }
                        guard attachment.text.utf8.count <= DocumentSearch.maximumLibraryBytes - total else { failures.append(L("Bibliothèque limitée à 16 Mio de texte.", "Library limited to 16 MiB of text.")); break }
                        imported.append(LibraryDocument(projectID: projectID, fileName: attachment.fileName, originalPath: file.path, text: attachment.text))
                        total += attachment.text.utf8.count
                    } else { failures += result.errors }
                }
                paths.removeAll()
            }
            return (imported, Array(failures.prefix(10)))
        }.value
        guard projects.contains(where: { $0.id == projectID }) else { return }
        documents += result.0
        if !result.1.isEmpty { featureError = result.1.joined(separator: "\n") }
        persistNow()
    }

    func removeLibraryDocument(_ id: UUID) {
        documents.removeAll { $0.id == id }
        schedulePersistence()
    }

    func startDictation() {
        guard !isGenerating else { return }
        let conversation = selectedConversationID
        let prefix = draft
        Task { [weak self] in
            guard let self else { return }
            await voice.start(locale: voiceLocale, draft: prefix) { [weak self] text in
                guard let self, self.selectedConversationID == conversation, !self.isGenerating else { return }
                self.draft = text
            }
        }
    }
}

/// When a scheduled workspace save runs (see `StudioModel.schedulePersistence`).
enum PersistenceDelay {
    static let edit: Duration = .seconds(1)
    /// After the last keystroke.
    static let typingPause: Duration = .seconds(2)
    /// Longest a stream of keystrokes postpones a pending save.
    static let typingLimit: Duration = .seconds(15)
    static let generating: Duration = .seconds(30)

    static func delay(generating: Bool, typing: Bool) -> Duration {
        generating ? Self.generating : typing ? typingPause : edit
    }

    /// A keystroke restarts the pending save's pause while the save has waited less than
    /// `typingLimit - typingPause`, so it runs at the latest `typingLimit` after the first change.
    static func typingRestarts(pendingFor elapsed: Duration) -> Bool {
        elapsed + typingPause < typingLimit
    }
}


// MARK: - Agent mode through pi (AGENT-2026-12-05-PI-HARNESS)

struct PiAgentError: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

extension StudioModel {
    /// The Agent model server is up for pi.
    var piModelRunning: Bool { piAgentActive && piServer.running }

    /// Loads the selected model in `mlxl3 serve` for pi once the bridge has left memory, then
    /// takes the model's limits from the server's capabilities.
    fileprivate func startPiModel(_ name: String, contextLength: Int, operation: UUID) async throws {
        bridgeUsesAgentRegistry = false
        await bridge.stopAndWait()
        await stopPiAgentAndWait()
        try Task.checkCancellation()
        guard modelLoadID == operation else { throw CancellationError() }
        piAgentActive = true
        let environment = QwenRuntimeProfile.environment(ProcessInfo.processInfo.environment,
            requested: UserDefaults.standard.string(forKey: QwenRuntimeProfile.preferenceKey))
        var speculation: [String] = []
        if mtpRememberedEnabled, let model = selectedModel {
            // The chosen head, else the head inside a Qwen4 checkpoint (without one the server
            // fails to start and starts again without MTP below).
            let head = !mtpHeadPath.isEmpty ? mtpHeadPath : ["qwen4_exp", "qwen4_moe"].contains(model.modelType) ? model.path : ""
            if !head.isEmpty { speculation = ["--mtp-head", head] }
        }
        // Without its MTP head when the server cannot start with it.
        for arguments in speculation.isEmpty ? [speculation] : [speculation, []] {
            guard let port = PiRuntime.freeLoopbackPort() else {
                throw PiAgentError(L("Aucun port local libre pour le modèle.", "No free local port for the model."))
            }
            piServer.start(model: name, port: port, context: contextLength, arguments: arguments,
                           environment: environment, readiness: .seconds(900))
            while !piServer.running && piServer.active {
                try await Task.sleep(for: .milliseconds(100))
                guard modelLoadID == operation else { throw CancellationError() }
            }
            if piServer.running { break }
        }
        guard piServer.running, let port = piServer.port, let key = piServer.apiKey else {
            throw PiAgentError(piServer.error ?? L("Le modèle n’a pas démarré.", "The model did not start."))
        }
        let capabilities: [String: Any]
        do { capabilities = try await Self.piCapabilities(port: port, key: key) }
        catch {
            if modelLoadID == operation { piServer.stop() }
            throw error
        }
        guard modelLoadID == operation else { throw CancellationError() }
        applyPiCapabilities(capabilities, model: name, requestedMTP: !speculation.isEmpty)
    }

    /// The Agent model server's `/v1/capabilities` become the app's view of the loaded engine.
    private func applyPiCapabilities(_ capabilities: [String: Any], model name: String, requestedMTP: Bool) {
        let bridgeInfo = capabilities["bridge"] as? [String: Any] ?? [:]
        let api = capabilities["api"] as? [String: Any] ?? [:]
        let levels = (bridgeInfo["reasoning_effort_template_levels"] as? [String] ?? []).compactMap(ReasoningEffort.init(rawValue:))
        engineReasoningSupported = api["reasoning_effort"] as? Bool == true && !levels.isEmpty
        engineReasoningLevels = levels.isEmpty ? ReasoningEffort.legacyLevels : Set(levels)
        imagesSupported = api["images"] as? Bool == true
        // The server takes its head at start: what it reports is what runs until the next load.
        let mtpServed = api["mtp"] as? Bool == true
        mtpSupported = bridgeInfo["mtp_supported"] as? Bool
        mtpActive = mtpServed
        mtpEnabled = mtpServed
        // APP-2026-12-06-AGENT-MTP-SAMPLING: as in chat, sampling stays free with MTP only when
        // the engine says it verifies drafts by exact speculative sampling.
        mtpSamplingSupported = bridgeInfo["mtp_sampling_supported"] as? Bool
        // The server drafts at its default depth and has no Tune.
        mtpMaxDepth = 1; mtpDepth = 1; mtpTuneSupported = false; mtpTuningKey = nil
        if requestedMTP && !mtpServed {
            mtpError = L("Le modèle a démarré sans MTP : sa tête n’a pas pu être chargée.", "The model started without MTP: its head could not be loaded.")
        }
        activeContextLimit = bridgeInfo["context_limit"] as? Int
        modelContextLimit = bridgeInfo["model_context_limit"] as? Int
        engineAgentLoop = false
        engineLivePromptCache = false
        engineAgentStatus = false
        engineCanYieldAgentTurn = false
        workspaceFeaturesAvailable = true
        mcpServerCount = 0
        mcpToolCount = 0
        mcpErrors = [:]
        let pi = PiRuntime.executable()?.version
        runtimeIdentity = [bridgeInfo["backend"] as? String, bridgeInfo["runtime_version"] as? String,
            (bridgeInfo["mlx_version"] as? String).map { "MLX \($0)" }, api["mtp"] as? Bool == true ? "MTP" : nil,
            pi.map { "pi \($0)" }].compactMap { $0 }.joined(separator: " · ")
        readyInfo = (model: name, modules: 0, residentGB: 0)
        engineState = .ready(model: name, modules: 0, residentGB: 0)
    }

    nonisolated static func piCapabilities(port: Int, key: String) async throws -> [String: Any] {
        guard let url = URL(string: "http://127.0.0.1:\(port)/v1/capabilities") else { throw PiAgentError("capabilities") }
        var request = URLRequest(url: url, timeoutInterval: 30)
        request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        let (data, response) = try await URLSession.shared.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200,
              let value = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw PiAgentError(L("Le serveur du modèle ne décrit pas ses capacités.", "The model server did not describe its capabilities."))
        }
        return value
    }

    /// Stops pi and the Agent model server without waiting for them.
    func stopPiAgent() {
        piProcess?.stop()
        piProcess = nil
        piProcessSignature = nil
        piTranslator = nil
        flushPiDeltas()
        piServer.stop()
        piAgentActive = false
    }

    fileprivate func stopPiAgentAndWait() async {
        stopPiAgent()
        while piServer.active { try? await Task.sleep(for: .milliseconds(50)) }
    }

    /// The server stopped on its own after it was ready.
    fileprivate func piServerFailed(_ error: String) {
        guard piAgentActive, modelLoadTask == nil else { return }
        piProcess?.stop()
        piProcess = nil
        piProcessSignature = nil
        if piTranslator != nil {
            piTranslator = nil
            flushPiDeltas()
            failActiveTurn(error)
        }
        readyInfo = nil
        engineState = .failed(error)
    }

    /// One Agent turn: the task's pi session (started or reused) receives the prompt.
    fileprivate func sendToPi(requestID: String, conversationID: UUID, prompt: String, images: [ChatImage], instructions: String) {
        do {
            guard piServer.running, let port = piServer.port, let key = piServer.apiKey,
                  let runtime = PiRuntime.executable(), let workspace = agentWorkspaceURL, let model = selectedModelName else {
                throw PiAgentError(L("pi ou le modèle n’est pas prêt.", "pi or the model is not ready."))
            }
            let sessions = agentTaskDirectory(conversationID).appending(path: "pi-sessions", directoryHint: .isDirectory)
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: sessions, withIntermediateDirectories: true)
            let configuration = PiModelConfiguration(
                port: port, modelName: model, contextWindow: activeContextLimit ?? modelContextLimit ?? 32_768,
                images: imagesSupported,
                reasoningLevels: engineReasoningSupported ? engineReasoningLevels.map(\.rawValue).sorted() : [],
                temperature: samplingTemperature, topK: samplingTopK, topP: samplingTopP,
                presencePenalty: samplingPresencePenalty, repetitionPenalty: samplingRepetitionPenalty)
            let thinking = engineReasoningSupported ? requestReasoningEffort.flatMap { PiModelConfiguration.piLevels[$0] } : nil
            let signature = [runtime.url.path, workspace.path, conversationID.uuidString, String(port), key, instructions,
                             String(describing: configuration)].joined(separator: "\u{1}")
            if piProcess?.isRunning != true || piProcessSignature != signature {
                piProcess?.stop()
                piProcess = nil
                try configuration.write(to: PiRuntime.agentDirectory)
                let instructionsFile = sessions.appending(path: "instructions.md")
                if instructions.isEmpty { try? FileManager.default.removeItem(at: instructionsFile) }
                else { try Data(instructions.utf8).write(to: instructionsFile, options: .atomic) }
                let process = PiProcess(
                    executable: runtime.url, workingDirectory: workspace, sessionID: conversationID.uuidString.lowercased(),
                    key: key, agentDirectory: PiRuntime.agentDirectory, sessionDirectory: sessions, thinking: thinking,
                    appendSystemPrompt: instructions.isEmpty ? nil : instructionsFile.path,
                    // Only a model that reads images gets `screenshot`.
                    extensions: configuration.images ? [try PiScreenshot.install(in: PiRuntime.agentDirectory)] : [])
                process.onRecord = { [weak self, weak process] record in
                    guard let self, let process else { return }
                    self.handlePiRecord(record, from: process)
                }
                process.onExit = { [weak self, weak process] status, stderr in
                    guard let self, let process else { return }
                    self.piExited(process, status: status, stderr: stderr)
                }
                try process.start()
                piProcess = process
                piProcessSignature = signature
            }
            guard let process = piProcess else { throw PiAgentError(L("pi n’a pas démarré.", "pi did not start.")) }
            piTranslator = PiEventTranslator(requestID: requestID, startedAt: .now, contextLimit: activeContextLimit)
            if let thinking { _ = process.send(["type": "set_thinking_level", "level": thinking]) }
            var command: [String: Any] = ["id": requestID, "type": "prompt", "message": prompt]
            if !images.isEmpty {
                command["images"] = images.map { ["type": "image", "data": $0.data.base64EncodedString(), "mimeType": $0.mimeType] }
            }
            guard process.send(command) else { throw PiAgentError(L("pi ne répond pas.", "pi is not responding.")) }
        } catch {
            piTranslator = nil
            failActiveTurn(error.localizedDescription)
        }
    }

    fileprivate func handlePiRecord(_ record: [String: Any], from process: PiProcess) {
        guard process === piProcess else { return }
        let type = record["type"] as? String
        // No dialog can be answered here: pi gets a cancellation rather than waiting forever.
        if type == "extension_ui_request", let id = record["id"] as? String,
           ["select", "confirm", "input", "editor"].contains(record["method"] as? String ?? "") {
            _ = process.send(["type": "extension_ui_response", "id": id, "cancelled": true])
            return
        }
        if type == "response", record["command"] as? String == "prompt", record["success"] as? Bool == false,
           let translator = piTranslator {
            piTranslator = nil
            dispatchPiEvent(["type": "error", "request_id": translator.requestID,
                             "message": record["error"] as? String ?? L("pi a refusé la demande.", "pi rejected the request.")])
            return
        }
        guard var translator = piTranslator else { return }
        let events = translator.translate(record, now: .now)
        piTranslator = translator.finished ? nil : translator
        for event in events { dispatchPiEvent(event) }
    }

    fileprivate func piExited(_ process: PiProcess, status: Int32, stderr: String) {
        guard process === piProcess else { return }
        piProcess = nil
        piProcessSignature = nil
        guard let translator = piTranslator else { return }
        piTranslator = nil
        let detail = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        dispatchPiEvent(["type": "error", "request_id": translator.requestID,
                         "message": L("pi s’est arrêté (\(status))", "pi exited (\(status))")
                            + (detail.isEmpty ? "" : ": " + String(detail.suffix(1500)))])
    }

    /// Stop asks pi to abort; a second Stop, or no answer within 5 s, ends pi itself.
    fileprivate func stopPiTurn(_ process: PiProcess, request: String) {
        guard cancellationFallback == nil, process.send(["type": "abort"]) else {
            forcePiCancel(process, request: request)
            return
        }
        activeMessage()?.processing(L("Arrêt de la génération…", "Stopping generation…"), phase: "stopping", interrupting: true)
        cancellationFallback = Task { [weak self] in
            try? await Task.sleep(for: .seconds(5))
            guard !Task.isCancelled, let self, self.activeRequestID == request else { return }
            self.forcePiCancel(process, request: request)
        }
    }

    fileprivate func forcePiCancel(_ process: PiProcess, request: String) {
        cancellationFallback = nil
        piTranslator = nil
        if process === piProcess {
            piProcess = nil
            piProcessSignature = nil
        }
        process.stop()
        dispatchPiEvent(["type": "cancelled", "request_id": request])
    }

    /// pi's events reach the app in order, with text joined for display like the bridge's.
    fileprivate func dispatchPiEvent(_ value: [String: Any]) {
        for event in piDeltas.add(value) { deliverPiEvent(event) }
        guard piDeltas.pending != nil, piDeltaFlush == nil else { return }
        piDeltaFlush = Task { [weak self] in
            try? await Task.sleep(for: PiDeltaBuffer.interval)
            guard !Task.isCancelled, let self else { return }
            self.piDeltaFlush = nil
            self.flushPiDeltas()
        }
    }

    /// Shows the text still held, before anything that ends or replaces the turn.
    fileprivate func flushPiDeltas() {
        piDeltaFlush?.cancel()
        piDeltaFlush = nil
        if let event = piDeltas.flush() { deliverPiEvent(event) }
    }

    private func deliverPiEvent(_ value: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: value),
              let event = try? JSONDecoder().decode(BridgeEvent.self, from: data) else { return }
        handle(event)
    }
}
