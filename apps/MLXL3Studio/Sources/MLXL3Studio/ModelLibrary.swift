import AppKit
import SwiftUI

struct HubModel: Decodable, Identifiable, Hashable, Sendable {
    let id: String
    let downloads: Int
    let likes: Int
    let gated: Bool

    enum CodingKeys: String, CodingKey { case id, downloads, likes, gated }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        id = try values.decode(String.self, forKey: .id)
        downloads = try values.decode(Int.self, forKey: .downloads)
        likes = try values.decode(Int.self, forKey: .likes)
        if try !values.contains(.gated) || values.decodeNil(forKey: .gated) {
            gated = false
        } else if let flag = try? values.decode(Bool.self, forKey: .gated) {
            gated = flag
        } else {
            let mode = try values.decode(String.self, forKey: .gated)
            switch mode {
            case "auto", "manual", "true": gated = true
            case "false": gated = false
            default:
                throw DecodingError.dataCorruptedError(
                    forKey: .gated, in: values, debugDescription: "Invalid model access mode")
            }
        }
    }
}

struct HubModelPreview: Decodable, Sendable, Hashable {
    let modelType: String?
    let architectureSupported: Bool
    let maximumContext: UInt64?
    let kvBytesPerToken: UInt64?
    let recurrentBytes: UInt64?
    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", architectureSupported = "architecture_supported"
        case maximumContext = "maximum_context", kvBytesPerToken = "kv_bytes_per_token", recurrentBytes = "recurrent_bytes"
    }
}

struct HubVariant: Decodable, Identifiable, Hashable, Sendable {
    let id: String
    let label: String
    let sizeBytes: Int64
    var preview: HubModelPreview? = nil
    enum CodingKeys: String, CodingKey { case id, label, preview; case sizeBytes = "size_bytes" }
}

struct HubDetails: Decodable, Sendable {
    let id: String
    let revision: String
    let commit: String
    let branches: [String]
    let variants: [HubVariant]
    let readme: String
    let gated: Bool
    let downloads: Int
    let likes: Int
}

private struct HubDownloadEvent: Decodable {
    let type: String
    let completed: Double?
    let total: Double?
    let phase: String?
    let model: LocalModel?
}

struct RecommendedHubChoice: Identifiable, Sendable {
    let id: String
    let label: String
    let revision: String
}

struct RecommendedHubModel: Identifiable, Sendable {
    let id: String
    let title: String
    let parameters: String
    let quantization: String
    let symbol: String
    let revision: String
    let preferredVariant: String?
    var choices: [RecommendedHubChoice] = []
    var format = "EXL3"
}

struct RecommendedModelFamily: Identifiable, Sendable {
    let id: String
    let models: [RecommendedHubModel]
}

struct PendingDownload: Decodable, Identifiable, Equatable, Sendable {
    let id: String
    let repo: String
    let size_bytes: Int64
    let retained_bytes: Int64
}

@MainActor
final class ModelLibrary: ObservableObject {
    static let recommendedFamilies: [RecommendedModelFamily] = [
      .init(id: "LFM", models: [
        .init(id: "0xzknw/LFM3-1.7B-Heretic-NX-EXL3-8bpw", title: "LFM3", parameters: "1.7B · Heretic NX", quantization: "8 bpw", symbol: "waveform.path", revision: "25511dcbc1f7c099509361cf1e2e9de034c56e22", preferredVariant: ""),
        .init(id: "0xzknw/LFM3-1.7B-EXL3-8bpw", title: "LFM3", parameters: "1.7B · Original", quantization: "4 · 4.49 · 8 bpw", symbol: "waveform.path", revision: "19aa14c461813d7a5abc462bdf2af2d90f7b771f", preferredVariant: "", choices: [
            .init(id: "0xzknw/LFM3-1.7B-EXL3-8bpw", label: "8 bpw", revision: "19aa14c461813d7a5abc462bdf2af2d90f7b771f"),
            .init(id: "0xzknw/LFM3-1.7B-EXL3-4.49bpw", label: "4.49 bpw", revision: "783640451c6b960b0db8c79b066c9416d3a782dc"),
            .init(id: "0xzknw/LFM3-1.7B-EXL3-4bpw", label: "4 bpw", revision: "26f5e42026aab68cd0797207f655748fe760c68c"),
        ]),
        .init(id: "0xzknw/LFM3-VL-2B-EXL3-8bpw", title: "LFM3-VL", parameters: "2B · Vision", quantization: "4 · 4.49 · 8 bpw", symbol: "photo", revision: "1e634d4bf8d3ede00988c1405121e8030b8bcde6", preferredVariant: "", choices: [
            .init(id: "0xzknw/LFM3-VL-2B-EXL3-8bpw", label: "8 bpw", revision: "1e634d4bf8d3ede00988c1405121e8030b8bcde6"),
            .init(id: "0xzknw/LFM3-VL-2B-EXL3-4.49bpw", label: "4.49 bpw", revision: "00f0e5078ad49f1ca1afabd7459bcaf07ea85cd3"),
            .init(id: "0xzknw/LFM3-VL-2B-EXL3-4bpw", label: "4 bpw", revision: "112c47cddfa6929d9c266bc45ed0154ed7665fab"),
        ]),
        .init(id: "0xzknw/LFM2.5-24B-A2B-EXL3-4bpw", title: "LFM2.5", parameters: "24B · A2B", quantization: "4 bpw · v2", symbol: "waveform.path", revision: "649b501fcc29910453eea313a763b7f7a12f4b41", preferredVariant: nil),
      ]),
      .init(id: "Decision", models: decisionModels),
      .init(id: "Qwen", models: [
        // Qwen4 MoE by Mia-AiLab: one card, six EXL3 `mcg` builds picked in the header selector (experts 2 to 4 bits,
        // 11.2 to 19.9 GB in RAM; the BF16 Engram n-gram table, 41 GB, is read from the SSD). No quantization_config.json.
        .init(id: "Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw", title: "Qwen4", parameters: "35B · A3B", quantization: "6 quants mcg · Engram SSD", symbol: "sparkle", revision: "6d9443886679227410c938d8654bedc0a6cfd12c", preferredVariant: "", choices: [
            .init(id: "Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw", label: "2.0 bpw", revision: "6d9443886679227410c938d8654bedc0a6cfd12c"),
            .init(id: "Mia-AiLab/Qwen4-35B-A3B-EXL3-2.5bpw", label: "2.5 bpw", revision: "4b07b1e7bfd866da9dfba015050ce1fc77465528"),
            .init(id: "Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB", label: "16 GB", revision: "7bcdef51fda6862f8fbf13c7f3f2928d0b5c5ad5"),
            .init(id: "Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw", label: "3.0 bpw", revision: "4a31d1e49db5238f681422d20cdde046bf132a46"),
            .init(id: "Mia-AiLab/Qwen4-35B-A3B-EXL3-3.5bpw", label: "3.5 bpw", revision: "df3d72290f7ea7bacfc71d673806552536b80e21"),
            .init(id: "Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB", label: "24 GB", revision: "9db95bc0262e15e2eb0d1efe5330fbe5aebd86b1"),
        ]),
        // Cyber-Frost 35B (Blackfrost-AI's cybersecurity fine-tune of Qwen4-35B-A3B), same six Mia-AiLab builds.
        // The repos ship no tokenizer.json: the engine installs Qwen4's from the model card's base_model chain.
        .init(id: "Mia-AiLab/Cyber-Frost-35B-EXL3-2.0bpw", title: "Cyber-Frost", parameters: "35B · A3B · Qwen4", quantization: "6 quants mcg · Engram SSD", symbol: "shield.lefthalf.filled", revision: "5aa672cf18dd901fdde529066e79654e71f5b2a2", preferredVariant: "", choices: [
            .init(id: "Mia-AiLab/Cyber-Frost-35B-EXL3-2.0bpw", label: "2.0 bpw", revision: "5aa672cf18dd901fdde529066e79654e71f5b2a2"),
            .init(id: "Mia-AiLab/Cyber-Frost-35B-EXL3-2.5bpw", label: "2.5 bpw", revision: "e1fb9eb2832f265483b9be4dab2a3588058ab8e3"),
            .init(id: "Mia-AiLab/Cyber-Frost-35B-EXL3-16GB", label: "16 GB", revision: "914f7cdc0c3fb365809c3186b3d2234442fe4e6c"),
            .init(id: "Mia-AiLab/Cyber-Frost-35B-EXL3-3.0bpw", label: "3.0 bpw", revision: "39e5f79b7eed5ec54cab1275b62c5ef5c2bbecd9"),
            .init(id: "Mia-AiLab/Cyber-Frost-35B-EXL3-3.5bpw", label: "3.5 bpw", revision: "297ce0b3b9ee94b34f59fe441c65da8cc33548f6"),
            .init(id: "Mia-AiLab/Cyber-Frost-35B-EXL3-24GB", label: "24 GB", revision: "a6926b7e733dc832dd752a706078f3545ac72f99"),
        ]),
        .init(id: "UnstableLlama/Qwen3.6-35B-A3B-exl3-2.49bpw", title: "Qwen3.6", parameters: "35B · A3B", quantization: "2.49 bpw", symbol: "sparkles", revision: "91a4efc46c1fece6426ece167f127d29d075f392", preferredVariant: nil),
        .init(id: "turboderp/Qwen3.8-27B-exl3", title: "Qwen3.8", parameters: "27B", quantization: "2.00 bpw", symbol: "square.stack.3d.up", revision: "e5e1f4b37c77641e465e24adf5f44d01bdd48de2", preferredVariant: nil),
        .init(id: "turboderp/Qwen3.8-Flash-Next-exl3", title: "Qwen3.8", parameters: "Flash Next", quantization: "2.05 bpw · SSD", symbol: "bolt", revision: "65c895314393431c09050b2e04e250836b3a6eb4", preferredVariant: nil),
      ]),
      // Thinking Machines Inkling 2 Mini: looped MoE, experts EXL3 3/4 bits, DSpark drafter and vision encoder in the same repo.
      .init(id: "Inkling", models: [
        .init(id: "0xzknw/Inkling-2-Mini-EXL3-3.33bpw", title: "Inkling 2 Mini", parameters: "26B · A3.4B · Loop", quantization: "3.33 bpw · DFlash2 · Vision", symbol: "repeat", revision: "deac6c50ece340a4096a0e26f86664ed50cf0274", preferredVariant: ""),
      ]),
      // OpenBMB MiniCPM5: 160-expert MoE, experts EXL3 4/5 bits, attention, shared expert and head 8 bits.
      .init(id: "MiniCPM", models: [
        .init(id: "0xzknw/MiniCPM5-15B-A2.5B-EXL3-4.55bpw", title: "MiniCPM5", parameters: "15B · A2.5B", quantization: "4.55 bpw", symbol: "cpu", revision: "abdd8e725185ac63e04c74388adab657aa088679", preferredVariant: ""),
      ]),
      .init(id: "QTIP · GLQ · EXLR8 · FITQ", models: [
        .init(id: "relaxml/Llama-2-7b-QTIP-2Bit", title: "Llama 2", parameters: "7B · Base", quantization: "2 bpw", symbol: "square.stack.3d.up", revision: "392a351a81d19c2af0ab0da9203e641cd8e441f9", preferredVariant: "", format: "QTIP"),
        .init(id: "xv0y5ncu/SmolLM2-360M-Instruct-GLQ-trellis-3inst-6bpw", title: "SmolLM2", parameters: "360M · Instruct", quantization: "6 bpw · 3inst", symbol: "square.stack.3d.up", revision: "533a7d32edc76fb99ea6dcad6beeca08c1c863b4", preferredVariant: "", format: "GLQ"),
        .init(id: "kindlingai/qwen3.8-27b-exlr8-bit235", title: "Qwen3.8", parameters: "27B", quantization: "bit235", symbol: "square.stack.3d.up", revision: "f107b46b49451e785425f5bc4eee62289b5d5a1e", preferredVariant: "manifests/exlr8-manifest-bit235.json", format: "EXLR8"),
        .init(id: "needmorevramog/LFM3-1.7B-FITQ-4.0bpw", title: "LFM3", parameters: "1.7B", quantization: "4 bpw", symbol: "waveform.path", revision: "a2b4aa06efc6cc295d91a09062fb2ba54291fbfc", preferredVariant: "", format: "FITQ"),
      ]),
    ]
    /// Liquid d1 decision models: they load in the Decision mode, not in Chat.
    static let decisionModels: [RecommendedHubModel] = [
        .init(id: "0xzknw/d1-2B-EXL3-8bpw", title: "d1", parameters: "2B · Decision · Vision", quantization: "8 bpw", symbol: "checklist.checked", revision: "0e99f8d8d54789a7dd022814e8844bdf14960d06", preferredVariant: ""),
        .init(id: "0xzknw/d1-Omni-2B-EXL3-8bpw", title: "d1-Omni", parameters: "2B · Decision · Vision · Audio", quantization: "8 bpw", symbol: "waveform", revision: "54ded3cfde24661248600f19e713e15f935144c9", preferredVariant: ""),
    ]
    static var recommendedModels: [RecommendedHubModel] { recommendedFamilies.flatMap(\.models) }

    static func recommendedChoices(for repo: String) -> [RecommendedHubChoice] {
        recommendedModels.first { $0.choices.contains { $0.id == repo } }?.choices ?? []
    }

    func selectRecommendedChoice(_ repo: String, from currentRepo: String) {
        guard let choice = Self.recommendedChoices(for: currentRepo).first(where: { $0.id == repo }) else { return }
        open(choice.id, revision: choice.revision, preferredVariant: "")
    }

    @Published var query = ""
    @Published private(set) var results: [HubModel] = []
    @Published private(set) var detail: HubDetails?
    @Published private(set) var searching = false
    @Published private(set) var loadingDetail = false
    @Published private(set) var error: String?
    @Published private(set) var downloading: String?
    @Published private(set) var downloadProgress = ModelDownloadProgress()
    @Published private(set) var downloadStatus = ModelDownloadStatus.idle
    @Published private(set) var lastDownloadRepo: String?
    @Published private(set) var downloadMessage: String?
    @Published var variantID = ""
    @Published private(set) var pending: [PendingDownload] = []
    @Published private(set) var discardingStorageID: String?
    @Published var authMessage: String?
    /// The repository a `trellis://` link opened, shown with a note that nothing downloads without a click.
    @Published private(set) var linkedRepo: String?
    private var resultLimit = 60
    private var cacheDate = Date()
    private var searchTask: Task<Void, Never>?
    private var detailTask: Task<Void, Never>?
    private var downloadTask: Task<Void, Never>?
    private var searchCache: [String: [HubModel]] = [:]
    private var detailCache: [String: HubDetails] = [:]
    private var downloadID: UUID?

    var selectedVariant: HubVariant? { detail?.variants.first { $0.id == variantID } }

    func search() {
        searchTask?.cancel()
        let text = query.trimmingCharacters(in: .whitespacesAndNewlines)
        searching = true
        error = nil
        if Date().timeIntervalSince(cacheDate) > 120 {
            searchCache.removeAll(); detailCache.removeAll(); cacheDate = Date()
        }
        searchTask = Task {
            do {
                try await Task.sleep(for: .milliseconds(300))
                if let cached = searchCache[text] { results = cached; searching = false; return }
                let data = try await CLICommand().output(["hub", "search", text, "--limit", String(resultLimit)])
                try Task.checkCancellation()
                let values = try JSONDecoder().decode([HubModel].self, from: data)
                if searchCache.count >= 30 { searchCache.removeAll() }
                searchCache[text] = values
                results = values
                searching = false
            } catch is CancellationError { }
            catch { self.error = error.localizedDescription; searching = false }
        }
    }

    /// Opens the repository a `trellis://models/download` link names. A repository without a
    /// supported checkpoint is refused on the search page; nothing is ever downloaded here.
    func openFromLink(_ link: HubDeepLink) {
        query = ""
        open(link.repo, revision: link.revision, fromLink: true)
    }

    /// Shows why a `trellis://` link was refused, on the search page.
    func refuseLink(_ message: String) {
        detailTask?.cancel()
        loadingDetail = false
        detail = nil
        linkedRepo = nil
        error = message
    }

    func open(_ repo: String, revision: String? = nil, preferredVariant: String? = nil) {
        open(repo, revision: revision, preferredVariant: preferredVariant, fromLink: false)
    }

    private func open(_ repo: String, revision: String?, preferredVariant: String? = nil, fromLink: Bool) {
        detailTask?.cancel()
        loadingDetail = true
        error = nil
        if !fromLink, linkedRepo?.caseInsensitiveCompare(repo) != .orderedSame { linkedRepo = nil }
        if Date().timeIntervalSince(cacheDate) > 120 {
            searchCache.removeAll(); detailCache.removeAll(); cacheDate = Date()
        }
        let key = repo + "@" + (revision ?? "auto")
        detailTask = Task {
            do {
                let value: HubDetails
                if let cached = detailCache[key] { value = cached }
                else {
                    var arguments = ["hub", "details", repo]
                    if let revision { arguments += ["--revision", revision] }
                    let data = try await CLICommand().output(arguments)
                    value = try JSONDecoder().decode(HubDetails.self, from: data)
                    if detailCache.count >= 20 { detailCache.removeAll() }
                    detailCache[key] = value
                }
                try Task.checkCancellation()
                if let preferredVariant, !value.variants.contains(where: { $0.id == preferredVariant }) {
                    throw MLXL3BridgeError.invalidResponse
                }
                if fromLink {
                    let support = HubDeepLink.support(variantArchitectures: value.variants.map { $0.preview?.architectureSupported })
                    if let refusal = HubDeepLink.refusal(support, repo: value.id) {
                        refuseLink(refusal)
                        return
                    }
                    linkedRepo = value.id
                }
                detail = value
                variantID = preferredVariant ?? value.variants.first?.id ?? ""
                loadingDetail = false
            } catch is CancellationError { }
            catch {
                // A link that fails must not leave the previous repository's page on screen.
                if fromLink { refuseLink(error.localizedDescription) } else {
                    self.error = error.localizedDescription; loadingDetail = false
                }
            }
        }
    }

    func back() {
        detailTask?.cancel()
        loadingDetail = false
        detail = nil
        linkedRepo = nil
        error = nil
    }

    func download(studio: StudioModel) {
        guard downloading == nil, let detail, let variant = selectedVariant else { return }
        startDownload(repo: detail.id, size: variant.sizeBytes,
                      arguments: ["hub", "download", detail.id, "--revision", detail.commit, "--folder", variant.id], studio: studio)
    }

    private func startDownload(repo: String, size: Int64, arguments: [String], studio: StudioModel) {
        guard downloading == nil, discardingStorageID == nil, !studio.modelInstallState.isWorking else { return }
        downloading = repo
        lastDownloadRepo = repo
        downloadProgress = ModelDownloadProgress(total: Double(size))
        downloadStatus = .transferring
        let id = UUID()
        downloadID = id
        downloadMessage = nil
        downloadTask = Task { [weak self] in
            guard let self else { return }
            do {
                let data = try await CLICommand().output(arguments) { line in
                    guard self.downloadID == id, self.downloading != nil,
                          let event = try? JSONDecoder().decode(HubDownloadEvent.self, from: line),
                          event.type == "progress" else { return }
                    self.downloadProgress.update(
                        completed: event.completed ?? self.downloadProgress.completed,
                        total: event.total ?? self.downloadProgress.total,
                        at: ProcessInfo.processInfo.systemUptime, phase: event.phase)
                }
                let event = try JSONDecoder().decode(HubDownloadEvent.self, from: data)
                guard event.type == "installed", let model = event.model else { throw MLXL3BridgeError.invalidResponse }
                downloadProgress.update(completed: downloadProgress.total, total: downloadProgress.total,
                                        at: ProcessInfo.processInfo.systemUptime)
                downloadStatus = .complete
                let decision = DecisionModelEntry.inspect(path: model.path, custom: false) != nil
                downloadMessage = decision
                    ? L("\(model.name) ajouté. Chargez-le dans le mode Décision.", "\(model.name) added. Load it in the Decision mode.")
                    : L("\(model.name) ajouté à la bibliothèque.", "\(model.name) added to your library.")
                studio.refreshModels(autoLoad: false)
            } catch is CancellationError {
                downloadStatus = .paused
                downloadMessage = L("Téléchargement suspendu. Relance la même variante pour reprendre.", "Download paused. Download the same variant again to resume.")
            } catch {
                downloadStatus = .failed
                downloadMessage = error.localizedDescription
            }
            downloading = nil
            downloadTask = nil
            refreshPending()
        }
    }

    func refreshPending() {
        Task {
            do { pending = try JSONDecoder().decode([PendingDownload].self, from: await CLICommand().output(["hub", "pending", ""])) }
            catch { self.error = error.localizedDescription }
        }
    }

    func resume(_ job: PendingDownload, studio: StudioModel) {
        startDownload(repo: job.repo, size: job.size_bytes, arguments: ["hub", "resume", job.id], studio: studio)
    }

    func discard(_ job: PendingDownload, storagePreview: ModelStorageItem, studio: StudioModel) {
        guard !studio.storageHasActiveWork, !studio.modelInstallState.isWorking, discardingStorageID == nil else { return }
        discardingStorageID = job.id
        error = nil
        Task {
            defer { discardingStorageID = nil }
            do {
                guard storagePreview.downloadID == job.id else { throw MLXL3BridgeError.invalidResponse }
                let models = try JSONDecoder().decode([LocalModel].self, from: await CLICommand().output(["list", "--json"]))
                let current = try JSONDecoder().decode([PendingDownload].self, from: await CLICommand().output(["hub", "pending", ""]))
                let image = studio.storageImageModelPath
                let inventory = try await Task.detached(priority: .utility) {
                    try ModelStorageInventory.scan(models: models, pending: current, imageModelPath: image)
                }.value
                try inventory.validateRemoval(storagePreview)
                guard !studio.storageHasActiveWork else {
                    throw MLXL3BridgeError.commandFailed(L("Une opération utilise les modèles. Réessaie après sa fin.", "Models are in use. Try again when the operation finishes."))
                }
                _ = try await CLICommand().output(["hub", "discard", job.id])
                pending = try JSONDecoder().decode([PendingDownload].self, from: await CLICommand().output(["hub", "pending", ""]))
            } catch { self.error = error.localizedDescription }
        }
    }

    func moreResults() {
        resultLimit = min(600, resultLimit + 60)
        searchCache.removeAll()
        search()
    }

    func refresh() {
        searchCache.removeAll(); detailCache.removeAll()
        if let detail { open(detail.id, revision: detail.revision) } else { search() }
    }

    func authenticate(token: String?) {
        Task {
            do {
                _ = try await CLICommand().output(["hub", "auth", token == nil ? "logout" : "login"],
                                                 input: token.map { Data(($0 + "\n").utf8) })
                authMessage = token == nil ? L("Déconnecté", "Signed out") : L("Connecté à Hugging Face", "Signed in to Hugging Face")
                refresh()
            } catch { authMessage = error.localizedDescription }
        }
    }

    func cancelDownload() { downloadTask?.cancel() }
}
