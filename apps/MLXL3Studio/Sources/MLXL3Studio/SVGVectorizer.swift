import AppKit
import Foundation
import UniformTypeIdentifiers

/// FEAT-2026-12-02-USVG-NATIVE: image → SVG with Unlimited-SVG (EXL3 8bpw) on the native engine (`mlxl3-rs svg`).
enum SVGModelPackage {
    static let repository = "0xzknw/Unlimited-SVG-EXL3-8bpw"
    /// Immutable revision; later revisions only add the model card.
    static let revision = "24945bccfb727fc56ca8dcb71f6f3bac390dcc02"
    static let directoryName = "Unlimited-SVG-EXL3-8bpw"

    /// Files the engine reads (`checkpoint::inspect`, the vision tower and `tokenizer.json`).
    static let files: [ImageModelDownloadFile] = ([
        ("config.json", 3400, "badd9809009318abf3f5439ebe9c37315ca34d5bb53785572b0d702aef74357c"),
        ("model-vision.safetensors", 802_803_056, "a3c3430bbd88cf8647c28fd34b11fbd37f5d6c7fc677d610e0d7237aec2fd336"),
        ("model.safetensors", 3_277_588_703, "49ede8aaef94a3a9abb1af5670dc1c02cc7eaaa30c9a7ac6a4eb7312d91893df"),
        ("model.safetensors.index.json", 659_686, "71166718c636c6c0b82743b95010c26f3d2cd2848d9013af96c05ffa178f1392"),
        ("quantization_config.json", 2_686_863, "c48f4c7ad7aba894cf7000aed788e1ce2bd0e54c641d13169c72594c7d8c701d"),
        ("special_tokens_map.json", 801, "ab4bd57ce17d62e39e0a39e739de1e407484f090f0b2c7e391312bca7a5b061a"),
        ("tokenizer.json", 10_350_376, "1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad"),
        ("tokenizer_config.json", 760_325, "6c0effa3f079bc97fb363e3813c0d272adde38d6c8645a06e0e1d554fef87f94"),
    ] as [(String, Int64, String)]).map { name, size, sha256 in
        let remote = URL(string: "https://huggingface.co")!.appendingPathComponent(repository)
            .appendingPathComponent("resolve").appendingPathComponent(revision).appendingPathComponent(name)
        return ImageModelDownloadFile(filename: name, url: remote, size: size, sha256: sha256)
    }

    static var totalBytes: Int64 { files.reduce(0) { $0 + $1.size } }

    static func destination(modelsRoot: URL = ImageModelCatalog.defaultModelsRoot) -> URL {
        modelsRoot.appendingPathComponent(directoryName, isDirectory: true)
    }

    /// Discovery only stats the files (exact published sizes); the installer verified their SHA-256.
    static func isInstalled(at directory: URL) -> Bool {
        files.allSatisfy { file in
            let url = directory.appendingPathComponent(file.filename).resolvingSymlinksInPath()
            guard let info = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  info.isRegularFile == true, let size = info.fileSize else { return false }
            return Int64(size) == file.size
        }
    }

    /// Managed folder first, then an `hf download` snapshot of this repository.
    static func installedDirectory(modelsRoot: URL = ImageModelCatalog.defaultModelsRoot,
                                   hubCache: URL? = ImageModelCatalog.defaultHubCache) -> URL? {
        let managed = destination(modelsRoot: modelsRoot)
        if isInstalled(at: managed) { return managed }
        guard let hubCache else { return nil }
        let snapshots = hubCache.appendingPathComponent("models--" + repository.replacingOccurrences(of: "/", with: "--"))
            .appendingPathComponent("snapshots", isDirectory: true)
        let pinned = snapshots.appendingPathComponent(revision, isDirectory: true)
        if isInstalled(at: pinned) { return pinned }
        let revisions = (try? FileManager.default.contentsOfDirectory(atPath: snapshots.path)) ?? []
        return revisions.sorted().lazy
            .map { snapshots.appendingPathComponent($0, isDirectory: true) }
            .first(where: isInstalled(at:))
    }
}

/// One JSON line of `mlxl3-rs svg`.
struct SVGEngineEvent: Decodable, Equatable {
    let event: String
    var tokens: Int?
    var text: String?
    var svg: String?
    var finished: Bool?
    /// `eos`, `max_tokens` or `repetition` (engine 2.0.43 and later).
    var stop_reason: String?
    var seconds: Double?
    var encode_seconds: Double?
    var prefill_seconds: Double?
    var decode_seconds: Double?
    var message: String?
}

/// A document the model is still writing, made renderable: cut after its last complete tag, open tags closed.
enum SVGPartial {
    static func renderable(_ text: String) -> String? { scan(text)?.document }

    /// Elements that paint when they are not inside a non-rendered container.
    private static let shapes: Set<Substring> = ["path", "rect", "circle", "ellipse", "line", "polyline", "polygon",
                                                 "text", "image", "use", "foreignObject"]
    /// Containers whose content is only referenced or metadata, never painted where it stands.
    private static let hidden: Set<Substring> = ["defs", "clipPath", "mask", "pattern", "marker", "symbol",
                                                 "linearGradient", "radialGradient", "filter", "style", "title",
                                                 "desc", "metadata"]

    /// The renderable document, and whether it paints anything yet. Models write `<defs>` (gradients, filters…)
    /// first, often for hundreds of tokens: rendering that gives a fully transparent image.
    static func scan(_ text: String) -> (document: String, draws: Bool)? {
        guard let start = text.range(of: "<svg") else { return nil }
        let body = text[start.lowerBound...]
        var open: [Substring] = []
        var draws = false
        var cut: String.Index?
        var index = body.startIndex
        while let tagStart = body[index...].firstIndex(of: "<") {
            // Comments and CDATA may hold `>`: they end at their own terminator.
            if let (opener, terminator) = [("<!--", "-->"), ("<![CDATA[", "]]>")].first(where: { body[tagStart...].hasPrefix($0.0) }) {
                guard let end = body[body.index(tagStart, offsetBy: opener.count)...].range(of: terminator) else { break }
                cut = end.upperBound
                index = end.upperBound
                continue
            }
            // The tag ends at the first `>` outside a quoted attribute value; an unfinished tag stops the scan.
            var cursor = body.index(after: tagStart)
            var quote: Character?
            var tagEnd: String.Index?
            while cursor < body.endIndex {
                let character = body[cursor]
                if let active = quote {
                    if character == active { quote = nil }
                } else if character == "\"" || character == "'" {
                    quote = character
                } else if character == ">" {
                    tagEnd = cursor
                    break
                }
                cursor = body.index(after: cursor)
            }
            guard let tagEnd else { break }
            let tag = body[body.index(after: tagStart)..<tagEnd]
            func name(_ tag: Substring) -> Substring { tag.prefix { !$0.isWhitespace && $0 != "/" } }
            if tag.hasPrefix("/") {
                let closed = name(tag.dropFirst())
                if let position = open.lastIndex(of: closed) { open.removeSubrange(position...) }
            } else if !tag.hasPrefix("!") && !tag.hasPrefix("?") {
                let element = name(tag)
                if !draws && shapes.contains(element) && !open.contains(where: hidden.contains) { draws = true }
                if !tag.hasSuffix("/") { open.append(element) }
            }
            cut = body.index(after: tagEnd)
            index = body.index(after: tagEnd)
            if open.isEmpty { break }
        }
        guard let cut, cut > body.startIndex else { return nil }
        return (String(body[..<cut]) + open.reversed().map { "</\($0)>" }.joined(), draws)
    }
}

struct SVGVectorization: Equatable {
    let svg: String
    /// False when the model stopped before `</svg>` (token limit, loop or cancel) and the document was closed here.
    var complete = true
    /// The engine stopped the model because it was repeating itself; the drawing stops before the repeated copies.
    var repeated = false
    let tokens: Int
    /// Vision encoding + image prefill + decoding (model loading excluded).
    let seconds: Double
    let decodeSeconds: Double
    let source: URL

    var tokensPerSecond: Double? { decodeSeconds > 0 ? Double(tokens) / decodeSeconds : nil }

    /// `<source name>.svg`, never empty.
    var filename: String {
        let stem = source.deletingPathExtension().lastPathComponent
        return (stem.isEmpty ? "Vector" : stem) + ".svg"
    }
}

enum SVGStyle: String, CaseIterable, Identifiable {
    /// Greedy decoding: icons, logos, illustrations and charts (the model card's default).
    case graphic
    /// Sampling at T 0.6 for photographs (the model card's advice).
    case photo

    var id: String { rawValue }
    var title: String {
        switch self {
        case .graphic: L("Graphique / icône", "Graphic / icon")
        case .photo: L("Photo", "Photo")
        }
    }
    var temperature: Double { self == .photo ? 0.6 : 0 }
}

@MainActor
final class SVGVectorizer: ObservableObject {
    enum Availability: Equatable {
        case checking, installed(URL), missing, downloading(Int64, Int64), failed(String)
    }

    @Published private(set) var availability: Availability = .checking
    @Published private(set) var source: URL?
    @Published private(set) var sourcePreview: NSImage?
    @Published var style: SVGStyle = .graphic
    @Published private(set) var running = false
    @Published private(set) var status = ""
    @Published private(set) var generatedTokens = 0
    @Published private(set) var liveText = ""
    /// Rendering of the document so far, refreshed while the model writes it.
    @Published private(set) var livePreview: NSImage?
    private var liveRenderable: String?
    @Published private(set) var result: SVGVectorization?
    @Published private(set) var resultPreview: NSImage?
    @Published private(set) var error: String?

    /// The model's whole context (32768) minus the 1060-token image prompt. Beyond 8192 tokens the EXL3 quant was
    /// not specifically checked, but a cut document is worse.
    static let maxTokens = 31_708
    static let progressEvery = 32

    private let modelsRoot: URL
    private let hubCache: URL?
    private let executable: URL?
    private var downloadTask: Task<Void, Never>?
    private var runTask: Task<Void, Never>?

    init(modelsRoot: URL = ImageModelCatalog.defaultModelsRoot, hubCache: URL? = ImageModelCatalog.defaultHubCache,
         executable: URL? = nil) {
        self.modelsRoot = modelsRoot
        self.hubCache = hubCache
        self.executable = executable
    }

    var modelDirectory: URL? {
        if case let .installed(url) = availability { return url }
        return nil
    }

    var canRun: Bool { modelDirectory != nil && source != nil && !running }

    func refresh() async {
        if case .downloading = availability { return }
        let root = modelsRoot, cache = hubCache
        let found = await Task.detached { SVGModelPackage.installedDirectory(modelsRoot: root, hubCache: cache) }.value
        if case .downloading = availability { return }
        availability = found.map(Availability.installed) ?? .missing
    }

    func download() {
        guard downloadTask == nil, !running else { return }
        availability = .downloading(0, SVGModelPackage.totalBytes)
        let destination = SVGModelPackage.destination(modelsRoot: modelsRoot)
        let progress: @Sendable (Int64, Int64) async -> Void = { [weak self] completed, total in
            await self?.downloaded(completed, of: total)
        }
        downloadTask = Task { [weak self] in
            do {
                try await ImageModelDownload().install(files: SVGModelPackage.files, to: destination, progress: progress)
                self?.availability = .installed(destination)
            } catch is CancellationError {
                self?.availability = .missing
            } catch {
                self?.availability = .failed(error.localizedDescription)
            }
            self?.downloadTask = nil
        }
    }

    private func downloaded(_ completed: Int64, of total: Int64) {
        guard case .downloading = availability else { return }
        availability = .downloading(completed, total)
    }

    func cancelDownload() { downloadTask?.cancel() }

    func choose(_ url: URL) {
        guard !running, url.isFileURL else { return }
        source = url
        sourcePreview = NSImage(contentsOf: url)
        result = nil
        resultPreview = nil
        error = nil
        clearLive()
    }

    private func clearLive() {
        liveText = ""
        livePreview = nil
        liveRenderable = nil
        generatedTokens = 0
    }

    /// Re-renders only when a new tag was completed, and only once the document paints something (until then the
    /// page shows the code being written).
    func updateLive(_ text: String) {
        liveText = text
        guard let partial = SVGPartial.scan(text), partial.document != liveRenderable else { return }
        liveRenderable = partial.document
        // A transparent image would replace the waiting state and leave the panel blank.
        guard partial.draws, let image = NSImage(data: Data(partial.document.utf8)) else { return }
        livePreview = image
    }

    static func arguments(model: URL, image: URL, style: SVGStyle) -> [String] {
        ["svg", model.path, "--image", image.path, "--max-tokens", String(maxTokens),
         "--temperature", String(style.temperature), "--progress-every", String(progressEvery)]
    }

    /// Parses the final line. A document cut before `</svg>` is closed and returned as incomplete; only output with
    /// no renderable `<svg …>` at all is an error.
    static func vectorization(from line: Data, source: URL) throws -> SVGVectorization {
        let event = try JSONDecoder().decode(SVGEngineEvent.self, from: line)
        if event.event == "error" { throw SVGVectorizerError.engine(event.message ?? "") }
        guard event.event == "done" else { throw SVGVectorizerError.engine(L("Réponse du moteur incomplète.", "Incomplete engine response.")) }
        let decode = event.decode_seconds ?? 0
        let seconds = (event.encode_seconds ?? 0) + (event.prefill_seconds ?? 0) + decode
        let repeated = event.stop_reason == "repetition"
        if let svg = event.svg, !svg.isEmpty {
            return SVGVectorization(svg: svg, repeated: repeated, tokens: event.tokens ?? 0, seconds: seconds,
                                    decodeSeconds: decode, source: source)
        }
        guard let partial = event.text.flatMap(SVGPartial.renderable) else {
            throw SVGVectorizerError.engine(L("Le modèle n’a pas produit de SVG.", "The model produced no SVG."))
        }
        return SVGVectorization(svg: partial, complete: false, repeated: repeated, tokens: event.tokens ?? 0,
                                seconds: seconds, decodeSeconds: decode, source: source)
    }

    func run() {
        guard canRun, let model = modelDirectory, let image = source else { return }
        running = true
        error = nil
        result = nil
        resultPreview = nil
        clearLive()
        status = L("Chargement du modèle…", "Loading the model…")
        let arguments = Self.arguments(model: model, image: image, style: style)
        let command = CLICommand(executable: executable)
        runTask = Task { [weak self] in
            do {
                let last = try await command.output(arguments) { line in
                    guard let self, let event = try? JSONDecoder().decode(SVGEngineEvent.self, from: line) else { return }
                    switch event.event {
                    case "loaded": self.status = L("Lecture de l’image…", "Reading the image…")
                    case "progress":
                        self.generatedTokens = event.tokens ?? self.generatedTokens
                        if let text = event.text { self.updateLive(text) }
                        self.status = L("Écriture du SVG…", "Writing the SVG…")
                    default: break
                    }
                }
                let output = try Self.vectorization(from: last, source: image)
                guard let self else { return }
                self.result = output
                self.generatedTokens = output.tokens
                self.resultPreview = NSImage(data: Data(output.svg.utf8))
            } catch is CancellationError {
                // Keep what was drawn: the document so far becomes an incomplete result.
                if let self, let partial = self.liveRenderable {
                    self.result = SVGVectorization(svg: partial, complete: false, tokens: self.generatedTokens, seconds: 0,
                                                   decodeSeconds: 0, source: image)
                    self.resultPreview = self.livePreview
                }
                self?.error = nil
            } catch {
                self?.error = error.localizedDescription
            }
            self?.running = false
            self?.status = ""
            self?.runTask = nil
        }
    }

    func cancel() { runTask?.cancel() }

    func copyCode() {
        guard let svg = result?.svg else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(svg, forType: .string)
    }

    func save(select: @MainActor (NSSavePanel) -> URL?) {
        guard let result else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.svg]
        panel.nameFieldStringValue = result.filename
        panel.directoryURL = result.source.deletingLastPathComponent()
        guard let url = select(panel) else { return }
        do { try Data(result.svg.utf8).write(to: url, options: .atomic) } catch { self.error = error.localizedDescription }
    }
}

enum SVGVectorizerError: LocalizedError {
    case engine(String)
    var errorDescription: String? {
        switch self {
        case let .engine(message): message.isEmpty ? L("Le moteur a échoué.", "The engine failed.") : message
        }
    }
}
