import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// A shareable picture of one Lab generation or one Lab comparison. It holds only what the Lab
/// measured and what identifies the setup (model name, bpw, chip, memory, engine version):
/// never the prompt, the answer or a file path. The card is written in English for sharing.
struct BenchmarkCard: Identifiable, Equatable, Sendable {
    enum Drafter: String, Equatable, Sendable {
        case none = "None", mtp = "MTP", dflash2 = "DFlash2", dspark = "DSpark"
    }

    struct Entry: Equatable, Sendable {
        var model: String
        /// A second line under the model, such as a comparison's thinking target.
        var detail: String? = nil
        var bits: Double? = nil
        var decodeTps: Double? = nil
        var prefillTps: Double? = nil
        var firstTokenSeconds: Double? = nil
        var promptTokens: Int? = nil
        var outputTokens: Int? = nil
        /// nil when the run did not say which drafter it used.
        var drafter: Drafter? = nil
        /// Accepted / proposed draft tokens, 0…1, when the engine counted them.
        var acceptance: Double? = nil
    }

    let id = UUID()
    var entries: [Entry]
    var chip: String?
    var memoryBytes: UInt64?
    var engineVersion: String?

    static let projectURL = "github.com/0xZKnw/trellis"
    static let size = CGSize(width: 1200, height: 675)
    static let missing = "—"

    static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.entries == rhs.entries && lhs.chip == rhs.chip && lhs.memoryBytes == rhs.memoryBytes
            && lhs.engineVersion == rhs.engineVersion
    }

    // MARK: Building from the Lab

    /// The chip and memory of this Mac, as the Lab's hardware page shows them.
    static var currentChip: String? { LabHardware.chip == "—" ? nil : LabHardware.chip }
    static var currentMemory: UInt64? { ProcessInfo.processInfo.physicalMemory }

    /// One reply from the Lab history. Its hardware is the one recorded with the reply.
    static func generation(_ sample: LabSample, fallbackChip: String? = currentChip,
                           fallbackMemory: UInt64? = currentMemory) -> BenchmarkCard {
        let stats = sample.stats
        let (drafter, acceptance) = drafter(stats, mtp: sample.mtp, dflash: sample.dflash)
        let recorded = hardware(sample.hardware)
        return BenchmarkCard(
            entries: [Entry(
                model: displayName(sample.model), bits: sample.bits,
                decodeTps: LabDecodeUsage.measurement(stats)?.average,
                prefillTps: positive(stats.prefillTps),
                firstTokenSeconds: positive(stats.endToEndTTFTSeconds) ?? positive(stats.ttftSeconds),
                promptTokens: stats.promptTokens >= 0 ? stats.promptTokens : nil,
                outputTokens: stats.generatedTokens >= 0 ? stats.generatedTokens : nil,
                drafter: drafter, acceptance: acceptance)],
            chip: recorded.chip ?? fallbackChip, memoryBytes: recorded.memory ?? fallbackMemory,
            engineVersion: engineVersion(sample.runtime))
    }

    /// The completed runs of a comparison, side by side (nil when none completed).
    static func comparison(_ runs: [LabComparison.Run], chip: String? = currentChip,
                           memory: UInt64? = currentMemory) -> BenchmarkCard? {
        let complete = runs.filter { $0.phase == .complete }
        guard !complete.isEmpty else { return nil }
        let entries = complete.map { run -> Entry in
            let stats = run.stats
            let (drafter, acceptance) = stats.map { self.drafter($0, mtp: false, dflash: false) } ?? (nil, nil)
            return Entry(
                model: displayName(run.model.name), detail: run.target.map(targetLabel), bits: run.model.bits,
                decodeTps: run.decodeTps,
                prefillTps: stats.flatMap { positive($0.prefillTps) },
                firstTokenSeconds: stats.flatMap { positive($0.endToEndTTFTSeconds) ?? positive($0.ttftSeconds) },
                promptTokens: stats.flatMap { $0.promptTokens >= 0 ? $0.promptTokens : nil },
                outputTokens: run.generatedTokens,
                drafter: drafter, acceptance: acceptance)
        }
        let versions = Set(complete.compactMap(\.engineVersion))
        return BenchmarkCard(entries: entries, chip: chip, memoryBytes: memory,
                             engineVersion: versions.count == 1 ? versions.first : nil)
    }

    /// The drafter the engine reports having used. A drafter that was switched on but reported no
    /// proposal is named without an acceptance rate.
    static func drafter(_ stats: GenerationStats, mtp: Bool, dflash: Bool) -> (Drafter, Double?) {
        func rate(_ accepted: Int?, _ proposed: Int?) -> Double? {
            guard let accepted, let proposed, proposed > 0, (0...proposed).contains(accepted) else { return nil }
            return Double(accepted) / Double(proposed)
        }
        if (stats.dsparkBlocks ?? 0) > 0 { return (.dspark, rate(stats.dsparkAcceptedTokens, stats.dsparkProposedTokens)) }
        if (stats.dflashBlocks ?? 0) > 0 { return (.dflash2, rate(stats.dflashAcceptedTokens, stats.dflashProposedTokens)) }
        if (stats.mtpBlocks ?? 0) > 0 { return (.mtp, rate(stats.mtpAcceptedTokens, stats.mtpProposedTokens)) }
        if dflash { return (.dflash2, nil) }
        if mtp { return (.mtp, nil) }
        return (.none, nil)
    }

    /// A library name, never a path: the last component, without the 8-digit download suffix the
    /// engine appends, printable characters only, at most 48 of them.
    static func displayName(_ name: String) -> String {
        var value = name.split(separator: "/").last.map(String.init) ?? ""
        value = String(value.unicodeScalars.filter { !CharacterSet.controlCharacters.contains($0) }.map(Character.init))
        if let dash = value.lastIndex(of: "-"), value.distance(from: dash, to: value.endIndex) == 9,
           value[value.index(after: dash)...].allSatisfy({ $0.isHexDigit && !$0.isUppercase }), dash > value.startIndex {
            value = String(value[..<dash])
        }
        value = value.trimmingCharacters(in: .whitespaces)
        if value.count > 48 { value = String(value.prefix(47)) + "…" }
        return value.isEmpty ? missing : value
    }

    /// The engine version inside the runtime identity the Lab recorded ("mlx · 2.0.40 · …").
    static func engineVersion(_ runtime: String) -> String? {
        runtime.components(separatedBy: " · ").first { part in
            let numbers = part.split(separator: "-", maxSplits: 1).first?.split(separator: ".", omittingEmptySubsequences: false) ?? []
            return (2...4).contains(numbers.count) && numbers.allSatisfy { !$0.isEmpty && $0.allSatisfy(\.isASCII) && $0.allSatisfy(\.isNumber) }
                && part.count <= 24
        }
    }

    /// `LabHardware.identity` as recorded: "machine · chip · <bytes> B".
    static func hardware(_ identity: String) -> (chip: String?, memory: UInt64?) {
        let parts = identity.components(separatedBy: " · ")
        guard parts.count == 3 else { return (nil, nil) }
        let chip = parts[1] == "—" || parts[1].isEmpty ? nil : parts[1]
        let bytes = parts[2].hasSuffix(" B") ? UInt64(parts[2].dropLast(2)) : nil
        return (chip, bytes.flatMap { $0 > 0 ? $0 : nil })
    }

    private static func positive(_ value: Double?) -> Double? {
        guard let value, value.isFinite, value > 0 else { return nil }
        return value
    }

    private static func targetLabel(_ target: AgentThinkingTarget) -> String {
        target.tokens.map { "Thinking target \(integer($0)) tokens" } ?? "Thinking target auto"
    }

    // MARK: Text shown on the card (English, fixed formatting)

    private static let english = Locale(identifier: "en_US")

    static func integer(_ value: Int) -> String { value.formatted(.number.locale(english)) }

    static func decimal(_ value: Double, digits: ClosedRange<Int>) -> String {
        value.formatted(.number.locale(english).precision(.fractionLength(digits)))
    }

    static func speed(_ value: Double?) -> String {
        guard let value, value.isFinite, value > 0 else { return missing }
        return decimal(value, digits: value >= 1000 ? 0...0 : 1...1)
    }

    static func duration(_ seconds: Double?) -> String {
        guard let seconds, seconds.isFinite, seconds > 0 else { return missing }
        return seconds < 1 ? "\(decimal(seconds * 1000, digits: 0...0)) ms" : "\(decimal(seconds, digits: 2...2)) s"
    }

    static func tokens(_ value: Int?) -> String { value.map(integer) ?? missing }

    static func bits(_ value: Double?) -> String? {
        guard let value, value.isFinite, value > 0 else { return nil }
        return "\(decimal(value, digits: 0...2)) bpw"
    }

    static func drafterText(_ entry: Entry) -> String {
        guard let drafter = entry.drafter else { return missing }
        guard let acceptance = entry.acceptance else { return drafter.rawValue }
        return "\(drafter.rawValue) · \(decimal(acceptance * 100, digits: 0...0))%"
    }

    static func memory(_ bytes: UInt64?) -> String {
        guard let bytes, bytes > 0 else { return missing }
        return "\(integer(Int((Double(bytes) / 1_073_741_824).rounded()))) GB"
    }

    var hardwareText: String { "\(chip ?? Self.missing) · \(Self.memory(memoryBytes))" }
    var engineText: String { "Trellis engine \(engineVersion ?? Self.missing)" }

    /// Every string the card draws, for the privacy check.
    var allText: [String] {
        var text = [hardwareText, engineText, Self.projectURL, "Trellis"]
        for entry in entries {
            text += [entry.model, entry.detail ?? "", Self.bits(entry.bits) ?? "", Self.speed(entry.decodeTps),
                     Self.speed(entry.prefillTps), Self.duration(entry.firstTokenSeconds), Self.tokens(entry.promptTokens),
                     Self.tokens(entry.outputTokens), Self.drafterText(entry)]
        }
        return text
    }

    // MARK: Picture

    /// The card as a PNG at twice its point size (2400 × 1350 pixels).
    @MainActor
    func png(scale: CGFloat = 2) -> Data? {
        let renderer = ImageRenderer(content: BenchmarkCardView(card: self))
        renderer.scale = scale
        renderer.proposedSize = ProposedViewSize(Self.size)
        guard let image = renderer.cgImage else { return nil }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(destination, image, nil)
        return CGImageDestinationFinalize(destination) ? data as Data : nil
    }

    /// A file name built from the model name only.
    var fileName: String {
        let model = entries.count == 1 ? entries[0].model : "comparison"
        let safe = model.unicodeScalars.map { CharacterSet.alphanumerics.contains($0) || "._-".unicodeScalars.contains($0) ? Character($0) : "-" }
        return "Trellis-benchmark-\(String(safe).prefix(60)).png"
    }
}

/// The picture itself: always dark, the ASCII aurora print, one Iris accent.
struct BenchmarkCardView: View {
    let card: BenchmarkCard

    private static let canvas = Color(.sRGB, white: 18 / 255)
    private static let ink = Color(.sRGB, white: 232 / 255)
    private static let quiet = ink.opacity(0.58)
    private static let edge = Color.white.opacity(0.085)
    private static let iris = Color(.sRGB, red: 0xBB / 255, green: 0xA4 / 255, blue: 0xF3 / 255)

    private func font(_ size: CGFloat, _ weight: Font.Weight = .regular) -> Font { StudioFonts.ui(size, weight: weight) }

    var body: some View {
        let size = BenchmarkCard.size
        ZStack(alignment: .topLeading) {
            Self.canvas
            StudioAurora.prints(size: CGSize(width: size.width * 1.05, height: size.height), fullHeight: true)
                .frame(width: size.width, height: size.height)
                .opacity(0.58)
            // Keep the figures readable where the light is brightest.
            LinearGradient(colors: [Self.canvas.opacity(0.88), Self.canvas.opacity(0.35), Self.canvas.opacity(0.05)],
                           startPoint: .leading, endPoint: .trailing)
            VStack(alignment: .leading, spacing: 0) {
                header
                Spacer(minLength: 18)
                if card.entries.count == 1 { single(card.entries[0]) } else { pair }
                Spacer(minLength: 18)
                footer
            }
            .padding(.horizontal, 64).padding(.top, 52).padding(.bottom, 44)
        }
        .frame(width: size.width, height: size.height)
        .foregroundStyle(Self.ink)
        .environment(\.colorScheme, .dark)
    }

    private var header: some View {
        HStack(spacing: 14) {
            if let logo = StudioBrand.logo {
                Image(nsImage: logo).renderingMode(.template).resizable().interpolation(.high)
                    .frame(width: 34, height: 34).foregroundStyle(Self.ink)
            }
            Text("Trellis").font(font(26, .semibold)).tracking(-0.5)
            Text(card.entries.count == 1 ? "LOCAL BENCHMARK" : "LOCAL COMPARISON")
                .font(font(13, .semibold)).tracking(2.2).foregroundStyle(Self.quiet).padding(.leading, 8)
            Spacer()
            Text("EXL3 · Apple silicon").font(font(14)).foregroundStyle(Self.quiet)
        }
    }

    private func title(_ entry: BenchmarkCard.Entry, size: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(entry.model).font(font(size)).tracking(-0.8).lineLimit(1).minimumScaleFactor(0.6)
            let line = [BenchmarkCard.bits(entry.bits), entry.detail].compactMap { $0 }.joined(separator: " · ")
            Text(line.isEmpty ? BenchmarkCard.missing : line).font(font(17)).foregroundStyle(Self.quiet)
        }
    }

    private func decode(_ entry: BenchmarkCard.Entry, size: CGFloat) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            // A missing figure is a plain dash, not a giant bar.
            Text(BenchmarkCard.speed(entry.decodeTps))
                .font(font(entry.decodeTps == nil ? size * 0.45 : size, .semibold)).tracking(-size * 0.03)
                .foregroundStyle(entry.decodeTps == nil ? Self.quiet : Self.iris)
            VStack(alignment: .leading, spacing: 2) {
                Text("tok/s").font(font(size * 0.22, .medium))
                Text("decode").font(font(size * 0.18)).foregroundStyle(Self.quiet)
            }
        }
    }

    private func metrics(_ entry: BenchmarkCard.Entry) -> [(String, String)] {
        [("Prefill", BenchmarkCard.speed(entry.prefillTps) + (entry.prefillTps == nil ? "" : " tok/s")),
         ("First token", BenchmarkCard.duration(entry.firstTokenSeconds)),
         ("Prompt", BenchmarkCard.tokens(entry.promptTokens) + (entry.promptTokens == nil ? "" : " tok")),
         ("Output", BenchmarkCard.tokens(entry.outputTokens) + (entry.outputTokens == nil ? "" : " tok")),
         ("Drafter", BenchmarkCard.drafterText(entry))]
    }

    private func metric(_ label: String, _ value: String, size: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label.uppercased()).font(font(11.5, .semibold)).tracking(1.4).foregroundStyle(Self.quiet)
            Text(value).font(font(size, .medium)).lineLimit(1).minimumScaleFactor(0.6)
                .foregroundStyle(value == BenchmarkCard.missing ? Self.quiet : Self.ink)
        }
    }

    private func single(_ entry: BenchmarkCard.Entry) -> some View {
        VStack(alignment: .leading, spacing: 26) {
            title(entry, size: 44)
            decode(entry, size: 124)
            HStack(alignment: .top, spacing: 0) {
                ForEach(Array(metrics(entry).enumerated()), id: \.offset) { _, item in
                    metric(item.0, item.1, size: 24).frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding(.vertical, 16).padding(.horizontal, 20)
            .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay { RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Self.edge, lineWidth: 1) }
        }
    }

    private var pair: some View {
        HStack(alignment: .top, spacing: 28) {
            ForEach(Array(card.entries.prefix(2).enumerated()), id: \.offset) { _, entry in
                VStack(alignment: .leading, spacing: 18) {
                    title(entry, size: 30)
                    decode(entry, size: 84)
                    LazyVGrid(columns: [GridItem(.flexible(), alignment: .leading), GridItem(.flexible(), alignment: .leading)],
                              alignment: .leading, spacing: 14) {
                        ForEach(Array(metrics(entry).enumerated()), id: \.offset) { _, item in
                            metric(item.0, item.1, size: 20)
                        }
                    }
                }
                .padding(22)
                .frame(maxWidth: .infinity, alignment: .topLeading)
                .background(Color.white.opacity(0.035), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay { RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Self.edge, lineWidth: 1) }
            }
        }
    }

    private var footer: some View {
        VStack(spacing: 14) {
            Rectangle().fill(Self.edge).frame(height: 1)
            HStack(spacing: 22) {
                Label(card.hardwareText, systemImage: "laptopcomputer")
                Label(card.engineText, systemImage: "cpu")
                Spacer()
                Text(BenchmarkCard.projectURL).foregroundStyle(Self.iris)
            }
            .font(font(15, .medium))
            .labelStyle(BenchmarkCardLabelStyle())
        }
    }
}

private struct BenchmarkCardLabelStyle: LabelStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 8) {
            configuration.icon.foregroundStyle(Color(.sRGB, white: 232 / 255).opacity(0.58))
            configuration.title
        }
    }
}

/// Preview of the card with Copy, Save and Share. The PNG is made once when the sheet opens.
struct BenchmarkCardSheet: View {
    let card: BenchmarkCard
    @Environment(\.dismiss) private var dismiss
    @State private var png: Data?
    @State private var shareURL: URL?
    @State private var status: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Text(L("Carte de benchmark", "Benchmark card")).font(StudioFonts.ui(17, weight: .semibold))
                Spacer()
                Button(L("Fermer", "Close")) { dismiss() }.buttonStyle(.studio(.quiet, height: 26))
                    .keyboardShortcut(.cancelAction)
            }
            Group {
                if let png, let image = NSImage(data: png) {
                    Image(nsImage: image).resizable().aspectRatio(BenchmarkCard.size, contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .accessibilityLabel(L("Aperçu de la carte de benchmark", "Benchmark card preview"))
                } else {
                    RoundedRectangle(cornerRadius: 10, style: .continuous).fill(StudioTheme.contrast.opacity(0.05))
                        .aspectRatio(BenchmarkCard.size, contentMode: .fit)
                        .overlay { ProgressView().controlSize(.small) }
                }
            }
            .frame(width: 600)
            Text(L("Seulement les mesures du Lab, le modèle et ce Mac : ni le prompt, ni la réponse, ni aucun chemin de fichier.",
                   "Only the Lab’s measurements, the model and this Mac: no prompt, no answer, no file path."))
                .font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.quiet)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 10) {
                Button(action: copy) { Label(L("Copier l’image", "Copy image"), systemImage: "doc.on.doc") }
                    .buttonStyle(.studio).accessibilityIdentifier("benchmarkCard.copy")
                Button(action: save) { Label(L("Enregistrer…", "Save…"), systemImage: "square.and.arrow.down") }
                    .buttonStyle(.studio).accessibilityIdentifier("benchmarkCard.save")
                if let shareURL, let png, let image = NSImage(data: png) {
                    ShareLink(item: shareURL, preview: SharePreview("Trellis benchmark", image: Image(nsImage: image))) {
                        Label(L("Partager…", "Share…"), systemImage: "square.and.arrow.up")
                    }
                    .buttonStyle(.studio(.primary)).accessibilityIdentifier("benchmarkCard.share")
                }
                Spacer()
                if let status { Text(status).font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.secondary) }
            }
            .disabled(png == nil)
        }
        .padding(22)
        .task { render() }
        .onDisappear { if let shareURL { try? FileManager.default.removeItem(at: shareURL.deletingLastPathComponent()) } }
    }

    private func render() {
        guard png == nil, let data = card.png() else {
            if png == nil { status = L("Impossible de créer l’image.", "Could not create the image.") }
            return
        }
        png = data
        // Share sends a real PNG file, kept in a private temporary folder until the sheet closes.
        let folder = FileManager.default.temporaryDirectory.appending(path: "mlxl3-card-\(UUID().uuidString)", directoryHint: .isDirectory)
        let url = folder.appending(path: card.fileName)
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try data.write(to: url, options: .atomic)
            shareURL = url
        } catch { shareURL = nil }
    }

    private func copy() {
        guard let png else { return }
        let item = NSPasteboardItem()
        item.setData(png, forType: .png)
        if let tiff = NSImage(data: png)?.tiffRepresentation { item.setData(tiff, forType: .tiff) }
        NSPasteboard.general.clearContents()
        status = NSPasteboard.general.writeObjects([item]) ? L("Image copiée.", "Image copied.") : L("Copie impossible.", "Could not copy.")
    }

    private func save() {
        guard let png else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = card.fileName
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try png.write(to: url, options: .atomic)
            status = L("Image enregistrée.", "Image saved.")
        } catch { status = error.localizedDescription }
    }
}
