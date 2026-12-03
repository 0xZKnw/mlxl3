import SwiftUI

struct LabComparisonDraft {
    var left = ""
    var right = ""
    var prompt = ""
    var budget = LabComparison.noOutputLimit
    var compareThinking = false
    var leftTarget: AgentThinkingTarget = .brief
    var rightTarget: AgentThinkingTarget = .extended
}

// The Hub appends eight hex digits to installation names. Keep the full name when two
// registered installations would otherwise have the same label.
private func comparisonLabel(_ name: String, among names: [String]) -> String {
    func short(_ text: String) -> String {
        guard let dash = text.lastIndex(of: "-") else { return text }
        let suffix = text[text.index(after: dash)...]
        guard suffix.count == 8, suffix.allSatisfy({ $0.isHexDigit }) else { return text }
        return String(text[..<dash])
    }
    let label = short(name)
    return names.contains(where: { $0 != name && short($0) == label }) ? name : label
}

struct LabComparisonView: View {
    @EnvironmentObject private var studio: StudioModel
    @ObservedObject var comparison: LabComparison
    @Binding var draft: LabComparisonDraft
    let width: CGFloat
    @State private var editing = false
    @State private var showingFullPrompt = false
    @State private var showingSites = false
    @State private var benchmarkCard: BenchmarkCard?
    @State private var thinkingSupported = false
    @FocusState private var writingPrompt: Bool

    private var models: [LocalModel] { studio.comparisonModels }
    private var firstModel: LocalModel? { models.first { $0.name == draft.left } }
    private var needsSetup: Bool { comparison.runs.isEmpty || editing }
    private var singleModelComparison: Bool { draft.compareThinking || models.count == 1 }
    private var canStart: Bool {
        guard !comparison.isRunning, studio.comparisonUnavailability == nil,
              firstModel != nil,
              LabComparison.validPrompt(draft.prompt) else { return false }
        if singleModelComparison {
            return draft.leftTarget != draft.rightTarget && thinkingSupported
        }
        return draft.left != draft.right && models.contains { $0.name == draft.right }
    }

    private var sites: [LabSiteComparisonView.Page] {
        let names = comparison.runs.map(\.model.name)
        return comparison.runs.compactMap { run in
            guard let source = run.htmlDocument else { return nil }
            return .init(id: run.id, title: comparisonLabel(run.model.name, among: names), source: source)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            if needsSetup {
                if models.isEmpty {
                    StudioEmptyState(
                        icon: "rectangle.split.2x1",
                        title: L("Installe un modèle de texte pour comparer.", "Install a text model to compare."),
                        detail: L("Compare deux modèles compatibles ou deux cibles de réflexion du même modèle.",
                                  "Compare two compatible models or two thinking targets on the same model.")
                    ) {
                        Button(action: studio.openModelManager) {
                            Label(L("Ouvrir les modèles", "Open Models"), systemImage: "square.stack")
                        }.buttonStyle(.studio(.primary))
                    }
                    .studioCard(padding: 0)
                    .accessibilityIdentifier("lab.compare.empty")
                } else {
                    setup
                }
            } else {
                submittedPrompt
            }

            if !comparison.runs.isEmpty && !editing {
                let layout = width >= 600 ? AnyLayout(HStackLayout(alignment: .top, spacing: 12))
                    : AnyLayout(VStackLayout(alignment: .leading, spacing: 12))
                layout {
                    ForEach(comparison.runs) { run in
                        let model = comparisonLabel(run.model.name, among: comparison.runs.map { $0.model.name })
                        let title = run.target.map { "\(model) · \($0.title)" } ?? model
                        LabComparisonAnswer(run: run, title: title)
                            .frame(maxWidth: .infinity, alignment: .topLeading)
                    }
                }
            }
        }
        .sheet(isPresented: $showingSites) {
            LabSiteComparisonView(pages: sites)
        }
        .onChange(of: models.map(\.name), initial: true) { _, names in
            if draft.left.isEmpty && draft.right.isEmpty, let first = comparison.runs.first,
               let last = comparison.runs.last {
                draft.left = first.model.name
                draft.right = last.model.name
                draft.prompt = comparison.prompt
                if let leftTarget = first.target, let rightTarget = last.target {
                    draft.compareThinking = true
                    draft.leftTarget = leftTarget
                    draft.rightTarget = rightTarget
                } else {
                    draft.budget = comparison.budget
                }
            }
            if !names.contains(draft.left) {
                draft.left = names.first(where: { $0 != draft.right }) ?? names.first ?? ""
            }
            if !names.contains(draft.right) || draft.left == draft.right {
                draft.right = names.first(where: { $0 != draft.left }) ?? ""
            }
        }
        .onChange(of: firstModel?.path, initial: true) { _, path in
            thinkingSupported = path.flatMap { ReasoningSupport.detect(modelPath: $0) } != nil
        }
    }

    private var setup: some View {
        VStack(alignment: .leading, spacing: 14) {
            let pair = width >= 520 ? AnyLayout(HStackLayout(spacing: 12)) : AnyLayout(VStackLayout(spacing: 10))
            if models.count >= 2 {
                Picker(L("Comparer", "Compare"), selection: $draft.compareThinking) {
                    Text(L("Deux modèles", "Two models")).tag(false)
                    Text(L("Deux cibles de réflexion", "Two thinking targets")).tag(true)
                }.pickerStyle(.segmented).labelsHidden()
            }
            if singleModelComparison {
                modelMenu(first: true)
                pair {
                    targetPicker(first: true)
                    targetPicker(first: false)
                }
            } else {
                pair {
                    modelMenu(first: true)
                    modelMenu(first: false)
                }
            }
            VStack(alignment: .leading, spacing: 9) {
                HStack {
                    StudioSectionTitle(title: L("Prompt commun", "Shared prompt"))
                    Spacer()
                    if draft.prompt.isEmpty {
                        Button(L("Essayer un exemple", "Try an example")) {
                            draft.prompt = L("Explique pourquoi la Lune présente toujours la même face à la Terre, en trois phrases.",
                                             "In three sentences, explain why the Moon always shows the same face to Earth.")
                        }.buttonStyle(.studio(.quiet, height: 24))
                    }
                }
                TextField(L("Saisis une question commune…", "Enter a shared question…"),
                          text: $draft.prompt, axis: .vertical)
                    .font(StudioFonts.ui(14)).textFieldStyle(.plain).lineLimit(3...8)
                    .focused($writingPrompt)
                    .accessibilityLabel(L("Prompt commun", "Shared prompt"))
                    .accessibilityIdentifier("lab.compare.prompt")
            }
            .padding(14)
            .background(StudioTheme.composer.opacity(0.9), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(writingPrompt ? StudioTheme.contrast.opacity(0.22) : StudioTheme.edge, lineWidth: writingPrompt ? 1 : 0.5)
                    .allowsHitTesting(false)
            }

            if singleModelComparison {
                startButton
                if !thinkingSupported {
                    StudioNotice(text: L("Choisis un modèle avec un réglage de réflexion.",
                                         "Choose a model with a thinking control."))
                }
            } else {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 14) { budgetPicker; Spacer(minLength: 12); startButton }
                    VStack(alignment: .leading, spacing: 12) { budgetPicker; startButton }
                }
            }
            Text(singleModelComparison
                ? L("Deux réponses sans outils, avec l’effort par défaut. Le prompt et la limite de sortie de 16 384 tokens laissent plus ou moins de place à chaque cible.",
                    "Two tool-free responses at the default effort. The prompt and the 16,384-token output limit determine how much room each target gets.")
                : L("Les modèles répondent l’un après l’autre.", "The models run one at a time."))
                .font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.quiet)
            if draft.prompt.utf8.count > 65_536 {
                StudioNotice(kind: .error, text: L("Le prompt dépasse la limite de 64 Kio.", "The prompt exceeds the 64 KiB limit."))
            }
            if let reason = studio.comparisonUnavailability {
                StudioNotice(text: reason)
            }
            if editing && !comparison.runs.isEmpty {
                Button(L("Revenir aux réponses", "Back to answers")) { editing = false }
                    .buttonStyle(.studio)
            }
        }
    }

    private func modelMenu(first: Bool) -> some View {
        let selected = first ? draft.left : draft.right
        let label = singleModelComparison ? L("Modèle", "Model")
            : first ? L("Premier modèle", "First model") : L("Second modèle", "Second model")
        return Menu {
            ForEach(models) { model in
                Button {
                    if first {
                        if !singleModelComparison && draft.right == model.name { draft.right = draft.left }
                        draft.left = model.name
                    } else {
                        if draft.left == model.name { draft.left = draft.right }
                        draft.right = model.name
                    }
                } label: {
                    if selected == model.name { Label(model.name, systemImage: "checkmark") }
                    else { Text(model.name) }
                }
            }
        } label: {
            HStack(spacing: 12) {
                Image(systemName: first ? "rectangle.lefthalf.inset.filled" : "rectangle.righthalf.inset.filled")
                    .font(StudioFonts.ui(17)).foregroundStyle(StudioTheme.secondary)
                VStack(alignment: .leading, spacing: 3) {
                    Text(label).font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.secondary)
                    Text(comparisonLabel(selected, among: models.map(\.name))).font(StudioFonts.ui(13.5, weight: .medium))
                        .foregroundStyle(StudioTheme.ink).lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 3)
                Image(systemName: "chevron.up.chevron.down").font(StudioFonts.ui(9, weight: .semibold))
                    .foregroundStyle(StudioTheme.quiet)
            }.padding(.horizontal, 13).frame(height: 54).frame(maxWidth: .infinity, alignment: .leading)
                .background(StudioTheme.panel, in: RoundedRectangle(cornerRadius: StudioPageMetrics.card, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: StudioPageMetrics.card, style: .continuous)
                        .strokeBorder(StudioTheme.edge.opacity(0.7), lineWidth: 0.5).allowsHitTesting(false)
                }
                .contentShape(Rectangle())
        }
        .menuStyle(.button).menuIndicator(.hidden).buttonStyle(StudioRowStyle(radius: StudioPageMetrics.card))
        .frame(maxWidth: .infinity, alignment: .leading)
        .help(selected).accessibilityLabel(label).accessibilityValue(selected)
        .accessibilityIdentifier(first ? "lab.compare.left" : "lab.compare.right")
    }

    private func targetPicker(first: Bool) -> some View {
        Picker(first ? L("Première cible", "First target") : L("Seconde cible", "Second target"),
               selection: first ? $draft.leftTarget : $draft.rightTarget) {
            ForEach(AgentThinkingTarget.allCases) { target in
                Text(target.title).tag(target)
            }
        }
        .accessibilityIdentifier(first ? "lab.compare.left-target" : "lab.compare.right-target")
    }

    private var budgetPicker: some View {
        HStack(spacing: 6) {
            Text(L("Limite de sortie", "Output limit")).foregroundStyle(StudioTheme.secondary)
            Picker(L("Limite de sortie", "Output limit"), selection: $draft.budget) {
                Text(L("Sans limite de sortie", "No output limit")).tag(LabComparison.noOutputLimit)
                ForEach([128, 256, 512, 1024, 2048, 4096], id: \.self) { Text("\($0) tokens").tag($0) }
            }.labelsHidden().fixedSize()
        }
        .help(L("Sans plafond, chaque modèle peut utiliser le reste de son contexte. Un plafond inclut la réflexion.",
                "With no output limit, each model can use its remaining context. A fixed limit includes thinking."))
    }

    private var startButton: some View {
        Button {
            writingPrompt = false
            if singleModelComparison {
                studio.startLabComparison(left: draft.left, right: draft.left, prompt: draft.prompt,
                                          budget: LabComparison.thinkingOutputLimit,
                                          thinkingTargets: (draft.leftTarget, draft.rightTarget))
            } else {
                studio.startLabComparison(left: draft.left, right: draft.right, prompt: draft.prompt, budget: draft.budget)
            }
            if comparison.isRunning {
                editing = false
                showingFullPrompt = false
            }
        } label: {
            Label(L("Comparer", "Compare"), systemImage: "play.fill")
        }
        .buttonStyle(.studio(.primary, height: 34)).disabled(!canStart)
        .help(L("Comparer · ⌘↩", "Compare · ⌘↩"))
        .keyboardShortcut(.return, modifiers: [.command])
        .accessibilityIdentifier("lab.compare.start")
    }

    private var submittedPrompt: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                StudioSectionTitle(title: L("Prompt commun", "Shared prompt"), icon: "text.quote")
                Spacer()
                if comparison.isRunning {
                    Button(L("Arrêter", "Stop")) { comparison.cancel() }.buttonStyle(.studio(.secondary, height: 26))
                        .accessibilityIdentifier("lab.compare.stop")
                } else {
                    if let card = BenchmarkCard.comparison(comparison.runs) {
                        Button { benchmarkCard = card } label: {
                            Label(L("Carte de benchmark", "Benchmark card"), systemImage: "photo.on.rectangle")
                        }
                        .buttonStyle(.studio(.secondary, height: 26))
                        .help(L("Créer une image à partager avec les mesures de cette comparaison.",
                                "Make a shareable image of this comparison’s measurements."))
                        .accessibilityIdentifier("lab.compare.card")
                    }
                    Button(L("Modifier", "Edit")) { editing = true }.buttonStyle(.studio(.secondary, height: 26))
                        .accessibilityIdentifier("lab.compare.edit")
                }
            }
            let prompt = comparison.prompt
            let needsDisclosure = prompt.count > 220 || prompt.prefix(220).filter(\.isNewline).count > 2
            Text(prompt).font(StudioFonts.ui(13.5)).textSelection(.enabled)
                .lineLimit(needsDisclosure && !showingFullPrompt ? 3 : nil)
            if needsDisclosure {
                Button(showingFullPrompt ? L("Réduire le prompt", "Collapse prompt") : L("Voir le prompt entier", "Show full prompt")) {
                    showingFullPrompt.toggle()
                }.buttonStyle(.studio(.quiet, height: 24))
            }
            Text(comparison.budget == LabComparison.noOutputLimit
                ? L("Jusqu’à la fin de la réponse ou du contexte", "Until the answer ends or the context fills")
                : L("Jusqu’à \(comparison.budget) tokens par réponse", "Up to \(comparison.budget) tokens per response"))
                .font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.quiet)
            if !comparison.isRunning && sites.count == 2 {
                Button { showingSites = true } label: {
                    Label(L("Comparer les sites", "Compare sites"), systemImage: "rectangle.split.2x1")
                }
                .buttonStyle(.studio(.secondary, height: 30))
                .accessibilityIdentifier("lab.compare.sites")
            }
        }
        .studioCard(padding: 16)
        .accessibilityIdentifier("lab.compare.submitted")
        .sheet(item: $benchmarkCard) { BenchmarkCardSheet(card: $0) }
    }
}

private struct LabSiteComparisonView: View {
    struct Page: Identifiable {
        let id: UUID
        let title: String
        let source: String
    }

    private enum Viewport: Hashable {
        case desktop, mobile
        var width: CGFloat { self == .desktop ? 1_280 : 390 }
    }

    let pages: [Page]
    @State private var viewport: Viewport = .desktop
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                StudioSectionTitle(title: L("Comparer les sites", "Compare sites"))
                Spacer()
                Picker(L("Format d’aperçu", "Preview size"), selection: $viewport) {
                    Text(L("Bureau", "Desktop")).tag(Viewport.desktop)
                    Text(L("Mobile", "Mobile")).tag(Viewport.mobile)
                }
                .pickerStyle(.segmented).labelsHidden().fixedSize()
                .accessibilityIdentifier("lab.compare.viewport")
                Button(L("Fermer", "Close")) { dismiss() }
                    .buttonStyle(.studio(.secondary, height: 28))
                    .keyboardShortcut(.cancelAction)
            }
            HStack(alignment: .top, spacing: 16) {
                ForEach(pages) { page in
                    VStack(alignment: .leading, spacing: 8) {
                        Text(page.title).font(StudioFonts.ui(13, weight: .semibold)).lineLimit(1).help(page.title)
                        GeometryReader { surface in
                            InlineHTMLPreview(
                                source: page.source,
                                pageZoom: max(1, surface.size.width) / viewport.width
                            )
                        }
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                    }
                    .frame(maxWidth: viewport == .mobile ? viewport.width : .infinity)
                    .frame(maxWidth: .infinity)
                }
            }
        }
        .padding(20)
        .frame(minWidth: 760, idealWidth: 1_100, minHeight: 500, idealHeight: 670)
    }
}

private struct LabComparisonAnswer: View {
    let run: LabComparison.Run
    let title: String
    @Environment(\.locale) private var locale

    private var status: String {
        switch run.phase {
        case .waiting: L("En attente", "Waiting")
        case .loading: L("Chargement du modèle…", "Loading model…")
        case .generating: run.isThinking ? L("Réflexion…", "Thinking…") : L("Génération…", "Generating…")
        case .complete: L("Terminée", "Complete")
        case .failed: L("Échec", "Failed")
        case .cancelled: L("Arrêtée", "Stopped")
        }
    }

    private var stopReason: String? {
        switch run.stopReason {
        case .eos: L("Fin naturelle", "Natural end")
        case .outputLimit: L("Plafond atteint", "Output limit")
        case .contextFull: L("Contexte plein", "Context full")
        case .stopped: L("Arrêt manuel", "Stopped manually")
        case .skipped: L("Non démarré", "Not started")
        case .timedOut: L("Délai dépassé", "Timed out")
        case .interrupted: L("Moteur interrompu", "Engine interrupted")
        case .error: L("Erreur", "Error")
        case .unknown: L("Non renseignée", "Not reported")
        case nil: nil
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(title).font(StudioFonts.ui(15, weight: .semibold))
                    .lineLimit(2).help(run.model.name).accessibilityAddTraits(.isHeader)
                Spacer(minLength: 6)
                if run.phase != .complete {
                    StudioStatusPill(text: status,
                                     color: run.phase == .failed ? StudioTheme.failure : StudioTheme.quiet,
                                     busy: run.phase == .loading || run.phase == .generating)
                }
            }
            HStack(alignment: .top, spacing: 12) {
                reading(L("Premier texte", "First text"), value: run.firstTextSeconds.map(duration))
                    .help(L("Délai jusqu’au premier texte visible, après le chargement du modèle.",
                            "Time to the first visible answer text after the model has loaded."))
                reading(L("Décodage", "Decode"), value: run.decodeTps.map { number($0, precision: 1) + " tok/s" },
                        color: LabWorkspaceView.outputColor)
            }
            HStack(alignment: .top, spacing: 12) {
                reading(L("Temps total", "Total time"), value: run.totalSeconds.map(duration))
                    .help(L("Du début du chargement à la fin de ce passage.",
                            "From the start of model loading to the end of this run."))
                reading(L("Tokens", "Tokens"), value: run.generatedTokens?.formatted(.number.locale(locale)))
                    .help(L("Tokens générés selon le moteur, réflexion incluse.",
                            "Generated tokens reported by the engine, including thinking."))
                reading(L("Raison de fin", "Stop reason"), value: stopReason)
            }
            Rectangle().fill(StudioTheme.edge).frame(height: 0.5).accessibilityHidden(true)
            if !run.answer.isEmpty {
                MarkdownResponseView(run.answer, streaming: run.phase == .generating, htmlPreviewEnabled: false)
                    .equatable().frame(maxWidth: .infinity, alignment: .leading)
            }
            if let error = run.error {
                StudioNotice(kind: .error, text: error)
            }
            if run.targetReducedByContext {
                StudioNotice(text: L("Le contexte restant a réduit cette cible de réflexion.",
                                     "The remaining context reduced this thinking target."))
            }
            if run.phase == .complete && run.answer.isEmpty {
                StudioNotice(text: L("Le modèle a atteint la limite avant de répondre. Essaie un budget plus élevé.",
                                     "The model reached the limit before answering. Try a larger output budget."))
            }
        }
        .studioCard(padding: 16)
    }

    private func reading(_ title: String, value: String?, color: Color = StudioTheme.ink) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(StudioFonts.ui(12, weight: .medium)).foregroundStyle(StudioTheme.secondary)
            Text(value ?? "—").font(StudioFonts.ui(17, weight: .semibold)).monospacedDigit()
                .foregroundStyle(value == nil ? StudioTheme.secondary : color)
        }.frame(maxWidth: .infinity, alignment: .leading).accessibilityElement(children: .combine)
    }

    private func duration(_ seconds: Double) -> String {
        seconds < 1 ? number(seconds * 1_000, precision: 0) + " ms" : number(seconds, precision: 2) + " s"
    }

    private func number(_ value: Double, precision: Int) -> String {
        value.formatted(.number.locale(locale).precision(.fractionLength(0...precision)))
    }
}
