import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Sidebar block of the Images › SVG page: model installation and decoding style.
struct SVGVectorizeSettings: View {
    @ObservedObject var vectorizer: SVGVectorizer

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 8) {
                Text(L("Modèle", "Model")).font(StudioFonts.mono(12.5, weight: .semibold)).foregroundStyle(StudioTheme.secondary)
                Text("Unlimited-SVG · EXL3 8 bpw").font(StudioFonts.mono(12.5))
                installation
            }
            Rectangle().fill(StudioTheme.edge).frame(height: 0.5).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 8) {
                Text(L("Style d’image", "Image style")).font(StudioFonts.mono(12.5, weight: .semibold))
                    .foregroundStyle(StudioTheme.secondary)
                Picker(L("Style d’image", "Image style"), selection: $vectorizer.style) {
                    ForEach(SVGStyle.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented).labelsHidden().disabled(vectorizer.running)
                .accessibilityIdentifier("svg.style")
                Text(vectorizer.style == .photo
                     ? L("Échantillonnage à 0,6 : plus fidèle sur les photos.", "Sampling at 0.6: better on photos.")
                     : L("Décodage glouton : icônes, logos, illustrations, graphiques.",
                         "Greedy decoding: icons, logos, illustrations, charts."))
                    .font(StudioFonts.mono(11.5)).foregroundStyle(StudioTheme.quiet).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    @ViewBuilder private var installation: some View {
        switch vectorizer.availability {
        case .checking:
            Text(L("Recherche sur ce Mac…", "Checking this Mac…")).font(StudioFonts.mono(10)).foregroundStyle(StudioTheme.secondary)
        case let .installed(url):
            Label(L("Installé sur ce Mac", "Installed on this Mac"), systemImage: "checkmark.circle.fill")
                .font(StudioFonts.mono(12, weight: .medium)).foregroundStyle(StudioTheme.success)
                .help(url.path).accessibilityIdentifier("svg.installed")
        case let .downloading(completed, total):
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text(L("Téléchargement", "Downloading"))
                    Spacer()
                    Button(L("Annuler", "Cancel"), action: vectorizer.cancelDownload)
                        .buttonStyle(.plain).foregroundStyle(StudioTheme.accent)
                }
                ProgressView(value: Double(completed), total: Double(max(1, total))).tint(StudioTheme.accent)
                Text(ByteCountFormatter.string(fromByteCount: completed, countStyle: .file) + " / "
                     + ByteCountFormatter.string(fromByteCount: total, countStyle: .file)).monospacedDigit()
            }
            .font(StudioFonts.mono(10)).foregroundStyle(StudioTheme.secondary)
        case .missing:
            downloadButton(L("Télécharger", "Download"))
        case let .failed(message):
            Text(message).font(StudioFonts.mono(10)).foregroundStyle(StudioTheme.warning).textSelection(.enabled)
            downloadButton(L("Réessayer", "Retry"))
        }
    }

    private func downloadButton(_ title: String) -> some View {
        Button(action: vectorizer.download) {
            Label(title + " · " + ByteCountFormatter.string(fromByteCount: SVGModelPackage.totalBytes, countStyle: .file),
                  systemImage: "arrow.down.circle")
        }
        .buttonStyle(.studio(.primary)).disabled(vectorizer.running)
        .accessibilityIdentifier("svg.download")
    }
}

/// Main pane of the Images › SVG page: source image, live code, rendered SVG and export.
struct SVGVectorizePane: View {
    @ObservedObject var vectorizer: SVGVectorizer
    var selectDestination: @MainActor (NSSavePanel) -> URL? = selectImageSaveDestination
    @State private var dropTargeted = false
    @State private var showsCode = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            StudioPageHeader(title: L("Image vers SVG", "Image to SVG"),
                             detail: L("Unlimited-SVG vectorise une image en SVG éditable, entièrement sur ce Mac.",
                                       "Unlimited-SVG turns an image into editable SVG, entirely on this Mac."))
            HStack(spacing: 12) {
                panel(title: L("Image source", "Source image")) { sourceContent }
                panel(title: showsCode ? L("Code SVG", "SVG code") : L("Résultat SVG", "SVG result"),
                      trailing: { resultActions }) { resultContent }
            }
            .frame(maxHeight: .infinity)
            composer
        }
        .padding(.horizontal, 32).padding(.top, 40).padding(.bottom, 24)
        .frame(maxWidth: 1100)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .contentShape(Rectangle())
        .dropDestination(for: URL.self) { urls, _ in
            accept(urls)
        } isTargeted: { dropTargeted = $0 && !vectorizer.running }
        .task { await vectorizer.refresh() }
    }

    @discardableResult
    func accept(_ urls: [URL]) -> Bool {
        guard !vectorizer.running, urls.count == 1, let url = urls.first, url.isFileURL,
              let type = UTType(filenameExtension: url.pathExtension), type.conforms(to: .image) else { return false }
        vectorizer.choose(url)
        return true
    }

    private func panel<Content: View, Trailing: View>(title: String, @ViewBuilder trailing: () -> Trailing = { EmptyView() },
                                                      @ViewBuilder content: () -> Content) -> some View {
        VStack(spacing: 10) {
            HStack {
                Text(title).font(StudioFonts.mono(12.5, weight: .medium)).foregroundStyle(StudioTheme.secondary)
                Spacer()
                trailing()
            }
            .frame(height: 26)
            ZStack { content() }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(StudioTheme.panel)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(dropTargeted ? StudioTheme.accent : StudioTheme.edge.opacity(0.7),
                                      lineWidth: dropTargeted ? 1.5 : 0.5)
                        .allowsHitTesting(false)
                }
        }
    }

    @ViewBuilder private var sourceContent: some View {
        if let image = vectorizer.sourcePreview {
            Image(nsImage: image).resizable().interpolation(.high).scaledToFit().padding(12)
                .accessibilityLabel(L("Image source", "Source image"))
        } else {
            VStack(spacing: 10) {
                Image(systemName: "photo.badge.plus").font(StudioFonts.mono(26)).foregroundStyle(StudioTheme.quiet)
                Text(L("Glisse une image ici", "Drop an image here")).font(StudioFonts.mono(12.5)).foregroundStyle(StudioTheme.secondary)
            }
        }
    }

    @ViewBuilder private var resultContent: some View {
        if vectorizer.running {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(vectorizer.status).foregroundStyle(StudioTheme.secondary)
                    Spacer()
                    if vectorizer.generatedTokens > 0 {
                        Text(L("\(vectorizer.generatedTokens) tokens", "\(vectorizer.generatedTokens) tokens"))
                            .monospacedDigit().foregroundStyle(StudioTheme.quiet)
                    }
                }
                .font(StudioFonts.mono(12.5))
                // Before the first shape (the model writes its <defs> first) the code being written is shown.
                if showsCode || (vectorizer.livePreview == nil && !vectorizer.liveText.isEmpty) {
                    ScrollView {
                        Text(String(vectorizer.liveText.suffix(6000)))
                            .font(StudioFonts.mono(11)).foregroundStyle(StudioTheme.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled)
                    }
                    .defaultScrollAnchor(.bottom)
                    .accessibilityIdentifier("svg.liveCode")
                } else if let image = vectorizer.livePreview {
                    // Redrawn each time the model completes a tag.
                    Image(nsImage: image).resizable().interpolation(.high).scaledToFit()
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .accessibilityLabel(L("SVG en cours d’écriture", "SVG being written"))
                        .accessibilityIdentifier("svg.livePreview")
                } else {
                    Image(systemName: "scribble.variable").font(StudioFonts.mono(26)).foregroundStyle(StudioTheme.quiet)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .padding(14)
        } else if let result = vectorizer.result {
            if showsCode {
                ScrollView {
                    Text(result.svg).font(StudioFonts.mono(11))
                        .frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled).padding(14)
                }
            } else if let image = vectorizer.resultPreview {
                Image(nsImage: image).resizable().interpolation(.high).scaledToFit().padding(12)
                    .accessibilityLabel(L("Rendu du SVG", "Rendered SVG"))
            } else {
                Text(L("Aperçu indisponible : affiche le code.", "Preview unavailable: show the code."))
                    .font(StudioFonts.mono(12.5)).foregroundStyle(StudioTheme.secondary)
            }
        } else {
            Image(systemName: "scribble.variable").font(StudioFonts.mono(26)).foregroundStyle(StudioTheme.quiet)
        }
    }

    @ViewBuilder private var resultActions: some View {
        HStack(spacing: 6) {
            if vectorizer.running || vectorizer.result != nil {
                Button { showsCode.toggle() } label: {
                    Label(showsCode ? L("Aperçu", "Preview") : L("Code", "Code"),
                          systemImage: showsCode ? "eye" : "chevron.left.forwardslash.chevron.right")
                }
                .buttonStyle(.studio(.secondary, height: 26)).accessibilityIdentifier("svg.toggleCode")
            }
            if let result = vectorizer.result, !vectorizer.running {
                Button(action: vectorizer.copyCode) { Label(L("Copier", "Copy"), systemImage: "doc.on.doc") }
                    .buttonStyle(.studio(.secondary, height: 26)).accessibilityIdentifier("svg.copy")
                Button { vectorizer.save(select: selectDestination) } label: {
                    Label(L("Enregistrer…", "Save…"), systemImage: "square.and.arrow.down")
                }
                .buttonStyle(.studio(.secondary, height: 26)).accessibilityIdentifier("svg.save")
                .help(result.filename)
            }
        }
    }

    private var composer: some View {
        HStack(spacing: 12) {
            Button(vectorizer.source == nil ? L("Choisir une image…", "Choose an image…") : L("Remplacer…", "Replace…"),
                   action: chooseImage)
                .buttonStyle(.studio(.secondary)).disabled(vectorizer.running)
                .accessibilityIdentifier("svg.choose")
            VStack(alignment: .leading, spacing: 2) {
                if let error = vectorizer.error {
                    Text(error).foregroundStyle(StudioTheme.failure).textSelection(.enabled).lineLimit(3).help(error)
                } else if let result = vectorizer.result, !vectorizer.running {
                    Text(summary(result)).foregroundStyle(StudioTheme.secondary).monospacedDigit()
                } else {
                    Text(vectorizer.source?.lastPathComponent ?? L("PNG, JPEG, HEIC… Une image par conversion.",
                                                                  "PNG, JPEG, HEIC… One image per conversion."))
                        .foregroundStyle(StudioTheme.quiet).lineLimit(1).truncationMode(.middle)
                }
            }
            .font(StudioFonts.mono(12.5))
            Spacer()
            if vectorizer.running {
                Button(L("Annuler", "Cancel"), action: vectorizer.cancel).buttonStyle(.studio)
                    .accessibilityIdentifier("svg.cancel")
            } else {
                Button(action: vectorizer.run) {
                    Label(L("Vectoriser", "Vectorize"), systemImage: "scribble.variable")
                }
                .buttonStyle(.studio(.primary)).keyboardShortcut(.return, modifiers: .command)
                .help(L("Vectoriser · ⌘↩", "Vectorize · ⌘↩"))
                .disabled(!vectorizer.canRun)
                .accessibilityIdentifier("svg.run")
            }
        }
        .padding(14)
        .background(StudioTheme.composer.opacity(0.9), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay { RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(StudioTheme.edge, lineWidth: 0.5).allowsHitTesting(false) }
    }

    private func summary(_ result: SVGVectorization) -> String {
        if result.repeated {
            return L("\(result.tokens) tokens · arrêté : le modèle se répétait, dessin gardé avant la boucle",
                     "\(result.tokens) tokens · stopped: the model was repeating itself, drawing kept up to the loop")
        }
        guard result.complete else {
            return L("\(result.tokens) tokens · arrêté avant la fin, SVG fermé tel quel",
                     "\(result.tokens) tokens · stopped before the end, SVG closed as is")
        }
        let seconds = result.seconds.formatted(.number.precision(.fractionLength(1)))
        let speed = result.tokensPerSecond.map { " · " + $0.formatted(.number.precision(.fractionLength(0))) + " tok/s" } ?? ""
        return L("\(result.tokens) tokens en \(seconds) s", "\(result.tokens) tokens in \(seconds) s") + speed
    }

    private func chooseImage() {
        guard !vectorizer.running else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url { accept([url]) }
    }
}
