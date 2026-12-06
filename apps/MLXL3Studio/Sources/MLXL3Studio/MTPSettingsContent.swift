import SwiftUI

struct MTPToolbarControl: View {
    @EnvironmentObject private var studio: StudioModel
    @State private var presented = false

    private var badge: String {
        if studio.mtpError != nil { return "!" }
        if !studio.mtpRememberedEnabled { return "Off" }
        return studio.mtpEnabled && !studio.mtpDownloading ? "On" : "Auto"
    }

    private var accessibleStatus: String {
        if studio.mtpError != nil { return L("Erreur", "Error") }
        if studio.mtpDownloading || studio.isTuningMTPDepth { return L("En cours", "In progress") }
        if !studio.mtpRememberedEnabled { return L("Désactivé", "Off") }
        return studio.mtpEnabled ? L("Activé", "On") : L("En attente", "Pending")
    }

    var body: some View {
        Button { presented.toggle() } label: {
            HStack(spacing: 5) {
                if studio.mtpDownloading || studio.isTuningMTPDepth {
                    ProgressView().controlSize(.mini)
                }
                Text("MTP")
                Text(badge)
                    .font(StudioFonts.ui(10, weight: .medium))
                    .foregroundStyle(studio.mtpError != nil ? Color.orange : studio.mtpRememberedEnabled ? studio.accentColor : StudioTheme.quiet)
            }
            .font(StudioFonts.ui(11, weight: .semibold))
            .padding(.horizontal, 8).frame(height: 30)
        }
        .buttonStyle(WorkspaceControlStyle(selected: presented))
        .disabled(!studio.mtpAvailable && !studio.isTuningMTPDepth)
        .help(L("Accélération MTP · activation mémorisée par modèle", "MTP acceleration · remembered per model"))
        .accessibilityLabel(L("Réglages MTP", "MTP settings"))
        .accessibilityValue(accessibleStatus)
        .onChange(of: studio.isTuningMTPDepth) { _, active in
            if active && !studio.mtpAutoTuneActive { presented = false }
        }
        .popover(isPresented: $presented, arrowEdge: .bottom) {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    HStack {
                        Label(L("Accélération", "Acceleration"), systemImage: "bolt.fill")
                            .font(StudioFonts.ui(18, weight: .semibold))
                        Spacer()
                        Button { presented = false } label: { Image(systemName: "xmark").frame(width: 24, height: 24) }
                            .buttonStyle(StudioControlStyle()).accessibilityLabel(L("Fermer", "Close"))
                    }
                    MTPSettingsContent()
                }.padding(20)
            }
            .frame(width: 360).frame(maxHeight: 540)
            .background(StudioTheme.canvas)
            .studioAppearance(studio)
            .environmentObject(studio)
        }
    }
}

struct MTPSettingsContent: View {
    @EnvironmentObject private var studio: StudioModel

    private var status: String {
        if studio.isTuningMTPDepth { return studio.mtpTuneStatus }
        if studio.mtpDownloading { return L("Préparation en cours…", "Preparing…") }
        if studio.mtpError != nil { return L("Activation à vérifier", "Activation needs attention") }
        if studio.isGenerating {
            return studio.mtpActive == true
                ? L("Actif", "Active")
                : L("Décodage normal", "Ordinary decoding")
        }
        if studio.mtpEnabled { return L("Prêt", "Ready") }
        if studio.mtpRememberedEnabled { return L("Sera activé au chargement", "Will enable on model load") }
        return L("Désactivé", "Off")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Toggle(isOn: Binding(get: { studio.mtpRememberedEnabled }, set: { studio.setMTPEnabled($0) })) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(L("Activer MTP", "Enable MTP")).font(StudioFonts.ui(13, weight: .semibold))
                }
            }
            .toggleStyle(.switch)
            .disabled(studio.isGenerating || !studio.engineState.isReady)
            .help(studio.mtpSamplingSupported == true
                ? L("Choix mémorisé par modèle. MTP garde tes réglages d'échantillonnage (température, top-k, top-p) : le modèle cible vérifie les propositions par échantillonnage spéculatif exact, le texte suit la même loi que sans MTP.",
                    "Remembered per model. MTP keeps your sampling settings (temperature, top-k, top-p): the target model verifies proposals by exact speculative sampling, so text follows the same distribution as without MTP.")
                : L("Choix mémorisé par modèle. Avec ce moteur, MTP utilise le décodage déterministe et vérifie les propositions avec le modèle cible.",
                    "Remembered per model. With this engine, MTP uses deterministic decoding and verifies proposals with the target model."))
            Text(status).font(StudioFonts.ui(11)).foregroundStyle(StudioTheme.secondary)
                .accessibilityIdentifier("mtp-state")
            if studio.mtpDownloading {
                if studio.mtpDownloadTotal > 0 {
                    ProgressView(value: studio.mtpDownloadCompleted, total: studio.mtpDownloadTotal)
                } else { ProgressView().controlSize(.small) }
            }
            if let error = studio.mtpError {
                Text(error).font(StudioFonts.ui(10)).foregroundStyle(.red).textSelection(.enabled)
                Button(L("Réessayer l’activation", "Retry activation")) { studio.setMTPEnabled(true) }
                    .disabled(studio.isGenerating || studio.mtpDownloading || !studio.engineState.isReady)
            }
            Divider()
            MTPTuningControls()
            if !studio.mtpUsesModelCheckpoint {
                DisclosureGroup(L("Tête MTP · options avancées", "MTP head · advanced options")) {
                    Button(L("Choisir une tête compatible…", "Choose a matching head…"), action: studio.chooseMTPHead)
                        .disabled(studio.mtpDownloading || studio.isGenerating)
                    if !studio.mtpHeadPath.isEmpty {
                        Text(studio.mtpHeadPath).font(StudioFonts.ui(10)).foregroundStyle(StudioTheme.quiet).textSelection(.enabled)
                    }
                }.font(StudioFonts.ui(10.5))
            }
        }
    }
}
