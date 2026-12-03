import SwiftUI

/// Settings › Conversations › Memories: the switch, the list, and adding, editing and deleting.
struct MemorySettingsSection: View {
    @EnvironmentObject private var studio: StudioModel
    @State private var newText = ""
    @State private var editingID: UUID?
    @State private var editingText = ""
    @State private var error: String?
    @State private var confirmClear = false

    var body: some View {
        SettingSection(
            title: L("Souvenirs", "Memories"), icon: "brain",
            footer: L(
                "Les souvenirs restent sur ce Mac et sont ajoutés aux instructions du modèle. Une conversation garde ceux qui existaient à son premier message ; modifier ou supprimer un souvenir s’applique partout.",
                "Memories stay on this Mac and are added to the model’s instructions. A conversation keeps the ones that existed at its first message; editing or deleting a memory applies everywhere.")
        ) {
            SettingToggleRow(
                title: L("Utiliser les souvenirs", "Use memories"),
                detail: L("Le modèle reçoit ce que vous lui avez demandé de retenir.", "The model receives what you asked it to remember."),
                isOn: Binding(get: { studio.memoriesEnabled }, set: { studio.setMemoriesEnabled($0) })
            )
            .accessibilityIdentifier("settings.memories.enabled")
            ForEach(studio.memories) { entry in
                row(entry)
            }
            HStack(alignment: .top, spacing: 8) {
                TextField(L("Ex. : je code en Swift et Rust, réponds en français.", "E.g. I code in Swift and Rust; answer in French."),
                          text: $newText, axis: .vertical)
                    .lineLimit(1...4)
                    .studioField()
                    .onSubmit(add)
                    .accessibilityIdentifier("settings.memories.new")
                Button(L("Ajouter", "Add"), action: add)
                    .buttonStyle(.studio)
                    .disabled(newText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .padding(.vertical, 10)
            HStack {
                Text(L("\(studio.memories.count) souvenir(s) · \(Memories.totalCharacters(studio.memories)) / \(Memories.maxTotalCharacters) caractères",
                       "\(studio.memories.count) memor\(studio.memories.count == 1 ? "y" : "ies") · \(Memories.totalCharacters(studio.memories)) / \(Memories.maxTotalCharacters) characters"))
                    .font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.quiet).monospacedDigit()
                if let error {
                    Text(error).font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.failure)
                }
                Spacer(minLength: 0)
                Button(L("Tout effacer…", "Clear all…"), role: .destructive) { confirmClear = true }
                    .buttonStyle(.studio(.quiet))
                    .disabled(studio.memories.isEmpty)
            }
            .padding(.vertical, 8)
        }
        .confirmationDialog(L("Effacer tous les souvenirs ?", "Clear all memories?"), isPresented: $confirmClear,
                            titleVisibility: .visible) {
            Button(L("Effacer", "Clear"), role: .destructive) { studio.clearMemories(); editingID = nil; error = nil }
        } message: {
            Text(L("Ils seront retirés de toutes les conversations.", "They will be removed from every conversation."))
        }
    }

    @ViewBuilder private func row(_ entry: MemoryEntry) -> some View {
        if editingID == entry.id {
            HStack(alignment: .top, spacing: 8) {
                TextField("", text: $editingText, axis: .vertical)
                    .lineLimit(1...6)
                    .studioField()
                    .onSubmit { save(entry.id) }
                    .onExitCommand { editingID = nil; error = nil }
                Button(L("Enregistrer", "Save")) { save(entry.id) }.buttonStyle(.studio(.primary))
                Button(L("Annuler", "Cancel")) { editingID = nil; error = nil }.buttonStyle(.studio(.quiet))
            }
            .padding(.vertical, 10)
        } else {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(entry.text).font(StudioFonts.ui(13)).foregroundStyle(StudioTheme.ink)
                    .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                StudioIconButton(icon: "pencil", label: L("Modifier le souvenir", "Edit memory")) {
                    editingID = entry.id; editingText = entry.text; error = nil
                }
                StudioIconButton(icon: "trash", label: L("Supprimer le souvenir", "Delete memory"), destructive: true) {
                    studio.deleteMemory(entry.id)
                    if editingID == entry.id { editingID = nil }
                    error = nil
                }
            }
            .padding(.vertical, 8)
        }
    }

    private func add() {
        guard !newText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        error = studio.addMemory(newText)
        if error == nil { newText = "" }
    }

    private func save(_ id: UUID) {
        error = studio.updateMemory(id, text: editingText)
        if error == nil { editingID = nil }
    }
}

/// "Remember": saves (an edited version of) a user message as a memory.
struct RememberMessageButton: View {
    @EnvironmentObject private var studio: StudioModel
    let text: String
    @State private var presented = false
    @State private var draft = ""
    @State private var error: String?

    var body: some View {
        Button {
            draft = String(Memories.normalized(text) ?? String(text.prefix(Memories.maxEntryCharacters)))
            error = nil
            presented = true
        } label: {
            Image(systemName: "brain")
                .font(StudioFonts.ui(11.5, weight: .medium))
                .foregroundStyle(StudioTheme.quiet)
                .frame(width: 26, height: 26)
        }
        .buttonStyle(StudioControlStyle())
        .help(L("Mémoriser", "Remember"))
        .accessibilityLabel(L("Mémoriser", "Remember"))
        .popover(isPresented: $presented, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: 10) {
                Text(L("Mémoriser pour les prochaines conversations", "Remember for future conversations"))
                    .font(StudioFonts.ui(13, weight: .medium))
                TextEditor(text: $draft)
                    .font(StudioFonts.ui(13))
                    .frame(width: 340, height: 110)
                    .scrollContentBackground(.hidden)
                    .studioField()
                HStack {
                    Text("\(draft.count) / \(Memories.maxEntryCharacters)")
                        .font(StudioFonts.ui(11.5)).monospacedDigit()
                        .foregroundStyle(draft.count > Memories.maxEntryCharacters ? StudioTheme.failure : StudioTheme.quiet)
                    if let error {
                        Text(error).font(StudioFonts.ui(11.5)).foregroundStyle(StudioTheme.failure).lineLimit(2)
                    }
                    Spacer(minLength: 0)
                    Button(L("Annuler", "Cancel")) { presented = false }.buttonStyle(.studio(.quiet))
                    Button(L("Mémoriser", "Remember")) {
                        error = studio.addMemory(draft)
                        if error == nil { presented = false }
                    }
                    .buttonStyle(.studio(.primary))
                    .keyboardShortcut(.defaultAction)
                }
            }
            .padding(14)
        }
    }
}
