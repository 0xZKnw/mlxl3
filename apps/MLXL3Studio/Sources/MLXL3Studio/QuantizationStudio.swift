import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct QuantizationSource: Codable, Sendable {
  let source: String
  let revision: String
  let fingerprint: String
  let modelType: String
  let inferenceSupported: Bool
  let conversionSupported: Bool
  let reason: String
  let sourceBytes: Int64
  let parameters: Int64
  let modules: [String]
  let headerChecked: Bool
  let tiedHead: Bool
}

struct QuantizationSettings: Encodable, Sendable {
  var bits = 4.0
  var headBits = 6
  var rows = 1024
  var sequence = 1024
  var excluded: [String] = []
  var keepHead = false
  var calibration = ""
  var validation = ""
}

@MainActor
final class QuantizationModel: ObservableObject {
  @Published var input = "" {
    didSet {
      if input != oldValue && !converting {
        task?.cancel()
        command?.cancel()
        operation = UUID()
        inspecting = false
        source = nil
        output = nil
        quality = nil
      }
    }
  }
  @Published var settings = QuantizationSettings()
  @Published private(set) var source: QuantizationSource?
  @Published private(set) var inspecting = false
  @Published private(set) var converting = false
  @Published private(set) var progress: Double?
  @Published private(set) var phase = ""
  @Published private(set) var logs = ""
  @Published private(set) var error: String?
  @Published private(set) var output: URL?
  @Published private(set) var quality: String?
  @Published var publishRepo = ""
  @Published var publishPrivate = true
  @Published private(set) var publishing = false
  @Published private(set) var published: URL?
  @Published private(set) var publishError: String?
  @Published private(set) var tokenSaved = HuggingFaceToken.read() != nil
  /// The finished conversion's job record (its quality metrics feed the model card).
  private var completedJob: URL?
  private var task: Task<Void, Never>?
  private var operation = UUID()
  private var command: CLICommand?
  private var job: URL?
  private var stopRequested = false
  private let workerOverride: URL?
  private let jobsDirectory: URL

  init(worker: URL? = nil, jobsDirectory: URL? = nil) {
    workerOverride = worker
    self.jobsDirectory =
      jobsDirectory
      ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("io.mlxl3.desktop/quantization-jobs")
  }

  var worker: URL? {
    if let workerOverride { return workerOverride }
    if let override = ProcessInfo.processInfo.environment["MLXL3_QUANTIZER"], !override.isEmpty {
      return URL(fileURLWithPath: override)
    }
    guard let resources = Bundle.main.resourceURL else { return nil }
    let url = resources.appendingPathComponent("quantizer/mlxl3-quantize")
    return FileManager.default.isExecutableFile(atPath: url.path) ? url : nil
  }

  func inspect() {
    guard !converting else { return }
    task?.cancel()
    command?.cancel()
    operation = UUID()
    let ticket = operation
    let sourceInput = input.trimmingCharacters(in: .whitespacesAndNewlines)
    source = nil
    output = nil
    error = nil
    quality = nil
    inspecting = true
    task = Task {
      defer { if ticket == operation { inspecting = false } }
      do {
        guard let worker else {
          throw MLXL3BridgeError.commandFailed(
            L(
              "Le convertisseur est absent de ce paquet. Utilise le DMG bêta 5 complet.",
              "This package has no converter. Use the full beta 5 DMG."))
        }
        let runner = CLICommand(executable: worker)
        command = runner
        let result = try await runner.output(
          [],
          input: JSONSerialization.data(withJSONObject: [
            "operation": "probe", "source": sourceInput,
          ]))
        guard ticket == operation, !Task.isCancelled else { return }
        let line = result.split(separator: 10).last ?? result[...]
        guard let event = try JSONSerialization.jsonObject(with: Data(line)) as? [String: Any],
              event["type"] as? String == "result", let value = event["result"] as? [String: Any] else {
          throw MLXL3BridgeError.invalidResponse
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        source = try decoder.decode(
          QuantizationSource.self, from: JSONSerialization.data(withJSONObject: value))
      } catch {
        if ticket == operation && !Task.isCancelled { self.error = error.localizedDescription }
      }
    }
  }

  func convert(
    to destination: URL, flashBits: Double = 4, flashRows: Int = 128,
    prepare: @escaping @MainActor () async -> Void
  ) {
    guard !inspecting, !converting, let source, source.conversionSupported, let worker else {
      return
    }
    operation = UUID()
    let ticket = operation
    stopRequested = false
    job = nil
    error = nil
    logs = ""
    output = nil
    quality = nil
    progress = nil
    converting = true
    phase = L("Libération du modèle interactif…", "Unloading the interactive model…")
    let settings = settings
    task = Task {
      defer {
        if ticket == operation {
          if stopRequested { markRunningJobInterrupted() }
          job = nil
          converting = false
        }
      }
      await prepare()
      guard !Task.isCancelled, ticket == operation else { return }
      do {
        let engine = await Task.detached(priority: .userInitiated) {
          CLIResolver.executable()?.path ?? ""
        }.value
        guard !Task.isCancelled, ticket == operation else { return }
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        let root = jobsDirectory
        var sourceValue =
          try JSONSerialization.jsonObject(with: encoder.encode(source)) as! [String: Any]
        sourceValue["modules"] = []
        var jobSettings = settings
        if source.modelType == "qwen4_exp" {
          jobSettings.bits = flashBits
          jobSettings.rows = flashRows
          jobSettings.excluded = []
          jobSettings.keepHead = true
        }
        let request: [String: Any] = [
          "operation": "convert", "engine": engine,
          "source": sourceValue,
          "settings": try JSONSerialization.jsonObject(with: encoder.encode(jobSettings)),
          "output": destination.path, "jobs": root.path,
        ]
        let runner = CLICommand(executable: worker)
        command = runner
        let final = try await runner.output(
          [], input: JSONSerialization.data(withJSONObject: request)
        ) { [weak self = self] line in
          guard let self, self.operation == ticket, self.converting else {
            return
          }
          self.receive(line)
        }
        guard !Task.isCancelled, ticket == operation else { return }
        guard error == nil,
          let event = try? JSONSerialization.jsonObject(with: final) as? [String: Any],
          event["type"] as? String == "result", let result = event["result"] as? [String: Any],
          result["status"] as? String == "complete", result["output"] as? String == destination.path
        else {
          throw MLXL3BridgeError.commandFailed(
            L(
              "Conversion terminée sans validation complète.",
              "Conversion ended without complete validation."))
        }
        output = destination
        completedJob = job?.appendingPathComponent("job.json")
        published = nil
        publishError = nil
        progress = 1
        phase = L(
          "Conversion EXL3 terminée et fichiers vérifiés",
          "EXL3 conversion complete; checkpoint files verified")
        if let metrics = result["quality"] as? [String: Any], let ppl = metrics["ppl"] as? Double,
          let teacher = metrics["teacher_ppl"] as? Double, let kl = metrics["kl"] as? Double
        {
          quality = String(
            format: "PPL %.4f · Source %.4f · KL %.6f · %@ tokens", ppl, teacher, kl,
            String(describing: metrics["tokens"] ?? 0))
        }
      } catch {
        if ticket == operation && !Task.isCancelled && self.error == nil {
          self.error = error.localizedDescription
        }
      }
    }
  }

  func saveToken(_ token: String) -> Bool {
    let saved = HuggingFaceToken.save(token)
    tokenSaved = HuggingFaceToken.read() != nil
    return saved
  }

  func forgetToken() {
    HuggingFaceToken.delete()
    tokenSaved = false
  }

  /// Uploads the finished conversion and its generated card to the user's account.
  func publish() {
    guard !converting, !publishing, let output, let worker else { return }
    let repo = publishRepo.trimmingCharacters(in: .whitespacesAndNewlines)
    var request: [String: Any] = [
      "operation": "publish", "output": output.path, "repo": repo, "private": publishPrivate,
    ]
    if let completedJob { request["job"] = completedJob.path }
    var environment: [String: String] = ["HF_HUB_DISABLE_TELEMETRY": "1"]
    if let token = HuggingFaceToken.read() { environment["HF_TOKEN"] = token }
    publishing = true
    publishError = nil
    published = nil
    phase = L("Publication sur Hugging Face…", "Publishing to Hugging Face…")
    progress = nil
    Task {
      defer { publishing = false }
      do {
        let runner = CLICommand(executable: worker, environment: environment)
        let final = try await runner.output(
          [], input: JSONSerialization.data(withJSONObject: request)
        ) { [weak self = self] line in
          guard let self, self.publishing else { return }
          self.receive(line)
        }
        guard let event = try? JSONSerialization.jsonObject(with: final) as? [String: Any],
          event["type"] as? String == "result", let result = event["result"] as? [String: Any],
          result["status"] as? String == "published", let address = result["url"] as? String,
          let url = URL(string: address), url.host == "huggingface.co"
        else {
          throw MLXL3BridgeError.commandFailed(
            error ?? L("La publication n’a pas abouti.", "Publishing did not complete."))
        }
        published = url
        progress = 1
        phase = L("Publié sur Hugging Face", "Published to Hugging Face")
      } catch {
        publishError = self.error ?? error.localizedDescription
        self.error = nil
      }
    }
  }

  private func receive(_ line: Data) {
    guard let event = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
      let type = event["type"] as? String, !stopRequested || type == "job"
    else { return }
    switch type {
    case "progress":
      let text = event["text"] as? String ?? ""
      phase = (event["phase"] as? String ?? "") + " · " + text
      let completed = event["completed"] as? Double ?? 0
      let total = event["total"] as? Double ?? 0
      progress =
        total > 0 && completed.isFinite && total.isFinite ? min(1, max(0, completed / total)) : nil
    case "log":
      logs = String((logs + (event["text"] as? String ?? "") + "\n").suffix(24_000))
    case "job": job = (event["path"] as? String).map { URL(fileURLWithPath: $0) }
    case "error": error = event["text"] as? String
    default: break
    }
  }

  func cancel() {
    guard inspecting || converting else { return }
    stopRequested = true
    task?.cancel()
    command?.cancel()
    guard converting else { return }
    progress = nil
    phase = L(
      "Arrêt demandé. Les fichiers partiels restent hors de la bibliothèque.",
      "Stop requested. Partial files remain outside the library.")
  }

  private func markRunningJobInterrupted() {
    if let job, let data = try? Data(contentsOf: job.appendingPathComponent("job.json")),
      var state = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
      state["status"] as? String == "running"
    {
      state["status"] = "interrupted"
      if let saved = try? JSONSerialization.data(withJSONObject: state, options: .prettyPrinted) {
        try? saved.write(to: job.appendingPathComponent("job.json"), options: .atomic)
      }
    }
  }
}

struct QuantizationStudioView: View {
  @EnvironmentObject private var studio: StudioModel
  @ObservedObject var quantizer: QuantizationModel
  @State private var expert = false
  @State private var preset = 4.0
  @State private var flashBits = 4.0
  @State private var flashRows = 128
  @State private var exclusions = ""
  @State private var validate = false
  @State private var tokenInput = ""
  @State private var confirmPublish = false

  private var blocked: Bool {
    quantizer.converting || studio.isGenerating || studio.labComparison.isRunning || studio.localServer.active
      || studio.agentStudioBusy
      || expert && validate && quantizer.settings.validation.isEmpty
  }

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 20) {
        StudioPageHeader(title: "Quantization Studio", detail: L("Safetensors → EXL3, sur ce Mac.", "Safetensors → EXL3, on this Mac."))
        VStack(alignment: .leading, spacing: 9) {
          StudioSectionTitle(title: L("Source", "Source"), icon: "shippingbox")
          HStack(spacing: 8) {
            TextField(
              L("Dossier local ou lien Hugging Face", "Local folder or Hugging Face URL"),
              text: $quantizer.input
            ).studioField(monospaced: true).onSubmit { quantizer.inspect() }
            Button { chooseSource() } label: { Label(L("Dossier…", "Folder…"), systemImage: "folder") }
              .buttonStyle(.studio)
            Button(L("Vérifier", "Inspect")) { quantizer.inspect() }
              .buttonStyle(.studio(.primary)).disabled(quantizer.input.isEmpty)
          }.disabled(quantizer.inspecting || quantizer.converting)
        }
        if quantizer.inspecting {
          HStack(spacing: 10) {
            ProgressView().controlSize(.small)
            Text(L("Lecture de la configuration et des en-têtes…", "Reading configuration and headers…"))
              .font(StudioFonts.ui(12.5)).foregroundStyle(StudioTheme.secondary)
            Spacer()
            Button(L("Annuler", "Cancel")) { quantizer.cancel() }.buttonStyle(.studio)
          }
          .studioCard(padding: 12, radius: 10)
        }
        if let source = quantizer.source {
          VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 8) {
              Text(source.modelType.uppercased()).font(StudioFonts.ui(14, weight: .semibold))
              Spacer()
              Text(ByteCountFormatter.string(fromByteCount: source.sourceBytes, countStyle: .file))
                .font(StudioFonts.ui(13, weight: .medium)).monospacedDigit().foregroundStyle(StudioTheme.secondary)
            }
            HStack(spacing: 8) {
              compatibility(
                L("Architecture du moteur", "Engine architecture"),
                available: source.inferenceSupported)
              compatibility(
                L("Conversion EXL3", "EXL3 conversion"), available: source.conversionSupported)
            }
            Text(source.reason).font(StudioFonts.ui(12)).foregroundStyle(
              source.conversionSupported ? StudioTheme.secondary : StudioTheme.warning)
              .fixedSize(horizontal: false, vertical: true)
            Text(
              source.headerChecked
                ? L("En-têtes vérifiés", "Headers verified")
                : !source.conversionSupported ? L("Métadonnées uniquement", "Metadata only") : L(
                  "En-têtes vérifiés après téléchargement, avant conversion",
                  "Headers checked after download, before conversion")
            ).font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.quiet)
            Text(
              source.revision == "local"
                ? source.source : source.source + " @ " + source.revision.prefix(12)
            ).font(StudioFonts.mono(11.5)).foregroundStyle(StudioTheme.secondary).textSelection(.enabled)
              .lineLimit(2).truncationMode(.middle)
          }.studioCard(padding: 15)
          if source.conversionSupported {
            VStack(alignment: .leading, spacing: 12) {
              HStack {
                StudioSectionTitle(title: L("Réglages", "Settings"), icon: "slider.horizontal.3")
                Spacer()
                Picker(L("Mode", "Mode"), selection: $expert) {
                  Text("Simple").tag(false)
                  Text("Expert").tag(true)
                }.pickerStyle(.segmented).labelsHidden().fixedSize()
              }
              Group {
                if !expert && source.modelType == "qwen4_exp" {
                  flashProfile
                } else if !expert {
                  SettingRow(
                    title: L("Objectif", "Target"),
                    detail: L(
                      "Les embeddings et autres tenseurs non quantifiés s’ajoutent aux poids EXL3. La calibration utilise du texte WikiText-2 inclus. Aucun réglage ne garantit à lui seul la qualité ou la RAM nécessaire.",
                      "Embeddings and other plain tensors add to the EXL3 weights. Calibration uses the included WikiText-2 excerpt. A setting alone does not guarantee quality or RAM usage."
                    )
                  ) {
                    Picker(L("Objectif", "Target"), selection: $preset) {
                      Text("3 bpw").tag(3.0)
                      Text("4 bpw").tag(4.0)
                      Text("6 bpw").tag(6.0)
                    }.pickerStyle(.segmented).labelsHidden().fixedSize()
                      .onChange(of: preset) { _, value in quantizer.settings.bits = value }
                  }
                } else {
                  expertSettings(source)
                }
              }
              .disabled(quantizer.converting)
              .studioCard(padding: 15)
            }
            HStack(spacing: 8) {
              Button { start() } label: {
                Label(L("Quantifier…", "Quantize…"), systemImage: "slider.horizontal.3")
              }
              .buttonStyle(.studio(.primary, height: 34)).disabled(blocked)
              if quantizer.converting {
                Button(L("Arrêter", "Stop"), role: .destructive) { quantizer.cancel() }
                  .buttonStyle(.studio(.destructive, height: 34))
              }
              Spacer()
              if let output = quantizer.output {
                Button(L("Ajouter à la bibliothèque", "Add to library")) {
                  studio.addQuantizedModel(output)
                }
                .buttonStyle(.studio)
                StudioIconButton(icon: "folder", label: L("Afficher dans Finder", "Show in Finder")) {
                  NSWorkspace.shared.activateFileViewerSelecting([output])
                }
              }
            }
          }
        }
        if let output = quantizer.output, !quantizer.converting {
          publishCard(output)
        }
        if !quantizer.phase.isEmpty {
          VStack(alignment: .leading, spacing: 8) {
            if let progress = quantizer.progress {
              ProgressView(value: progress).tint(studio.accentColor)
            } else if quantizer.converting {
              ProgressView().controlSize(.small)
            }
            Text(quantizer.phase).font(StudioFonts.ui(12.5)).textSelection(.enabled)
            if let quality = quantizer.quality {
              Text(quality).font(StudioFonts.mono(11.5)).textSelection(.enabled)
              Text(
                L(
                  "Validation limitée à une fenêtre indépendante de 256 tokens maximum.",
                  "Validation covers one independent window of at most 256 tokens.")
              ).font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.quiet)
            }
          }
          .studioCard(padding: 14, radius: 10)
        }
        if let error = quantizer.error {
          StudioNotice(kind: .warning, text: error)
        }
        if !quantizer.logs.isEmpty {
          DisclosureGroup(L("Journal de conversion", "Conversion log")) {
            ScrollView {
              Text(quantizer.logs).font(StudioFonts.mono(11)).textSelection(
                .enabled
              ).frame(maxWidth: .infinity, alignment: .leading)
            }.frame(height: 170).studioCard(padding: 12, radius: 10).padding(.top, 8)
          }
          .font(StudioFonts.ui(12.5, weight: .medium)).foregroundStyle(StudioTheme.secondary)
        }
        Text(
          L(
            "Le moteur natif convertit les LFM2, LFM3 et Qwen 3.5 denses, les experts d’Inkling 2 Mini et ceux de Qwen3.8 Flash Next. Pour Inkling, choisis le checkpoint ModelOpt d’origine. Les autres architectures, dont LFM2-MoE, Ling, Qwen MoE et Gemma 4, peuvent être lisibles par le moteur sans être convertibles ici. Les poids source restent inchangés ; la conversion utilise un nouveau dossier et décharge le modèle en cours.",
            "The native engine converts dense LFM2, LFM3 and Qwen 3.5 models, the experts of Inkling 2 Mini and those of Qwen3.8 Flash Next. For Inkling, choose the original ModelOpt checkpoint. Other architectures, including LFM2-MoE, Ling, Qwen MoE and Gemma 4, may run in the engine without being convertible here. Source weights remain unchanged; conversion uses a new output folder and unloads the active model."
          )
        ).font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.quiet).fixedSize(horizontal: false, vertical: true)
      }.padding(.horizontal, 32).padding(.top, 40).padding(.bottom, 36)
    }
    .font(StudioFonts.ui(13))
  }

  private var publishRepoValid: Bool {
    let repo = quantizer.publishRepo.trimmingCharacters(in: .whitespacesAndNewlines)
    let parts = repo.split(separator: "/", omittingEmptySubsequences: false)
    return parts.count == 2 && parts.allSatisfy { part in
      !part.isEmpty && part.count <= 96 && !part.hasPrefix(".") && !part.contains("..")
        && part.unicodeScalars.allSatisfy {
          CharacterSet.alphanumerics.contains($0) && $0.isASCII || "-_.".unicodeScalars.contains($0)
        }
    }
  }

  private func publishCard(_ output: URL) -> some View {
    VStack(alignment: .leading, spacing: 10) {
      StudioSectionTitle(title: L("Publier sur Hugging Face", "Publish to Hugging Face"), icon: "arrow.up.circle")
      Text(
        L(
          "Crée le dépôt, envoie les shards et une carte de modèle (format EXL3, bpw, modèle source, licence, mesures de qualité réellement faites, « Converted with Trellis »).",
          "Creates the repository and uploads the shards with a model card (EXL3 format, bpw, source model, license, quality measured here, “Converted with Trellis”).")
      ).font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.secondary).fixedSize(horizontal: false, vertical: true)
      HStack(spacing: 8) {
        TextField(L("compte/nom-du-modele", "owner/model-name"), text: $quantizer.publishRepo)
          .studioField(monospaced: true)
        Toggle(L("Privé", "Private"), isOn: $quantizer.publishPrivate).toggleStyle(.checkbox)
      }
      HStack(spacing: 8) {
        if quantizer.tokenSaved {
          Label(L("Jeton dans le trousseau", "Token in Keychain"), systemImage: "key.fill")
            .font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.secondary)
          Button(L("Oublier", "Forget")) { quantizer.forgetToken() }.buttonStyle(.studio)
        } else {
          SecureField(L("Jeton d’écriture hf_… (sinon hf auth login)", "Write token hf_… (or hf auth login)"), text: $tokenInput)
            .studioField(monospaced: true)
          Button(L("Enregistrer", "Save")) {
            if quantizer.saveToken(tokenInput) { tokenInput = "" }
          }
          .buttonStyle(.studio).disabled(!HuggingFaceToken.isPlausible(tokenInput.trimmingCharacters(in: .whitespacesAndNewlines)))
        }
        Spacer()
        Button {
          confirmPublish = true
        } label: {
          Label(L("Publier…", "Publish…"), systemImage: "arrow.up.circle")
        }
        .buttonStyle(.studio(.primary)).disabled(!publishRepoValid || quantizer.publishing)
      }
      if quantizer.publishing {
        ProgressView().controlSize(.small)
      }
      if let url = quantizer.published {
        Button(url.absoluteString) { NSWorkspace.shared.open(url) }.buttonStyle(.link)
      }
      if let error = quantizer.publishError {
        StudioNotice(kind: .warning, text: error)
      }
    }
    .studioCard(padding: 15)
    .confirmationDialog(
      L("Publier ce modèle ?", "Publish this model?"), isPresented: $confirmPublish, titleVisibility: .visible
    ) {
      Button(quantizer.publishPrivate ? L("Publier en privé", "Publish privately") : L("Publier en public", "Publish publicly")) {
        quantizer.publish()
      }
      Button(L("Annuler", "Cancel"), role: .cancel) {}
    } message: {
      Text(
        "huggingface.co/\(quantizer.publishRepo.trimmingCharacters(in: .whitespacesAndNewlines)) · "
          + output.lastPathComponent + " · "
          + (quantizer.publishPrivate ? L("dépôt privé", "private repository") : L("dépôt public", "public repository")))
    }
  }

  private func compatibility(_ label: String, available: Bool) -> some View {
    StudioStatusPill(
      text: label + " · "
        + (available ? L("pris en charge", "supported") : L("non pris en charge", "unsupported")),
      color: available ? StudioTheme.success : StudioTheme.warning)
  }

  private func hint(_ title: String, _ explanation: String) -> some View {
    HStack(spacing: 5) {
      Text(title).font(StudioFonts.ui(12.5, weight: .medium))
      Image(systemName: "questionmark.circle").font(StudioFonts.ui(11)).foregroundStyle(StudioTheme.quiet).help(explanation)
        .accessibilityLabel(explanation)
    }
  }

  private var flashProfile: some View {
    SettingRow(
      title: L("Précision des experts", "Expert precision"),
      detail: L("Les autres poids conservent leur précision source.", "Other weights keep their source precision.")
    ) {
      Picker("EXL3 MUL1", selection: $flashBits) {
        Text("2 bits").tag(2.0)
        Text("4 bits").tag(4.0)
        Text("6 bits").tag(6.0)
      }.pickerStyle(.segmented).labelsHidden().fixedSize()
    }
  }

  private func expertSettings(_ source: QuantizationSource) -> some View {
    VStack(alignment: .leading, spacing: 12) {
      if source.modelType == "qwen4_exp" {
        flashProfile
      } else {
        HStack {
          hint(
            "BPW",
            L(
              "Bits moyens par poids des projections quantifiées, entre 2 et 8. Moins de bits réduit la taille et peut diminuer la qualité. Les tenseurs FP16 sont en plus.",
              "Average bits per quantized projection weight, from 2 to 8. Fewer bits reduces size and can reduce quality. Plain FP16 tensors are additional."
            ))
          Slider(value: $quantizer.settings.bits, in: 2...8, step: 0.1).tint(studio.accentColor)
            .accessibilityLabel("BPW")
          Text(String(format: "%.1f", quantizer.settings.bits)).font(StudioFonts.ui(12.5, weight: .medium)).monospacedDigit().frame(width: 32)
        }
      }
      HStack {
        hint(
          L("Lignes de calibration", "Calibration rows"),
          L(
            "Nombre d’activations capturées par projection pour guider LDLQ. Plus de lignes utilise davantage de temps, de mémoire et de disque.",
            "Activation rows captured per projection for LDLQ. More rows use more time, memory and disk."
          ))
        let rows = source.modelType == "qwen4_exp" ? $flashRows : $quantizer.settings.rows
        Stepper("\(rows.wrappedValue)", value: rows, in: 32...8192, step: 32)
        Spacer(minLength: 12)
        hint(
          L("Contexte", "Sequence"),
          L(
            "Longueur des séquences de calibration, indépendante du contexte utilisé en Chat.",
            "Calibration sequence length, independent of Chat context."))
        Stepper(
          "\(quantizer.settings.sequence)", value: $quantizer.settings.sequence, in: 32...4096,
          step: 32)
      }
      .monospacedDigit()
      HStack {
        hint(
          L("Texte de calibration", "Calibration text"),
          L(
            "Un fichier UTF-8 représentatif. Sans fichier, le convertisseur utilise son extrait WikiText-2 inclus.",
            "Representative UTF-8 text. Without a file, the converter uses its included WikiText-2 excerpt."
          ))
        Text(
          quantizer.settings.calibration.isEmpty
            ? "WikiText-2" : URL(fileURLWithPath: quantizer.settings.calibration).lastPathComponent
        ).font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.secondary).lineLimit(1).truncationMode(.middle)
        Spacer(minLength: 8)
        Button(L("Choisir…", "Choose…")) { chooseText(validation: false) }
          .buttonStyle(.studio(.secondary, height: 26))
        if !quantizer.settings.calibration.isEmpty {
          Button(L("Réinitialiser", "Reset")) { quantizer.settings.calibration = "" }
            .buttonStyle(.studio(.quiet, height: 26))
        }
      }
      if source.modelType == "inkling2_loop" {
        Text(L(
          "Seuls les experts routés sont quantifiés. La tête de vocabulaire, les routeurs et les autres poids conservent leur précision source.",
          "Only routed experts are quantized. The vocabulary head, routers and other weights retain their source precision."
        )).font(StudioFonts.ui(12)).foregroundStyle(StudioTheme.secondary)
      } else if source.modelType != "qwen4_exp" {
        projectionSettings(source)
      }
      HStack {
        Toggle(L("Validation KL / perplexité", "KL / perplexity validation"), isOn: $validate)
          .toggleStyle(.checkbox)
          .onChange(of: validate) { _, enabled in if !enabled { quantizer.settings.validation = "" }
          }
        hint(
          "",
          L(
            "Compare BF16 et EXL3 sur un texte séparé, 256 tokens maximum, un seul modèle GPU à la fois. Flash Next lit les projections à la demande.",
            "Compare BF16 and EXL3 on separate text, up to 256 tokens, one GPU model at a time. Flash Next reads projections on demand."
          ))
        if validate {
          Button(
            quantizer.settings.validation.isEmpty
              ? L("Choisir le texte test…", "Choose held-out text…")
              : URL(fileURLWithPath: quantizer.settings.validation).lastPathComponent
          ) { chooseText(validation: true) }
            .buttonStyle(.studio(.secondary, height: 26))
        }
      }
    }
    .font(StudioFonts.ui(12.5))
  }

  private func chooseSource() {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = true
    panel.allowedContentTypes = [UTType(filenameExtension: "safetensors") ?? .data]
    guard panel.runModal() == .OK, let url = panel.url else { return }
    quantizer.input = url.path
    quantizer.inspect()
  }

  @ViewBuilder
  private func projectionSettings(_ source: QuantizationSource) -> some View {
    hint(
      L("Couches exclues", "Excluded modules"),
      L(
        "Préfixes exacts, un par ligne, par exemple model.layers.0. Ces poids restent en FP16 ; les noms sans correspondance sont refusés.",
        "Exact prefixes, one per line, e.g. model.layers.0. These weights remain FP16; unmatched names are refused."
      ))
    TextField("model.layers.0", text: $exclusions, axis: .vertical).studioField(monospaced: true)
      .accessibilityLabel(L("Couches exclues", "Excluded modules"))
    if !source.modules.isEmpty {
      DisclosureGroup(L("Noms des modules", "Module names")) {
        ScrollView {
          Text(source.modules.prefix(1000).joined(separator: "\n")).font(
            StudioFonts.mono(11)
          ).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
        }.frame(height: 110).padding(.top, 6)
      }
      .font(StudioFonts.ui(12.5)).foregroundStyle(StudioTheme.secondary)
    }
    HStack {
      hint(
        "lm_head",
        L(
          "Projection du vocabulaire. Une précision supérieure peut aider la qualité, au prix de poids plus lourds. Une tête liée suit l’embedding conservé en FP16.",
          "Vocabulary projection. Higher precision can help quality at a size cost. A tied head follows the plain FP16 embedding."
        ))
      if source.tiedHead {
        Text(L("Liée à l’embedding · FP16", "Tied to embedding · FP16")).font(StudioFonts.ui(12))
          .foregroundStyle(StudioTheme.secondary)
      } else {
        Toggle(L("Conserver en FP16", "Keep FP16"), isOn: $quantizer.settings.keepHead)
          .toggleStyle(.checkbox)
        Stepper(
          "\(quantizer.settings.headBits) bits", value: $quantizer.settings.headBits, in: 2...8
        ).disabled(quantizer.settings.keepHead)
      }
    }
  }

  private func chooseText(validation: Bool) {
    let panel = NSOpenPanel()
    panel.allowedContentTypes = [.plainText]
    panel.canChooseDirectories = false
    guard panel.runModal() == .OK, let url = panel.url else { return }
    if validation {
      quantizer.settings.validation = url.path
    } else {
      quantizer.settings.calibration = url.path
    }
  }

  private func start() {
    guard !studio.labComparison.isRunning else { return }
    if !expert {
      quantizer.settings = QuantizationSettings()
      quantizer.settings.bits = preset
    } else {
      quantizer.settings.excluded = quantizer.source?.modelType == "inkling2_loop" ? [] : exclusions.split(whereSeparator: { $0.isNewline || $0 == "," })
        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
    }
    guard !validate || !expert || !quantizer.settings.validation.isEmpty else { return }
    let panel = NSSavePanel()
    let bits = quantizer.source?.modelType == "qwen4_exp" ? flashBits : quantizer.settings.bits
    panel.nameFieldStringValue = "Model-EXL3-\(String(format: "%.1f", bits))bpw"
    panel.canCreateDirectories = true
    panel.message = L(
      "Nouveau dossier de sortie. Les fichiers existants ne seront pas écrasés.",
      "New output folder. Existing files will not be overwritten.")
    guard panel.runModal() == .OK, let output = panel.url else { return }
    quantizer.convert(to: output, flashBits: flashBits, flashRows: expert ? flashRows : 128) { await studio.prepareForQuantization() }
  }
}
