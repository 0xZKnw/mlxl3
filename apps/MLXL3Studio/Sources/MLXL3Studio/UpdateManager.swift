import AppKit
import Combine
import CryptoKit
import Darwin
import Foundation
import Synchronization

struct UpdateDownloadProgress: Sendable {
    var transfer: ModelDownloadProgress
    var isVerifying = false
    var observedAt = ProcessInfo.processInfo.systemUptime
}

private final class UpdateDownloadDelegate: NSObject, URLSessionDownloadDelegate, Sendable {
    private let samples: Mutex<(ModelDownloadProgress, Double)>
    private let report: @Sendable (UpdateDownloadProgress) -> Void
    private let expectedSize: Int64
    private let location: URL
    private let completion = Mutex<CheckedContinuation<Void, any Error>?>(nil)

    init(size: Int64, location: URL, report: @escaping @Sendable (UpdateDownloadProgress) -> Void) {
        expectedSize = size
        self.location = location
        var tracker = ModelDownloadProgress(total: Double(size))
        tracker.update(completed: 0, total: Double(size), at: ProcessInfo.processInfo.systemUptime)
        samples = Mutex((tracker, -.infinity))
        self.report = report
    }

    var snapshot: UpdateDownloadProgress { samples.withLock { UpdateDownloadProgress(transfer: $0.0) } }

    func download(_ request: URLRequest, configuration: URLSessionConfiguration) async throws {
        let session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        let task = session.downloadTask(with: request)
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            try await withCheckedThrowingContinuation { continuation in
                completion.withLock { $0 = continuation }
                if Task.isCancelled { finish(.failure(CancellationError())) } else { task.resume() }
            }
        } onCancel: { task.cancel() }
        try Task.checkCancellation()
    }

    private func finish(_ result: Result<Void, any Error>) {
        let continuation = completion.withLock { value in
            let pending = value; value = nil; return pending
        }
        continuation?.resume(with: result)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        if let response = downloadTask.response as? HTTPURLResponse, response.statusCode != 200 {
            finish(.failure(UpdateError.http(response)))
            downloadTask.cancel()
            return
        }
        guard totalBytesWritten <= expectedSize else {
            finish(.failure(UpdateError.integrityCheckFailed))
            downloadTask.cancel()
            return
        }
        let now = ProcessInfo.processInfo.systemUptime
        let progress = samples.withLock { state -> UpdateDownloadProgress? in
            state.0.update(completed: Double(totalBytesWritten), total: Double(expectedSize), at: now)
            guard now - state.1 >= 0.2 || totalBytesWritten == expectedSize else { return nil }
            state.1 = now
            return UpdateDownloadProgress(transfer: state.0)
        }
        if let progress { report(progress) }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didFinishDownloadingTo temporaryURL: URL) {
        do {
            guard let response = downloadTask.response as? HTTPURLResponse else { throw UpdateError.downloadFailed }
            guard response.statusCode == 200 else { throw UpdateError.http(response) }
            guard downloadTask.countOfBytesReceived <= expectedSize else { throw UpdateError.integrityCheckFailed }
            // URLSession removes its temporary file as soon as this callback returns.
            try FileManager.default.moveItem(at: temporaryURL, to: location)
            finish(.success(()))
        } catch { finish(.failure(error)) }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
        finish(.failure(error ?? URLError(.badServerResponse)))
    }
}

enum UpdateChannel: String, CaseIterable, Sendable { case stable, beta }

struct AppUpdateRelease: Sendable, Equatable {
    let version: String
    let tag: String
    let title: String
    let notes: String
    let pageURL: URL
    let asset: AppUpdateAsset
    var betaNumber: Int? {
        let parts = tag.components(separatedBy: "-beta.")
        return parts.count == 2 ? Int(parts[1]) : nil
    }
    var build: Int {
        guard let range = asset.name.range(of: "-b[0-9]+-", options: .regularExpression) else { return 0 }
        return Int(asset.name[range].dropFirst(2).dropLast()) ?? 0
    }
}

struct AppUpdateAsset: Sendable, Equatable {
    let name: String
    let downloadURL: URL
    let size: Int64
    let digest: String?
}

enum AppUpdateState: Equatable {
    case idle
    case checking
    case upToDate(checkedAt: Date)
    case downloading(AppUpdateRelease)
    case ready(release: AppUpdateRelease, diskImage: URL)
    case installing(AppUpdateRelease)
    case failed(String)

    var isBusy: Bool {
        switch self {
        case .checking, .downloading, .installing: true
        default: false
        }
    }

    var readyRelease: AppUpdateRelease? {
        guard case let .ready(release, _) = self else { return nil }
        return release
    }
}

/// What the detached installer left when it could not replace the app: the release it was
/// installing and its exit code. The previous app reads it at launch.
struct UpdateInstallFailure: Equatable, Sendable {
    let version: String
    let build: Int
    let code: Int

    /// `<version> <build> <exit code>`, exactly as the installer script writes it.
    init?(record: String) {
        let fields = record.split(separator: " ", omittingEmptySubsequences: false)
        guard record.utf8.count <= 64, fields.count == 3, SemanticVersion(String(fields[0])) != nil,
              fields[0].utf8.allSatisfy({ (48...57).contains($0) || $0 == 46 }),
              fields[1...].allSatisfy({ !$0.isEmpty && $0.count <= 9 && $0.utf8.allSatisfy { (48...57).contains($0) } }),
              let build = Int(fields[1]), let code = Int(fields[2]), (1...255).contains(code) else { return nil }
        version = String(fields[0]); self.build = build; self.code = code
    }

    var reason: String {
        switch code {
        case 20: L("l’app installée n’a pas pu être déplacée (droits sur son dossier, ou macOS a bloqué la modification de l’app)",
                   "the installed app could not be moved (permissions on its folder, or macOS blocked changing the app)")
        case 21: L("la nouvelle app n’a pas pu être copiée (espace disque ou droits sur le dossier)",
                   "the new app could not be copied (disk space or permissions on the folder)")
        case 22: L("Trellis ne s’est pas fermé à temps", "Trellis did not quit in time")
        case 23:
            L(
                "l’installateur a été interrompu pendant le redémarrage",
                "the installer was interrupted during restart")
        case 24: L("la nouvelle app n’a pas passé les vérifications (signature, version ou moteur)",
                   "the new app did not pass verification (signature, version or engine)")
        case 25: L("la nouvelle app n’a pas pu être lancée", "the new app could not be opened")
        case 26: L("une ancienne version a démarré", "an older version started")
        default: L("erreur inattendue", "unexpected error")
        }
    }

    var message: String {
        if code == 23 {
            return L(
                "L’installation de \(version) a été interrompue (code 23). L’app précédente a été conservée. Pour installer la mise à jour manuellement, ouvre le DMG vérifié et quitte l’app avant de la remplacer.",
                "Installation of \(version) was interrupted (code 23). The previous app was kept. To install manually, open the verified DMG and quit the app before replacing it."
            )
        }
        if code == 26 {
            return L(
                "Une ancienne version a démarré après l’installation de \(version) (build \(build)). Vérifie quelle copie de l’app tu ouvres dans le Finder.",
                "An older version opened after installing \(version) (build \(build)). Check which copy you open in Finder."
            )
        }
        return L(
            "La version \(version) n’a pas pu être installée : \(reason) (code \(code)). L’app précédente a été conservée. Tu peux réessayer, ou installer le DMG à la main depuis la page de la release.",
            "Version \(version) could not be installed: \(reason) (code \(code)). The previous app was kept. You can retry, or install the DMG by hand from the release page."
        )
    }
}

struct SemanticVersion: Comparable, Sendable {
    let components: [Int]

    init?(_ rawValue: String) {
        var version = rawValue.trimmingCharacters(in: .whitespacesAndNewlines)
        if version.hasPrefix("v") || version.hasPrefix("V") { version.removeFirst() }
        let pieces = version.split(separator: ".", omittingEmptySubsequences: false)
        guard (1...3).contains(pieces.count) else { return nil }
        var parsed: [Int] = []
        for piece in pieces {
            guard !piece.isEmpty, piece.utf8.allSatisfy({ (48...57).contains($0) }),
                  piece.count == 1 || !piece.hasPrefix("0"),
                  let number = Int(piece), number >= 0 else { return nil }
            parsed.append(number)
        }
        while parsed.count > 1 && parsed.last == 0 { parsed.removeLast() }
        components = parsed
    }

    static func < (lhs: SemanticVersion, rhs: SemanticVersion) -> Bool {
        let count = max(lhs.components.count, rhs.components.count)
        for index in 0..<count {
            let left = index < lhs.components.count ? lhs.components[index] : 0
            let right = index < rhs.components.count ? rhs.components[index] : 0
            if left != right { return left < right }
        }
        return false
    }
}

/// Release ordering is independent from the numeric runtime/protocol version.
/// Legacy provenance is unknown: wait for stable rather than risk replacing a
/// historical stable with an older beta of the same base.
struct EngineReleaseIdentity: Comparable, Sendable {
    let version: SemanticVersion
    let rawValue: String
    let beta: Int?
    let legacy: Bool
    init?(_ value: String) {
        let raw = value.hasPrefix("engine-v") ? String(value.dropFirst(8)) : value
        let legacy = raw.hasSuffix("-legacy")
        let parts = (legacy ? String(raw.dropLast(7)) : raw).components(separatedBy: "-beta.")
        guard (1...2).contains(parts.count),
              parts[0].split(separator: ".", omittingEmptySubsequences: false).count == 3,
              parts[0].utf8.allSatisfy({ (48...57).contains($0) || $0 == 46 }),
              let version = SemanticVersion(parts[0]) else { return nil }
        var beta: Int?
        if parts.count == 2 {
            guard !legacy, !parts[1].hasPrefix("0"),
                  parts[1].utf8.allSatisfy({ (48...57).contains($0) }),
                  let number = Int(parts[1]), number > 0 else { return nil }
            beta = number
        }
        self.version = version; self.rawValue = raw; self.beta = beta; self.legacy = legacy
    }
    static func < (lhs: Self, rhs: Self) -> Bool {
        if lhs.version != rhs.version { return lhs.version < rhs.version }
        if lhs.legacy != rhs.legacy {
            return lhs.legacy ? rhs.beta == nil : lhs.beta != nil
        }
        switch (lhs.beta, rhs.beta) {
        case let (.some(a), .some(b)): return a < b
        case (.some, .none): return true
        default: return false
        }
    }
}

@MainActor
final class UpdateManager: ObservableObject {
    nonisolated static let repository = "0xZKnw/trellis"

    @Published private(set) var state: AppUpdateState = .idle
    @Published private(set) var latestRelease: AppUpdateRelease?
    @Published private(set) var engineState: AppUpdateState = .idle
    @Published private(set) var engineRelease: AppUpdateRelease?
    @Published private(set) var downloadProgress: UpdateDownloadProgress?
    @Published private(set) var engineDownloadProgress: UpdateDownloadProgress?
    @Published private(set) var currentEngineVersion: String
    @Published private(set) var updateChannel: UpdateChannel
    /// The last installation that failed after the app had quit, until dismissed or retried.
    @Published private(set) var installFailure: UpdateInstallFailure?

    private let installFailureRecord: URL?
    private var runtimeObservation: AnyCancellable?
    private var identityRefreshID = UUID()
    private let preferences: UserDefaults
    private let session: URLSession
    private let cacheDirectory: URL?
    private var updateOperationID = UUID()

    let currentVersion: String
    let currentBuild: Int
    var installedVersionLabel: String {
        if let release = Bundle.main.object(forInfoDictionaryKey: "MLXL3ReleaseVersion") as? String,
            release.hasPrefix(currentVersion + "-beta.")
        {
            return "\(release) (\(currentBuild))"
        }
        return "\(currentVersion) (\(currentBuild))"
    }

    private let releasesURL: URL
    private var updateTask: Task<Void, Never>?
    private var didRunAutomaticCheck = false

    init(
        currentVersion: String = Bundle.main.object(
            forInfoDictionaryKey: "CFBundleShortVersionString"
        ) as? String ?? "0.0.0",
        currentBuild: Int? = nil,
        releasesURL: URL = URL(
            string: "https://api.github.com/repos/0xZKnw/trellis/releases?per_page=100"
        )!,
        preferences: UserDefaults = .standard,
        session: URLSession = .shared,
        cacheDirectory: URL? = nil,
        installFailureRecord: URL? = nil
    ) {
        self.currentVersion = currentVersion
        self.currentBuild = currentBuild ?? Int(Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "0") ?? 0
        self.releasesURL = releasesURL
        self.currentEngineVersion = EngineRuntimeStore.bundledVersion
        self.preferences = preferences
        self.session = session
        self.cacheDirectory = cacheDirectory
        self.installFailureRecord = installFailureRecord
        self.updateChannel = UpdateChannel(rawValue: preferences.string(forKey: "updates.channel") ?? "") ?? .stable
        runtimeObservation = NotificationCenter.default.publisher(for: EngineRuntimeStore.identityChanged)
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in
                Task { @MainActor [weak self] in await self?.refreshEngineIdentity() }
            }
        Task { [weak self] in await self?.refreshEngineIdentity() }

    }

    deinit {
        updateTask?.cancel()
    }

    func refreshEngineIdentity() async {
        let ticket = UUID()
        identityRefreshID = ticket
        let identity = await Task.detached(priority: .utility) {
            // Old engines from earlier updates are removed once the current one is known.
            EngineRuntimeStore.pruneUnused()
            return EngineRuntimeStore.installedVersion()
        }.value
        guard ticket == identityRefreshID else { return }
        currentEngineVersion = identity
    }

    var hasAppUpdate: Bool {
        switch state {
        case .downloading, .ready, .installing:
            return true
        default:
            guard let latestRelease,
                  let current = SemanticVersion(currentVersion),
                  let latest = SemanticVersion(latestRelease.version)
            else { return false }
            return latest > current || (latest == current && latestRelease.build > currentBuild)
        }
    }

    var hasAvailableUpdate: Bool { hasAppUpdate || hasEngineUpdate }
    var hasEngineUpdate: Bool {
        switch engineState {
        case .downloading, .ready, .installing: true
        default:
            if let release = engineRelease, let current = EngineReleaseIdentity(currentEngineVersion),
               let latest = EngineReleaseIdentity(release.tag) { latest > current } else { false }
        }
    }
    var hasReadyUpdate: Bool { state.readyRelease != nil || engineState.readyRelease != nil }
    var isBusy: Bool { state.isBusy || engineState.isBusy }
    var isInstalling: Bool {
        if case .installing = state { return true }
        if case .installing = engineState { return true }
        return false
    }

    nonisolated static var logDirectory: URL {
        FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0]
            .appending(path: "Logs/MLXL3", directoryHint: .isDirectory)
    }
    nonisolated static var installerLog: URL { logDirectory.appending(path: "updater.log") }
    /// The installer records a failure or the build expected at next launch.
    nonisolated static var defaultInstallFailureRecord: URL { logDirectory.appending(path: "update-failure") }

    /// Reads and removes the installer's failure record. A record for a release this app
    /// already is (or is newer than) is stale and ignored. True when a failure is shown.
    @discardableResult
    func loadInstallFailure() -> Bool {
        guard let installFailureRecord else { return false }
        installFailure = Self.takeInstallFailure(
            at: installFailureRecord, currentVersion: currentVersion, currentBuild: currentBuild)
        return installFailure != nil
    }

    nonisolated static func takeInstallFailure(
        at url: URL, currentVersion: String, currentBuild: Int
    ) -> UpdateInstallFailure? {
        // Never through a symbolic link, and a regular file only (the descriptor is checked,
        // not a cached attribute of the path). Removed whatever it holds: it is shown once.
        let descriptor = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard descriptor >= 0 else { return nil }
        defer { Darwin.close(descriptor) }
        var status = stat()
        guard fstat(descriptor, &status) == 0, status.st_mode & S_IFMT == S_IFREG else { return nil }
        _ = Darwin.unlink(url.path)
        var bytes = [UInt8](repeating: 0, count: 65)
        let count = Darwin.read(descriptor, &bytes, bytes.count)
        guard (0...64).contains(count), let text = String(bytes: bytes.prefix(count), encoding: .utf8),
              let failure = UpdateInstallFailure(record: text.hasSuffix("\n") ? String(text.dropLast()) : text),
              let failed = SemanticVersion(failure.version), let current = SemanticVersion(currentVersion),
              failed > current || (failed == current && failure.build > currentBuild) else { return nil }
        return failure
    }

    func dismissInstallFailure() { installFailure = nil }

    func openInstallerLog() {
        NSWorkspace.shared.activateFileViewerSelecting([Self.installerLog])
    }

    func startAutomaticCheck() {
        guard !didRunAutomaticCheck else { return }
        didRunAutomaticCheck = true
        checkForUpdates()
    }

    func setUpdateChannel(_ channel: UpdateChannel) {
        guard channel != updateChannel, !isInstalling else { return }
        updateOperationID = UUID()
        updateTask?.cancel()
        updateTask = nil
        updateChannel = channel
        preferences.set(channel.rawValue, forKey: "updates.channel")
        latestRelease = nil
        engineRelease = nil
        state = .idle
        engineState = .idle
        downloadProgress = nil
        engineDownloadProgress = nil
    }

    func checkForUpdates() {
        guard !isBusy else { return }
        updateTask?.cancel()
        updateOperationID = UUID()
        let operation = updateOperationID
        let selectedChannel = updateChannel
        latestRelease = nil
        engineRelease = nil
        downloadProgress = nil
        engineDownloadProgress = nil
        state = .checking
        engineState = .checking
        updateTask = Task { [weak self] in
            guard let self else { return }
            do {
                let data = try await Self.fetchReleases(from: releasesURL, currentVersion: currentVersion, session: session)
                try Task.checkCancellation()
                guard operation == updateOperationID else { return }
                var release = try Self.selectRelease(data, channel: .app, updateChannel: selectedChannel)
                // Engine tags can push Desktop off the first page. Only then do we
                // need GitHub's latest stable release. Keep the engine list on failure.
                if release == nil, releasesURL.host == "api.github.com",
                    releasesURL.path == "/repos/\(Self.repository)/releases"
                {
                    do {
                        let latest = try await Self.fetchReleases(
                            from: URL(string: "https://api.github.com/repos/\(Self.repository)/releases/latest")!,
                            currentVersion: currentVersion, session: session)
                        release = try Self.selectRelease(latest, channel: .app, updateChannel: .stable)
                        guard release != nil else { throw UpdateError.missingDiskImage }
                    } catch {
                        guard !Task.isCancelled, operation == updateOperationID else { return }
                        state = .failed(error.localizedDescription)
                    }
                    guard !Task.isCancelled, operation == updateOperationID else { return }
                }
                latestRelease = release
                if let release, let current = SemanticVersion(currentVersion),
                   let latest = SemanticVersion(release.version),
                   latest > current || (latest == current && release.build > currentBuild) {
                    state = .downloading(release)
                    do {
                        let diskImage = try await Self.downloadAndVerify(release: release, session: session, cacheDirectory: cacheDirectory) { [weak self] progress in
                            guard let self, operation == self.updateOperationID,
                                  self.state == .downloading(release) else { return }
                            if self.downloadProgress?.isVerifying == true && !progress.isVerifying && progress.transfer.completed > 0 { return }
                            self.downloadProgress = progress
                        }
                        try Task.checkCancellation()
                        guard operation == updateOperationID else { return }
                        state = .ready(release: release, diskImage: diskImage)
                    } catch {
                        guard !Task.isCancelled, operation == updateOperationID else { return }
                        state = .failed(error.localizedDescription)
                    }
                } else if state == .checking {
                    state = .upToDate(checkedAt: Date())
                }
                let engine = try Self.selectRelease(data, channel: .engine, updateChannel: selectedChannel)
                engineRelease = engine
                await refreshEngineIdentity()
                guard !Task.isCancelled, operation == updateOperationID else { return }
                if let engine, let current = EngineReleaseIdentity(currentEngineVersion),
                   let latest = EngineReleaseIdentity(engine.tag), latest > current {
                    engineState = .downloading(engine)
                    do {
                        let archive = try await Self.downloadAndVerify(release: engine, session: session, cacheDirectory: cacheDirectory) { [weak self] progress in
                            guard let self, operation == self.updateOperationID,
                                  self.engineState == .downloading(engine) else { return }
                            if self.engineDownloadProgress?.isVerifying == true && !progress.isVerifying && progress.transfer.completed > 0 { return }
                            self.engineDownloadProgress = progress
                        }
                        try Task.checkCancellation()
                        guard operation == updateOperationID else { return }
                        engineState = .ready(release: engine, diskImage: archive)
                    } catch {
                        guard !Task.isCancelled, operation == updateOperationID else { return }
                        engineState = .failed(error.localizedDescription)
                    }
                } else { engineState = .upToDate(checkedAt: Date()) }
                try Task.checkCancellation()
            } catch is CancellationError {
                guard operation == updateOperationID else { return }
                state = .idle
                engineState = .idle
            } catch {
                guard !Task.isCancelled, operation == updateOperationID else { return }
                if state == .checking { state = .failed(error.localizedDescription) }
                engineState = .failed(error.localizedDescription)
            }
        }
    }

    enum Installation { case restartApp, reloadEngine }

    func beginInstallation() async -> Installation? {
        guard !isBusy, hasReadyUpdate else { return nil }
        installFailure = nil
        var engineInstalled = false
        if case let .ready(release, archive) = engineState {
            engineState = .installing(release)
            let version = state.readyRelease?.version ?? currentVersion
            do {
                try await Task.detached(priority: .userInitiated) {
                    try EngineRuntimeStore.install(archive: archive, release: release, appVersion: version)
                }.value
                await refreshEngineIdentity()
                engineState = .upToDate(checkedAt: Date())
                engineInstalled = true
            } catch {
                engineState = .failed(error.localizedDescription)
            }
        }
        guard case let .ready(release, diskImage) = state else {
            return engineInstalled ? .reloadEngine : nil
        }
        state = .installing(release)
        let currentApp = Bundle.main.bundleURL
        let currentVersion = currentVersion
        let currentBuild = currentBuild
        do {
            try await Task.detached(priority: .userInitiated) {
                try Self.stageInstaller(diskImage: diskImage, currentApp: currentApp,
                                        currentVersion: currentVersion, currentBuild: currentBuild, release: release)
            }.value
            return .restartApp
        } catch {
            state = .failed(error.localizedDescription)
            return engineInstalled ? .reloadEngine : nil
        }
    }

    var releasePageURL: URL {
        if let page = latestRelease?.pageURL { return page }
        let suffix = updateChannel == .stable ? "/latest" : ""
        return URL(string: "https://github.com/\(Self.repository)/releases\(suffix)")!
    }

    func openReleasePage() {
        NSWorkspace.shared.open(releasePageURL)
    }

    private static func retryTransfer<T>(_ transfer: () async throws -> T) async throws -> T {
        for delay in [1, 2] {
            try Task.checkCancellation()
            do { return try await transfer() } catch {
                if let failure = error as? URLError {
                    guard
                        [.timedOut, .networkConnectionLost, .cannotConnectToHost, .dnsLookupFailed]
                            .contains(failure.code)
                    else { throw failure }
                } else if case UpdateError.http(let response) = error {
                    guard [408, 500, 502, 503, 504].contains(response.statusCode),
                        response.value(forHTTPHeaderField: "Retry-After") == nil
                    else { throw error }
                } else {
                    throw error
                }
                try await Task.sleep(for: .seconds(delay))
            }
        }
        try Task.checkCancellation()
        return try await transfer()
    }

    private static func fetchReleases(
        from url: URL,
        currentVersion: String,
        session: URLSession
    ) async throws -> Data {
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
        request.timeoutInterval = 20
        request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        request.setValue("2022-11-28", forHTTPHeaderField: "X-GitHub-Api-Version")
        request.setValue("MLXL3-Desktop/\(currentVersion)", forHTTPHeaderField: "User-Agent")

        return try await retryTransfer {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else { throw UpdateError.releaseLookupFailed }
            guard http.statusCode == 200 else { throw UpdateError.http(http) }
            guard data.count <= 16 * 1_024 * 1_024 else { throw UpdateError.invalidRelease }
            return data
        }
    }

    enum ReleaseChannel {
        case app, engine

        func assetPattern(versionPattern: String) -> String {
            switch self {
            case .app: return "^MLXL3-Desktop-v\(versionPattern)-b[0-9]+-Apple-Silicon\\.dmg$"
            case .engine: return "^MLXL3-Engine-v\(versionPattern)-arm64\\.tar\\.gz$"
            }
        }
    }

    nonisolated static func selectRelease(_ data: Data, channel: ReleaseChannel, updateChannel: UpdateChannel = .stable) throws -> AppUpdateRelease? {
        let payloads: [GitHubRelease]
        if let list = try? JSONDecoder().decode([GitHubRelease].self, from: data) { payloads = list }
        else { payloads = [try JSONDecoder().decode(GitHubRelease.self, from: data)] }
        let prefix = channel == .app ? "v" : "engine-v"
        let releases = payloads.compactMap { payload -> AppUpdateRelease? in
            guard !payload.draft, payload.tagName.hasPrefix(prefix) else { return nil }
            let rawVersion = String(payload.tagName.dropFirst(prefix.count))
            let parts = rawVersion.components(separatedBy: "-beta.")
            if parts.count == 1 {
                guard !payload.prerelease else { return nil }
            } else if parts.count == 2 {
                let suffix = parts[1]
                guard updateChannel == .beta, payload.prerelease,
                      !suffix.isEmpty, suffix.utf8.allSatisfy({ (48...57).contains($0) }),
                      !suffix.hasPrefix("0"), let number = Int(suffix), number > 0 else { return nil }
            } else { return nil }
            let version = parts[0]
            guard version.split(separator: ".", omittingEmptySubsequences: false).count == 3,
                  version.utf8.allSatisfy({ (48...57).contains($0) || $0 == 46 }),
                  SemanticVersion(version) != nil,
                  let page = URL(string: payload.htmlURL),
                  trustedURL(page, path: "/\(repository)/releases/tag/\(payload.tagName)") else { return nil }
            let pattern = channel.assetPattern(versionPattern: NSRegularExpression.escapedPattern(for: rawVersion))
            let assets = payload.assets.compactMap { asset -> AppUpdateAsset? in
                guard asset.name.range(of: pattern, options: .regularExpression) != nil,
                      asset.size > 0, asset.size <= 1_500_000_000,
                      let digest = asset.digest, validDigest(digest),
                      let url = URL(string: asset.browserDownloadURL),
                      trustedURL(url, path: "/\(repository)/releases/download/\(payload.tagName)/\(asset.name)") else { return nil }
                return AppUpdateAsset(name: asset.name, downloadURL: url, size: asset.size, digest: digest)
            }
            guard let asset = assets.max(by: { $0.name.localizedStandardCompare($1.name) == .orderedAscending }) else { return nil }
            return AppUpdateRelease(version: version, tag: payload.tagName, title: payload.name ?? payload.tagName,
                                    notes: payload.body ?? "", pageURL: page, asset: asset)
        }
        return releases.max {
            let left = SemanticVersion($0.version)!, right = SemanticVersion($1.version)!
            if left != right { return left < right }
            if $0.build != $1.build { return $0.build < $1.build }
            switch ($0.betaNumber, $1.betaNumber) {
            case let (.some(a), .some(b)): return a < b
            case (.some, .none): return true
            default: return false
            }
        }
    }

    nonisolated static func trustedURL(_ url: URL, path: String) -> Bool {
        url.scheme == "https" && url.host == "github.com" && url.port == nil
            && url.user == nil && url.password == nil && url.query == nil && url.fragment == nil && url.path == path
    }

    nonisolated static func validDigest(_ digest: String) -> Bool {
        digest.hasPrefix("sha256:") && digest.count == 71 && digest.dropFirst(7).utf8.allSatisfy {
            (48...57).contains($0) || (65...70).contains($0) || (97...102).contains($0)
        }
    }

    private static func downloadAndVerify(release: AppUpdateRelease, session: URLSession, cacheDirectory: URL?,
                                         progress: @escaping @MainActor @Sendable (UpdateDownloadProgress) -> Void = { _ in }) async throws -> URL {
        try Task.checkCancellation()
        let cacheRoot = cacheDirectory ?? FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appending(path: "io.mlxl3.desktop/Updates", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: cacheRoot, withIntermediateDirectories: true)
        let destination = cacheRoot.appending(path: release.asset.name)

        var initial = UpdateDownloadProgress(transfer: ModelDownloadProgress(total: Double(release.asset.size)))
        if FileManager.default.fileExists(atPath: destination.path) {
            initial.isVerifying = true
            progress(initial)
            if try await verifyAsset(at: destination, asset: release.asset) {
                try Task.checkCancellation()
                pruneCache(cacheRoot, keeping: destination)
                return destination
            }
        }
        var request = URLRequest(url: release.asset.downloadURL, cachePolicy: .reloadIgnoringLocalCacheData)
        request.timeoutInterval = 30
        request.setValue("MLXL3-Desktop", forHTTPHeaderField: "User-Agent")
        let staged = cacheRoot.appending(path: UUID().uuidString + ".download")
        defer { try? FileManager.default.removeItem(at: staged) }
        let delegate = try await retryTransfer {
            initial.isVerifying = false
            progress(initial)
            let delegate = UpdateDownloadDelegate(size: release.asset.size, location: staged) { value in
                Task { @MainActor in progress(value) }
            }
            try await delegate.download(request, configuration: session.configuration)
            return delegate
        }
        var final = delegate.snapshot
        final.isVerifying = true
        progress(final)
        guard try await verifyAsset(at: staged, asset: release.asset) else {
            throw UpdateError.integrityCheckFailed
        }
        try Task.checkCancellation()
        if FileManager.default.fileExists(atPath: destination.path) {
            try FileManager.default.removeItem(at: destination)
        }
        try FileManager.default.moveItem(at: staged, to: destination)
        pruneCache(cacheRoot, keeping: destination)
        return destination
    }

    /// Drops older downloads of the same family (Desktop DMG or engine archive)
    /// once a newer one is verified; other families and unrelated files stay.
    nonisolated static func pruneCache(_ root: URL, keeping kept: URL) {
        let name = kept.lastPathComponent
        let version = #"[0-9]+\.[0-9]+\.[0-9]+(?:-beta\.[1-9][0-9]*)?"#
        let families = [ReleaseChannel.app, .engine].map { $0.assetPattern(versionPattern: version) }
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey]
        guard let pattern = families.first(where: { name.range(of: $0, options: .regularExpression) != nil }),
              let entries = try? FileManager.default.contentsOfDirectory(
                at: root, includingPropertiesForKeys: Array(keys), options: [.skipsHiddenFiles])
        else { return }
        for entry in entries where entry.lastPathComponent != name {
            guard entry.lastPathComponent.range(of: pattern, options: .regularExpression) != nil,
                  let values = try? entry.resourceValues(forKeys: keys),
                  values.isRegularFile == true, values.isSymbolicLink == false else { continue }
            // A directory replacing the checked file must never be removed recursively.
            _ = Darwin.unlink(entry.path)
        }
    }

    static func verifyAsset(at url: URL, asset: AppUpdateAsset) async throws -> Bool {
        let values = try url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey])
        guard values.isRegularFile == true, values.isSymbolicLink != true else { return false }
        if asset.size > 0, Int64(values.fileSize ?? -1) != asset.size { return false }
        guard let digest = asset.digest, validDigest(digest) else {
            throw UpdateError.missingDigest
        }
        let expected = String(digest.dropFirst("sha256:".count)).lowercased()
        let actual = try await Task.detached(priority: .utility) {
            try sha256(at: url)
        }.value
        return actual == expected
    }

    nonisolated static func sha256(at url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let data = try handle.read(upToCount: 4 * 1_024 * 1_024) ?? Data()
            if data.isEmpty { break }
            hasher.update(data: data)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    nonisolated private static func stageInstaller(
        diskImage: URL,
        currentApp: URL,
        currentVersion: String,
        currentBuild: Int,
        release: AppUpdateRelease
    ) throws {
        guard currentApp.pathExtension == "app" else { throw UpdateError.notRunningFromApp }
        let parent = currentApp.deletingLastPathComponent()
        guard FileManager.default.isWritableFile(atPath: parent.path),
              try currentApp.resourceValues(forKeys: [.volumeIsReadOnlyKey]).volumeIsReadOnly != true
        else { throw UpdateError.applicationNotWritable }

        guard try verifyFile(source: diskImage, asset: release.asset) else { throw UpdateError.integrityCheckFailed }
        let mount = try mountDiskImage(diskImage)
        var shouldDetach = true
        defer {
            if shouldDetach { try? detachDiskImage(mount) }
        }

        let entries = try FileManager.default.contentsOfDirectory(
            at: mount,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        )
        guard let sourceApp = entries.first(where: {
            $0.pathExtension == "app" && ["Trellis Desktop.app", "MLXL3 Desktop.app"].contains($0.lastPathComponent)
        }) ?? entries.first(where: { $0.pathExtension == "app" }) else {
            throw UpdateError.invalidDiskImage
        }
        try validateApplication(sourceApp, newerThan: currentVersion, currentBuild: currentBuild, release: release)
        // Validate the bundled Rust/Metal runtime before stopping the working app.
        _ = try runProcess(sourceApp.appending(path: "Contents/Resources/runtime/mlxl3").path,
                           arguments: ["list", "--json"])

        let helperRoot = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appending(path: "io.mlxl3.desktop/Installers", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: helperRoot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: logDirectory, withIntermediateDirectories: true)
        let logURL = installerLog
        let helper = helperRoot.appending(path: "install-\(UUID().uuidString).zsh")
        try installerScript.write(to: helper, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o700],
            ofItemAtPath: helper.path
        )
        _ = try runProcess("/bin/zsh", arguments: ["-n", helper.path])

        try spawnDetached(
            "/bin/zsh",
            arguments: [
                "/bin/zsh", "-f",
                helper.path,
                String(ProcessInfo.processInfo.processIdentifier),
                sourceApp.path,
                currentApp.path,
                mount.path,
                logURL.path,
                release.version,
                String(release.build),
                defaultInstallFailureRecord.path,
            ]
        )
        shouldDetach = false
    }

    nonisolated private static func spawnDetached(
        _ executable: String,
        arguments: [String]
    ) throws {
        // The installer must survive termination of the GUI's process group.
        // Don't keep the app's pipes, open files or controlling terminal alive.
        func check(_ result: Int32) throws {
            guard result == 0 else { throw UpdateError.commandFailed(String(cString: strerror(result))) }
        }
        var attributes: posix_spawnattr_t?
        try check(posix_spawnattr_init(&attributes))
        defer { posix_spawnattr_destroy(&attributes) }
        try check(posix_spawnattr_setflags(&attributes, Int16(POSIX_SPAWN_SETSID | POSIX_SPAWN_CLOEXEC_DEFAULT)))
        var actions: posix_spawn_file_actions_t?
        try check(posix_spawn_file_actions_init(&actions))
        defer { posix_spawn_file_actions_destroy(&actions) }
        for descriptor in [STDIN_FILENO, STDOUT_FILENO, STDERR_FILENO] {
            try check(posix_spawn_file_actions_addopen(&actions, descriptor, "/dev/null", O_RDWR, 0))
        }

        var processID: pid_t = 0
        var argv = arguments.map { strdup($0) }
        argv.append(nil)
        defer {
            for pointer in argv where pointer != nil { free(pointer) }
        }
        let result = executable.withCString { executablePath in
            argv.withUnsafeMutableBufferPointer { buffer in
                posix_spawn(
                    &processID,
                    executablePath,
                    &actions,
                    &attributes,
                    buffer.baseAddress!,
                    environ
                )
            }
        }
        try check(result)
    }

    nonisolated private static func validateApplication(
        _ app: URL,
        newerThan currentVersion: String,
        currentBuild: Int,
        release: AppUpdateRelease
    ) throws {
        _ = try runProcess(
            "/usr/bin/codesign",
            arguments: ["--verify", "--deep", "--strict", app.path]
        )
        let infoURL = app.appending(path: "Contents/Info.plist")
        let data = try Data(contentsOf: infoURL)
        guard let info = try PropertyListSerialization.propertyList(
            from: data,
            format: nil
        ) as? [String: Any],
              info["CFBundleIdentifier"] as? String == "io.mlxl3.desktop",
              let version = info["CFBundleShortVersionString"] as? String,
              let current = SemanticVersion(currentVersion),
              let incoming = SemanticVersion(version),
              version == release.version,
              Int(info["CFBundleVersion"] as? String ?? "0") == release.build,
              let minimumOS = info["LSMinimumSystemVersion"] as? String,
              let required = SemanticVersion(minimumOS),
              let installedOS = SemanticVersion(EngineRuntimeStore.osVersion), installedOS >= required,
              incoming > current || (incoming == current && (Int(info["CFBundleVersion"] as? String ?? "0") ?? 0) > currentBuild)
        else { throw UpdateError.invalidApplication }
        _ = try runProcess("/usr/bin/lipo", arguments: [app.appending(path: "Contents/MacOS/MLXL3Studio").path, "-verify_arch", "arm64"])
        let runtime = app.appending(path: "Contents/Resources/runtime")
        let engineVersion = try EngineRuntimeStore.readManifest(runtime).version
        try EngineRuntimeStore.verify(runtime, appVersion: version, expectedVersion: engineVersion)
    }

    nonisolated private static func verifyFile(source: URL, asset: AppUpdateAsset) throws -> Bool {
        let values = try source.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey])
        guard values.isRegularFile == true, values.isSymbolicLink != true,
              values.fileSize.map(Int64.init) == asset.size,
              let digest = asset.digest, validDigest(digest) else { return false }
        return try sha256(at: source) == digest.dropFirst(7).lowercased()
    }

    nonisolated private static func mountDiskImage(_ diskImage: URL) throws -> URL {
        let data = try runProcess(
            "/usr/bin/hdiutil",
            arguments: ["attach", "-nobrowse", "-readonly", "-plist", diskImage.path]
        )
        guard let plist = try PropertyListSerialization.propertyList(
            from: data,
            format: nil
        ) as? [String: Any],
              let entities = plist["system-entities"] as? [[String: Any]],
              let mountPath = entities.compactMap({ $0["mount-point"] as? String }).first
        else { throw UpdateError.invalidDiskImage }
        return URL(fileURLWithPath: mountPath, isDirectory: true)
    }

    nonisolated private static func detachDiskImage(_ mount: URL) throws {
        _ = try runProcess("/usr/bin/hdiutil", arguments: ["detach", mount.path, "-quiet"])
    }

    nonisolated static func runProcess(
        _ executable: String,
        arguments: [String],
        outputLimit: Int = 256 * 1_024 * 1_024,
        timeout: TimeInterval = 60
    ) throws -> Data {
        let process = Process()
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("mlxl3-updater-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let outURL = root.appendingPathComponent("stdout")
        let errURL = root.appendingPathComponent("stderr")
        FileManager.default.createFile(atPath: outURL.path, contents: nil)
        FileManager.default.createFile(atPath: errURL.path, contents: nil)
        let output = try FileHandle(forWritingTo: outURL)
        let errors = try FileHandle(forWritingTo: errURL)
        defer { try? output.close(); try? errors.close() }
        let finished = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in finished.signal() }
        // Pass metadata as positional arguments and bound output on disk.
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", "ulimit -f \"$1\" || exit 77; shift; exec \"$@\"", "mlxl3-helper",
                             String(max(1, (outputLimit + 511) / 512)), executable] + arguments
        process.standardOutput = output
        process.standardError = errors
        try process.run()
        if finished.wait(timeout: .now() + timeout) == .timedOut {
            process.terminate()
            if finished.wait(timeout: .now() + 2) == .timedOut { Darwin.kill(process.processIdentifier, SIGKILL) }
            process.waitUntilExit()
            throw UpdateError.commandFailed("Update helper timed out")
        }
        guard (try outURL.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0) <= outputLimit,
              (try errURL.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0) <= outputLimit else {
            throw UpdateError.commandFailed("Update helper output limit exceeded")
        }
        let data = try Data(contentsOf: outURL)
        let errorData = try Data(contentsOf: errURL)
        guard process.terminationStatus == 0 else {
            let message = String(data: errorData, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            throw UpdateError.commandFailed(message ?? executable)
        }
        return data
    }

    nonisolated static let installerScript = #"""
#!/bin/zsh
set -u
parent_pid="$1"
source_app="$2"
destination_app="$3"
mount_path="$4"
log_path="$5"
backup_app="${destination_app}.mlxl3-backup"
stage_dir=""
expected_version="$6"
expected_build="$7"
failure_path="${8:-}"
replacing=0
record_result() {
    [[ -n "$failure_path" ]] || return 0
    print -r -- "$expected_version $expected_build $1" > "${failure_path}.$$" \
        && /bin/mv -f "${failure_path}.$$" "$failure_path"
}
cleanup() {
    # `status` is read-only in zsh: assigning it aborted cleanup and leaked mounts.
    local exit_code="$?"
    trap '' HUP INT TERM
    if (( replacing )) && [[ -d "$backup_app" ]]; then
        if [[ -e "$destination_app" ]]; then
            /bin/mv "$destination_app" "$stage_dir/rejected.app" || echo "could not move failed replacement"
        fi
        if [[ ! -e "$destination_app" && ! -L "$destination_app" ]]; then
            /bin/mv "$backup_app" "$destination_app" || echo "restore failed; previous app at $backup_app"
        fi
    fi
    [[ -z "$stage_dir" ]] || /bin/rm -rf "$stage_dir"
    /usr/bin/hdiutil detach "$mount_path" -quiet >/dev/null 2>&1 || true
    if (( exit_code != 0 )); then
        # The app has quit by now. A failure used to leave nothing running and no
        # message: the previous app is reopened and told why (it reads this record).
        echo "update failed with exit code $exit_code; previous application kept"
        record_result "$exit_code" || echo "could not record installer failure"
        # Without -n: a previous app that is still running is only brought forward.
        [[ ! -d "$destination_app" ]] || /usr/bin/open "$destination_app" \
            || echo "previous application could not be reopened"
    fi
    return "$exit_code"
}
trap cleanup EXIT
trap 'echo "installer interrupted by SIGHUP"; exit 23' HUP
trap 'echo "installer interrupted by SIGINT"; exit 23' INT
trap 'echo "installer interrupted by SIGTERM"; exit 23' TERM

exec >> "$log_path" 2>&1
echo "[$(/bin/date -u +%Y-%m-%dT%H:%M:%SZ)] update start"
echo "source=$source_app"
echo "destination=$destination_app"
echo "target=$expected_version build=$expected_build"

parent_is_alive() {
    local state
    state="$(/bin/ps -o stat= -p "$parent_pid" 2>/dev/null | /usr/bin/tr -d ' ')"
    [[ -n "$state" && "$state" != Z* ]]
}

for _ in {1..300}; do
    if ! parent_is_alive; then
        break
    fi
    /bin/sleep 0.1
done

if parent_is_alive; then
    echo "parent process did not terminate"
    exit 22
fi

# Copy and verify before moving the working application. A failed copy or
# signature/version check leaves both the installed app and its backup intact.
stage_dir="$(/usr/bin/mktemp -d "${destination_app}.mlxl3-stage-XXXXXXXX")" || exit 21
staged_app="$stage_dir/new.app"
/usr/bin/ditto "$source_app" "$staged_app" || exit 21
/usr/bin/codesign --verify --deep --strict "$staged_app" || exit 24
/usr/bin/lipo "$staged_app/Contents/MacOS/MLXL3Studio" -verify_arch arm64 || exit 24
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$staged_app/Contents/Info.plist")" == "$expected_version" ]] || exit 24
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$staged_app/Contents/Info.plist")" == "$expected_build" ]] || exit 24
"$staged_app/Contents/Resources/runtime/mlxl3" runtime-info || exit 24

# A locked backup from an earlier installation must not block this one.
# Never move a bundle *into* an existing directory or follow a dangling link.
old_backup="${backup_app}.previous-$$"
[[ ! -e "$old_backup" && ! -L "$old_backup" ]] || exit 20
if [[ -e "$backup_app" || -L "$backup_app" ]]; then
    if ! /bin/mv "$backup_app" "$old_backup"; then
        backup_app="$old_backup"
        echo "older backup retained; using $backup_app"
    fi
fi
[[ -d "$destination_app" && ! -L "$destination_app" ]] || exit 20
# Arm rollback before mv: zsh may deliver a pending signal immediately after it.
replacing=1
/bin/mv "$destination_app" "$backup_app" || exit 20
/bin/mv "$staged_app" "$destination_app" || exit 21
# open returning zero only acknowledges the request. The next app consumes
# this record silently if its actual version/build meets the target.
record_result 26 || echo "could not record expected launch"
/usr/bin/open -n "$destination_app" || exit 25
replacing=0
echo "new application installed; launch requested; previous application at $backup_app"
for stale in "${destination_app}.mlxl3-backup".previous-<->(N); do
    [[ "$stale" == "$backup_app" ]] || /bin/rm -rf "$stale"
done

/bin/rm -f "$0"
"""#
}

private struct GitHubRelease: Decodable, Sendable {
    let tagName: String
    let name: String?
    let body: String?
    let htmlURL: String
    let draft: Bool
    let prerelease: Bool
    let assets: [GitHubAsset]

    enum CodingKeys: String, CodingKey {
        case tagName = "tag_name"
        case name
        case body
        case htmlURL = "html_url"
        case draft
        case prerelease
        case assets
    }
}

private struct GitHubAsset: Decodable, Sendable {
    let name: String
    let browserDownloadURL: String
    let size: Int64
    let digest: String?

    enum CodingKeys: String, CodingKey {
        case name
        case browserDownloadURL = "browser_download_url"
        case size
        case digest
    }
}

enum UpdateError: LocalizedError {
    case http(HTTPURLResponse)
    case releaseLookupFailed
    case invalidRelease
    case invalidVersion(String)
    case missingDiskImage
    case downloadFailed
    case missingDigest
    case integrityCheckFailed
    case notRunningFromApp
    case applicationNotWritable
    case invalidDiskImage
    case invalidApplication
    case commandFailed(String)

    var errorDescription: String? {
        switch self {
        case .http(let response):
            if response.statusCode == 429 || response.value(forHTTPHeaderField: "X-RateLimit-Remaining") == "0" {
                L(
                    "Limite de requêtes GitHub atteinte (HTTP \(response.statusCode)). Réessaie plus tard.",
                    "GitHub request limit reached (HTTP \(response.statusCode)). Try again later.")
            } else {
                L(
                    "GitHub a renvoyé une erreur HTTP \(response.statusCode). Réessaie dans quelques instants.",
                    "GitHub returned HTTP \(response.statusCode). Try again shortly.")
            }
        case .releaseLookupFailed:
            L("GitHub ne répond pas correctement. Réessaie dans quelques instants.", "GitHub is not responding correctly. Try again shortly.")
        case .invalidRelease:
            L("La dernière release GitHub n’est pas valide.", "The latest GitHub release is invalid.")
        case let .invalidVersion(version):
            L("Version de release invalide : \(version).", "Invalid release version: \(version).")
        case .missingDiskImage:
            L("Cette release ne contient pas de DMG Apple Silicon.", "This release has no Apple Silicon DMG.")
        case .downloadFailed:
            L("Le téléchargement de la mise à jour a échoué.", "The update download failed.")
        case .missingDigest:
            L("GitHub n’a pas fourni l’empreinte SHA-256 de la release.", "GitHub did not provide a SHA-256 checksum for the release.")
        case .integrityCheckFailed:
            L("L’empreinte SHA-256 du DMG ne correspond pas à la release GitHub.", "The DMG checksum does not match the GitHub release.")
        case .notRunningFromApp:
            L("L’installation automatique fonctionne depuis Trellis Desktop.app.", "Automatic installation requires Trellis Desktop.app.")
        case .applicationNotWritable:
            L("Trellis Desktop doit être placé dans un dossier modifiable, par exemple Applications.", "Trellis Desktop must be in a writable folder, such as Applications.")
        case .invalidDiskImage:
            L("Le DMG téléchargé ne contient pas une application Trellis valide.", "The downloaded DMG does not contain a valid Trellis app.")
        case .invalidApplication:
            L("La nouvelle application a une identité ou une version invalide.", "The new app has an invalid identity or version.")
        case let .commandFailed(message):
            L("La préparation de la mise à jour a échoué : \(message)", "Update preparation failed: \(message)")
        }
    }
}
