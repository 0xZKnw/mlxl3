import Foundation

// Compiled with UpdateManager.swift so the real private preflight is exercised.
extension UpdateManager {
    // This runs in a disposable parent process. Never signal the test runner's group.
    nonisolated static func simulateQuit(_ args: [String]) throws {
        let parent = getpid()
        guard getpgrp() == parent || setpgid(0, 0) == 0, getpgrp() == parent,
            getpgid(getppid()) != parent
        else { throw POSIXError(.EPERM) }
        let command = ["/bin/zsh", "-f", args[0], String(parent)] + args.dropFirst()
        try spawnDetached("/bin/zsh", arguments: command)
        let deadline = Date().addingTimeInterval(5)
        while Date() < deadline {
            if let log = try? String(contentsOfFile: args[4], encoding: .utf8), log.contains("destination=") {
                // Only the parent ignores TERM. The spawned installer already has its traps.
                signal(SIGTERM, SIG_IGN)
                guard kill(-parent, SIGTERM) == 0 else { throw POSIXError(.ESRCH) }
                return
            }
            Thread.sleep(forTimeInterval: 0.02)
        }
        throw UpdateError.commandFailed("Installer never started")
    }

    nonisolated static func checkApplicationPreflight(
        _ app: URL, release: AppUpdateRelease, currentVersion: String = "1.4.3",
        currentBuild: Int = 25
    ) throws {
        try validateApplication(
            app, newerThan: currentVersion, currentBuild: currentBuild, release: release)
    }

    nonisolated static func checkDiskImagePreflight(_ image: URL, version: String) throws {
        let mount = try mountDiskImage(image)
        do {
            let app = mount.appendingPathComponent("MLXL3 Desktop.app")
            let release = AppUpdateRelease(
                version: version, tag: "v" + version, title: "DMG preflight", notes: "",
                pageURL: image,
                asset: AppUpdateAsset(name: image.lastPathComponent, downloadURL: image,
                    size: Int64(try image.resourceValues(forKeys: [.fileSizeKey]).fileSize!), digest: nil))
            try checkApplicationPreflight(app, release: release)
            _ = try runProcess(app.appendingPathComponent("Contents/Resources/runtime/mlxl3").path,
                arguments: ["list", "--json"])
        } catch {
            try detachDiskImage(mount)
            throw error
        }
        try detachDiskImage(mount)
    }
}

@main struct UpdaterApplicationCheck {
    static func main() throws {
        // Signed Mach-O doubles exercise the real installer, without MLX or a user app.
        let executable = URL(fileURLWithPath: CommandLine.arguments[0])
        if CommandLine.arguments.count == 10, CommandLine.arguments[1] == "--simulate-quit" {
            try UpdateManager.simulateQuit(Array(CommandLine.arguments.dropFirst(2)))
            return
        }
        if executable.lastPathComponent == "mlxl3" {
            precondition(CommandLine.arguments.dropFirst() == ["runtime-info"]
                || CommandLine.arguments.dropFirst() == ["list", "--json"])
            print(CommandLine.arguments[1] == "runtime-info"
                ? #"{"bridge_protocol":1,"version":"1.4.5","backend":"mlx","mlx_enabled":true}"# : "[]")
            return
        }
        if executable.lastPathComponent == "MLXL3Studio" {
            // A fixture app asked to prove that it was launched.
            let request = executable.deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("Resources/launch-marker")
            if let marker = try? String(contentsOf: request, encoding: .utf8) {
                try Data("launched".utf8).write(to: URL(fileURLWithPath: marker))
            }
            return
        }
        precondition(CommandLine.arguments.count == 2 || CommandLine.arguments.count == 4)
        let files = FileManager.default
        let root = files.temporaryDirectory.appendingPathComponent("mlxl3-app-preflight-" + UUID().uuidString)
        try files.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? files.removeItem(at: root) }
        let app = root.appendingPathComponent("MLXL3 Desktop.app")
        let runtime = app.appendingPathComponent("Contents/Resources/runtime")
        try files.createDirectory(at: app.appendingPathComponent("Contents/MacOS"), withIntermediateDirectories: true)
        try files.createDirectory(at: runtime.deletingLastPathComponent(), withIntermediateDirectories: true)
        try files.copyItem(at: URL(fileURLWithPath: CommandLine.arguments[0]), to: app.appendingPathComponent("Contents/MacOS/MLXL3Studio"))
        try EngineRuntimeStore.stage(
            archive: URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("valid.tar.gz"),
            directory: runtime, releaseVersion: "1.2.0", appVersion: "1.4.4")
        let original = try JSONSerialization.jsonObject(
            with: Data(contentsOf: runtime.appendingPathComponent("engine.json"))) as! [String: Any]
        func prepare(appVersion: String = "1.4.4", engineVersion: String = "1.4.5",
                     change: (inout [String: Any]) -> Void = { _ in }) throws -> AppUpdateRelease {
            let info: [String: String] = [
                "CFBundleIdentifier": "io.mlxl3.desktop", "CFBundleExecutable": "MLXL3Studio",
                "CFBundlePackageType": "APPL", "CFBundleShortVersionString": appVersion,
                "CFBundleVersion": "27", "LSMinimumSystemVersion": "26.2"]
            try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
                .write(to: app.appendingPathComponent("Contents/Info.plist"))
            var manifest = original
            manifest["version"] = engineVersion
            manifest["minimum_app_version"] = "1.4.0"
            change(&manifest)
            try JSONSerialization.data(withJSONObject: manifest)
                .write(to: runtime.appendingPathComponent("engine.json"))
            _ = try UpdateManager.runProcess("/usr/bin/codesign", arguments: ["--force", "--sign", "-", app.path])
            return AppUpdateRelease(version: appVersion, tag: "v" + appVersion,
                title: "Fixture", notes: "", pageURL: app,
                asset: AppUpdateAsset(name: "MLXL3-Desktop-v\(appVersion)-b27-Apple-Silicon.dmg",
                    downloadURL: app, size: 1, digest: nil))
        }
        var checks = 0
        for (appVersion, engineVersion) in [("1.4.4", "1.4.5"), ("1.4.5", "1.4.5"),
                                            ("1.4.6", "1.4.5"), ("1.4.5", "1.4.6")] {
            try UpdateManager.checkApplicationPreflight(app,
                release: prepare(appVersion: appVersion, engineVersion: engineVersion))
            checks += 1
        }
        let sameVersion = try prepare()
        try UpdateManager.checkApplicationPreflight(app, release: sameVersion,
            currentVersion: "1.4.4", currentBuild: 26)
        checks += 1
        do {
            try UpdateManager.checkApplicationPreflight(app, release: sameVersion,
                currentVersion: "1.4.4", currentBuild: 27)
            preconditionFailure("Accepted an identical app build")
        } catch UpdateError.invalidApplication { checks += 1 }
        let wrongRelease = AppUpdateRelease(version: "1.4.5", tag: "v1.4.5",
            title: "Wrong version", notes: "", pageURL: app, asset: sameVersion.asset)
        do {
            try UpdateManager.checkApplicationPreflight(app, release: wrongRelease)
            preconditionFailure("Accepted app/release mismatch")
        } catch UpdateError.invalidApplication { checks += 1 }
        for key in ["minimum_app_version", "minimum_macos", "architecture", "bridge_protocol", "schema", "version"] {
            let release = try prepare { manifest in
                switch key {
                case "architecture": manifest[key] = "x86_64"
                case "bridge_protocol", "schema": manifest[key] = 2
                case "version": manifest[key] = "../1.4.5"
                case "minimum_app_version": manifest[key] = "1.4.5"
                default: manifest[key] = "999.0.0"
                }
            }
            do {
                try UpdateManager.checkApplicationPreflight(app, release: release)
                preconditionFailure("Accepted incompatible manifest: " + key)
            } catch EngineError.incompatible { checks += 1 }
        }
        let release = try prepare { manifest in
            var records = manifest["files"] as! [String: [String: Any]]
            records["mlxl3"]!["sha256"] = String(repeating: "0", count: 64)
            manifest["files"] = records
        }
        do {
            try UpdateManager.checkApplicationPreflight(app, release: release)
            preconditionFailure("Accepted corrupt engine")
        } catch EngineError.integrity { checks += 1 }
        let signed = try prepare()
        try Data("tampered".utf8).write(to: runtime.appendingPathComponent("mlx.metallib"))
        do {
            try UpdateManager.checkApplicationPreflight(app, release: signed)
            preconditionFailure("Accepted broken app signature")
        } catch UpdateError.commandFailed { checks += 1 }
        precondition(checks == 15)
        try checkInstallerBoundaries(root: root, executable: executable)
        if CommandLine.arguments.count == 4 {
            try UpdateManager.checkDiskImagePreflight(
                URL(fileURLWithPath: CommandLine.arguments[2]), version: CommandLine.arguments[3])
            print("Real DMG preflight passed: signature, versions, compatibility, runtime hashes/list; detached")
        }
        print("App updater preflight passed: \(checks) signed independent-version, compatibility and integrity cases")
    }

    static func checkInstallerBoundaries(root: URL, executable: URL) throws {
        let files = FileManager.default
        let source = root.appendingPathComponent("Fixture.app")
        let runtime = source.appendingPathComponent("Contents/Resources/runtime")
        let macOS = source.appendingPathComponent("Contents/MacOS")
        try files.createDirectory(at: runtime, withIntermediateDirectories: true)
        try files.createDirectory(at: macOS, withIntermediateDirectories: true)
        try files.copyItem(at: executable, to: macOS.appendingPathComponent("MLXL3Studio"))
        var records: [String: [String: Any]] = [:]
        for name in EngineRuntimeStore.runtimeFiles.sorted() {
            let file = runtime.appendingPathComponent(name)
            if name == "mlx.metallib" {
                try Data("test double; no Metal library".utf8).write(to: file)
            } else {
                try files.copyItem(at: executable, to: file)
                _ = try UpdateManager.runProcess("/usr/bin/codesign", arguments: ["--force", "--sign", "-", file.path])
            }
            records[name] = ["size": try file.resourceValues(forKeys: [.fileSizeKey]).fileSize!,
                             "sha256": try UpdateManager.sha256(at: file)]
        }
        let manifest: [String: Any] = ["schema": 1, "bridge_protocol": 1,
            "version": "1.4.5", "architecture": "arm64", "minimum_app_version": "1.4.0",
            "minimum_macos": "26.2.0", "files": records]
        try JSONSerialization.data(withJSONObject: manifest).write(to: runtime.appendingPathComponent("engine.json"))
        let archive = root.appendingPathComponent("signed-fixture.tar.gz")
        _ = try UpdateManager.runProcess("/usr/bin/tar", arguments: ["-czf", archive.path, "-C", runtime.path]
            + EngineRuntimeStore.runtimeFiles.sorted() + ["engine.json"])
        let release = AppUpdateRelease(version: "1.4.5", tag: "engine-v1.4.5", title: "Fixture",
            notes: "", pageURL: archive, asset: AppUpdateAsset(name: archive.lastPathComponent,
                downloadURL: archive, size: Int64(try archive.resourceValues(forKeys: [.fileSizeKey]).fileSize!),
                digest: "sha256:" + (try UpdateManager.sha256(at: archive))))
        let store = root.appendingPathComponent("engine-store")
        try EngineRuntimeStore.install(archive: archive, release: release, appVersion: "1.4.5", root: store)
        precondition(EngineRuntimeStore.resolve(appVersion: "1.4.5", root: store, bundledVersion: "1.4.5") == nil)
        precondition(EngineRuntimeStore.resolve(appVersion: "1.4.5", root: store, bundledVersion: "1.4.4") != nil)

        // A distinct identity and no-op executable prevent launching the real Desktop.
        let info: [String: Any] = ["CFBundleIdentifier": "io.mlxl3.updater-fixture",
            "CFBundleExecutable": "MLXL3Studio", "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": "1.4.5", "CFBundleVersion": "27", "LSUIElement": true]
        try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
            .write(to: source.appendingPathComponent("Contents/Info.plist"))
        _ = try UpdateManager.runProcess("/usr/bin/codesign", arguments: ["--force", "--sign", "-", source.path])
        let destination = root.appendingPathComponent("InstalledFixture.app")
        try files.createDirectory(at: destination, withIntermediateDirectories: true)
        try Data("previous app".utf8).write(to: destination.appendingPathComponent("sentinel"))
        // An earlier backup and one orphaned by an interrupted update: both are full app copies.
        let olderBackup = root.appendingPathComponent("InstalledFixture.app.mlxl3-backup")
        let orphan = root.appendingPathComponent("InstalledFixture.app.mlxl3-backup.previous-12345")
        let unrelated = root.appendingPathComponent("InstalledFixture.app.previous-keep")
        for directory in [olderBackup, orphan, unrelated] {
            try files.createDirectory(at: directory, withIntermediateDirectories: true)
        }
        let script = root.appendingPathComponent("install-fixture.zsh")
        try UpdateManager.installerScript.write(to: script, atomically: true, encoding: .utf8)
        // A record left by an earlier failed attempt: a successful installation removes it.
        let failureRecord = root.appendingPathComponent("update-failure")
        try Data("1.4.5 27 21\n".utf8).write(to: failureRecord)
        do {
            _ = try UpdateManager.runProcess("/bin/zsh", arguments: [script.path, "99999999", source.path,
                destination.path, root.path, root.appendingPathComponent("installer.log").path, "1.4.5", "27",
                failureRecord.path])
        } catch {
            print(try String(contentsOf: root.appendingPathComponent("installer.log"), encoding: .utf8))
            throw error
        }
        let installedInfo = try Data(contentsOf: destination.appendingPathComponent("Contents/Info.plist"))
        let sourceInfo = try Data(contentsOf: source.appendingPathComponent("Contents/Info.plist"))
        precondition(installedInfo == sourceInfo)
        let previous = try String(contentsOf: root.appendingPathComponent("InstalledFixture.app.mlxl3-backup/sentinel"),
            encoding: .utf8)
        precondition(previous == "previous app")
        precondition(!files.fileExists(atPath: script.path))
        let remaining = try files.contentsOfDirectory(atPath: root.path)
        precondition(remaining.allSatisfy { !$0.contains(".mlxl3-stage-") })
        precondition(remaining.allSatisfy { !$0.contains(".mlxl3-backup.previous-") }, "stale app backups remain")
        precondition(files.fileExists(atPath: unrelated.path))
        let pending = try String(contentsOf: failureRecord, encoding: .utf8)
        precondition(pending == "1.4.5 27 26\n", "Expected launch must replace an earlier failure")
        let result = UpdateManager.takeInstallFailure(at: failureRecord, currentVersion: "1.4.5", currentBuild: 27)
        precondition(result == nil && !files.fileExists(atPath: failureRecord.path))
        try checkQuitSignal(
            root: root, executable: executable, source: source, script: script,
            failureRecord: failureRecord)
        try checkLockedBackup(root: root, source: source, script: script, failureRecord: failureRecord)
        try checkInstallerFailure(root: root, source: source, script: script, failureRecord: failureRecord)
        print("Installer boundaries passed: signed Mach-O engine activation and disposable app replacement/backup")
    }

    static func checkQuitSignal(root: URL, executable: URL, source: URL, script: URL, failureRecord: URL) throws {
        let files = FileManager.default
        let installed = root.appendingPathComponent("QuitFixture.app")
        let log = root.appendingPathComponent("quit.log")
        try files.copyItem(at: source, to: installed)
        let marker = root.appendingPathComponent("relaunched-after-quit")
        try Data(marker.path.utf8).write(to: source.appendingPathComponent("Contents/Resources/launch-marker"))
        _ = try UpdateManager.runProcess("/usr/bin/codesign", arguments: ["--force", "--sign", "-", source.path])
        try UpdateManager.installerScript.write(to: script, atomically: true, encoding: .utf8)
        _ = try UpdateManager.runProcess(
            executable.path,
            arguments: [
                "--simulate-quit", script.path, source.path,
                installed.path, root.path, log.path, "1.4.5", "27", failureRecord.path,
            ], timeout: 10)
        let deadline = Date().addingTimeInterval(15)
        while files.fileExists(atPath: script.path) || !files.fileExists(atPath: marker.path) {
            if Date() >= deadline || (try? String(contentsOf: failureRecord, encoding: .utf8)) == "1.4.5 27 23\n" {
                throw UpdateError.commandFailed(try String(contentsOf: log, encoding: .utf8))
            }
            Thread.sleep(forTimeInterval: 0.05)
        }
        let failure = UpdateManager.takeInstallFailure(at: failureRecord, currentVersion: "1.4.5", currentBuild: 27)
        precondition(failure == nil)
        try files.removeItem(at: source.appendingPathComponent("Contents/Resources/launch-marker"))
        _ = try UpdateManager.runProcess("/usr/bin/codesign", arguments: ["--force", "--sign", "-", source.path])
        print("Installer survived the parent group's SIGTERM and launched the new copy")
    }

    static func checkLockedBackup(root: URL, source: URL, script: URL, failureRecord: URL) throws {
        let files = FileManager.default
        let installed = root.appendingPathComponent("Locked Backup.app")
        let backup = root.appendingPathComponent("Locked Backup.app.mlxl3-backup")
        try files.copyItem(at: source, to: installed)
        try files.createDirectory(at: backup, withIntermediateDirectories: false)
        try Data("old backup".utf8).write(to: backup.appendingPathComponent("sentinel"))
        _ = try UpdateManager.runProcess("/usr/bin/chflags", arguments: ["uchg", backup.path])
        defer { _ = try? UpdateManager.runProcess("/usr/bin/chflags", arguments: ["nouchg", backup.path]) }
        let marker = root.appendingPathComponent("new-launched")
        try Data(marker.path.utf8).write(to: source.appendingPathComponent("Contents/Resources/launch-marker"))
        _ = try UpdateManager.runProcess("/usr/bin/codesign", arguments: ["--force", "--sign", "-", source.path])
        let log = root.appendingPathComponent("locked-backup.log")
        try UpdateManager.installerScript.write(to: script, atomically: true, encoding: .utf8)
        do {
            _ = try UpdateManager.runProcess(
                "/bin/zsh",
                arguments: [
                    "-f", script.path, "99999999", source.path,
                    installed.path, root.path, log.path, "1.4.5", "27", failureRecord.path,
                ])
        } catch {
            throw UpdateError.commandFailed(try String(contentsOf: log, encoding: .utf8))
        }
        let deadline = Date().addingTimeInterval(15)
        while !files.fileExists(atPath: marker.path), Date() < deadline { Thread.sleep(forTimeInterval: 0.1) }
        precondition(files.fileExists(atPath: marker.path), "New app did not launch")
        let stale = UpdateManager.takeInstallFailure(at: failureRecord, currentVersion: "1.4.5", currentBuild: 26)
        precondition(stale?.code == 26 && stale?.message.contains("27") == true)
        let sentinel = try String(contentsOf: backup.appendingPathComponent("sentinel"), encoding: .utf8)
        precondition(sentinel == "old backup")
        let backups = try files.contentsOfDirectory(atPath: root.path).filter {
            $0.hasPrefix("Locked Backup.app.mlxl3-backup.previous-")
        }
        precondition(backups.count == 1, "Keep the working copy if an older backup is locked")
        try files.removeItem(at: source.appendingPathComponent("Contents/Resources/launch-marker"))
        _ = try UpdateManager.runProcess("/usr/bin/codesign", arguments: ["--force", "--sign", "-", source.path])
        print("Locked backup preserved and new app launched")
    }

    /// The installer runs after the app has quit. When it fails, the previous app must be left
    /// intact, reopened, and told which release failed and how.
    static func checkInstallerFailure(root: URL, source: URL, script: URL, failureRecord: URL) throws {
        let files = FileManager.default
        let previous = root.appendingPathComponent("PreviousFixture.app")
        let marker = root.appendingPathComponent("previous-launched")
        try files.copyItem(at: source, to: previous)
        try Data(marker.path.utf8).write(to: previous.appendingPathComponent("Contents/Resources/launch-marker"))
        _ = try UpdateManager.runProcess("/usr/bin/codesign", arguments: ["--force", "--sign", "-", previous.path])
        let before = try UpdateManager.sha256(at: previous.appendingPathComponent("Contents/MacOS/MLXL3Studio"))
        let log = root.appendingPathComponent("installer-failure.log")
        // The source is 1.4.5: announcing 9.9.9 fails the staged copy's version check (exit 24).
        try UpdateManager.installerScript.write(to: script, atomically: true, encoding: .utf8)
        do {
            _ = try UpdateManager.runProcess("/bin/zsh", arguments: [script.path, "99999999", source.path,
                previous.path, root.path, log.path, "9.9.9", "27", failureRecord.path])
            preconditionFailure("Installer accepted a release whose version differs")
        } catch UpdateError.commandFailed {}
        let record = try String(contentsOf: failureRecord, encoding: .utf8)
        precondition(record == "9.9.9 27 24\n", "unexpected failure record: " + record)
        let text = try String(contentsOf: log, encoding: .utf8)
        precondition(text.contains("update failed with exit code 24; previous application kept"))
        precondition(!text.contains("previous application could not be reopened"), text)
        let after = try UpdateManager.sha256(at: previous.appendingPathComponent("Contents/MacOS/MLXL3Studio"))
        precondition(after == before, "previous app changed by a failed installation")
        precondition(files.fileExists(atPath: previous.appendingPathComponent("Contents/Resources/launch-marker").path))
        let leftovers = try files.contentsOfDirectory(atPath: root.path).filter {
            $0.contains(".mlxl3-stage-") || $0.hasPrefix("PreviousFixture.app.") || $0.hasPrefix("update-failure.")
        }
        precondition(leftovers.isEmpty, "failed installation left a staged copy, a backup or a partial record")
        let deadline = Date().addingTimeInterval(30)
        while !files.fileExists(atPath: marker.path), Date() < deadline { Thread.sleep(forTimeInterval: 0.1) }
        precondition(files.fileExists(atPath: marker.path), "previous app was not reopened after the failure")
        let failure = UpdateManager.takeInstallFailure(at: failureRecord, currentVersion: "1.4.5", currentBuild: 27)
        precondition(failure?.version == "9.9.9" && failure?.build == 27 && failure?.code == 24)
        precondition(!files.fileExists(atPath: failureRecord.path))
        // Inject TERM immediately after moving the old app aside, before publishing the new one.
        let move = #"/bin/mv "$destination_app" "$backup_app" || exit 20"#
        let interrupted = UpdateManager.installerScript.replacingOccurrences(
            of: move, with: move + "\n/bin/kill -TERM $$")
        precondition(interrupted != UpdateManager.installerScript)
        try interrupted.write(to: script, atomically: true, encoding: .utf8)
        try files.removeItem(at: marker)
        do {
            _ = try UpdateManager.runProcess(
                "/bin/zsh",
                arguments: [
                    "-f", script.path, "99999999", source.path,
                    previous.path, root.path, log.path, "1.4.5", "27", failureRecord.path,
                ])
            preconditionFailure("Direct interruption was ignored")
        } catch UpdateError.commandFailed {}
        let interruptedLog = try String(contentsOf: log, encoding: .utf8)
        precondition(interruptedLog.contains("installer interrupted by SIGTERM"))
        let recovered = UpdateManager.takeInstallFailure(at: failureRecord, currentVersion: "1.4.5", currentBuild: 26)
        precondition(recovered?.code == 23)
        let restored = try UpdateManager.sha256(at: previous.appendingPathComponent("Contents/MacOS/MLXL3Studio"))
        precondition(restored == before)
        let retryDeadline = Date().addingTimeInterval(15)
        while !files.fileExists(atPath: marker.path), Date() < retryDeadline { Thread.sleep(forTimeInterval: 0.1) }
        precondition(files.fileExists(atPath: marker.path), "Interrupted swap failed to restore and reopen old app")
        print("Installer failure passed: invalid version and direct TERM restored the previous app, codes 24 and 23")
    }
}
