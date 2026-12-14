// Run: swiftc -parse-as-library apps/MLXL3Studio/Sources/MLXL3Studio/LegalNotice.swift tests/legal-notice-check.swift -o /tmp/mlxl3-legal-check && /tmp/mlxl3-legal-check
import Foundation

@main struct LegalNoticeCheck {
    static func main() throws {
        var checks = 0
        func check(_ condition: @autoclosure () -> Bool, _ message: String) {
            checks += 1
            // Evaluated first: the compiler of Xcode 26.6 (the hosted runner default) rejects passing the
            // autoclosure on into precondition's own (SendingRisksDataRace).
            let passed = condition()
            precondition(passed, message)
        }
        let repo = "https://github.com/0xZKnw/trellis"
        check(LegalNotice.licenseIdentifier == "GPL-3.0-or-later", "Wrong license identifier")
        check(LegalNotice.repository.absoluteString == repo, "Wrong repository URL")
        // Settings → License offers a star link that opens the repository itself.
        let settings = try String(
            contentsOf: URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appending(path: "../apps/MLXL3Studio/Sources/MLXL3Studio/AppSettingsView.swift"), encoding: .utf8)
        let starButton = try Regex(
            #"Button \{ NSWorkspace\.shared\.open\(LegalNotice\.repository\) \} label: \{\s*Label\(L\("Étoile sur GitHub", "Star on GitHub"\), systemImage: "star"\)\s*\}\s*\.buttonStyle\(\.studio\(\.quiet, height: 24\)\)\s*\.accessibilityIdentifier\("settings\.star"\)"#)
        check(settings.contains(starButton), "Settings must offer the GitHub star link")
        // Next to it, the Telegram channel where every release is announced.
        check(LegalNotice.telegram.absoluteString == "https://t.me/mlxl3", "Wrong Telegram channel URL")
        let telegramButton = try Regex(
            #"Button \{ NSWorkspace\.shared\.open\(LegalNotice\.telegram\) \} label: \{\s*Label\("Telegram", systemImage: "paperplane"\)\s*\}\s*\.buttonStyle\(\.studio\(\.quiet, height: 24\)\)\s*\.accessibilityIdentifier\("settings\.telegram"\)"#)
        check(settings.contains(telegramButton), "Settings must offer the Telegram channel link")
        // The MTPLX NOTICE requires "Powered by MTPLX" and its link in-product: the License
        // section footer carries it (the engine's --help prints it too, see native/src/cli.rs).
        check(LegalNotice.mtplxAttribution.contains("Powered by MTPLX"), "MTPLX attribution lost its wording")
        check(LegalNotice.mtplxAttribution.contains("github.com/youssofal/mtplx"), "MTPLX attribution lost its link")
        let footer = try Regex(
            #"title: L\("Licence", "License"\), icon: "doc\.text",\s*footer: L\([^)]*\)\s*\+ " " \+ LegalNotice\.mtplxAttribution"#)
        check(settings.contains(footer), "Settings → License footer must show the MTPLX attribution")
        for (version, expected) in [
            ("2.2.1", "\(repo)/tree/v2.2.1"),
            ("1.0.0", "\(repo)/tree/v1.0.0"),
            ("10.20.30", "\(repo)/tree/v10.20.30"),
        ] {
            check(LegalNotice.sourceURL(version: version).absoluteString == expected, "Wrong source tag for \(version)")
        }
        // Anything that is not a canonical release triplet must fall back to the repository,
        // never build a path from untrusted text.
        for version in ["", "0.0.0", "dev", "2.2", "2.2.1.0", "2.2.1-beta.1", "02.2.1", "2..1", "2.2.x",
                        "../../x", "2.2.1/../../evil", "2.2.1?x=1", "١.٢.٣", "99999999999999999999.0.0", " 2.2.1"] {
            check(LegalNotice.sourceURL(version: version).absoluteString == repo, "Non-canonical version \(version) not rejected")
        }
        // Deterministic fuzz: random strings over the risky alphabet never escape the repository.
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        let alphabet = Array("0123456789./-?#%a ")
        let tagPattern = try Regex("/tree/v[0-9]+\\.[0-9]+\\.[0-9]+")
        for _ in 0..<5_000 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let length = Int(state >> 59)
            var text = ""
            for _ in 0..<length {
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                text.append(alphabet[Int(state >> 33) % alphabet.count])
            }
            let url = LegalNotice.sourceURL(version: text).absoluteString
            let tag = url.dropFirst(repo.count)
            check(url.hasPrefix(repo) && (tag.isEmpty || tag.wholeMatch(of: tagPattern) != nil),
                  "Unexpected source URL \(url) for \(text.debugDescription)")
        }

        let empty = FileManager.default.temporaryDirectory.appending(path: "mlxl3-legal-\(UUID().uuidString)")
        let bundleDir = empty.appending(path: "Fake.bundle")
        try FileManager.default.createDirectory(at: bundleDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: empty) }
        check(LegalNotice.licenseURL(bundle: Bundle(url: bundleDir)!) == LegalNotice.onlineLicense,
              "Missing bundled license must fall back to the published copy")
        // Bundle caches lookups per path, so the app layout with a license is a second bundle.
        let appResources = empty.appending(path: "Fake.app/Contents/Resources")
        try FileManager.default.createDirectory(at: appResources, withIntermediateDirectories: true)
        try Data("GNU GENERAL PUBLIC LICENSE".utf8).write(to: appResources.appending(path: "LICENSE"))
        let resolved = LegalNotice.licenseURL(bundle: Bundle(url: empty.appending(path: "Fake.app"))!)
        check(resolved.isFileURL && resolved.lastPathComponent == "LICENSE", "Bundled license not preferred")
        print("legal notice: \(checks) checks passed")
    }
}
