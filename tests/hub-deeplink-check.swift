// Run: swiftc -parse-as-library apps/MLXL3Studio/Sources/MLXL3Studio/HubDeepLink.swift \
//   apps/MLXL3Studio/Sources/MLXL3Studio/Localization.swift tests/hub-deeplink-check.swift -o /tmp/hub-deeplink-check
// `mlxl3://models/download?repo=…[&revision=…]`: strict parsing, the EXL3 refusal rule,
// the bundle's URL scheme and the no-automatic-download contract of the link path.
import Foundation

@main struct HubDeepLinkCheck {
    static func main() throws {
        var checks = 0
        func check(_ condition: @autoclosure () -> Bool, _ message: String) {
            checks += 1
            precondition(condition(), message)
        }
        func accepted(_ text: String) -> HubDeepLink? {
            if case .success(let link) = HubDeepLink.parse(text) { return link }
            return nil
        }
        func failure(_ text: String) -> HubDeepLink.Failure? {
            if case .failure(let failure) = HubDeepLink.parse(text) { return failure }
            return nil
        }

        // Accepted links.
        let plain = accepted("mlxl3://models/download?repo=turboderp/Qwen3.8-27B-exl3")
        check(plain == HubDeepLink(repo: "turboderp/Qwen3.8-27B-exl3", revision: nil), "Plain link not parsed")
        check(accepted("mlxl3://models/download?repo=0xzknw/LFM3-1.7B-EXL3-8bpw&revision=main")?.revision == "main", "Branch lost")
        check(accepted("mlxl3://models/download?revision=4.0bpw&repo=turboderp/Qwen3.8-27B-exl3")?.revision == "4.0bpw",
              "Parameter order must not matter")
        let sha = "25511dcbc1f7c099509361cf1e2e9de034c56e22"
        check(accepted("mlxl3://models/download?repo=a/b&revision=\(sha)")?.revision == sha, "Commit revision refused")
        check(accepted("MLXL3://Models/download?repo=a/b") != nil, "Scheme and host are case-insensitive")
        check(accepted("mlxl3://models/download?repo=Org_1/model_v2.5") != nil, "Underscores and dots are valid")
        check(accepted("mlxl3://models/download?repo=a%2Fb")?.repo == "a/b", "A percent-encoded slash is the same repository")
        check(accepted("mlxl3://models/download?repo=\(String(repeating: "o", count: 96))/\(String(repeating: "n", count: 96))") != nil,
              "96-character parts are valid")

        // Wrong action or URL shape.
        for text in [
            "https://models/download?repo=a/b", "mlxl3x://models/download?repo=a/b", "mlxl3://model/download?repo=a/b",
            "mlxl3://models/install?repo=a/b", "mlxl3://models/download/?repo=a/b", "mlxl3://models/download/x?repo=a/b",
            "mlxl3://models?repo=a/b", "mlxl3://models/download?repo=a/b#frag", "mlxl3://user@models/download?repo=a/b",
            "mlxl3://user:pw@models/download?repo=a/b", "mlxl3://models:8080/download?repo=a/b",
            "mlxl3:models/download?repo=a/b", "mlxl3:///download?repo=a/b", "mlxl3://models/%64ownload?repo=a/b",
            "mlxl3://models/download/../download?repo=a/b", "not a url",
        ] {
            check(failure(text) == .unsupportedAction, "Unexpected action accepted: \(text)")
        }

        // Parameters.
        check(failure("mlxl3://models/download") == .missingRepository, "Missing repository must be refused")
        check(failure("mlxl3://models/download?repo=") == .missingRepository, "Empty repository must be refused")
        check(failure("mlxl3://models/download?repo") == .invalidParameter("repo"), "Valueless repo must be refused")
        check(failure("mlxl3://models/download?repo=a/b&repo=c/d") == .invalidParameter("repo"), "Repeated repo must be refused")
        check(failure("mlxl3://models/download?repo=a/b&revision=main&revision=dev") == .invalidParameter("revision"),
              "Repeated revision must be refused")
        check(failure("mlxl3://models/download?repo=a/b&file=model.safetensors") == .invalidParameter("file"),
              "Unknown parameters must be refused")
        check(failure("mlxl3://models/download?repo=a/b&url=https://evil.example") == .invalidParameter("url"),
              "An arbitrary URL parameter must be refused")
        check(failure("mlxl3://models/download?Repo=a/b") == .invalidParameter("Repo"), "Parameter names are exact")
        check(failure("mlxl3://models/download?repo=a/b&autodownload=1") == .invalidParameter("autodownload"),
              "No parameter can start a download")

        // Repositories: no paths, no URLs, Hugging Face naming rules.
        for repo in [
            "a", "a/", "/b", "a/b/c", "../b", "a/..", "a/b%2Fc", "a/b%2F..%2Fc", "..%2F..%2Fetc", "%2Fetc/passwd",
            "https://huggingface.co/a/b", "huggingface.co/a/b", "a/b?x", "a/b%3Fx", "a/b%23x", "a/b%00", "a%0A/b",
            "-a/b", "a-/b", ".a/b", "a/b.", "a--x/b", "a/b..c", "a b/c", "a/b%20c", "a/é", "a/b+c", "~/b", "a/b\\c",
            "a%5Cb/c", "\(String(repeating: "o", count: 97))/b", "a/\(String(repeating: "n", count: 97))",
        ] {
            check(failure("mlxl3://models/download?repo=\(repo)") == .invalidRepository, "Invalid repository accepted: \(repo)")
        }
        // Revisions: a commit or one branch/tag name, never a path.
        for revision in ["refs/pr/1", "../main", "main/..", "-main", ".main", "main.", "a..b", "a b", "main%2F..",
                         String(repeating: "r", count: 101), "%00", "main%0A"] {
            check(failure("mlxl3://models/download?repo=a/b&revision=\(revision)") == .invalidRevision,
                  "Invalid revision accepted: \(revision)")
        }
        check(failure("mlxl3://models/download?repo=a/b&revision=") == .invalidRevision, "Empty revision must be refused")
        check(failure("mlxl3://models/download?repo=a/b&pad=\(String(repeating: "x", count: 600))") == .tooLong, "Long link must be refused")
        check(HubDeepLink.parse(URL(string: "mlxl3://models/download?repo=a/b&pad=\(String(repeating: "x", count: 600))")!) == .failure(.tooLong),
              "Long URL must be refused")
        // A refused parameter name is shown back, so it must be short and printable.
        let shown = HubDeepLink.Failure.invalidParameter(String(repeating: "\u{202E}x", count: 40)).message
        check(!shown.unicodeScalars.contains { $0.value == 0x202E } && shown.count < 160, "Refused names must be sanitized")

        // Property: whatever is accepted satisfies the engine's own repository rule (Rust
        // `valid_repo_bytes`: ASCII alphanumerics and `-._/`, exactly one non-edge slash), and
        // generated valid repositories round-trip through a URL built by URLComponents.
        func engineValid(_ repo: String) -> Bool {
            let bytes = Array(repo.utf8)
            guard bytes.allSatisfy({ ($0 >= 48 && $0 <= 57) || ($0 >= 65 && $0 <= 90) || ($0 >= 97 && $0 <= 122) || "-._/".utf8.contains($0) })
            else { return false }
            let slashes = bytes.indices.filter { bytes[$0] == UInt8(ascii: "/") }
            return slashes.count == 1 && slashes[0] > 0 && slashes[0] + 1 < bytes.count
        }
        var generator = SplitMix(seed: 0x6d6c786c33)
        // Mostly name characters, so that many inputs are accepted, plus every risky one.
        let common = Array("aZ09-_./"), risky = Array("%:?&=#@ é\\+~")
        var acceptedCount = 0
        for _ in 0..<20_000 {
            let length = Int(generator.next() % 14)
            let repo = String((0..<length).map { _ -> Character in
                generator.next() % 10 == 0 ? risky[Int(generator.next() % UInt64(risky.count))]
                    : common[Int(generator.next() % UInt64(common.count))]
            })
            var components = URLComponents()
            components.scheme = "mlxl3"; components.host = "models"; components.path = "/download"
            components.queryItems = [URLQueryItem(name: "repo", value: repo)]
            guard let url = components.url, case .success(let link) = HubDeepLink.parse(url) else { continue }
            acceptedCount += 1
            check(link.repo == repo, "Accepted repository changed: \(repo)")
            check(engineValid(link.repo), "Accepted a repository the engine refuses: \(repo)")
            check(!link.repo.contains("..") && !link.repo.hasPrefix(".") && !link.repo.contains("/."), "Accepted a path-like repository: \(repo)")
        }
        check(acceptedCount > 50, "The fuzz corpus must reach accepted links (\(acceptedCount))")
        let safe = Array("abcXYZ019-_.")
        var roundTrips = 0
        for _ in 0..<5_000 {
            func part() -> String {
                let length = 1 + Int(generator.next() % 20)
                return String((0..<length).map { _ in safe[Int(generator.next() % UInt64(safe.count))] })
            }
            let repo = part() + "/" + part()
            var components = URLComponents()
            components.scheme = "mlxl3"; components.host = "models"; components.path = "/download"
            components.queryItems = [URLQueryItem(name: "repo", value: repo)]
            let expected = HubDeepLink.validRepository(repo)
            if case .success(let link) = HubDeepLink.parse(components.url!) {
                check(expected && link.repo == repo, "Round trip changed \(repo)")
                roundTrips += 1
            } else {
                check(!expected, "Valid repository refused: \(repo)")
            }
        }
        check(roundTrips > 1000, "Round trips must cover valid names (\(roundTrips))")

        // A repository is refused unless it has a complete EXL3 checkpoint MLXL3 can run.
        check(HubDeepLink.support(variantArchitectures: []) == .noCheckpoint, "No variant means not EXL3")
        check(HubDeepLink.support(variantArchitectures: [false]) == .unsupportedArchitecture, "Unsupported architecture accepted")
        check(HubDeepLink.support(variantArchitectures: [false, false]) == .unsupportedArchitecture, "Unsupported variants accepted")
        check(HubDeepLink.support(variantArchitectures: [false, true]) == .supported, "One supported variant is enough")
        check(HubDeepLink.support(variantArchitectures: [nil]) == .supported, "An unknown architecture is shown, not refused")
        check(HubDeepLink.refusal(.supported, repo: "a/b") == nil, "Supported repository refused")
        check(HubDeepLink.refusal(.noCheckpoint, repo: "a/b")?.contains("a/b") == true, "The refusal names the repository")

        // The bundle registers the scheme, and the link path never downloads on its own.
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let plist = try PropertyListSerialization.propertyList(
            from: Data(contentsOf: root.appending(path: "apps/MLXL3Studio/Resources/Info.plist")), format: nil) as? [String: Any]
        let types = plist?["CFBundleURLTypes"] as? [[String: Any]] ?? []
        for scheme in HubDeepLink.schemes {
            check((try? HubDeepLink.parse("\(scheme)://models/download?repo=owner/name").get())?.repo == "owner/name", "Scheme must open the same repository")
        }
        check(types.contains { ($0["CFBundleURLSchemes"] as? [String]) == HubDeepLink.schemes }, "Info.plist must register the current and legacy schemes")
        let sources = root.appending(path: "apps/MLXL3Studio/Sources/MLXL3Studio")
        let library = try String(contentsOf: sources.appending(path: "ModelLibrary.swift"), encoding: .utf8)
        let studio = try String(contentsOf: sources.appending(path: "StudioModel.swift"), encoding: .utf8)
        let app = try String(contentsOf: sources.appending(path: "MLXL3StudioApp.swift"), encoding: .utf8)
        func body(_ source: String, from start: String) -> Substring {
            guard let range = source.range(of: start) else { return "" }
            let rest = source[range.upperBound...]
            return rest.split(separator: "\n    func ", maxSplits: 1).first ?? rest
        }
        let linkPath = body(library, from: "func openFromLink(") + body(studio, from: "func handleOpenURL(")
        check(!linkPath.isEmpty, "Link handlers not found")
        check(!linkPath.contains("download(") && !linkPath.contains("startDownload") && !linkPath.contains("\"download\""),
              "Opening a link must never start a download")
        check(app.contains(".onOpenURL { url in studio.handleOpenURL(url) }"), "The window must receive mlxl3:// links")

        print("Hub deep link checks passed: \(checks) assertions (strict parsing, fuzzed engine rule, EXL3 refusal, no automatic download)")
    }
}

/// Deterministic generator for the fuzz corpus.
struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}
