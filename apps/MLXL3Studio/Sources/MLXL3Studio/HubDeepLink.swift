import Foundation

/// `trellis://models/download?repo=<owner>/<name>[&revision=<sha|branch>]`, the link behind
/// Hugging Face's "Use this model → Trellis" button. It only names a public repository: the app
/// opens that repository's page in Models and waits for the user to click Download.
struct HubDeepLink: Equatable, Sendable {
    static let schemes = ["trellis", "mlxl3"]

    static func accepts(_ scheme: String?) -> Bool { schemes.contains(scheme?.lowercased() ?? "") }
    /// Longer links are refused before parsing; a valid one is under 250 bytes.
    static let maximumLength = 512

    let repo: String
    let revision: String?

    enum Failure: Error, Equatable, Sendable {
        /// Not `trellis://models/download`, or it carries a user, port, fragment or extra path.
        case unsupportedAction
        case tooLong
        /// A parameter other than `repo` and `revision`, a repeated one, or one without a value.
        case invalidParameter(String)
        case missingRepository
        case invalidRepository
        case invalidRevision

        var message: String {
            switch self {
            case .unsupportedAction, .tooLong:
                L("Ce lien Trellis n’est pas pris en charge.", "This Trellis link is not supported.")
            case .invalidParameter(let name):
                L("Paramètre de lien refusé : \(Self.printable(name)).", "Link parameter refused: \(Self.printable(name)).")
            case .missingRepository:
                L("Le lien ne nomme aucun dépôt Hugging Face.", "The link names no Hugging Face repository.")
            case .invalidRepository:
                L("Le lien ne nomme pas un dépôt Hugging Face valide (propriétaire/nom).",
                  "The link does not name a valid Hugging Face repository (owner/name).")
            case .invalidRevision:
                L("La révision du lien n’est ni un commit ni un nom de branche valide.",
                  "The link’s revision is neither a commit nor a valid branch name.")
            }
        }

        /// A refused name is shown back, so it is cut short and stripped of anything but plain ASCII.
        private static func printable(_ name: String) -> String {
            let kept = name.unicodeScalars.prefix(32).map {
                $0.isASCII && $0.value >= 0x20 && $0.value < 0x7F ? Character($0) : "?"
            }
            return String(kept)
        }
    }

    static func parse(_ text: String) -> Result<HubDeepLink, Failure> {
        guard text.utf8.count <= maximumLength else { return .failure(.tooLong) }
        guard let url = URL(string: text) else { return .failure(.unsupportedAction) }
        return parse(url)
    }

    static func parse(_ url: URL) -> Result<HubDeepLink, Failure> {
        guard url.absoluteString.utf8.count <= maximumLength else { return .failure(.tooLong) }
        guard let components = URLComponents(url: url, resolvingAgainstBaseURL: false),
              accepts(components.scheme),
              components.host?.lowercased() == "models",
              components.percentEncodedPath == "/download",
              components.user == nil, components.password == nil, components.port == nil,
              components.fragment == nil
        else { return .failure(.unsupportedAction) }

        var repo: String?
        var revision: String?
        for item in components.queryItems ?? [] {
            switch item.name {
            case "repo" where repo == nil && item.value != nil: repo = item.value
            case "revision" where revision == nil && item.value != nil: revision = item.value
            default: return .failure(.invalidParameter(item.name))
            }
        }
        guard let repo, !repo.isEmpty else { return .failure(.missingRepository) }
        guard validRepository(repo) else { return .failure(.invalidRepository) }
        if let revision, !validRevision(revision) { return .failure(.invalidRevision) }
        return .success(HubDeepLink(repo: repo, revision: revision))
    }

    /// Hugging Face's repository rules (huggingface_hub `validate_repo_id`): `owner/name`, each part
    /// 1–96 of `A–Z a–z 0–9 - _ .`, not starting or ending with `-` or `.`, without `--` or `..`.
    /// This is stricter than the engine's own check, so a link the app accepts the engine accepts too.
    static func validRepository(_ repo: String) -> Bool {
        let parts = repo.split(separator: "/", omittingEmptySubsequences: false)
        return parts.count == 2 && parts.allSatisfy { validName(Substring($0), limit: 96) }
    }

    /// A 40-digit commit, or a branch or tag name such as `main` or `4.0bpw`. Slashes are refused:
    /// the link never names a path.
    static func validRevision(_ revision: String) -> Bool {
        if revision.utf8.count == 40, revision.utf8.allSatisfy({ isHexDigit($0) }) { return true }
        return validName(Substring(revision), limit: 100)
    }

    private static func validName(_ name: Substring, limit: Int) -> Bool {
        let bytes = Array(name.utf8)
        guard (1...limit).contains(bytes.count),
              bytes.allSatisfy({ isAlphanumeric($0) || $0 == UInt8(ascii: "-") || $0 == UInt8(ascii: "_") || $0 == UInt8(ascii: ".") }),
              let first = bytes.first, let last = bytes.last,
              ![UInt8(ascii: "-"), UInt8(ascii: ".")].contains(first),
              ![UInt8(ascii: "-"), UInt8(ascii: ".")].contains(last),
              !name.contains("--"), !name.contains("..")
        else { return false }
        return true
    }

    private static func isAlphanumeric(_ byte: UInt8) -> Bool {
        (UInt8(ascii: "a")...UInt8(ascii: "z")).contains(byte) || (UInt8(ascii: "A")...UInt8(ascii: "Z")).contains(byte)
            || (UInt8(ascii: "0")...UInt8(ascii: "9")).contains(byte)
    }

    private static func isHexDigit(_ byte: UInt8) -> Bool {
        (UInt8(ascii: "0")...UInt8(ascii: "9")).contains(byte) || (UInt8(ascii: "a")...UInt8(ascii: "f")).contains(byte)
            || (UInt8(ascii: "A")...UInt8(ascii: "F")).contains(byte)
    }

    /// What the opened repository offers, from `trellis hub details`: one entry per complete
    /// variant, holding whether the engine supports its architecture (nil when its config.json
    /// could not be read).
    enum Support: Equatable, Sendable {
        case supported
        /// No complete supported checkpoint.
        case noCheckpoint
        /// Every variant with a known architecture requires a different backend.
        case unsupportedArchitecture
    }

    static func support(variantArchitectures: [Bool?]) -> Support {
        if variantArchitectures.isEmpty { return .noCheckpoint }
        // Unknown architectures are not refused: the page still shows the compatibility advice.
        return variantArchitectures.contains { $0 != false } ? .supported : .unsupportedArchitecture
    }

    static func refusal(_ support: Support, repo: String) -> String? {
        switch support {
        case .supported: nil
        case .noCheckpoint:
            L("Aucun checkpoint compatible trouvé pour \(repo) sur cette révision.",
              "No supported checkpoint found for \(repo) at this revision.")
        case .unsupportedArchitecture:
            L("Trellis ne prend pas encore en charge l’architecture de \(repo).",
              "Trellis does not yet support the architecture of \(repo).")
        }
    }
}
