import Foundation

/// The GPL-3.0 "Appropriate Legal Notices" (section 0 and 5(d)) shown in Settings,
/// plus the in-product MTPLX attribution required by its Apache-2.0 NOTICE (also printed by
/// the engine's `--help`).
enum LegalNotice {
    static let licenseIdentifier = "GPL-3.0-or-later"
    static let copyright = "Copyright © 2026 MLXL3 contributors"
    static let repository = URL(string: "https://github.com/0xZKnw/trellis")!
    /// Public channel where every published release is announced.
    static let telegram = URL(string: "https://t.me/mlxl3")!
    static let onlineLicense = URL(string: "https://github.com/0xZKnw/trellis/blob/main/LICENSE")!
    static let mtplxAttribution = "Powered by MTPLX · github.com/youssofal/mtplx"

    /// The source of the running Desktop release: its `vX.Y.Z` tag when the version is a
    /// canonical release triplet, otherwise (0.0.0 dev builds, betas, garbage) the repository.
    static func sourceURL(version: String) -> URL {
        let parts = version.split(separator: ".", omittingEmptySubsequences: false)
        let canonical = parts.count == 3 && parts.allSatisfy { part in
            (1...19).contains(part.count) && part.allSatisfy { ("0"..."9").contains($0) }
                && (part == "0" || part.first != "0")
        }
        guard canonical, version != "0.0.0" else { return repository }
        return repository.appending(path: "tree").appending(path: "v\(version)")
    }

    /// The license file shipped in the app bundle, or the published copy when it is missing
    /// (for example when the app runs from `swift run`).
    static func licenseURL(bundle: Bundle = .main) -> URL {
        guard let local = bundle.url(forResource: "LICENSE", withExtension: nil),
              FileManager.default.isReadableFile(atPath: local.path) else { return onlineLicense }
        return local
    }
}
