import AppKit
import CoreText
import SwiftUI

/// Bundled typefaces. OpenMono (SIL OFL 1.1, anomalyco/openmono) is the app's
/// typeface: interface, titles, code, the code editor and the ASCII aurora.
/// Messages use it too unless another conversation font is chosen. When the
/// font files are missing, every helper falls back to SF Mono.
///
/// The app reads OpenMono one step heavier than asked (Regular → Medium,
/// Medium → SemiBold…): the normal width at a Medium base was preferred to
/// Regular and to the SemiCondensed and Condensed widths in a side-by-side
/// comparison (2026-12-02). Faces are resolved by PostScript name so that
/// each weight is exactly the bundled file.
enum StudioFonts {
    /// Bundled styles, lightest first. Regular only serves light weights.
    static let styles = ["Regular", "Medium", "SemiBold", "Bold"]
    static let italicStyles = ["MediumItalic", "BoldItalic"]

    static func postScriptName(_ style: String) -> String { "OpenMono-\(style)" }

    /// Bundled style for a SwiftUI weight: one step heavier, capped at Bold.
    static func style(for weight: Font.Weight) -> String {
        switch weight {
        case .ultraLight, .thin, .light: "Regular"
        case .medium: "SemiBold"
        case .semibold, .bold, .heavy, .black: "Bold"
        default: "Medium"
        }
    }

    /// Registers the bundled fonts once for this process and reports whether
    /// OpenMono can be resolved afterwards.
    static let monoAvailable: Bool = {
        // OpenMono Nerd (icons, see NerdIcons) is optional: icons fall back to SF Symbols.
        let nerd = fontDirectories().map { $0.appending(path: NerdIcons.fileName) }
            .first { FileManager.default.fileExists(atPath: $0.path) }
        for url in fontURLs() + [nerd].compactMap({ $0 }) {
            // Already-registered fonts return an error; resolution below is the oracle.
            CTFontManagerRegisterFontsForURL(url as CFURL, .process, nil)
        }
        return (styles + italicStyles).allSatisfy {
            NSFont(name: postScriptName($0), size: 12)?.fontName == postScriptName($0)
        }
    }()

    static func mono(_ size: CGFloat, weight: Font.Weight = .regular) -> Font {
        guard monoAvailable else { return .system(size: size, weight: weight, design: .monospaced) }
        return .custom(postScriptName(style(for: weight)), fixedSize: size)
    }

    /// AppKit text (code editor): OpenMono at the base weight, else SF Mono.
    static func nsMono(_ size: CGFloat) -> NSFont {
        (monoAvailable ? NSFont(name: postScriptName(style(for: .regular)), size: size) : nil)
            ?? .monospacedSystemFont(ofSize: size, weight: .regular)
    }

    /// File name of a bundled face.
    static func fileName(_ style: String) -> String { "\(postScriptName(style)).ttf" }

    /// Fonts folder of the packaged app, then of the source checkout (`swift run`).
    static func fontDirectories() -> [URL] {
        [
            Bundle.main.resourceURL?.appending(path: "Fonts", directoryHint: .isDirectory),
            URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent() // MLXL3Studio
                .deletingLastPathComponent() // Sources
                .deletingLastPathComponent() // MLXL3Studio package
                .appending(path: "Resources/Fonts", directoryHint: .isDirectory),
        ].compactMap { $0 }
    }

    /// The OpenMono files of the first folder that has all of them.
    static func fontURLs(directories: [URL] = fontDirectories()) -> [URL] {
        for directory in directories {
            let urls = (styles + italicStyles).map { directory.appending(path: fileName($0)) }
            if urls.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) {
                return urls
            }
        }
        return []
    }
}
