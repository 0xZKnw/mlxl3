import AppKit
import CoreText
import SwiftUI

/// `--check-fonts`: the bundled Schibsted Grotesk, OpenMono faces and OpenMono Nerd icons resolve
/// from the source checkout, every icon code point is drawn by the font in one
/// cell, and the language, file and tool mappings pick the expected icons.
enum FontsCheck {
    struct Failure: Error, CustomStringConvertible { let description: String }
    static func check(_ condition: Bool, _ message: @autoclosure () -> String) throws {
        if !condition { throw Failure(description: message()) }
    }

    static func run() throws -> String {
        // Faces: every bundled style resolves to its own PostScript name.
        try check(StudioFonts.monoAvailable, "OpenMono faces did not register")
        for style in StudioFonts.styles + StudioFonts.italicStyles {
            let name = StudioFonts.postScriptName(style)
            try check(NSFont(name: name, size: 12)?.fontName == name, "\(name) does not resolve")
        }
        // Weights: one step heavier, never lighter than asked, monotonic, capped at Bold.
        let order: [Font.Weight] = [.ultraLight, .thin, .light, .regular, .medium, .semibold, .bold, .heavy, .black]
        let picked = order.map { StudioFonts.styles.firstIndex(of: StudioFonts.style(for: $0)) ?? -1 }
        try check(!picked.contains(-1), "A weight maps to an unbundled style")
        try check(zip(picked, picked.dropFirst()).allSatisfy { $0 <= $1 }, "Weight mapping not monotonic: \(picked)")
        try check(StudioFonts.style(for: .regular) == "Medium" && StudioFonts.style(for: .medium) == "SemiBold"
                  && StudioFonts.style(for: .semibold) == "Bold" && StudioFonts.style(for: .light) == "Regular",
                  "Medium base mapping changed")
        try check(StudioFonts.nsMono(12).fontName == "OpenMono-Medium", "Code editor font is not OpenMono Medium")

        // Interface: Schibsted Grotesk, regular to black and italic, used for messages too;
        // the monospaced message choice is OpenMono.
        try check(StudioFonts.uiAvailable, "Schibsted Grotesk did not register")
        let members = NSFontManager.shared.availableMembers(ofFontFamily: StudioFonts.uiFamily) ?? []
        try check(members.count >= 12, "Schibsted Grotesk has \(members.count) of 12 styles")
        let regular = NSFontManager.shared.font(withFamily: StudioFonts.uiFamily, traits: [], weight: 5, size: 12)
        let bold = NSFontManager.shared.font(withFamily: StudioFonts.uiFamily, traits: .boldFontMask, weight: 9, size: 12)
        try check(regular?.familyName == StudioFonts.uiFamily && bold?.familyName == StudioFonts.uiFamily
                  && regular?.fontName != bold?.fontName, "Schibsted Grotesk weights do not resolve")
        try check(ConversationFont.standard.title == StudioFonts.uiFamily && ConversationFont.monospaced.title == "OpenMono",
                  "Message font titles changed")

        // Icons: each code point is a real glyph of OpenMono Nerd, one cell wide,
        // inside the Nerd Fonts range of its icon set (NERD-FONTS.md).
        try check(NerdIcons.available, "OpenMono Nerd did not register")
        let font = CTFontCreateWithName(NerdIcons.postScriptName as CFString, 16, nil)
        try check(CTFontCopyPostScriptName(font) as String == NerdIcons.postScriptName, "OpenMono Nerd not resolved")
        let cell = advance(of: UInt32(UInt8(ascii: "a")), in: font)
        let actions: [NerdGlyph] = [NerdIcons.terminal, NerdIcons.readFile, NerdIcons.newFile, NerdIcons.edit,
                                    NerdIcons.search, NerdIcons.folder, NerdIcons.history, NerdIcons.warning,
                                    NerdIcons.globe, NerdIcons.tools]
        let seti: ClosedRange<UInt32> = 0xE5FA...0xE6BB, codicons: ClosedRange<UInt32> = 0xEA60...0xEC84
        for glyph in actions {
            try check(codicons.contains(glyph.scalar) || seti.contains(glyph.scalar),
                      String(format: "U+%04X is neither a Codicon nor a Seti-UI icon", glyph.scalar))
            try check(glyph.rgb == nil, String(format: "Action U+%04X should follow the row colour", glyph.scalar))
        }
        for (name, glyph) in NerdIcons.kinds {
            try check(seti.contains(glyph.scalar), String(format: "%@ U+%04X is outside Seti-UI", name, glyph.scalar))
            try check(glyph.rgb != nil, "\(name) has no colour")
        }
        for glyph in actions + Array(NerdIcons.kinds.values) {
            var unit = UniChar(glyph.scalar), id: CGGlyph = 0
            try check(CTFontGetGlyphsForCharacters(font, &unit, &id, 1) && id != 0,
                      String(format: "U+%04X has no glyph in OpenMono Nerd", glyph.scalar))
            try check(abs(advance(of: glyph.scalar, in: font) - cell) < 0.01,
                      String(format: "U+%04X is not one cell wide", glyph.scalar))
        }
        try check(Set(NerdIcons.aliases.values).isSubset(of: Set(NerdIcons.kinds.keys)), "An alias names no icon")

        // Languages, as code fences write them.
        let languages: [(String?, String?)] = [
            ("rust", "rust"), ("RS", "rust"), (" python title=a.py", "python"), ("py3", "python"),
            ("shell-session", "shell"), ("zsh", "shell"), ("c++", "cpp"), ("tsx", "react"), ("yml", "yaml"),
            ("jsonc", "json"), ("swift", "swift"), ("", nil), (nil, nil), ("brainfuck", nil), ("{", nil),
        ]
        for (fence, kind) in languages {
            try check(NerdIcons.language(fence) == kind.flatMap { NerdIcons.kinds[$0] },
                      "Language \(fence ?? "nil") should map to \(kind ?? "nothing")")
        }
        // Files, by name then extension.
        let files: [(String, String?)] = [
            ("src/stats.pl", "perl"), ("Makefile", "makefile"), ("docker/Dockerfile", "docker"),
            ("a.tar.gz", "archive"), ("README.md", "markdown"), ("Cargo.lock", "lock"), (".gitignore", "git"),
            ("“src/main.rs”", "rust"), ("Photo.HEIC", "image"), ("notes", nil), ("", nil), ("x.unknown", nil),
        ]
        for (path, kind) in files {
            try check(NerdIcons.file(path) == kind.flatMap { NerdIcons.kinds[$0] },
                      "File \(path) should map to \(kind ?? "nothing")")
        }
        // Tool calls: the file's icon for file actions, else the action's.
        func tool(_ name: String, server: String? = "sandbox", _ arguments: String?) -> NerdGlyph {
            NerdIcons.tool(ToolCallPresentation(ToolActivity(
                id: "x", serverName: server, toolName: name, state: .complete, result: nil, arguments: arguments)))
        }
        try check(tool("read_file", #"{"path":"src/stats.pl"}"#) == NerdIcons.kinds["perl"], "Read file icon")
        try check(tool("read_file", #"{"path":"notes"}"#) == NerdIcons.readFile, "Unknown read falls back")
        try check(tool("write_file", #"{"path":"out/app.ts","content":"x"}"#) == NerdIcons.kinds["typescript"], "Write file icon")
        try check(tool("run_command", #"{"command":"sh test.sh"}"#) == NerdIcons.terminal, "Command icon")
        try check(tool("web_search_exa", server: "exa", #"{"query":"mlx"}"#) == NerdIcons.search, "MCP search icon")
        try check(tool("fetch_url", server: "web", #"{"url":"https://a.b"}"#) == NerdIcons.globe, "MCP fetch icon")
        try check(tool("create_issue", server: "github", #"{}"#) == NerdIcons.tools, "Other MCP icon")

        return "Font checks passed: Schibsted Grotesk \(members.count) styles, \(StudioFonts.styles.count + StudioFonts.italicStyles.count) OpenMono faces, "
            + "\(actions.count + NerdIcons.kinds.count) Nerd icons drawn in one cell, \(NerdIcons.aliases.count) aliases, "
            + "\(languages.count) languages, \(files.count) files, 7 tool calls"
    }

    private static func advance(of scalar: UInt32, in font: CTFont) -> Double {
        var unit = UniChar(scalar), id: CGGlyph = 0
        guard CTFontGetGlyphsForCharacters(font, &unit, &id, 1) else { return -1 }
        return CTFontGetAdvancesForGlyphs(font, .horizontal, &id, nil, 1)
    }
}
