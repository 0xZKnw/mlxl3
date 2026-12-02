import AppKit
import SwiftUI

/// An icon of OpenMono Nerd: Nerd Fonts v3.5.1 code points, one cell wide.
/// Code points come from the Nerd Fonts `glyphnames.json` of that release
/// (names in the comments); `NerdIconsCheck` verifies each one is in the font.
struct NerdGlyph: Equatable, Sendable {
    let scalar: UInt32
    /// Brand colour for the dark appearance; nil keeps the surrounding colour.
    let rgb: UInt32?

    init(_ scalar: UInt32, _ rgb: UInt32? = nil) {
        self.scalar = scalar
        self.rgb = rgb
    }

    var text: String { Unicode.Scalar(scalar).map { String(Character($0)) } ?? "" }

    /// The brand colour, darkened in the light appearance so it stays legible on paper.
    var color: Color? {
        rgb.map { value in
            let base = NSColor(
                srgbRed: CGFloat((value >> 16) & 0xFF) / 255, green: CGFloat((value >> 8) & 0xFF) / 255,
                blue: CGFloat(value & 0xFF) / 255, alpha: 1)
            return Color(nsColor: NSColor(name: nil) { appearance in
                appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
                    ? base : base.blended(withFraction: 0.32, of: .black) ?? base
            })
        }
    }
}

enum NerdIcons {
    static let postScriptName = "OpenMonoNerd-Regular"
    static let fileName = "OpenMonoNerd-Regular.ttf"

    /// Registered with the app fonts and resolvable by name.
    static let available: Bool = {
        _ = StudioFonts.monoAvailable
        return NSFont(name: postScriptName, size: 12)?.fontName == postScriptName
    }()

    // Actions (Codicons).
    static let terminal = NerdGlyph(0xE691) // seti-shell (cod-terminal reads as a box at 15 pt)
    static let readFile = NerdGlyph(0xEA7B) // cod-file
    static let newFile = NerdGlyph(0xEA7F) // cod-new_file
    static let edit = NerdGlyph(0xEA73) // cod-edit
    static let search = NerdGlyph(0xEA6D) // cod-search
    static let folder = NerdGlyph(0xEA83) // cod-folder
    static let history = NerdGlyph(0xEA82) // cod-history
    static let warning = NerdGlyph(0xEA6C) // cod-warning
    static let globe = NerdGlyph(0xEB01) // cod-globe
    static let tools = NerdGlyph(0xEB6D) // cod-tools

    /// Languages and file kinds (Seti-UI and Nerd Fonts custom icons).
    static let kinds: [String: NerdGlyph] = [
        "rust": NerdGlyph(0xE68B, 0xDEA584), // seti-rust
        "python": NerdGlyph(0xE606, 0xE8C46A), // seti-python
        "swift": NerdGlyph(0xE699, 0xF0884F), // seti-swift
        "javascript": NerdGlyph(0xE60C, 0xF0DB4F), // seti-javascript
        "typescript": NerdGlyph(0xE628, 0x6E9CF0), // seti-typescript
        "react": NerdGlyph(0xE625, 0x61DAFB), // seti-react
        "html": NerdGlyph(0xE60E, 0xE8744A), // seti-html
        "css": NerdGlyph(0xE614, 0x6BA4E8), // seti-css
        "sass": NerdGlyph(0xE603, 0xF06AA8), // seti-sass
        "json": NerdGlyph(0xE60B, 0xE8C46A), // seti-json
        "shell": NerdGlyph(0xE691, 0x8DC149), // seti-shell
        "powershell": NerdGlyph(0xE683, 0x5391FE), // seti-powershell
        "c": NerdGlyph(0xE649, 0x7AA7E0), // seti-c
        "cpp": NerdGlyph(0xE646, 0x7AA7E0), // seti-cpp
        "csharp": NerdGlyph(0xE648, 0xA97BD8), // seti-c_sharp
        "go": NerdGlyph(0xE627, 0x6AD7E5), // seti-go
        "java": NerdGlyph(0xE66D, 0xE8894A), // seti-java
        "kotlin": NerdGlyph(0xE634, 0xA97BFF), // seti-kotlin
        "ruby": NerdGlyph(0xE605, 0xE0534F), // seti-ruby
        "php": NerdGlyph(0xE608, 0x8892BF), // seti-php
        "markdown": NerdGlyph(0xE609, 0x6AB7D0), // seti-markdown
        "yaml": NerdGlyph(0xE6A8, 0xB38BD8), // seti-yml
        "toml": NerdGlyph(0xE6B2, 0xB49B8B), // custom-toml
        "xml": NerdGlyph(0xE619, 0xE8894A), // seti-xml
        "svg": NerdGlyph(0xE698, 0xE8C46A), // seti-svg
        "sql": NerdGlyph(0xE64D, 0xE0A458), // seti-db
        "docker": NerdGlyph(0xE650, 0x4AA3E8), // seti-docker
        "lua": NerdGlyph(0xE620, 0x6B7BE8), // seti-lua
        "zig": NerdGlyph(0xE6A9, 0xF7A41D), // seti-zig
        "haskell": NerdGlyph(0xE61F, 0xA97BD8), // seti-haskell
        "perl": NerdGlyph(0xE67E, 0x7AA7E0), // seti-perl
        "r": NerdGlyph(0xE68A, 0x4A8FD8), // seti-r
        "scala": NerdGlyph(0xE68E, 0xE0534F), // seti-scala
        "dart": NerdGlyph(0xE64C, 0x4AB8E8), // seti-dart
        "elixir": NerdGlyph(0xE62D, 0xA97BD8), // seti-elixir
        "julia": NerdGlyph(0xE624, 0xA97BD8), // seti-julia
        "vue": NerdGlyph(0xE6A0, 0x41B883), // seti-vue
        "svelte": NerdGlyph(0xE697, 0xFF6A3D), // seti-svelte
        "tex": NerdGlyph(0xE69B, 0x8DC149), // seti-tex
        "graphql": NerdGlyph(0xE662, 0xE535AB), // seti-graphql
        "makefile": NerdGlyph(0xE673, 0xE8894A), // seti-makefile
        "ocaml": NerdGlyph(0xE67A, 0xE8894A), // seti-ocaml
        "clojure": NerdGlyph(0xE642, 0x8DC149), // seti-clojure
        "git": NerdGlyph(0xE65D, 0xE8744A), // seti-git
        "csv": NerdGlyph(0xE64A, 0x8DC149), // seti-csv
        "config": NerdGlyph(0xE615, 0x9AA0A6), // seti-config
        "text": NerdGlyph(0xE64E, 0x9AA0A6), // seti-text
        "wasm": NerdGlyph(0xE6A1, 0xA97BD8), // seti-wasm
        "asm": NerdGlyph(0xE637, 0x9AA0A6), // seti-asm
        "pdf": NerdGlyph(0xE67D, 0xE0534F), // seti-pdf
        "image": NerdGlyph(0xE60D, 0xA97BD8), // seti-image
        "audio": NerdGlyph(0xE638, 0xE8C46A), // seti-audio
        "video": NerdGlyph(0xE69F, 0xE8744A), // seti-video
        "archive": NerdGlyph(0xE6AA, 0xE8C46A), // seti-zip
        "word": NerdGlyph(0xE6A5, 0x4A8FD8), // seti-word
        "spreadsheet": NerdGlyph(0xE6A6, 0x8DC149), // seti-xls
        "lock": NerdGlyph(0xE672, 0x9AA0A6), // seti-lock
    ]

    /// Code-fence names and file extensions that name a kind differently.
    static let aliases: [String: String] = [
        "rs": "rust", "py": "python", "py3": "python", "python3": "python", "pyi": "python",
        "js": "javascript", "mjs": "javascript", "cjs": "javascript", "node": "javascript",
        "ts": "typescript", "mts": "typescript", "cts": "typescript",
        "jsx": "react", "tsx": "react", "htm": "html", "xhtml": "html", "scss": "sass", "less": "css",
        "jsonc": "json", "json5": "json", "jsonl": "json", "ndjson": "json",
        "sh": "shell", "bash": "shell", "zsh": "shell", "fish": "shell", "ksh": "shell",
        "console": "shell", "terminal": "shell", "shellscript": "shell", "shell-session": "shell",
        "ps1": "powershell", "pwsh": "powershell", "h": "c", "objc": "c", "objective-c": "c",
        "cc": "cpp", "cxx": "cpp", "hpp": "cpp", "hh": "cpp", "c++": "cpp", "metal": "cpp",
        "cs": "csharp", "c#": "csharp", "golang": "go", "kt": "kotlin", "kts": "kotlin", "rb": "ruby",
        "md": "markdown", "mdx": "markdown", "yml": "yaml", "plist": "xml",
        "mysql": "sql", "postgres": "sql", "postgresql": "sql", "psql": "sql", "sqlite": "sql", "plsql": "sql",
        "dockerfile": "docker", "containerfile": "docker", "hs": "haskell", "pl": "perl", "pm": "perl",
        "ex": "elixir", "exs": "elixir", "jl": "julia", "latex": "tex", "gql": "graphql",
        "make": "makefile", "mk": "makefile", "ml": "ocaml", "mli": "ocaml", "clj": "clojure", "cljs": "clojure",
        "diff": "git", "patch": "git", "gitignore": "git", "gitattributes": "git", "tsv": "csv",
        "ini": "config", "cfg": "config", "conf": "config", "env": "config", "properties": "config",
        "txt": "text", "plain": "text", "plaintext": "text", "log": "text", "output": "text",
        "wat": "wasm", "s": "asm", "nasm": "asm",
        "png": "image", "jpg": "image", "jpeg": "image", "gif": "image", "webp": "image",
        "heic": "image", "tif": "image", "tiff": "image", "bmp": "image",
        "wav": "audio", "mp3": "audio", "m4a": "audio", "flac": "audio", "ogg": "audio", "aac": "audio",
        "mp4": "video", "mov": "video", "mkv": "video", "webm": "video",
        "zip": "archive", "tar": "archive", "gz": "archive", "tgz": "archive", "7z": "archive", "xz": "archive",
        "doc": "word", "docx": "word", "rtf": "word", "xls": "spreadsheet", "xlsx": "spreadsheet",
    ]

    /// The icon of a code fence's language (`rust`, `py`, `shell-session`); nil when unknown.
    static func language(_ name: String?) -> NerdGlyph? {
        guard let raw = name?.trimmingCharacters(in: .whitespaces).lowercased(), !raw.isEmpty else { return nil }
        // Fences may carry attributes after the name ("python title=a.py").
        let key = String(raw.prefix { !$0.isWhitespace && $0 != "{" && $0 != "," })
        return kinds[aliases[key] ?? key]
    }

    /// The icon of a file name or path, from its name or extension; nil when unknown.
    static func file(_ path: String) -> NerdGlyph? {
        let name = (path.trimmingCharacters(in: CharacterSet(charactersIn: " “”\"'`")) as NSString)
            .lastPathComponent.lowercased()
        guard !name.isEmpty else { return nil }
        if let whole = kinds[aliases[name] ?? name] { return whole } // Makefile, Dockerfile
        if name.hasSuffix(".lock") || name == "package-lock.json" { return kinds["lock"] }
        let dot = name.lastIndex(of: ".")
        guard let dot else { return nil }
        let ext = String(name[name.index(after: dot)...])
        return kinds[aliases[ext] ?? ext]
    }

    /// The icon of a tool call: the file's own icon for a file action, else the action.
    static func tool(_ shown: ToolCallPresentation) -> NerdGlyph {
        switch shown.kind {
        case .javascript: return kinds["javascript"]!
        case .command: return terminal
        case .readFile: return shown.detail.flatMap(file) ?? readFile
        case .writeFile: return shown.detail.flatMap(file) ?? newFile
        case .editFile: return shown.detail.flatMap(file) ?? edit
        case .search: return search
        case .findFiles, .listFiles: return folder
        case .job: return history
        case .unreadable: return warning
        case .mcp:
            switch shown.symbol {
            case "magnifyingglass": return search
            case "globe": return globe
            default: return tools
            }
        }
    }
}

/// Draws a Nerd icon in its brand colour, or in `tint` when given.
struct NerdIconView: View {
    let glyph: NerdGlyph
    var size: CGFloat = 12
    var tint: Color? = nil

    var body: some View {
        Text(glyph.text)
            .font(.custom(NerdIcons.postScriptName, fixedSize: size))
            .foregroundStyle(tint.map(AnyShapeStyle.init) ?? glyph.color.map(AnyShapeStyle.init) ?? AnyShapeStyle(.foreground))
            .accessibilityHidden(true)
    }
}
