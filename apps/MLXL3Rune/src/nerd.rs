//! Language icons of OpenMono Nerd with their brand colours, generated from
//! `apps/MLXL3Studio/Sources/MLXL3Studio/NerdIcons.swift` (`kinds`, `aliases`, `language`).

/// (code point, brand colour for the dark appearance).
pub type Glyph = (char, u32);

const KINDS: &[(&str, u32, u32)] = &[
    ("rust", 0xE68B, 0xDEA584),
    ("python", 0xE606, 0xE8C46A),
    ("swift", 0xE699, 0xF0884F),
    ("javascript", 0xE60C, 0xF0DB4F),
    ("typescript", 0xE628, 0x6E9CF0),
    ("react", 0xE625, 0x61DAFB),
    ("html", 0xE60E, 0xE8744A),
    ("css", 0xE614, 0x6BA4E8),
    ("sass", 0xE603, 0xF06AA8),
    ("json", 0xE60B, 0xE8C46A),
    ("shell", 0xE691, 0x8DC149),
    ("powershell", 0xE683, 0x5391FE),
    ("c", 0xE649, 0x7AA7E0),
    ("cpp", 0xE646, 0x7AA7E0),
    ("csharp", 0xE648, 0xA97BD8),
    ("go", 0xE627, 0x6AD7E5),
    ("java", 0xE66D, 0xE8894A),
    ("kotlin", 0xE634, 0xA97BFF),
    ("ruby", 0xE605, 0xE0534F),
    ("php", 0xE608, 0x8892BF),
    ("markdown", 0xE609, 0x6AB7D0),
    ("yaml", 0xE6A8, 0xB38BD8),
    ("toml", 0xE6B2, 0xB49B8B),
    ("xml", 0xE619, 0xE8894A),
    ("svg", 0xE698, 0xE8C46A),
    ("sql", 0xE64D, 0xE0A458),
    ("docker", 0xE650, 0x4AA3E8),
    ("lua", 0xE620, 0x6B7BE8),
    ("zig", 0xE6A9, 0xF7A41D),
    ("haskell", 0xE61F, 0xA97BD8),
    ("perl", 0xE67E, 0x7AA7E0),
    ("r", 0xE68A, 0x4A8FD8),
    ("scala", 0xE68E, 0xE0534F),
    ("dart", 0xE64C, 0x4AB8E8),
    ("elixir", 0xE62D, 0xA97BD8),
    ("julia", 0xE624, 0xA97BD8),
    ("vue", 0xE6A0, 0x41B883),
    ("svelte", 0xE697, 0xFF6A3D),
    ("tex", 0xE69B, 0x8DC149),
    ("graphql", 0xE662, 0xE535AB),
    ("makefile", 0xE673, 0xE8894A),
    ("ocaml", 0xE67A, 0xE8894A),
    ("clojure", 0xE642, 0x8DC149),
    ("git", 0xE65D, 0xE8744A),
    ("csv", 0xE64A, 0x8DC149),
    ("config", 0xE615, 0x9AA0A6),
    ("text", 0xE64E, 0x9AA0A6),
    ("wasm", 0xE6A1, 0xA97BD8),
    ("asm", 0xE637, 0x9AA0A6),
    ("pdf", 0xE67D, 0xE0534F),
    ("image", 0xE60D, 0xA97BD8),
    ("audio", 0xE638, 0xE8C46A),
    ("video", 0xE69F, 0xE8744A),
    ("archive", 0xE6AA, 0xE8C46A),
    ("word", 0xE6A5, 0x4A8FD8),
    ("spreadsheet", 0xE6A6, 0x8DC149),
    ("lock", 0xE672, 0x9AA0A6),
];

const ALIASES: &[(&str, &str)] = &[
    ("rs", "rust"),
    ("py", "python"),
    ("py3", "python"),
    ("python3", "python"),
    ("pyi", "python"),
    ("js", "javascript"),
    ("mjs", "javascript"),
    ("cjs", "javascript"),
    ("node", "javascript"),
    ("ts", "typescript"),
    ("mts", "typescript"),
    ("cts", "typescript"),
    ("jsx", "react"),
    ("tsx", "react"),
    ("htm", "html"),
    ("xhtml", "html"),
    ("scss", "sass"),
    ("less", "css"),
    ("jsonc", "json"),
    ("json5", "json"),
    ("jsonl", "json"),
    ("ndjson", "json"),
    ("sh", "shell"),
    ("bash", "shell"),
    ("zsh", "shell"),
    ("fish", "shell"),
    ("ksh", "shell"),
    ("console", "shell"),
    ("terminal", "shell"),
    ("shellscript", "shell"),
    ("shell-session", "shell"),
    ("ps1", "powershell"),
    ("pwsh", "powershell"),
    ("h", "c"),
    ("objc", "c"),
    ("objective-c", "c"),
    ("cc", "cpp"),
    ("cxx", "cpp"),
    ("hpp", "cpp"),
    ("hh", "cpp"),
    ("c++", "cpp"),
    ("metal", "cpp"),
    ("cs", "csharp"),
    ("c#", "csharp"),
    ("golang", "go"),
    ("kt", "kotlin"),
    ("kts", "kotlin"),
    ("rb", "ruby"),
    ("md", "markdown"),
    ("mdx", "markdown"),
    ("yml", "yaml"),
    ("plist", "xml"),
    ("mysql", "sql"),
    ("postgres", "sql"),
    ("postgresql", "sql"),
    ("psql", "sql"),
    ("sqlite", "sql"),
    ("plsql", "sql"),
    ("dockerfile", "docker"),
    ("containerfile", "docker"),
    ("hs", "haskell"),
    ("pl", "perl"),
    ("pm", "perl"),
    ("ex", "elixir"),
    ("exs", "elixir"),
    ("jl", "julia"),
    ("latex", "tex"),
    ("gql", "graphql"),
    ("make", "makefile"),
    ("mk", "makefile"),
    ("ml", "ocaml"),
    ("mli", "ocaml"),
    ("clj", "clojure"),
    ("cljs", "clojure"),
    ("diff", "git"),
    ("patch", "git"),
    ("gitignore", "git"),
    ("gitattributes", "git"),
    ("tsv", "csv"),
    ("ini", "config"),
    ("cfg", "config"),
    ("conf", "config"),
    ("env", "config"),
    ("properties", "config"),
    ("txt", "text"),
    ("plain", "text"),
    ("plaintext", "text"),
    ("log", "text"),
    ("output", "text"),
    ("wat", "wasm"),
    ("s", "asm"),
    ("nasm", "asm"),
    ("png", "image"),
    ("jpg", "image"),
    ("jpeg", "image"),
    ("gif", "image"),
    ("webp", "image"),
    ("heic", "image"),
    ("tif", "image"),
    ("tiff", "image"),
    ("bmp", "image"),
    ("wav", "audio"),
    ("mp3", "audio"),
    ("m4a", "audio"),
    ("flac", "audio"),
    ("ogg", "audio"),
    ("aac", "audio"),
    ("mp4", "video"),
    ("mov", "video"),
    ("mkv", "video"),
    ("webm", "video"),
    ("zip", "archive"),
    ("tar", "archive"),
    ("gz", "archive"),
    ("tgz", "archive"),
    ("7z", "archive"),
    ("xz", "archive"),
    ("doc", "word"),
    ("docx", "word"),
    ("rtf", "word"),
    ("xls", "spreadsheet"),
    ("xlsx", "spreadsheet"),
];

fn kind(key: &str) -> Option<Glyph> {
    KINDS
        .iter()
        .find(|(k, ..)| *k == key)
        .and_then(|&(_, c, rgb)| char::from_u32(c).map(|c| (c, rgb)))
}

/// `NerdIcons.language`: a fence's language ("rust", "py", "shell-session", "python title=a.py").
pub fn language(name: Option<&str>) -> Option<Glyph> {
    let raw = name?.trim().to_lowercase();
    if raw.is_empty() {
        return None;
    }
    let key: String = raw
        .chars()
        .take_while(|c| !c.is_whitespace() && *c != '{' && *c != ',')
        .collect();
    let key = ALIASES
        .iter()
        .find(|(a, _)| *a == key)
        .map_or(key.as_str(), |(_, k)| k);
    kind(key)
}

/// `NerdIcons.kinds[name]`.
pub fn named(name: &str) -> Option<Glyph> {
    kind(name)
}

/// `NerdIcons.file`: a file name or path's icon, by whole name or extension.
pub fn file(path: &str) -> Option<Glyph> {
    let trimmed = path.trim_matches(|c| " “”\"'`".contains(c));
    let name = crate::svg::last_path_component(trimmed).to_lowercase();
    if name.is_empty() {
        return None;
    }
    let alias = |k: &str| {
        ALIASES
            .iter()
            .find(|(a, _)| *a == k)
            .map_or(k.to_string(), |(_, v)| v.to_string())
    };
    if let Some(whole) = kind(&alias(&name)) {
        return Some(whole);
    }
    if name.ends_with(".lock") || name == "package-lock.json" {
        return kind("lock");
    }
    let dot = name.rfind('.')?;
    kind(&alias(&name[dot + 1..]))
}

/// The brand colour, darkened by 32 % towards black in the light appearance (as the app).
pub fn color(rgb: u32, dark: bool) -> [f32; 3] {
    let [r, g, b] = crate::view::components(rgb);
    if dark {
        [r, g, b]
    } else {
        [r * 0.68, g * 0.68, b * 0.68]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fences_resolve_through_aliases_and_attributes() {
        assert_eq!(language(Some("rust")), Some(('\u{E68B}', 0xDEA584)));
        assert_eq!(language(Some("rs")), language(Some("rust")));
        assert_eq!(
            language(Some(" Python title=a.py")),
            language(Some("python"))
        );
        assert_eq!(language(Some("shell-session")), language(Some("shell")));
        assert_eq!(language(Some("unknown")), None);
        assert_eq!(language(Some("")), None);
        assert_eq!(language(None), None);
    }
}
