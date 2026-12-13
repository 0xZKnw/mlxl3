//! How a tool call reads in the transcript (`ToolCallPresentation.swift`): an action and its
//! object ("Read src/stats.pl", "Ran sh test.sh") instead of the raw function name, its server
//! and a status badge. Pure: built from the saved `ToolActivity`, so restored conversations
//! read the same.

use serde_json::{Map, Value};
use unicode_segmentation::UnicodeSegmentation;

use crate::i18n::{l, ls};

/// `ToolActivity` as `conversations.json` keeps it.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolActivity {
    pub id: String,
    pub server_name: Option<String>,
    pub tool_name: String,
    pub state: ToolState,
    pub result: Option<String>,
    pub arguments: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolState {
    Running,
    Complete,
    Failed,
}

impl ToolActivity {
    /// A saved activity; `None` when it is not one (the app would fail to decode it).
    pub fn from_json(v: &Value) -> Option<ToolActivity> {
        let o = v.as_object()?;
        let state = match o.get("state")?.as_str()? {
            "running" => ToolState::Running,
            "complete" => ToolState::Complete,
            "failed" => ToolState::Failed,
            _ => return None,
        };
        let text = |k: &str| -> Option<Option<String>> {
            match o.get(k) {
                None | Some(Value::Null) => Some(None),
                Some(Value::String(s)) => Some(Some(s.clone())),
                _ => None,
            }
        };
        Some(ToolActivity {
            id: o.get("id")?.as_str()?.to_string(),
            server_name: text("serverName")?,
            tool_name: o.get("toolName")?.as_str()?.to_string(),
            state,
            result: text("result")?,
            arguments: text("arguments")?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Javascript,
    Command,
    ReadFile,
    WriteFile,
    EditFile,
    Search,
    FindFiles,
    Job,
    ListFiles,
    Unreadable,
    Mcp,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Presentation {
    pub kind: Kind,
    /// SF Symbol of the action (the app's name for it; the view maps it to a glyph).
    pub symbol: &'static str,
    /// The action, in the tense of the call's state.
    pub title: String,
    /// What the action applies to (path, command, query, first line of code).
    pub detail: Option<String>,
    pub monospaced: bool,
    /// The detail is a path: truncated in the middle so the file name stays visible.
    pub is_path: bool,
    /// MCP server named after the action; none for the Agent sandbox and unnamed servers.
    pub source: Option<String>,
    /// The detail already shows every argument: the expanded view need not repeat them.
    pub detail_covers_arguments: bool,
    /// Short outcome shown beside a finished call ("Exit 1", "Failed").
    pub outcome: Option<String>,
}

pub const MAXIMUM_DETAIL: usize = 160;

const PRIMARY_KEYS: [&str; 18] = [
    "path",
    "file_path",
    "file",
    "filename",
    "command",
    "cmd",
    "query",
    "q",
    "search",
    "url",
    "uri",
    "pattern",
    "name",
    "prompt",
    "text",
    "input",
    "directory",
    "dir",
];
const QUOTED_KEYS: [&str; 6] = ["query", "q", "search", "prompt", "text", "input"];

/// `Character.isWhitespace` (Unicode White_Space, which holds the newlines too).
fn whitespace(g: &str) -> bool {
    g.chars().all(char::is_whitespace)
}
/// `Character.isNewline`.
fn newline(g: &str) -> bool {
    g.chars().all(|c| {
        matches!(
            c,
            '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        )
    })
}
/// `CharacterSet.whitespaces`: spaces and tabs, no newlines.
fn space(c: char) -> bool {
    c.is_whitespace()
        && !matches!(
            c,
            '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        )
}

/// `split(whereSeparator:)` over grapheme clusters, empty pieces left out.
fn split_graphemes(text: &str, separator: impl Fn(&str) -> bool) -> Vec<String> {
    let mut out = vec![];
    let mut current = String::new();
    for g in text.graphemes(true) {
        if separator(g) {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current))
            }
        } else {
            current.push_str(g)
        }
    }
    if !current.is_empty() {
        out.push(current)
    }
    out
}

pub fn one_line(text: &str) -> String {
    split_graphemes(text, whitespace).join(" ")
}

pub fn clipped(text: &str) -> String {
    let count = text.graphemes(true).count();
    if count > MAXIMUM_DETAIL {
        text.graphemes(true)
            .take(MAXIMUM_DETAIL - 1)
            .collect::<String>()
            + "…"
    } else {
        text.to_string()
    }
}

/// The first line of code that says something: blank lines and `//` comments are skipped.
pub fn first_code_line(code: &str) -> Option<String> {
    for line in split_graphemes(code, newline) {
        let trimmed = line.trim_matches(space);
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        return Some(clipped(&one_line(trimmed)));
    }
    None
}

/// `exa.web_search_exa` → `web_search_exa`: the engine may prefix the public name with its server.
pub fn bare_name(name: &str, server: Option<&str>) -> String {
    if let Some(server) = server.filter(|s| !s.is_empty())
        && let Some(rest) = name.strip_prefix(&format!("{server}."))
        && name.graphemes(true).count() > server.graphemes(true).count() + 1
    {
        return rest.to_string();
    }
    if let Some(dot) = name.rfind('.')
        && dot + 1 < name.len()
        && ["sandbox", "workspace"].contains(&name[..dot].to_lowercase().as_str())
    {
        return name[dot + 1..].to_string();
    }
    name.to_string()
}

pub fn kind_of(name: &str) -> Kind {
    match name {
        "javascript" => Kind::Javascript,
        "run" | "run_command" | "shell" | "bash" => Kind::Command,
        "read_file" | "read_text_file" | "read" => Kind::ReadFile,
        "write_file" | "write" => Kind::WriteFile,
        "edit" => Kind::EditFile,
        "grep" => Kind::Search,
        "glob" => Kind::FindFiles,
        "job_output" | "job_list" | "job_kill" => Kind::Job,
        "list_files" | "list_directory" => Kind::ListFiles,
        "invalid_tool_call" => Kind::Unreadable,
        _ => Kind::Mcp,
    }
}

fn upper(g: &str) -> bool {
    let c = g.chars().next().unwrap_or(' ');
    c.is_uppercase()
}
fn lower(g: &str) -> bool {
    let c = g.chars().next().unwrap_or(' ');
    c.is_lowercase()
}

/// `web_search_exa` from server `exa` → "Web search"; camelCase and dashes split too.
pub fn humanized(name: &str, server: Option<&str>) -> String {
    let mut words: Vec<String> = vec![];
    let mut current = String::new();
    let mut previous: Option<&str> = None;
    for g in name.graphemes(true) {
        if matches!(g, "_" | "-" | "." | " ") {
            if !current.is_empty() {
                words.push(std::mem::take(&mut current))
            }
        } else if upper(g) && previous.is_some_and(lower) {
            words.push(std::mem::take(&mut current));
            current.push_str(g);
        } else {
            current.push_str(g);
        }
        previous = Some(g);
    }
    if !current.is_empty() {
        words.push(current)
    }
    let server_words: std::collections::HashSet<String> = server
        .unwrap_or("")
        .to_lowercase()
        .split(|c: char| "_-. ".contains(c))
        .filter(|w| !w.is_empty())
        .map(String::from)
        .collect();
    let kept: Vec<&String> = words
        .iter()
        .filter(|w| !server_words.contains(&w.to_lowercase()))
        .collect();
    let chosen: Vec<&String> = if kept.is_empty() {
        words.iter().collect()
    } else {
        kept
    };
    let sentence = chosen
        .iter()
        .map(|w| w.to_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    if sentence.is_empty() {
        return if name.is_empty() {
            l("Outil", "Tool").into()
        } else {
            name.to_string()
        };
    }
    let mut g = sentence.graphemes(true);
    let first = g.next().unwrap_or("").to_uppercase();
    first + g.as_str()
}

/// The arguments as a JSON object, or as text when they are not one (JavaScript code, a truncated prefix).
pub struct Arguments {
    pub object: Option<Map<String, Value>>,
    pub text: Option<String>,
}

pub fn arguments(text: Option<&str>) -> Arguments {
    let Some(text) = text.filter(|t| !t.trim_matches(char::is_whitespace).is_empty()) else {
        return Arguments {
            object: None,
            text: None,
        };
    };
    if text.starts_with('{')
        && let Ok(Value::Object(o)) = serde_json::from_str::<Value>(text)
    {
        return Arguments {
            object: Some(o),
            text: None,
        };
    }
    Arguments {
        object: None,
        text: Some(text.to_string()),
    }
}

fn string<'a>(o: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    o.get(key).and_then(Value::as_str)
}

/// The value the action applies to and its key.
pub fn primary_argument(
    object: Option<&Map<String, Value>>,
    fallback: Option<&str>,
) -> (Option<String>, Option<String>) {
    let Some(object) = object else {
        return (None, fallback.map(|f| clipped(&one_line(f))));
    };
    for key in PRIMARY_KEYS {
        if let Some(v) = string(object, key)
            && !one_line(v).is_empty()
        {
            return (Some(key.into()), Some(clipped(&one_line(v))));
        }
    }
    let mut keys: Vec<&String> = object.keys().collect();
    keys.sort();
    for key in keys {
        if let Some(v) = string(object, key)
            && !one_line(v).is_empty()
        {
            return (Some(key.clone()), Some(clipped(&one_line(v))));
        }
    }
    (None, None)
}

/// `"\(value)"` of a JSON value as Foundation prints it (`NSNumber`, `NSString`).
fn described(v: &Value) -> String {
    description(v, 0, true)
}

/// `"\(value)"` of what `JSONSerialization` returns: a string as it is, an `NSNumber`'s
/// description (`%.16g` for a double), `<null>`, and `NSArray` / `NSDictionary`
/// `descriptionWithLocale:indent:` (keys in code point order, nested containers indented).
fn description(v: &Value, level: usize, top: bool) -> String {
    let pad = |n: usize| " ".repeat(4 * n);
    let scalar = |text: String| if top { text } else { quoted_plist(&text) };
    match v {
        Value::String(s) => scalar(s.clone()),
        Value::Bool(b) => (if *b { "1" } else { "0" }).into(),
        Value::Number(n) => scalar(match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => i.to_string(),
            (None, Some(u), _) => u.to_string(),
            (_, _, Some(f)) => g_format(f, 16),
            _ => n.to_string(),
        }),
        Value::Null => scalar("<null>".into()),
        Value::Array(a) => {
            let items: Vec<String> = a
                .iter()
                .map(|x| format!("{}{}", pad(level + 1), description(x, level + 1, false)))
                .collect();
            format!(
                "{}(\n{}{}{})",
                pad(level),
                items.join(",\n"),
                if items.is_empty() { "" } else { "\n" },
                pad(level)
            )
        }
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
            let items: Vec<String> = keys
                .iter()
                .map(|k| {
                    format!(
                        "{}{} = {};",
                        pad(level + 1),
                        quoted_plist(k),
                        description(&o[*k], level + 1, false)
                    )
                })
                .collect();
            format!(
                "{}{{\n{}{}{}}}",
                pad(level),
                items.join("\n"),
                if items.is_empty() { "" } else { "\n" },
                pad(level)
            )
        }
    }
}

/// An old-style property list string: bare when ASCII letters and digits only, otherwise
/// quoted with C escapes and `\Uxxxx` for each UTF-16 unit past ASCII.
fn quoted_plist(s: &str) -> String {
    if !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return s.into();
    }
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '\0' => {}
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\u{b}' => out.push_str("\\v"),
            '\u{7}' => out.push_str("\\a"),
            c if c.is_ascii() => out.push(c),
            c => {
                let mut b = [0u16; 2];
                for u in c.encode_utf16(&mut b) {
                    out.push_str(&format!("\\U{u:04x}"))
                }
            }
        }
    }
    out.push('"');
    out
}

/// A command's exit status when it failed ("Exit 1"), otherwise "Failed" for a failed call.
pub fn outcome(kind: Kind, failed: bool, result: Option<&str>) -> Option<String> {
    if kind == Kind::Command
        && let Some(result) = result
    {
        let last = split_graphemes(result, newline)
            .last()
            .map(|l| l.trim_matches(space).to_string())
            .unwrap_or_default();
        if let Some(code) = last.strip_prefix("Exit status: ").and_then(swift_int)
            && code != 0
        {
            return Some(ls(format!("Code {code}"), format!("Exit {code}")));
        }
        if last.starts_with("Command stopped") {
            return Some(l("Arrêtée", "Stopped").into());
        }
        // The native `bash` tool ends its result with `[exit code: N]`.
        if last.ends_with(']')
            && let Some(mark) = last.rfind("[exit code: ")
            && let Some(code) = swift_int(&last[mark + "[exit code: ".len()..last.len() - 1])
            && code != 0
        {
            return Some(if last.contains("[stopped by") {
                l("Arrêtée", "Stopped").into()
            } else {
                ls(format!("Code {code}"), format!("Exit {code}"))
            });
        }
    }
    failed.then(|| l("Échec", "Failed").to_string())
}

/// `Int(_:)` of a string: an optional sign then ASCII digits, within 64 bits.
fn swift_int(s: &str) -> Option<i64> {
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<i64>().ok()
}

impl Presentation {
    pub fn new(activity: &ToolActivity) -> Presentation {
        let name = bare_name(&activity.tool_name, activity.server_name.as_deref());
        let kind = kind_of(&name);
        let state = activity.state;
        let args = arguments(activity.arguments.as_deref());
        let code = (kind == Kind::Javascript)
            .then(|| {
                args.object
                    .as_ref()
                    .and_then(|o| string(o, "code"))
                    .map(String::from)
                    .or(args.text.clone())
            })
            .flatten();

        let (mut key, mut detail): (Option<String>, Option<String>) = (None, None);
        match kind {
            Kind::Javascript => detail = code.as_deref().and_then(first_code_line),
            Kind::Unreadable | Kind::ListFiles => {}
            Kind::Search | Kind::FindFiles => {
                match args
                    .object
                    .as_ref()
                    .and_then(|o| string(o, "pattern"))
                    .filter(|p| !one_line(p).is_empty())
                {
                    Some(pattern) => {
                        (key, detail) = (Some("pattern".into()), Some(clipped(&one_line(pattern))))
                    }
                    None => {
                        (key, detail) = primary_argument(args.object.as_ref(), args.text.as_deref())
                    }
                }
            }
            Kind::Job => {
                detail = args
                    .object
                    .as_ref()
                    .and_then(|o| o.get("job_id"))
                    .filter(|v| !v.is_null())
                    .map(|v| format!("#{}", described(v)))
            }
            _ => (key, detail) = primary_argument(args.object.as_ref(), args.text.as_deref()),
        }
        if let Some(value) = &detail
            && QUOTED_KEYS.contains(&key.as_deref().unwrap_or(""))
        {
            detail = Some(format!("“{value}”"));
        }
        let is_path = ["path", "file", "filename", "file_path", "directory", "dir"]
            .contains(&key.as_deref().unwrap_or(""))
            || matches!(kind, Kind::ReadFile | Kind::WriteFile | Kind::EditFile);
        let monospaced = matches!(
            kind,
            Kind::Javascript | Kind::Command | Kind::Search | Kind::FindFiles
        ) || is_path;
        let covered = match &args.object {
            None => args.text.is_none(),
            Some(o) if o.len() == 1 => match o.values().next() {
                Some(Value::String(only)) => {
                    one_line(only).graphemes(true).count() <= MAXIMUM_DETAIL
                        && !bridged_contains_newline(only)
                }
                _ => false,
            },
            Some(o) => o.is_empty(),
        };
        let server = activity
            .server_name
            .as_deref()
            .map(|s| s.trim_matches(space).to_string())
            .unwrap_or_default();
        let source =
            (kind == Kind::Mcp && !server.is_empty() && !server.to_lowercase().contains("sandbox"))
                .then_some(server);

        let running = state == ToolState::Running;
        let failed = state == ToolState::Failed;
        let tense = |r: (&'static str, &'static str),
                     f: (&'static str, &'static str),
                     d: (&'static str, &'static str)|
         -> String {
            let (fr, en) = if running {
                r
            } else if failed {
                f
            } else {
                d
            };
            l(fr, en).to_string()
        };
        let (symbol, title) = match kind {
            Kind::Javascript => (
                "curlybraces",
                tense(
                    ("Exécution du JavaScript", "Running JavaScript"),
                    ("JavaScript", "JavaScript"),
                    ("JavaScript exécuté", "Ran JavaScript"),
                ),
            ),
            Kind::Command => (
                "terminal",
                tense(
                    ("Exécution", "Running"),
                    ("Commande", "Command"),
                    ("Commande exécutée", "Ran"),
                ),
            ),
            Kind::ReadFile => (
                "doc.text",
                tense(
                    ("Lecture", "Reading"),
                    ("Lecture", "Read file"),
                    ("Fichier lu", "Read"),
                ),
            ),
            Kind::WriteFile => (
                "square.and.pencil",
                tense(
                    ("Écriture", "Writing"),
                    ("Écriture", "Write file"),
                    ("Fichier écrit", "Wrote"),
                ),
            ),
            Kind::EditFile => (
                "pencil.line",
                tense(
                    ("Modification", "Editing"),
                    ("Modification", "Edit file"),
                    ("Fichier modifié", "Edited"),
                ),
            ),
            Kind::Search => (
                "magnifyingglass",
                tense(
                    ("Recherche", "Searching"),
                    ("Recherche", "Search"),
                    ("Recherche faite", "Searched"),
                ),
            ),
            Kind::FindFiles => (
                "folder",
                tense(
                    ("Recherche de fichiers", "Finding files"),
                    ("Recherche de fichiers", "Find files"),
                    ("Fichiers trouvés", "Found files"),
                ),
            ),
            Kind::Job => (
                "clock.arrow.circlepath",
                match name.as_str() {
                    "job_kill" => l("Tâche de fond arrêtée", "Stopped background job").into(),
                    "job_list" => l("Tâches de fond", "Background jobs").into(),
                    _ => l("Tâche de fond", "Background job").into(),
                },
            ),
            Kind::ListFiles => (
                "folder",
                tense(
                    ("Liste des fichiers", "Listing files"),
                    ("Liste des fichiers", "List files"),
                    ("Fichiers listés", "Listed files"),
                ),
            ),
            Kind::Unreadable => (
                "exclamationmark.triangle",
                l("Appel d’outil illisible", "Unreadable tool call").into(),
            ),
            Kind::Mcp => {
                let lowered = name.to_lowercase();
                let symbol = if lowered.contains("search") {
                    "magnifyingglass"
                } else if ["fetch", "url", "browse", "crawl", "web"]
                    .iter()
                    .any(|w| lowered.contains(w))
                {
                    "globe"
                } else {
                    "wrench.and.screwdriver"
                };
                (symbol, humanized(&name, activity.server_name.as_deref()))
            }
        };
        let outcome = if running {
            None
        } else {
            outcome(kind, failed, activity.result.as_deref())
        };
        Presentation {
            kind,
            symbol,
            title,
            detail,
            monospaced,
            is_path,
            source,
            detail_covers_arguments: kind != Kind::Javascript && covered,
            outcome,
        }
    }

    /// The arguments worth showing under the line: JavaScript as written, a written file's
    /// content as text, other JSON indented; none when the line already shows the only argument.
    pub fn input(&self, activity: &ToolActivity) -> Option<(String, String)> {
        let text = activity.arguments.as_deref().filter(|t| !t.is_empty())?;
        if self.detail_covers_arguments {
            return None;
        }
        let object = arguments(Some(text)).object;
        match self.kind {
            Kind::Javascript => {
                if let Some(o) = &object
                    && let Some(code) = string(o, "code")
                {
                    if o.len() == 1 {
                        return Some((l("Code", "Code").into(), code.into()));
                    }
                    // The `text` argument (a file's content) follows the code that uses it.
                    if o.len() == 2
                        && let Some(content) = string(o, "text")
                    {
                        return Some((
                            l("Code", "Code").into(),
                            format!("{code}\n\n— text —\n{content}"),
                        ));
                    }
                }
                return Some((l("Code", "Code").into(), text.into()));
            }
            Kind::WriteFile => {
                if let Some(content) = object.as_ref().and_then(|o| string(o, "content")) {
                    return Some((l("Contenu", "Content").into(), content.into()));
                }
            }
            Kind::EditFile => {
                // The replaced text, then its replacement, as written: no JSON escapes to read through.
                if let Some(o) = &object
                    && let (Some(old), Some(new)) =
                        (string(o, "old_string"), string(o, "new_string"))
                {
                    return Some((
                        l("Modification", "Change").into(),
                        format!(
                            "- {}\n+ {}",
                            old.replace('\n', "\n- "),
                            new.replace('\n', "\n+ ")
                        ),
                    ));
                }
            }
            _ => {}
        }
        match object {
            Some(o) => Some((l("Entrée", "Input").into(), pretty_json(&Value::Object(o)))),
            None => Some((l("Entrée", "Input").into(), text.into())),
        }
    }
}

/// `only.contains("\n")` on a string from `JSONSerialization`: a short ASCII one (a tagged
/// pointer, made native) compares characters, so "\r\n" is not "\n"; a longer one stays a
/// bridged `NSString` and finds the "\n" inside "\r\n" (probe `nl2.swift`).
pub fn bridged_contains_newline(s: &str) -> bool {
    if s.is_ascii() && s.len() <= 7 {
        s.graphemes(true).any(|g| g == "\n")
    } else {
        s.contains('\n')
    }
}

/// The order of `JSONSerialization`'s `.sortedKeys`: a collation (punctuation, then numbers by
/// value, then letters), accents then case breaking ties (lower case first), code points last.
/// ASCII punctuation follows the Unicode root order; letters without a decomposition (ø, æ)
/// are placed by code point, an approximation of their place after their base letter.
pub fn sorted_keys_order(a: &str, b: &str) -> std::cmp::Ordering {
    use unicode_normalization::UnicodeNormalization;
    #[derive(PartialEq, Eq, PartialOrd, Ord, Debug)]
    enum P {
        Space(u32),
        Punct(usize),
        Number(usize, String),
        Letter(char),
        Other(u32),
    }
    const PUNCT: &str = "_-,;:!?.'\"()[]{}@*/\\&#%`^+<=>|~$";
    fn key(s: &str) -> (Vec<P>, Vec<u32>, Vec<u8>) {
        let (mut p, mut sec, mut ter) = (vec![], vec![], vec![]);
        let chars: Vec<char> = s.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c.is_ascii_digit() {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1
                }
                let digits: String = chars[start..i].iter().collect();
                let value = digits.trim_start_matches('0').to_string();
                p.push(P::Number(value.len(), value));
                continue;
            }
            i += 1;
            // Width: full-width ASCII reads as ASCII, one level below case.
            let (c, wide) = if ('\u{FF01}'..='\u{FF5E}').contains(&c) {
                (char::from_u32(c as u32 - 0xFEE0).unwrap(), true)
            } else {
                (c, false)
            };
            if c.is_whitespace() || c.is_control() {
                p.push(P::Space(c as u32));
                sec.push(0);
                ter.push(0);
                continue;
            }
            if let Some(r) = PUNCT.find(c) {
                p.push(P::Punct(r));
                sec.push(0);
                ter.push(wide as u8 * 2);
                continue;
            }
            if c == 'ß' {
                p.push(P::Letter('s'));
                p.push(P::Letter('s'));
                sec.push(0);
                sec.push(0);
                ter.push(3);
                ter.push(3);
                continue;
            }
            let mut parts = c.to_string().nfd().collect::<Vec<char>>().into_iter();
            let base = parts.next().unwrap_or(c);
            let marks: u32 = parts.map(|m| m as u32).sum();
            if base.is_alphabetic() {
                let lower = base.to_lowercase().next().unwrap_or(base);
                p.push(P::Letter(lower));
                sec.push(marks);
                ter.push(if base != lower { 1 } else { 0 } + wide as u8 * 2);
            } else {
                p.push(P::Other(c as u32));
                sec.push(0);
                ter.push(0);
            }
        }
        (p, sec, ter)
    }
    let a1: String = a.nfc().collect();
    let b1: String = b.nfc().collect();
    let (ka, kb) = (key(&a1), key(&b1));
    ka.0.cmp(&kb.0)
        .then_with(|| ka.1.cmp(&kb.1))
        .then_with(|| ka.2.cmp(&kb.2))
        .then_with(|| a1.cmp(&b1))
        .then_with(|| a.cmp(b))
}

/// `%.17g`, as Foundation writes a JSON double.
pub fn g17(f: f64) -> String {
    g_format(f, 17)
}

/// C's `%.{precision}g`.
pub fn g_format(f: f64, precision: i32) -> String {
    if f == 0.0 {
        return if f.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    let e = format!("{f:.*e}", (precision - 1) as usize);
    let (mantissa, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let trim = |s: String| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    if !(-4..precision).contains(&exp) {
        format!(
            "{}e{}{:02}",
            trim(mantissa.to_string()),
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    } else {
        trim(format!("{:.*}", (precision - 1 - exp).max(0) as usize, f))
    }
}

/// `JSONSerialization` with `.prettyPrinted, .sortedKeys, .withoutEscapingSlashes`.
#[cfg(test)]
#[path = "tool_call_tests.rs"]
mod tests;

/// See below.
pub fn pretty_json(v: &Value) -> String {
    foundation_json(
        v,
        Style {
            pretty: true,
            escape_slashes: false,
            doubles: false,
        },
    )
}

/// `JSONSerialization.data(withJSONObject:options: [.prettyPrinted, .sortedKeys])`, as the app
/// writes `mcp.json`.
pub fn foundation_pretty(v: &Value) -> String {
    foundation_json(
        v,
        Style {
            pretty: true,
            escape_slashes: true,
            doubles: false,
        },
    )
}

/// `ToolArguments.text`: a string as it is, `{"code": "…"}` as its code, otherwise compact JSON
/// with sorted keys and unescaped slashes, every number read as a `Double`.
pub fn arguments_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Object(o) if o.len() == 1 && o.get("code").is_some_and(Value::is_string) => {
            o["code"].as_str().unwrap().into()
        }
        _ => foundation_json(
            v,
            Style {
                pretty: false,
                escape_slashes: false,
                doubles: true,
            },
        ),
    }
}

#[derive(Clone, Copy)]
struct Style {
    pretty: bool,
    escape_slashes: bool,
    doubles: bool,
}

fn foundation_json(v: &Value, style: Style) -> String {
    fn put(v: &Value, depth: usize, out: &mut String, st: Style) {
        let pad = |d: usize| "  ".repeat(d);
        match v {
            Value::Object(o) if o.is_empty() && !st.pretty => out.push_str("{}"),
            Value::Array(a) if a.is_empty() && !st.pretty => out.push_str("[]"),
            Value::Object(o) if o.is_empty() => {
                out.push_str("{\n\n");
                out.push_str(&pad(depth));
                out.push('}')
            }
            Value::Object(o) => {
                let mut keys: Vec<&String> = o.keys().collect();
                keys.sort_by(|a, b| sorted_keys_order(a, b));
                out.push('{');
                if st.pretty {
                    out.push('\n')
                }
                for (i, k) in keys.iter().enumerate() {
                    if st.pretty {
                        out.push_str(&pad(depth + 1))
                    }
                    out.push_str(&quoted(k, st));
                    out.push_str(if st.pretty { " : " } else { ":" });
                    put(&o[*k], depth + 1, out, st);
                    if i + 1 < keys.len() {
                        out.push(',')
                    }
                    if st.pretty {
                        out.push('\n')
                    }
                }
                if st.pretty {
                    out.push_str(&pad(depth))
                }
                out.push('}');
            }
            Value::Array(a) if a.is_empty() => {
                out.push_str("[\n\n");
                out.push_str(&pad(depth));
                out.push(']')
            }
            Value::Array(a) => {
                out.push('[');
                if st.pretty {
                    out.push('\n')
                }
                for (i, item) in a.iter().enumerate() {
                    if st.pretty {
                        out.push_str(&pad(depth + 1))
                    }
                    put(item, depth + 1, out, st);
                    if i + 1 < a.len() {
                        out.push(',')
                    }
                    if st.pretty {
                        out.push('\n')
                    }
                }
                if st.pretty {
                    out.push_str(&pad(depth))
                }
                out.push(']');
            }
            Value::String(s) => out.push_str(&quoted(s, st)),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Null => out.push_str("null"),
            Value::Number(n) => out.push_str(&if st.doubles {
                g17(n.as_f64().unwrap_or(0.0))
            } else {
                number(n)
            }),
        }
    }
    fn quoted(s: &str, st: Style) -> String {
        let mut out = String::from("\"");
        for c in s.chars() {
            match c {
                '/' if st.escape_slashes => out.push_str("\\/"),
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{08}' => out.push_str("\\b"),
                '\u{0C}' => out.push_str("\\f"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }
    fn number(n: &serde_json::Number) -> String {
        if let Some(i) = n.as_i64() {
            return i.to_string();
        }
        if let Some(u) = n.as_u64() {
            return u.to_string();
        }
        g17(n.as_f64().unwrap_or(0.0))
    }
    let mut out = String::new();
    put(v, 0, &mut out, style);
    out
}
