//! Inkling 2 tool-call blocks on a request that offers no tools ("stray-call rescue").
//!
//! Asked for code with no tools declared (the OpenAI server, a Chat-mode project with no
//! allowed tool), Inkling 2 Mini sometimes writes its action as a tool-call block anyway: a
//! `<|message_model|>` header with no content tag that holds the code itself, or a named
//! `<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}` call. Without this
//! module the answer shows that block raw (`bash<|content_invoke_tool_json|>{"name":"bash",…}`),
//! so a client that runs fenced blocks gets no code and a reader gets markup.
//!
//! [`StrayFilter`] turns such a block into content: a fenced block (python, bash or javascript)
//! when it holds code, else the call as written under a one-line note. A block that already holds
//! a fence, a header that does not read as code, and every reply with no stray block are shown
//! byte for byte as before. Only the visible answer changes: tokens, sampling, `raw` and the tool
//! parser's input are untouched. `MLXL3_INKLING_STRAY_CALLS=0` turns it off.
//!
//! The reading rules are ported from patch 0050 of the Inkling 2 Mini TensorFold recipe
//! (MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold, by professorpalmer, Apache-2.0), with two
//! additions: javascript tools (the Desktop sandbox's `sandbox.javascript`) give a javascript
//! block, and a fence longer than any backtick run in the code keeps the block closed.
use crate::tool_call::{INKLING_INVOKE, trailing_name_start};
use serde_json::Value;

const MESSAGE_MODEL: &str = "<|message_model|>";
const END_MESSAGE: &str = "<|end_message|>";
const CONTENT_TEXT: &str = "<|content_text|>";
const CONTENT_THINKING: &str = "<|content_thinking|>";
/// A header is held until its message ends; a longer one is shown as text (no code block is
/// rendered from it).
const HEADER_HOLD_LIMIT: usize = 64 * 1024;

/// `MLXL3_INKLING_STRAY_CALLS`: unset or anything but `0` keeps the rescue on.
pub fn enabled(setting: Option<&str>) -> bool {
    setting.is_none_or(|value| value.trim() != "0")
}

const CODE_KEYS: [&str; 7] = [
    "code", "python", "script", "source", "command", "cmd", "input",
];
const PYTHON_NAMES: [&str; 14] = [
    "python",
    "ipython",
    "py",
    "code",
    "code_block",
    "code_interpreter",
    "execute_code",
    "run_code",
    "run_python",
    "python_exec",
    "exec",
    "execute",
    "jupyter",
    "repl",
];
const SHELL_NAMES: [&str; 9] = [
    "bash",
    "shell",
    "sh",
    "zsh",
    "terminal",
    "run_shell_command",
    "shell_command",
    "run_command",
    "execute_command",
];
const JAVASCRIPT_NAMES: [&str; 5] = ["javascript", "js", "node", "nodejs", "run_javascript"];

fn among(list: &[&str], text: &str) -> bool {
    list.iter().any(|name| name.eq_ignore_ascii_case(text))
}

/// The last segment of an MCP-style name (`sandbox.javascript` → `javascript`).
fn base_name(tool: &str) -> &str {
    tool.rsplit('.').next().unwrap_or(tool)
}

/// What separates the content shown so far (its last characters: `tail`) from a rendered block.
fn separator(tail: &str) -> &'static str {
    if tail.is_empty() || tail.ends_with("\n\n") {
        ""
    } else if tail.ends_with('\n') {
        "\n"
    } else {
        "\n\n"
    }
}

fn fenced(tail: &str, language: &str, code: &str) -> String {
    let code = code.trim_end_matches([' ', '\t', '\r', '\n']);
    let mut longest = 0usize;
    let mut run = 0usize;
    for character in code.chars() {
        run = if character == '`' { run + 1 } else { 0 };
        longest = longest.max(run);
    }
    let fence = "`".repeat(longest.max(2) + 1);
    format!("{}{fence}{language}\n{code}\n{fence}", separator(tail))
}

/// A header-only block's text as a fenced python block, or `None` to show the text as written.
pub fn header(tail: &str, text: &str) -> Option<String> {
    let mut body = text.trim();
    // the name slot's word alone on the first line ("code", "python"): the tool meant, not code
    if let Some(newline) = body.find('\n')
        && among(&PYTHON_NAMES, body[..newline].trim())
    {
        body = body[newline + 1..].trim();
    }
    if has_fence(body) {
        return None; // a client reads that block today
    }
    // a lone closing fence at the end: the model closes a block it never opened
    if body.matches("```").count() == 1 && body.ends_with("```") {
        body = body[..body.len() - 3].trim_end();
    }
    if body.is_empty() || body.contains("```") || !looks_python(body) {
        return None;
    }
    // a lone call is a REPL line whose value the model expects back; a script shows it printed
    let code = if bare_call(body) {
        format!("print({body})")
    } else {
        body.to_owned()
    };
    Some(fenced(tail, "python", &code))
}

struct Found {
    key: &'static str,
    code: String,
    language: Option<String>,
}

/// A named call (`named`: the name written before the tag, `payload`: the text after it) as a
/// fenced block when it carries code, else as written under a note; `None` keeps the old text
/// (a payload that holds a fence a client already reads).
pub fn call(tail: &str, named: &str, payload: &str) -> Option<String> {
    let payload = payload.trim();
    if has_fence(payload) {
        return None;
    }
    let mut tool = named.trim().to_owned();
    if !identifier(&tool) {
        tool = string_after(payload, "name").unwrap_or_default();
    }
    let base = base_name(&tool);
    let code_tool =
        among(&PYTHON_NAMES, base) || among(&SHELL_NAMES, base) || among(&JAVASCRIPT_NAMES, base);
    let found = strict(payload, code_tool).or_else(|| lenient(payload));
    if let Some(found) = found
        && !found.code.trim().is_empty()
        && (code_tool || (found.key != "input" && !found.key.is_empty()))
    {
        return Some(fenced(tail, language(base, &found), &found.code));
    }
    let note = if tool.is_empty() {
        "(tool call not run: this request declares no tools)\n".to_owned()
    } else {
        format!("(tool call `{tool}` not run: this request declares no tools)\n")
    };
    Some(format!("{}{note}{payload}", separator(tail)))
}

fn language(base: &str, found: &Found) -> &'static str {
    if let Some(language) = found.language.as_deref() {
        if among(&["python", "py", "python3"], language) {
            return "python";
        }
        if among(&["bash", "sh", "shell", "zsh"], language) {
            return "bash";
        }
        if among(&["javascript", "js", "node", "nodejs"], language) {
            return "javascript";
        }
    }
    if among(&PYTHON_NAMES, base) {
        return "python";
    }
    if among(&JAVASCRIPT_NAMES, base) {
        return "javascript";
    }
    let shell = among(&SHELL_NAMES, base) || found.key == "command" || found.key == "cmd";
    // a shell call often carries python (the model's own channel choice): it runs only as python
    if shell && !looks_python(found.code.trim()) {
        "bash"
    } else {
        "python"
    }
}

/// `{"name":…,"args":{…}}` read as JSON: the first code-named string argument, or, for a code
/// tool, its only argument.
fn strict(payload: &str, code_tool: bool) -> Option<Found> {
    let value: Value = serde_json::from_str(payload).ok()?;
    let arguments = value.get("args")?.as_object()?;
    let language = arguments
        .get("language")
        .and_then(Value::as_str)
        .map(str::to_owned);
    for key in CODE_KEYS {
        if let Some(code) = arguments.get(key).and_then(Value::as_str) {
            return Some(Found {
                key,
                code: code.to_owned(),
                language,
            });
        }
    }
    if code_tool
        && arguments.len() == 1
        && let Some(code) = arguments.values().next().and_then(Value::as_str)
    {
        return Some(Found {
            key: "",
            code: code.to_owned(),
            language,
        });
    }
    None
}

/// A payload that is not JSON (cut or mis-sampled): the first code-named string member found.
fn lenient(payload: &str) -> Option<Found> {
    let language = string_after(payload, "language");
    CODE_KEYS.into_iter().find_map(|key| {
        string_after(payload, key).map(|code| Found {
            key,
            code,
            language: language.clone(),
        })
    })
}

/// The JSON string value after the first `"key"` + `:` in `text`, decoded.
fn string_after(text: &str, key: &str) -> Option<String> {
    let quoted = format!("\"{key}\"");
    let bytes = text.as_bytes();
    let mut from = 0;
    while let Some(found) = text[from..].find(&quoted) {
        from += found + quoted.len();
        let mut index = from;
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index >= bytes.len() || bytes[index] != b':' {
            continue;
        }
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index >= bytes.len() || bytes[index] != b'"' {
            continue;
        }
        let mut end = index + 1;
        while end < bytes.len() && bytes[end] != b'"' {
            end += if bytes[end] == b'\\' { 2 } else { 1 };
        }
        if end >= bytes.len() {
            return None;
        }
        return serde_json::from_str(&text[index..=end]).ok();
    }
    None
}

/// Whether `text` holds a whole fenced block: "```", a language word, a line break, then "```".
fn has_fence(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut from = 0;
    while let Some(found) = text[from..].find("```") {
        let at = from + found;
        let mut index = at + 3;
        while index < bytes.len()
            && (bytes[index].is_ascii_alphanumeric() || b"_-+".contains(&bytes[index]))
        {
            index += 1;
        }
        if index < bytes.len() && bytes[index] == b'\n' && text[index..].contains("```") {
            return true;
        }
        from = at + 3;
    }
    false
}

fn identifier(text: &str) -> bool {
    let mut characters = text.chars();
    characters
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && characters
            .all(|character| character.is_ascii_alphanumeric() || "_-.".contains(character))
}

/// The end of a dotted name `a.b_c.d` at the start of `text` (0 when there is none).
fn dotted(text: &[u8]) -> usize {
    let mut index = 0;
    loop {
        if index >= text.len() || !(text[index].is_ascii_alphabetic() || text[index] == b'_') {
            return if index > 0 && text[index - 1] == b'.' {
                index - 1
            } else {
                index
            };
        }
        while index < text.len() && (text[index].is_ascii_alphanumeric() || text[index] == b'_') {
            index += 1;
        }
        if index < text.len() && text[index] == b'.' {
            index += 1;
        } else {
            return index;
        }
    }
}

/// Whether the first line reads as a Python statement: a keyword start, a call, an index or an
/// assignment.
pub fn looks_python(text: &str) -> bool {
    let first = text
        .split('\n')
        .next()
        .unwrap_or("")
        .trim_matches([' ', '\t', '\r']);
    const STARTS: [&str; 15] = [
        "print(", "import ", "from ", "def ", "class ", "for ", "while ", "if ", "with ", "try:",
        "return ", "async ", "await ", "#", "@",
    ];
    if STARTS.iter().any(|start| first.starts_with(start)) {
        return true;
    }
    let bytes = first.as_bytes();
    let name = dotted(bytes);
    if name == 0 || name >= bytes.len() {
        return false;
    }
    if bytes[name] == b'(' || bytes[name] == b'[' {
        return true;
    }
    let mut index = name;
    while index < bytes.len() && bytes[index] == b' ' {
        index += 1;
    }
    if index + 1 < bytes.len() && b"+-*/%|&".contains(&bytes[index]) && bytes[index + 1] == b'=' {
        return true;
    }
    index < bytes.len() && bytes[index] == b'=' && bytes.get(index + 1) != Some(&b'=')
}

/// One line that is a single call `a.b(...)`: its first bracket closes at its last character
/// (strings skipped).
fn bare_call(body: &str) -> bool {
    if body.contains('\n') || body.starts_with("print(") {
        return false;
    }
    let bytes = body.as_bytes();
    let name = dotted(bytes);
    if name == 0 || name >= bytes.len() || bytes[name] != b'(' || bytes[bytes.len() - 1] != b')' {
        return false;
    }
    let mut depth = 0usize;
    let mut index = name;
    while index < bytes.len() {
        let character = bytes[index];
        if character == b'\'' || character == b'"' {
            index += 1;
            while index < bytes.len() && bytes[index] != character {
                index += if bytes[index] == b'\\' { 2 } else { 1 };
            }
            if index >= bytes.len() {
                return false;
            }
            index += 1;
            continue;
        }
        if b"([{".contains(&character) {
            depth += 1;
        }
        if b")]}".contains(&character) {
            if depth == 0 {
                return false;
            }
            depth -= 1;
            if depth == 0 {
                return index == bytes.len() - 1;
            }
        }
        index += 1;
    }
    false
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum State {
    /// Ordinary answer text; a trailing name (or part of the call tag) is held back until the
    /// next text tells whether a named call starts there.
    #[default]
    Text,
    /// A `<|message_model|>` after an earlier block, no content tag yet: the header is held.
    Header,
    /// `NAME<|content_invoke_tool_json|>…` until its message ends; `held` starts at the name.
    Call { name_len: usize },
}

/// Streaming rescue of stray Inkling 2 tool-call blocks, for a round that offers no tools.
///
/// The bridge feeds it the answer fragments of the thinking splitter and, after each token's
/// fragments, the token's control marker. Concatenated, its output equals its input except where
/// a stray block was rendered ([`StrayFilter::rescued`] counts them).
#[derive(Debug, Default)]
pub struct StrayFilter {
    state: State,
    /// Input not shown yet, as received.
    held: String,
    /// The last characters shown (enough for [`separator`]).
    tail: String,
    /// A content-tagged or closed block came before: a later header with no tag is an action.
    opened: bool,
    /// A rendered block (no final line break) ended the output.
    after_block: bool,
    rescued: usize,
}

impl StrayFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Stray blocks rendered so far.
    pub fn rescued(&self) -> usize {
        self.rescued
    }

    fn show(&mut self, text: &str, out: &mut Vec<String>) {
        if text.is_empty() {
            return;
        }
        // a rendered block ends with its closing line: what follows starts on a new line
        let text = if std::mem::take(&mut self.after_block) && !text.starts_with('\n') {
            format!("\n{text}")
        } else {
            text.to_owned()
        };
        let keep: Vec<char> = self.tail.chars().chain(text.chars()).collect();
        self.tail = keep[keep.len().saturating_sub(2)..].iter().collect();
        out.push(text);
    }

    fn show_block(&mut self, block: String, out: &mut Vec<String>) {
        self.rescued += 1;
        self.show(&block, out);
        self.after_block = true;
    }

    /// Text state: show what cannot start a call; a call tag starts the Call state.
    fn scan_text(&mut self, out: &mut Vec<String>) {
        if let Some(position) = self.held.find(INKLING_INVOKE) {
            let name_start = trailing_name_start(&self.held[..position]);
            let prose: String = self.held.drain(..name_start).collect();
            self.show(&prose, out);
            self.state = State::Call {
                name_len: position - name_start,
            };
            return;
        }
        let partial = (1..INKLING_INVOKE.len())
            .rev()
            .find(|&length| self.held.ends_with(&INKLING_INVOKE[..length]))
            .unwrap_or(0);
        let held = trailing_name_start(&self.held[..self.held.len() - partial]);
        if held > 0 {
            let shown: String = self.held.drain(..held).collect();
            self.show(&shown, out);
        }
    }

    /// Header state: a call tag makes it a named call; a first line that is not code (nor a
    /// tool word) makes it text.
    fn scan_header(&mut self, out: &mut Vec<String>) {
        if self.held.contains(INKLING_INVOKE) {
            self.state = State::Text;
            self.scan_text(out);
            return;
        }
        let body = self.held.trim_start();
        let release = self.held.len() > HEADER_HOLD_LIMIT
            || body.find('\n').is_some_and(|newline| {
                let first = body[..newline].trim();
                !among(&PYTHON_NAMES, first) && !looks_python(first)
            });
        if release {
            self.state = State::Text;
            self.scan_text(out);
        }
    }

    /// Answer text from the thinking splitter.
    pub fn feed(&mut self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        self.held.push_str(text);
        match self.state {
            State::Text => self.scan_text(&mut out),
            State::Header => self.scan_header(&mut out),
            State::Call { .. } => {}
        }
        out
    }

    /// The block in progress ends: render it when it is a stray action, else show it as written.
    fn close_block(&mut self, out: &mut Vec<String>) {
        let held = std::mem::take(&mut self.held);
        let rendered = match self.state {
            State::Text => None,
            State::Header => header(&self.tail, &held).map(|block| (String::new(), block)),
            State::Call { name_len } => {
                let (named, payload) = held.split_at(name_len);
                let payload = &payload[INKLING_INVOKE.len()..];
                // A name glued to the text before it (`explore.bash`): the JSON `name` it ends
                // with is the tool, the rest is text.
                let json_name = string_after(payload, "name").filter(|name| {
                    !name.is_empty() && named.len() > name.len() && named.ends_with(name.as_str())
                });
                let (prose, name) = match json_name {
                    Some(name) => named.split_at(named.len() - name.len()),
                    None => ("", named),
                };
                let mut tail = self.tail.clone();
                tail.push_str(prose);
                call(&tail, name, payload).map(|block| (prose.to_owned(), block))
            }
        };
        self.state = State::Text;
        match rendered {
            Some((prose, block)) => {
                self.show(&prose, out);
                self.show_block(block, out);
            }
            None => self.show(&held, out),
        }
    }

    /// A control marker of the Inkling message structure, after the token's fragments were fed.
    pub fn control(&mut self, marker: &str) -> Vec<String> {
        let mut out = Vec::new();
        match marker {
            MESSAGE_MODEL => {
                self.close_block(&mut out);
                if self.opened {
                    self.state = State::Header;
                }
            }
            END_MESSAGE => {
                self.close_block(&mut out);
                self.opened = true;
            }
            CONTENT_TEXT | CONTENT_THINKING => {
                match self.state {
                    // a tagged message: what its header held is shown as written
                    State::Header => {
                        self.state = State::Text;
                        self.scan_text(&mut out);
                    }
                    State::Call { .. } => self.close_block(&mut out),
                    State::Text => {}
                }
                self.opened = true;
            }
            _ => {}
        }
        out
    }

    /// The reply ended: a held header or call is rendered (or shown), held text is shown.
    pub fn finish(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        self.close_block(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::{Channel, ThinkingSplitter};

    const CONTROLS: [&str; 4] = [MESSAGE_MODEL, END_MESSAGE, CONTENT_TEXT, CONTENT_THINKING];

    /// Tokens as the bridge sees them: control markers alone, other text cut every `step` bytes
    /// (on character boundaries).
    fn tokens(reply: &str, step: usize) -> Vec<(String, Option<&'static str>)> {
        let mut out = Vec::new();
        let mut rest = reply;
        while !rest.is_empty() {
            if let Some(marker) = CONTROLS.iter().find(|marker| rest.starts_with(**marker)) {
                out.push(((*marker).to_owned(), Some(*marker)));
                rest = &rest[marker.len()..];
                continue;
            }
            let next_control = CONTROLS
                .iter()
                .filter_map(|marker| rest.find(marker))
                .min()
                .unwrap_or(rest.len());
            let mut end = step.min(next_control).max(1);
            while !rest.is_char_boundary(end) {
                end += 1;
            }
            out.push((rest[..end].to_owned(), None));
            rest = &rest[end..];
        }
        out
    }

    /// The bridge's order: splitter fragments, the answer ones through the filter, then the
    /// token's control marker; at the end the splitter's tail and the filter's.
    fn run(reply: &str, step: usize, rescue: bool) -> (String, String, usize) {
        let mut splitter = ThinkingSplitter::new("");
        let mut filter = StrayFilter::new();
        let (mut answer, mut thinking) = (String::new(), String::new());
        for (text, control) in tokens(reply, step) {
            for fragment in splitter.feed_token(&text, control) {
                match fragment.channel {
                    Channel::Thinking => thinking.push_str(&fragment.text),
                    Channel::Answer if rescue => answer.extend(filter.feed(&fragment.text)),
                    Channel::Answer => answer.push_str(&fragment.text),
                }
            }
            if let (true, Some(marker)) = (rescue, control) {
                answer.extend(filter.control(marker));
            }
        }
        for fragment in splitter.finish() {
            match fragment.channel {
                Channel::Thinking => thinking.push_str(&fragment.text),
                Channel::Answer if rescue => answer.extend(filter.feed(&fragment.text)),
                Channel::Answer => answer.push_str(&fragment.text),
            }
        }
        if rescue {
            answer.extend(filter.finish());
        }
        (answer, thinking, filter.rescued())
    }

    /// Replies with a stray block, as Inkling writes them, and their rescued answers.
    const STRAY: [(&str, &str); 9] = [
        // a sentence, then the action as a header with no content tag
        (
            "<|message_model|><|content_thinking|>Look at the APIs first.<|end_message|><|message_model|><|content_text|>I'll start by exploring the APIs.<|end_message|><|message_model|>apis.api_docs.show_api_descriptions(app_name='amazon')<|end_message|>",
            "I'll start by exploring the APIs.\n\n```python\nprint(apis.api_docs.show_api_descriptions(app_name='amazon'))\n```",
        ),
        // two such headers
        (
            "<|message_model|><|content_text|>Checking.<|end_message|><|message_model|>apis.a(x=1)<|end_message|><|message_model|>print(apis.b())<|end_message|>",
            "Checking.\n\n```python\nprint(apis.a(x=1))\n```\n\n```python\nprint(apis.b())\n```",
        ),
        // a named call to a tool the request does not offer
        (
            "<|message_model|><|content_thinking|>t<|end_message|><|message_model|><|content_text|>I'll check.<|end_message|><|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls /tmp\"}}<|end_message|>",
            "I'll check.\n\n```bash\nls /tmp\n```",
        ),
        // a call with no code, then more text
        (
            "<|message_model|><|content_text|>Saving.<|end_message|><|message_model|>write<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{\"file_path\":\"a\",\"content\":\"b\"}}<|end_message|><|message_model|><|content_text|>Done.<|end_message|>",
            "Saving.\n\n(tool call `write` not run: this request declares no tools)\n{\"name\":\"write\",\"args\":{\"file_path\":\"a\",\"content\":\"b\"}}\n\nDone.",
        ),
        // a header the reply ends inside (no end marker)
        (
            "<|message_model|><|content_text|>Now.<|end_message|><|message_model|>print(1)",
            "Now.\n\n```python\nprint(1)\n```",
        ),
        // a reply that starts with text, then a stray header
        (
            "Sure.<|end_message|><|message_model|>x = apis.c()<|end_message|>",
            "Sure.\n\n```python\nx = apis.c()\n```",
        ),
        // the Desktop sandbox's javascript tool, with a multi-line program
        (
            "<|message_model|><|content_text|>Je liste.<|end_message|><|message_model|>sandbox.javascript<|content_invoke_tool_json|>{\"name\":\"sandbox.javascript\",\"args\":{\"code\":\"const x = 1;\\nreturn x;\"}}<|end_message|>",
            "Je liste.\n\n```javascript\nconst x = 1;\nreturn x;\n```",
        ),
        // a named call as the whole reply (no message before it)
        (
            "python<|content_invoke_tool_json|>{\"name\":\"python\",\"args\":{\"code\":\"print(2)\"}}<|end_message|>",
            "```python\nprint(2)\n```",
        ),
        // code that holds a fence: the block's fence is longer
        (
            "<|message_model|><|content_text|>Ok.<|end_message|><|message_model|>python<|content_invoke_tool_json|>{\"name\":\"python\",\"args\":{\"code\":\"s = '```'\\nprint(s)\"}}<|end_message|>",
            "Ok.\n\n````python\ns = '```'\nprint(s)\n````",
        ),
    ];

    /// Replies the rescue must show exactly as before.
    const SAME: [&str; 12] = [
        "<|message_model|><|content_thinking|>The user says hello. \n<|end_message|><|message_model|><|content_text|>Hello! How can I help?<|end_message|>",
        "<|message_model|><|content_text|>4<|end_message|>",
        "Hi there<|end_message|>",
        "<|message_model|>Hi",
        // a header-only FIRST block: no block came before it
        "<|message_model|>print(1)<|end_message|>",
        "<|message_model|><|content_text|>Here:<|end_message|><|message_model|><|content_text|>```python\nprint(1)\n```<|end_message|>",
        // a header that holds a fence
        "<|message_model|><|content_text|>I'll explore.<|end_message|><|message_model|>code\n```python\nprint(1)\n```<|end_message|>",
        // a header that is not code
        "<|message_model|><|content_text|>Ok.<|end_message|><|message_model|>Let me look.<|end_message|>",
        "<|message_model|><|content_thinking|>a<|content_text|>b<|end_message|>",
        // a payload whose argument holds a real fence
        "<|message_model|><|content_text|>x<|end_message|><|message_model|>write<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{\"content\":\"```python\nprint(1)\n```\"}}<|end_message|>",
        // a long non-code header released before its end
        "<|message_model|><|content_text|>Ok.<|end_message|><|message_model|>Here is a plan:\n1. read\n2. write<|end_message|><|message_model|><|content_text|>Bye<|end_message|>",
        // names, dots and partial tags in ordinary text
        "<|message_model|><|content_text|>Use sandbox.javascript or <|content_invoke then stop. v1.2.3<|end_message|>",
    ];

    #[test]
    fn stray_blocks_become_runnable_content_at_every_chunking() {
        for (reply, want) in STRAY {
            for step in [1, 2, 3, 7, 64, usize::MAX] {
                let (answer, _, rescued) = run(reply, step, true);
                assert_eq!(answer, want, "reply {reply:?} cut every {step} bytes");
                assert!(rescued > 0);
            }
        }
    }

    #[test]
    fn replies_without_a_stray_block_are_unchanged_at_every_chunking() {
        for reply in SAME.iter().chain(STRAY.iter().map(|(reply, _)| reply)) {
            let (before, thinking_before, _) = run(reply, usize::MAX, false);
            for step in [1, 2, 3, 7, 64, usize::MAX] {
                let (answer, thinking, rescued) = run(reply, step, true);
                assert_eq!(thinking, thinking_before);
                if SAME.contains(reply) {
                    assert_eq!(answer, before, "reply {reply:?} cut every {step} bytes");
                    assert_eq!(rescued, 0);
                }
            }
        }
    }

    #[test]
    fn the_rescue_is_the_old_answer_before_and_the_new_block_after() {
        // The old answer shows the raw tag; the new one never does.
        let reply = STRAY[2].0;
        assert!(run(reply, usize::MAX, false).0.contains(INKLING_INVOKE));
        for (reply, _) in STRAY {
            assert!(!run(reply, 1, true).0.contains(INKLING_INVOKE));
        }
    }

    #[test]
    fn a_cut_call_is_noted_with_what_was_written() {
        let reply = "<|message_model|><|content_text|>Go.<|end_message|><|message_model|>python<|content_invoke_tool_json|>{\"name\":\"python\",\"args\":{\"code\":\"for i in";
        for step in [1, 5, usize::MAX] {
            let (answer, _, rescued) = run(reply, step, true);
            assert_eq!(
                answer,
                "Go.\n\n(tool call `python` not run: this request declares no tools)\n{\"name\":\"python\",\"args\":{\"code\":\"for i in"
            );
            assert_eq!(rescued, 1);
        }
    }

    #[test]
    fn text_right_after_a_block_starts_on_a_new_line() {
        // A call closed by a content tag (no end marker, so no splitter separator).
        let reply = "python<|content_invoke_tool_json|>{\"name\":\"python\",\"args\":{\"code\":\"print(1)\"}}<|content_text|>Done.";
        for step in [1, 3, usize::MAX] {
            assert_eq!(run(reply, step, true).0, "```python\nprint(1)\n```\nDone.");
        }
    }

    #[test]
    fn a_name_glued_to_text_keeps_the_text() {
        let reply = "I'll explore.bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls\"}}<|end_message|>";
        for step in [1, 4, usize::MAX] {
            assert_eq!(
                run(reply, step, true).0,
                "I'll explore.\n\n```bash\nls\n```"
            );
        }
    }

    #[test]
    fn deterministic_fuzz_output_is_chunking_invariant_and_old_bytes_without_tags() {
        // Replies built from Inkling's pieces in pseudo-random order: the rescued answer does not
        // depend on how the text is cut, and a reply with no call tag and no header after a block
        // is shown as before.
        const PIECES: [&str; 12] = [
            MESSAGE_MODEL,
            END_MESSAGE,
            CONTENT_TEXT,
            CONTENT_THINKING,
            INKLING_INVOKE,
            "bash",
            "{\"name\":\"bash\",\"args\":{\"command\":\"ls\"}}",
            "print(1)",
            "Hello. ",
            "x = 2\n",
            "```",
            "sandbox.js",
        ];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let (mut rescued, mut unchanged) = (0usize, 0usize);
        for _ in 0..3000 {
            let mut reply = String::new();
            for _ in 0..(seed % 9 + 1) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                reply.push_str(PIECES[(seed % PIECES.len() as u64) as usize]);
            }
            let whole = run(&reply, usize::MAX, true);
            for step in [1, 2, 5] {
                assert_eq!(
                    run(&reply, step, true),
                    whole,
                    "reply {reply:?} step {step}"
                );
            }
            if whole.2 == 0 {
                assert_eq!(whole.0, run(&reply, usize::MAX, false).0, "reply {reply:?}");
                unchanged += 1;
            } else {
                rescued += 1;
            }
        }
        // both kinds of replies are exercised
        assert!(
            rescued > 300 && unchanged > 300,
            "{rescued} rescued, {unchanged} unchanged"
        );
    }

    #[test]
    fn header_and_call_rules() {
        assert_eq!(
            header("I'll look first.", "apis.x.y(a=1)\n```").unwrap(),
            "\n\n```python\nprint(apis.x.y(a=1))\n```"
        );
        assert_eq!(
            header("Now.", "code\nprint(apis.x())").unwrap(),
            "\n\n```python\nprint(apis.x())\n```"
        );
        assert_eq!(
            header("ok\n", "print(1)").unwrap(),
            "\n```python\nprint(1)\n```"
        );
        for text in [
            "Sure, here it is",
            "code\n```python\nprint(1)\n```",
            "  ",
            "Let me look.",
        ] {
            assert!(header("x", text).is_none(), "{text:?}");
        }
        let cases = [
            (
                "python",
                r#"{"name":"python","args":{"code":"print(2)"}}"#,
                "python\nprint(2)",
            ),
            (
                "bash",
                r#"{"name":"bash","args":{"command":"ls /tmp"}}"#,
                "bash\nls /tmp",
            ),
            (
                "shell",
                r#"{"name":"shell","args":{"command":"print(apis.x())"}}"#,
                "python\nprint(apis.x())",
            ),
            (
                "code",
                r#"{"name":"code","args":{"language":"python","code":"a = 1\nprint(a)"}}"#,
                "python\na = 1\nprint(a)",
            ),
            (
                "ipython",
                r#"{"name":"ipython","args":{"snippet":"print(3)"}}"#,
                "python\nprint(3)",
            ),
            (
                "sandbox.bash",
                r#"{"name":"sandbox.bash","args":{"command":"ls"}}"#,
                "bash\nls",
            ),
            // not JSON: the code member is still found
            (
                "bash",
                r#"{"name"""bash","args":{"command":"print(apis.y(app_name='a'))"}}"#,
                "python\nprint(apis.y(app_name='a'))",
            ),
        ];
        for (name, payload, body) in cases {
            assert_eq!(
                call("I'll check.", name, payload).unwrap(),
                format!("\n\n```{body}\n```"),
                "{name} {payload}"
            );
        }
        let search = r#"{"name":"search","args":{"input":"cats"}}"#;
        assert_eq!(
            call("", "search", search).unwrap(),
            format!("(tool call `search` not run: this request declares no tools)\n{search}")
        );
        let escaped = r#"{"name":"write","args":{"content":"```python\nprint(1)\n```"}}"#;
        assert!(call("x", "write", escaped).unwrap().contains("not run"));
    }

    #[test]
    fn python_reading_of_a_first_line() {
        for text in [
            "print(1)",
            "apis.a.b(c=1)",
            "x = 1",
            "x[0] = 2",
            "import os",
            "total += 3",
            "for i in range(3):",
        ] {
            assert!(looks_python(text), "{text}");
        }
        for text in [
            "Hello there",
            "a == b",
            "ls -la /tmp",
            "cd /tmp && ls",
            "code",
            "Sure (yes)",
            "",
        ] {
            assert!(!looks_python(text), "{text}");
        }
        assert!(bare_call("apis.x.y(a='(', b=[1, 2])"));
        for text in [
            "f(1) + g(2)",
            "print(f(1))",
            "x = f(1)",
            "f(1)\ng(2)",
            "f(')'",
        ] {
            assert!(!bare_call(text), "{text}");
        }
    }

    #[test]
    fn the_setting_turns_it_off_only_with_zero() {
        assert!(enabled(None));
        assert!(enabled(Some("1")));
        assert!(!enabled(Some("0")));
        assert!(!enabled(Some(" 0 ")));
    }
}
