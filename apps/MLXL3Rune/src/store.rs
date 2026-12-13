//! Conversations in MLXL3 Desktop's own file format (`WorkspaceSnapshot` v2,
//! `ConversationStore.swift`): the fields the app uses are typed, every other field is kept as it
//! was read and written back unchanged. The packaged app (`MLXL3Studio` in an app bundle) reads
//! and writes the SwiftUI app's own `conversations.json`, with its checks and its `.backup`; a run
//! outside a bundle writes only its own file (`MLXL3_CONVERSATIONS_PATH`, else
//! `~/Library/Application Support/io.mlxl3.rune-prototype/`), copied from the app's on first
//! launch, read-only on the original.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const VERSION: u32 = 2;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Workspace {
    pub version: u32,
    #[serde(
        rename = "selectedConversationID",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub selected: Option<String>,
    #[serde(
        rename = "selectedModelName",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub model: Option<String>,
    pub conversations: Vec<Conversation>,
    pub temperature: f64,
    #[serde(rename = "topK")]
    pub top_k: i64,
    #[serde(rename = "repetitionPenalty")]
    pub repetition_penalty: f64,
    #[serde(rename = "systemPrompt")]
    pub system_prompt: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Default for Workspace {
    fn default() -> Self {
        Workspace {
            version: VERSION,
            selected: None,
            model: None,
            conversations: Vec::new(),
            temperature: 0.2,
            top_k: 80,
            repetition_penalty: 1.05,
            system_prompt: String::new(),
            extra: Map::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub messages: Vec<Message>,
    #[serde(rename = "createdAt")]
    pub created_at: String,
    #[serde(rename = "updatedAt", default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
    #[serde(rename = "isPinned", default, skip_serializing_if = "Option::is_none")]
    pub pinned: Option<bool>,
    /// Every conversation is an Agent task in the unified app (2.1+): `adopted` sets it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<bool>,
    /// The project the conversation belongs to (`WorkspaceProject.id`); none: no project.
    #[serde(rename = "projectID", default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    /// Agent: the user's folder the task works in directly (canonical path); none: its own copy.
    #[serde(
        rename = "agentFolder",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub agent_folder: Option<String>,
    /// The context the last turn used with `model` (`ContextUsage`).
    #[serde(
        rename = "contextUsage",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub context_usage: Option<ContextUsage>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ContextUsage {
    pub used: i64,
    pub limit: i64,
    pub model: String,
}

impl ContextUsage {
    /// `finalized(with:)`: the turn's exact count (`context_used`), else prompt plus output for a
    /// single-round turn, capped at the limit; none when it cannot be told.
    pub fn finalized(&self, stats: &Value) -> Option<ContextUsage> {
        let n = |k: &str| stats.get(k).and_then(Value::as_i64);
        let limit = n("context_limit").unwrap_or(self.limit);
        if limit <= 0 {
            return None;
        }
        let total = match n("context_used") {
            Some(exact) => exact,
            None => {
                if n("tool_rounds").unwrap_or(0) != 0 {
                    return None;
                }
                let (p, g) = (n("prompt_tokens")?, n("generated_tokens")?);
                if p < 0 || g < 0 {
                    return None;
                }
                p.checked_add(g)?
            }
        };
        if total < 0 {
            return None;
        }
        Some(ContextUsage {
            used: total.min(limit),
            limit,
            model: self.model.clone(),
        })
    }
}

/// A count with thin groups, as `Int.formatted()` in French ("262 144") or English ("262,144").
pub fn grouped(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let sep = if crate::i18n::french() {
        '\u{202F}'
    } else {
        ','
    };
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(sep)
        }
        out.push(c);
    }
    if n < 0 { format!("-{out}") } else { out }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub id: String,
    pub role: String,
    pub content: String,
    pub thinking: String,
    #[serde(rename = "wasStreaming")]
    pub was_streaming: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Message {
        Message {
            id: uuid(),
            role: role.into(),
            content: content.into(),
            thinking: String::new(),
            was_streaming: false,
            stats: None,
            error: None,
            extra: Map::new(),
        }
    }
    pub fn is_plan(&self) -> bool {
        self.user() && self.extra.get("trellisPlan").and_then(Value::as_bool) == Some(true)
    }
    pub fn user(&self) -> bool {
        self.role == "user"
    }
}

impl Conversation {
    pub fn new(title: impl Into<String>) -> Conversation {
        let now = now_iso8601();
        Conversation {
            id: uuid(),
            title: title.into(),
            messages: Vec::new(),
            created_at: now.clone(),
            updated_at: Some(now),
            pinned: None,
            agent: Some(true),
            project_id: None,
            agent_folder: None,
            context_usage: None,
            extra: Map::new(),
        }
    }
    pub fn last_activity(&self) -> &str {
        self.updated_at.as_deref().unwrap_or(&self.created_at)
    }
}

/// `ConversationStore.defaultFileURL`: `MLXL3_CONVERSATIONS_PATH`; the app's history when this is
/// the packaged app; else the development build's own Application Support folder.
pub fn default_path() -> PathBuf {
    if let Some(p) = std::env::var_os("MLXL3_CONVERSATIONS_PATH").filter(|v| !v.is_empty()) {
        return PathBuf::from(p);
    }
    if std::env::current_exe().is_ok_and(|e| is_app_executable(&e)) {
        return app_history_path();
    }
    home().join("Library/Application Support/io.mlxl3.rune-prototype/conversations.json")
}

/// The executable is the app's own (`<bundle>.app/Contents/MacOS/MLXL3Studio`), not a
/// development or test build.
pub fn is_app_executable(path: &Path) -> bool {
    let parts: Vec<_> = path
        .components()
        .rev()
        .take(4)
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    parts.len() == 4
        && parts[0] == "MLXL3Studio"
        && parts[1] == "MacOS"
        && parts[2] == "Contents"
        && parts[3].ends_with(".app")
}

/// MLXL3 Desktop's history, the source of the first-launch copy.
pub fn app_history_path() -> PathBuf {
    home().join("Library/Application Support/io.mlxl3.desktop/conversations.json")
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
}

pub fn load(path: &Path) -> Result<Option<Workspace>, String> {
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    decode(&data)
        .map(Some)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// `ConversationStore.decode`: a known version and a valid workspace, else an error.
pub(crate) fn decode(data: &[u8]) -> Result<Workspace, String> {
    let w: Workspace = serde_json::from_slice(data).map_err(|e| e.to_string())?;
    if !(1..=VERSION).contains(&w.version) {
        return Err(format!("unsupported version {}", w.version));
    }
    validate(&w)?;
    Ok(w)
}

/// Opens the prototype's file; on first launch (no file and no override) copies the app's.
pub fn open(path: &Path, import_app_history: bool) -> (Workspace, Option<String>) {
    match load(path) {
        Ok(Some(w)) => return (w, None),
        Err(e) => return (Workspace::default(), Some(format!("History not read: {e}"))),
        Ok(None) => {}
    }
    if import_app_history {
        match load(&app_history_path()) {
            Ok(Some(w)) => return (w, None),
            Ok(None) => {}
            Err(e) => {
                return (
                    Workspace::default(),
                    Some(format!("Trellis Desktop history not imported: {e}")),
                );
            }
        }
    }
    (Workspace::default(), None)
}

/// The file the store last wrote, recognised on disk (`ConversationStore.WrittenFile`): its
/// content's digest, inode, size and modification date.
#[derive(Clone, Debug, PartialEq)]
pub struct Written {
    digest: String,
    inode: u64,
    size: u64,
    modified: SystemTime,
}

fn identity(path: &Path, digest: &str) -> Option<Written> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(path).ok()?;
    Some(Written {
        digest: digest.into(),
        inode: m.ino(),
        size: m.len(),
        modified: m.modified().ok()?,
    })
}

/// `ConversationStore.save`: a valid workspace only; unchanged content over the store's own file
/// is not rewritten; any other file is read first, and an unreadable one (a future schema
/// included) is never overwritten; the previous file stays as `conversations.json.backup`.
/// Returns whether the file was written.
pub fn save(path: &Path, w: &Workspace, written: &mut Option<Written>) -> Result<bool, String> {
    validate(w)?;
    let data = serde_json::to_vec(w).map_err(|e| e.to_string())?;
    let digest = crate::macos::sha256_hex(&data);
    let ours = written
        .as_ref()
        .is_some_and(|f| identity(path, &f.digest).as_ref() == Some(f));
    if ours && written.as_ref().is_some_and(|f| f.digest == digest) {
        return Ok(false);
    }
    replace(path, &data, ours)?;
    *written = identity(path, &digest);
    Ok(true)
}

/// `ConversationStore.replace`.
fn replace(path: &Path, data: &[u8], previous_is_readable: bool) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?
    }
    if std::fs::symlink_metadata(path).is_ok() {
        if !previous_is_readable {
            let previous = std::fs::read(path).map_err(|e| e.to_string())?;
            decode(&previous).map_err(|e| format!("{}: {e}", path.display()))?;
            crate::recovery::preserve_initial(path, &previous)?;
        }
        keep_backup(path).map_err(|e| e.to_string())?;
    }
    atomic_write(path, data).map_err(|e| e.to_string())
}

/// `ConversationStore.keepBackup`: `.backup` becomes a second name of the current file (no
/// copy); the atomic write that follows gives the history a new file. A volume without hard
/// links falls back to a copy.
fn keep_backup(path: &Path) -> std::io::Result<()> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let backup = path.with_file_name(format!("{name}.backup"));
    let staged = path.with_file_name(format!("{name}.backup-{}", uuid()));
    if std::fs::hard_link(path, &staged).is_ok() {
        return std::fs::rename(&staged, &backup).inspect_err(|_| {
            let _ = std::fs::remove_file(&staged);
        });
    }
    atomic_write(&backup, &std::fs::read(path)?)
}

/// `exportConversations`: the workspace as written, without the store's checks.
pub fn export(path: &Path, w: &Workspace) -> Result<(), String> {
    let data = serde_json::to_vec(w).map_err(|e| e.to_string())?;
    atomic_write(path, &data).map_err(|e| e.to_string())
}

const MAX_DRAFT_TEXT_BYTES: usize = 64 * 1024;
const MAX_DRAFT_ATTACHMENTS: usize = 8;
const MAX_DRAFTS: usize = 128;
const MAX_DRAFT_BYTES: usize = 16 * 1024 * 1024;
const MAX_PROJECTS: usize = 256;
const MAX_PROFILES: usize = 128;
/// `DocumentSearch.maximumDocuments`, `maximumLibraryBytes`.
const MAX_DOCUMENTS: usize = 128;
const MAX_LIBRARY_BYTES: usize = 16 * 1024 * 1024;

/// A saved draft (`ConversationDraft`): the conversation, its text and its attachments.
#[derive(Clone, Debug, PartialEq)]
pub struct Draft {
    pub plan: bool,
    pub conversation: String,
    pub text: String,
    pub attachments: Vec<crate::attachment::ChatAttachment>,
}

impl Draft {
    pub fn from_json(v: &Value) -> Option<Draft> {
        let attachments = v
            .get("attachments")?
            .as_array()?
            .iter()
            .map(crate::attachment::ChatAttachment::from_json)
            .collect::<Option<Vec<_>>>()?;
        Some(Draft {
            plan: v
                .get("trellisPlan")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            conversation: v.get("conversationID")?.as_str()?.into(),
            text: v.get("text")?.as_str()?.into(),
            attachments,
        })
    }
    pub fn to_json(&self) -> Value {
        let mut v = serde_json::json!({"conversationID": self.conversation, "text": self.text,
            "attachments": self.attachments.iter().map(crate::attachment::ChatAttachment::to_json).collect::<Vec<_>>()});
        if self.plan {
            v["trellisPlan"] = true.into();
        }
        v
    }
    /// `ConversationDraft.valid`.
    pub fn valid(&self) -> bool {
        use crate::attachment::{MAX_TEXT_BYTES, MAX_TOTAL_IMAGE_BYTES};
        self.text.len() <= MAX_DRAFT_TEXT_BYTES
            && self.attachments.len() <= MAX_DRAFT_ATTACHMENTS
            && self.attachments.iter().all(|a| {
                a.text.len() <= MAX_TEXT_BYTES && a.image.as_ref().is_none_or(|i| i.within_limits())
            })
            && self
                .attachments
                .iter()
                .map(|a| a.image.as_ref().map_or(0, |i| i.data.len()))
                .sum::<usize>()
                <= MAX_TOTAL_IMAGE_BYTES
    }
    /// `ConversationDraft.byteCount`.
    pub fn byte_count(&self) -> usize {
        self.text.len()
            + self
                .attachments
                .iter()
                .map(|a| a.text.len() + a.image.as_ref().map_or(0, |i| i.data.len()))
                .sum::<usize>()
    }
}

/// The saved drafts of a workspace; a malformed list is an error.
pub fn drafts(w: &Workspace) -> Result<Vec<Draft>, String> {
    match w.extra.get("drafts") {
        None | Some(Value::Null) => Ok(vec![]),
        Some(Value::Array(list)) => list
            .iter()
            .map(|v| Draft::from_json(v).ok_or_else(|| "invalid draft".to_string()))
            .collect(),
        Some(_) => Err("invalid drafts".into()),
    }
}

/// The entries of an optional list field, each an object; a malformed list is an error.
fn objects<'a>(w: &'a Workspace, key: &str) -> Result<Vec<&'a Map<String, Value>>, String> {
    match w.extra.get(key) {
        None | Some(Value::Null) => Ok(vec![]),
        Some(Value::Array(list)) => list
            .iter()
            .map(|v| v.as_object().ok_or_else(|| format!("invalid {key}")))
            .collect(),
        Some(_) => Err(format!("invalid {key}")),
    }
}

fn id_of(o: &Map<String, Value>, key: &str) -> Result<String, String> {
    o.get(key)
        .and_then(Value::as_str)
        .map(str::to_uppercase)
        .ok_or_else(|| format!("missing {key}"))
}

/// `ConversationStore.validate`: what the SwiftUI app refuses to read or to save. Identifiers
/// compare as UUIDs do (case-insensitive).
pub fn validate(w: &Workspace) -> Result<(), String> {
    use std::collections::HashSet;
    let corrupt = |why: &str| Err(format!("corrupt history: {why}"));
    if let Some(v) = w.extra.get("labUsage").filter(|v| !v.is_null())
        && !crate::lab_usage::Ledger::from_json(v).is_some_and(|l| l.valid())
    {
        return corrupt("lab usage");
    }
    let conversations: HashSet<String> = w
        .conversations
        .iter()
        .map(|c| c.id.to_uppercase())
        .collect();
    if conversations.len() != w.conversations.len() {
        return corrupt("duplicate conversation");
    }
    for c in &w.conversations {
        let ids: HashSet<String> = c.messages.iter().map(|m| m.id.to_uppercase()).collect();
        if ids.len() != c.messages.len() {
            return corrupt("duplicate message");
        }
        if !c
            .messages
            .iter()
            .all(|m| m.role == "user" || m.role == "assistant")
        {
            return corrupt("message role");
        }
    }
    let drafts = drafts(w)?;
    let draft_ids: HashSet<String> = drafts
        .iter()
        .map(|d| d.conversation.to_uppercase())
        .collect();
    let home = w
        .extra
        .get("trellisHomeDraft")
        .map(|v| {
            Draft::from_json(v)
                .filter(|d| d.conversation.is_empty() && d.valid())
                .ok_or_else(|| "invalid home draft".to_string())
        })
        .transpose()?;
    if drafts.len() + usize::from(home.is_some()) > MAX_DRAFTS
        || draft_ids.len() != drafts.len()
        || !drafts
            .iter()
            .all(|d| d.valid() && conversations.contains(&d.conversation.to_uppercase()))
        || drafts
            .iter()
            .chain(home.iter())
            .map(Draft::byte_count)
            .sum::<usize>()
            > MAX_DRAFT_BYTES
    {
        return corrupt("drafts");
    }
    let projects = objects(w, "projects")?;
    let profiles = objects(w, "profiles")?;
    let documents = objects(w, "documents")?;
    let project_ids = projects
        .iter()
        .map(|p| id_of(p, "id"))
        .collect::<Result<HashSet<_>, _>>()?;
    let named = |p: &&Map<String, Value>| {
        p.get("name").and_then(Value::as_str).is_some_and(|n| {
            use unicode_segmentation::UnicodeSegmentation;
            !n.trim_matches(|c: char| c.is_whitespace() || c == '\u{200B}')
                .is_empty()
                && n.graphemes(true).count() <= 100
        })
    };
    if projects.len() > MAX_PROJECTS
        || project_ids.len() != projects.len()
        || !projects.iter().all(named)
        || !w.conversations.iter().all(|c| {
            c.project_id
                .as_ref()
                .is_none_or(|p| project_ids.contains(&p.to_uppercase()))
        })
    {
        return corrupt("projects");
    }
    let profile_ids = profiles
        .iter()
        .map(|p| id_of(p, "id"))
        .collect::<Result<HashSet<_>, _>>()?;
    if profiles.len() > MAX_PROFILES || profile_ids.len() != profiles.len() {
        return corrupt("profiles");
    }
    let document_ids = documents
        .iter()
        .map(|d| id_of(d, "id"))
        .collect::<Result<HashSet<_>, _>>()?;
    let texts = documents
        .iter()
        .map(|d| {
            d.get("text")
                .and_then(Value::as_str)
                .map(str::len)
                .ok_or("document text")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if documents.len() > MAX_DOCUMENTS
        || document_ids.len() != documents.len()
        || !documents
            .iter()
            .all(|d| id_of(d, "projectID").is_ok_and(|p| project_ids.contains(&p)))
        || !texts
            .iter()
            .all(|&n| n <= crate::attachment::MAX_TEXT_BYTES)
        || texts.iter().sum::<usize>() > MAX_LIBRARY_BYTES
    {
        return corrupt("documents");
    }
    Ok(())
}

/// A random version-4 UUID in the app's upper-case form.
pub fn uuid() -> String {
    let mut b = [0u8; 16];
    // SAFETY: arc4random_buf fills the buffer it is given.
    unsafe { libc::arc4random_buf(b.as_mut_ptr().cast(), b.len()) };
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h: String = b.iter().map(|x| format!("{x:02X}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

/// `Data.write(to:options: .atomic)`: a sibling temporary file renamed over `path`.
pub fn atomic_write(path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_file_name(format!(
        ".{}.tmp-{}",
        path.file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default(),
        uuid()
    ));
    use std::{io::Write, os::unix::fs::OpenOptionsExt};
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(&tmp)?;
    file.write_all(data)
        .and_then(|_| file.sync_all())
        .and_then(|_| std::fs::rename(&tmp, path))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
}

/// Now as Foundation's `.iso8601` writes it: `2026-12-09T10:04:05Z`.
pub fn now_iso8601() -> String {
    iso8601(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0),
    )
}

pub fn iso8601(secs: i64) -> String {
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// A title from the first prompt, like the app's (first line, 48 characters).
pub fn title_for(prompt: &str) -> String {
    let line = prompt
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("New conversation")
        .trim();
    let mut t: String = line.chars().take(48).collect();
    if line.chars().count() > 48 {
        t.push('…')
    }
    t
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod file_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso8601_matches_known_dates() {
        assert_eq!(iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso8601(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(iso8601(1_796_836_773), "2026-12-09T17:19:33Z");
        assert_eq!(iso8601(-1), "1969-12-31T23:59:59Z");
    }

    #[test]
    fn uuids_are_version_4_and_distinct() {
        let (a, b) = (uuid(), uuid());
        assert_ne!(a, b);
        assert_eq!(a.len(), 36);
        assert_eq!(&a[14..15], "4");
        assert!(matches!(&a[19..20], "8" | "9" | "A" | "B"));
    }

    /// Unknown fields (projects, lab samples, tool parts…) survive a read and a write.
    #[test]
    fn a_round_trip_keeps_the_fields_it_does_not_know() {
        let src = r#"{"version":2,"selectedConversationID":"C1","selectedModelName":"m","temperature":0.3,"topK":40,
            "repetitionPenalty":1.1,"systemPrompt":"s","labUsage":{"days":{}},"projects":[],
            "conversations":[{"id":"C1","title":"t","createdAt":"2026-12-01T10:00:00Z","isPinned":true,"memoryIDs":[],
              "messages":[{"id":"M1","role":"assistant","content":"c","thinking":"","wasStreaming":false,
                "parts":[{"id":"P","kind":"answer","text":"c"}],"stats":{"decode_tps":40}}]}]}"#;
        let w: Workspace = serde_json::from_str(src).unwrap();
        assert_eq!(w.conversations[0].pinned, Some(true));
        assert!(w.extra.contains_key("labUsage"));
        let back: Value = serde_json::to_value(&w).unwrap();
        let orig: Value = serde_json::from_str(src).unwrap();
        assert_eq!(back, orig, "nothing added, nothing lost");
        let dir = std::env::temp_dir().join(format!("rune-proto-store-{}", uuid()));
        let path = dir.join("conversations.json");
        save(&path, &w, &mut None).unwrap();
        assert_eq!(load(&path).unwrap(), Some(w));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unreadable_or_future_files_are_refused_not_overwritten() {
        let dir = std::env::temp_dir().join(format!("rune-proto-store-{}", uuid()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("conversations.json");
        std::fs::write(&path, br#"{"version":9,"conversations":[],"temperature":0,"topK":0,"repetitionPenalty":1,"systemPrompt":""}"#).unwrap();
        assert!(load(&path).is_err());
        let (w, warning) = open(&path, false);
        assert!(w.conversations.is_empty() && warning.is_some());
        std::fs::write(&path, b"{").unwrap();
        assert!(load(&path).is_err());
        assert_eq!(load(&dir.join("missing.json")).unwrap(), None);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn titles_come_from_the_first_line() {
        assert_eq!(title_for("\n  Hello there\nsecond"), "Hello there");
        assert_eq!(title_for(""), "New conversation");
        assert_eq!(title_for(&"x".repeat(60)).chars().count(), 49);
    }
}
