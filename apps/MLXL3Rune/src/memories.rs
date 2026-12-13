//! Memories (`Memories.swift`, `StudioModel`'s memory functions): facts the user asked the app
//! to remember, kept in the workspace file and added to the system prompt of the conversations
//! that started after them (`Conversation.memoryIDs`), so a later memory never changes an
//! existing conversation's prompt cache. An edit or a deletion applies everywhere.

use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

use crate::i18n::{l, ls};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: String,
    pub text: String,
    /// `Date` as the workspace file encodes it, kept as written.
    #[serde(rename = "createdAt")]
    pub created_at: serde_json::Value,
}

pub const MAX_ENTRY_CHARACTERS: usize = 500;
pub const MAX_TOTAL_CHARACTERS: usize = 4000;
pub const MAX_ENTRIES: usize = 64;

fn count(s: &str) -> usize {
    s.graphemes(true).count()
}
fn newline(g: &str) -> bool {
    g.chars().all(|c| {
        matches!(
            c,
            '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        )
    })
}
/// `CharacterSet.whitespaces`: tab, Unicode Zs, and U+200B, which CoreFoundation still counts.
pub(crate) fn space(c: char) -> bool {
    c == '\u{200B}'
        || c == '\t'
        || (c.is_whitespace()
            && !matches!(
                c,
                '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}' | '\u{2029}'
            ))
}
/// `CharacterSet.whitespacesAndNewlines` (probed: Rust's `is_whitespace` plus U+200B).
fn blank(c: char) -> bool {
    c == '\u{200B}' || c.is_whitespace()
}

/// `Memories.normalized`: lines trimmed and joined by a space; None when empty or too long.
pub fn normalized(text: &str) -> Option<String> {
    let mut lines = vec![];
    let mut current = String::new();
    for g in text.graphemes(true) {
        if newline(g) {
            lines.push(std::mem::take(&mut current))
        } else {
            current.push_str(g)
        }
    }
    lines.push(current);
    let folded = lines
        .iter()
        .map(|l| l.trim_matches(space))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let folded = folded.trim_matches(blank).to_string();
    (!folded.is_empty() && count(&folded) <= MAX_ENTRY_CHARACTERS).then_some(folded)
}

pub fn total_characters(entries: &[MemoryEntry]) -> usize {
    entries.iter().map(|e| count(&e.text)).sum()
}

/// `Memories.valid`.
pub fn valid(entries: &[MemoryEntry]) -> bool {
    let ids: std::collections::HashSet<String> =
        entries.iter().map(|e| e.id.to_uppercase()).collect();
    entries.len() <= MAX_ENTRIES
        && total_characters(entries) <= MAX_TOTAL_CHARACTERS
        && ids.len() == entries.len()
        && entries
            .iter()
            .all(|e| normalized(&e.text).as_deref() == Some(e.text.as_str()))
}

/// `Memories.restored`: the valid ones, in order, within the limits.
pub fn restored(entries: Option<&[MemoryEntry]>) -> Vec<MemoryEntry> {
    let mut kept = vec![];
    let mut seen = std::collections::HashSet::new();
    let mut total = 0;
    for e in entries.unwrap_or_default() {
        if kept.len() >= MAX_ENTRIES || normalized(&e.text).as_deref() != Some(e.text.as_str()) {
            continue;
        }
        if !crate::agent_store::is_uuid(&e.id) || !seen.insert(e.id.to_uppercase()) {
            continue;
        }
        // The id stays seen, as `seen.insert` ran before the total was checked.
        if total + count(&e.text) > MAX_TOTAL_CHARACTERS {
            continue;
        }
        total += count(&e.text);
        kept.push(e.clone());
    }
    kept
}

pub const INSTRUCTION: &str = "Memory: facts the user asked you to remember across conversations. Use them only when they are relevant to the request, and do not mention this list unless the user asks about it. You cannot add, change or delete memories yourself: the user manages them in the app's Settings, so never claim you saved or forgot something.";

/// `Memories.block`: the memories of `entries` whose ids are in `ids`, in the user's order.
pub fn block(entries: &[MemoryEntry], ids: &[String]) -> String {
    let frozen: std::collections::HashSet<String> = ids.iter().map(|i| i.to_uppercase()).collect();
    let lines: Vec<String> = entries
        .iter()
        .filter(|e| frozen.contains(&e.id.to_uppercase()))
        .map(|e| format!("- {}", e.text))
        .collect();
    if lines.is_empty() {
        String::new()
    } else {
        format!("{INSTRUCTION}\n{}", lines.join("\n"))
    }
}

/// `memoryTextError`.
pub fn text_error(text: &str) -> String {
    if text.trim_matches(blank).is_empty() {
        l("Le souvenir est vide.", "The memory is empty.").into()
    } else {
        ls(
            format!("Un souvenir fait au plus {MAX_ENTRY_CHARACTERS} caractères."),
            format!("A memory is at most {MAX_ENTRY_CHARACTERS} characters."),
        )
    }
}

/// `commitMemories`' checks: why `updated` is refused, or None.
pub fn refusal(updated: &[MemoryEntry]) -> Option<String> {
    if updated.len() > MAX_ENTRIES {
        return Some(ls(
            format!("Limite de {MAX_ENTRIES} souvenirs atteinte."),
            format!("Limit of {MAX_ENTRIES} memories reached."),
        ));
    }
    if !valid(updated) {
        return Some(ls(
            format!("Les souvenirs dépasseraient {MAX_TOTAL_CHARACTERS} caractères au total."),
            format!("Memories would exceed {MAX_TOTAL_CHARACTERS} characters in total."),
        ));
    }
    None
}

/// The count line under the list.
pub fn summary(entries: &[MemoryEntry]) -> String {
    let (n, t) = (entries.len(), total_characters(entries));
    ls(
        format!("{n} souvenir(s) · {t} / {MAX_TOTAL_CHARACTERS} caractères"),
        format!(
            "{n} memor{} · {t} / {MAX_TOTAL_CHARACTERS} characters",
            if n == 1 { "y" } else { "ies" }
        ),
    )
}

/// The « Mémoriser » sheet: the message's text to edit, then its refusal if any.
pub struct Remember {
    pub draft: rune::TextEdit,
    pub error: Option<String>,
}

/// The settings section's own state: the row being edited, the last refusal, the clear confirm.
#[derive(Default)]
pub struct Editing {
    pub row: Option<(String, rune::TextEdit)>,
    pub error: Option<String>,
    pub confirm_clear: bool,
}

impl crate::State {
    /// The workspace's memories (`WorkspaceSnapshot.memories`, restored as the app restores them).
    pub fn memories(&self) -> Vec<MemoryEntry> {
        let saved: Option<Vec<MemoryEntry>> = self
            .ws
            .extra
            .get("memories")
            .and_then(|v| serde_json::from_value(v.clone()).ok());
        restored(saved.as_deref())
    }

    /// `commitMemories`: refused past the limits, otherwise saved.
    fn commit_memories(&mut self, updated: Vec<MemoryEntry>) -> Option<String> {
        if let Some(why) = refusal(&updated) {
            return Some(why);
        }
        self.ws.extra.insert(
            "memories".into(),
            serde_json::to_value(&updated).unwrap_or_default(),
        );
        self.touch();
        None
    }

    /// `addMemory`.
    pub fn add_memory(&mut self, text: &str) -> Option<String> {
        let Some(t) = normalized(text) else {
            return Some(text_error(text));
        };
        let mut updated = self.memories();
        updated.push(MemoryEntry {
            id: crate::store::uuid(),
            text: t,
            created_at: serde_json::Value::String(crate::store::now_iso8601()),
        });
        self.commit_memories(updated)
    }

    /// `updateMemory`: every conversation that uses it gets the new text.
    pub fn update_memory(&mut self, id: &str, text: &str) -> Option<String> {
        let mut updated = self.memories();
        let index = updated.iter().position(|e| e.id == id)?;
        let Some(t) = normalized(text) else {
            return Some(text_error(text));
        };
        updated[index].text = t;
        self.commit_memories(updated)
    }

    pub fn delete_memory(&mut self, id: &str) {
        let kept = self.memories().into_iter().filter(|e| e.id != id).collect();
        self.commit_memories(kept);
    }
    pub fn clear_memories(&mut self) {
        self.commit_memories(vec![]);
    }

    /// A conversation keeps the memories that existed at its first message.
    pub fn freeze_memories(&mut self, conversation: &str) {
        let ids: Vec<serde_json::Value> = self
            .memories()
            .into_iter()
            .map(|e| serde_json::Value::String(e.id))
            .collect();
        if let Some(c) = self
            .ws
            .conversations
            .iter_mut()
            .find(|c| c.id == conversation)
            && c.messages.is_empty()
            && !c.extra.contains_key("memoryIDs")
        {
            c.extra
                .insert("memoryIDs".into(), serde_json::Value::Array(ids));
        }
    }

    /// The memory block of `conversation`'s system prompt, when memories are on.
    pub fn memory_block(&self, conversation: &str) -> String {
        if !self.prefs.memories {
            return String::new();
        }
        let ids: Vec<String> = self
            .ws
            .conversations
            .iter()
            .find(|c| c.id == conversation)
            .and_then(|c| c.extra.get("memoryIDs"))
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        block(&self.memories(), &ids)
    }

    /// The button's draft: the message normalized, or its first 500 characters.
    pub fn remember_open(&mut self, text: &str) {
        let draft = normalized(text)
            .unwrap_or_else(|| text.graphemes(true).take(MAX_ENTRY_CHARACTERS).collect());
        self.remember = Some(Remember {
            draft: rune::TextEdit::new(draft),
            error: None,
        });
    }

    pub fn remember_commit(&mut self) {
        let Some(r) = &self.remember else { return };
        let draft = r.draft.text.clone();
        match self.add_memory(&draft) {
            None => self.remember = None,
            Some(e) => {
                if let Some(r) = &mut self.remember {
                    r.error = Some(e)
                }
            }
        }
    }
}

/// « Mémoriser pour les prochaines conversations ».
pub fn remember_sheet(s: &crate::State, p: &crate::view::Palette) -> Option<rune::El> {
    use crate::view::style;
    use rune::{col, el, row, text, text_input};
    let r = s.remember.as_ref()?;
    let n = count(&r.draft.text);
    let mut status = row().w_full().gap(8.0).center_y().child(
        text(format!("{n} / {MAX_ENTRY_CHARACTERS}"))
            .font(style(11.5, 400.0))
            .color(if n > MAX_ENTRY_CHARACTERS {
                crate::timeline::failure(p)
            } else {
                p.quiet()
            }),
    );
    if let Some(e) = &r.error {
        status = status.child(
            text(e.clone())
                .font(style(11.5, 400.0))
                .color(crate::timeline::failure(p))
                .wrap()
                .shrink(),
        )
    }
    status = status
        .child(el().grow(1.0))
        .child(
            crate::settings::quiet_button("remember-cancel", l("Annuler", "Cancel"), None, p)
                .focusable(true)
                .on_press(|s: &mut crate::State| s.remember = None),
        )
        .child(
            row()
                .key("remember-save")
                .role("button")
                .focusable(true)
                .label(l("Mémoriser", "Remember"))
                .h(24.0)
                .px(10.0)
                .center_y()
                .radius(7.0)
                .fill(p.ink)
                .child(
                    text(l("Mémoriser", "Remember"))
                        .font(style(12.0, 500.0))
                        .color(p.canvas),
                )
                .on_press(|s: &mut crate::State| s.remember_commit()),
        );
    Some(
        el().key("remember-scrim")
            .absolute(0.0, 0.0)
            .w_full()
            .h_full()
            .fill(rune::Color::BLACK.alpha(0.18))
            .center()
            .on_press(|s: &mut crate::State| s.remember = None)
            .child(
                col()
                    .key("remember-sheet")
                    .w(368.0)
                    .padding(14.0)
                    .gap(10.0)
                    .radius(12.0)
                    .fill(p.composer)
                    .border(0.5, p.edge())
                    .on_press(|_: &mut crate::State| {})
                    .child(
                        text(l(
                            "Mémoriser pour les prochaines conversations",
                            "Remember for future conversations",
                        ))
                        .font(style(13.0, 500.0))
                        .color(p.ink),
                    )
                    .child(
                        text_input(&r.draft, style(13.0, 400.0))
                            .key("remember-draft")
                            .label(l("Souvenir", "Memory"))
                            .color(p.ink)
                            .w(340.0)
                            .h(110.0)
                            .padding(8.0)
                            .radius(8.0)
                            .fill(p.c(0.04))
                            .border(0.5, p.edge())
                            .on_edit_opt(|s: &mut crate::State| {
                                s.remember.as_mut().map(|r| &mut r.draft)
                            }),
                    )
                    .child(status),
            ),
    )
}

#[cfg(test)]
#[path = "memories_tests.rs"]
mod tests;
