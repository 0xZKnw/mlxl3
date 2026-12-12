//! `exportConversations` / `importWorkspace`: the whole workspace to a file, and an exported
//! file's conversations, drafts, projects, profiles, documents and memories added to this one.

use std::collections::HashSet;
use std::path::Path;

use serde_json::Value;

use crate::i18n::ls;
use crate::store;

impl crate::State {
    /// `exportConversations`: the workspace as it would be saved, drafts included.
    pub fn export_conversations(&mut self, path: &Path) {
        self.store_drafts();
        if let Err(e) = store::export(path, &self.ws) {
            self.warning = Some(e)
        }
    }

    /// `importWorkspace(from:)`: what the file adds, checked as a whole, then saved at once.
    /// Nothing changes when the file cannot be read or the result would be refused.
    pub fn import_workspace(&mut self, path: &Path) {
        if self.generating() {
            return;
        }
        if let Err(e) = self.merge_workspace(path) {
            self.warning = Some(ls(
                format!("Import impossible : {e}"),
                format!("Import failed: {e}"),
            ))
        }
    }

    fn merge_workspace(&mut self, path: &Path) -> Result<(), String> {
        let Some(other) = store::load(path)? else {
            return Ok(());
        };
        self.store_drafts();
        let known: HashSet<String> = self
            .ws
            .conversations
            .iter()
            .map(|c| c.id.to_uppercase())
            .collect();
        let added: Vec<store::Conversation> = other
            .conversations
            .iter()
            .filter(|c| !known.contains(&c.id.to_uppercase()))
            .cloned()
            .collect();
        let drafts: Vec<store::Draft> = store::drafts(&other)?
            .into_iter()
            .filter(|d| !known.contains(&d.conversation.to_uppercase()))
            .collect();
        let mut merged = self.ws.clone();
        merged.conversations.splice(
            0..0,
            added.iter().cloned().map(|mut c| {
                c.agent = Some(true);
                c
            }),
        );
        let mut list: Vec<Value> = store::drafts(&self.ws)?
            .iter()
            .map(store::Draft::to_json)
            .collect();
        list.extend(drafts.iter().map(store::Draft::to_json));
        merged.extra.insert("drafts".into(), Value::Array(list));
        for key in ["projects", "profiles", "documents"] {
            let mine: Vec<Value> = merged
                .extra
                .get(key)
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let ids: HashSet<String> = mine
                .iter()
                .filter_map(|v| v.get("id").and_then(Value::as_str))
                .map(str::to_uppercase)
                .collect();
            let theirs = other
                .extra
                .get(key)
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|v| {
                    v.get("id")
                        .and_then(Value::as_str)
                        .is_none_or(|id| !ids.contains(&id.to_uppercase()))
                });
            merged.extra.insert(
                key.into(),
                Value::Array(mine.iter().cloned().chain(theirs.cloned()).collect()),
            );
        }
        // Imported memories follow the current ones, as many as the limits allow.
        let mut memories = self.memories();
        let ids: HashSet<String> = memories.iter().map(|m| m.id.to_uppercase()).collect();
        let theirs: Vec<crate::memories::MemoryEntry> = other
            .extra
            .get("memories")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        memories.extend(
            theirs
                .into_iter()
                .filter(|m| !ids.contains(&m.id.to_uppercase())),
        );
        merged.extra.insert(
            "memories".into(),
            serde_json::to_value(crate::memories::restored(Some(&memories)))
                .map_err(|e| e.to_string())?,
        );
        store::validate(&merged)?;
        self.ws = merged;
        for d in drafts {
            if !d.text.is_empty() {
                self.attach.texts.insert(d.conversation.clone(), d.text);
            }
            if !d.attachments.is_empty() {
                self.attach.drafts.insert(d.conversation, d.attachments);
            }
        }
        self.touch();
        self.save_now();
        Ok(())
    }
}

#[cfg(test)]
#[path = "history_tests.rs"]
mod tests;
