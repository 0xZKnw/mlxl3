//! The composer's attachments (`StudioModel`'s `attachmentDrafts`, `importChatFiles`,
//! `importPastedImage`, `removeChatAttachment`, `cancelChatFileImport`): a draft per
//! conversation, one import at a time on a background thread, its result taken only if it is
//! still the current import.
//!
//! The home screen has no conversation yet in this port (the SwiftUI app creates one at once):
//! its draft is kept under the empty key and moves to the conversation its message creates.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::State;
use crate::attachment::{self as att, Batch, ChatAttachment, ChatImage, ImportError};
use crate::i18n::l;

/// What turns an audio file into its transcript; tests give their own.
pub type Recognizer = Arc<dyn Fn(&Path, &str) -> Result<String, ImportError> + Send + Sync>;

/// `visionModelTypes`: the engine still confirms images per checkpoint (`images_supported`).
pub const VISION_MODEL_TYPES: [&str; 3] = ["lfm3_vl", "inkling2_loop", "qwen4_moe"];

#[derive(Default)]
pub struct Attachments {
    pub plans: std::collections::HashSet<String>,
    pub drafts: HashMap<String, Vec<ChatAttachment>>,
    /// `drafts`: the composer's text of every conversation but the open one (in the composer);
    /// "" is the home screen's.
    pub texts: HashMap<String, String>,
    pub errors: HashMap<String, String>,
    pub import: Option<Import>,
    ticket: u64,
    /// None: on-device speech recognition (`crate::speech`).
    pub recognize: Option<Recognizer>,
    /// The composer is a drop target under the pointer.
    pub drop_targeted: bool,
    /// The chip whose preview is open (its attachment's id).
    pub preview: Option<String>,
}

impl Attachments {
    /// A scene's import line, with nothing running.
    pub fn demo_import(&mut self, conversation: String, transcribing: bool) {
        self.ticket += 1;
        self.import = Some(Import {
            token: self.ticket,
            conversation,
            transcribing,
            cancel: Arc::new(AtomicBool::new(false)),
        });
    }
}

pub struct Import {
    pub token: u64,
    pub conversation: String,
    pub transcribing: bool,
    cancel: Arc<AtomicBool>,
}

/// A finished import, posted from its thread.
#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub token: u64,
    pub batch: Batch,
}

/// What a paste brings (`ComposerPasteboard.Image`).
#[derive(Clone, Debug, PartialEq)]
pub enum Pasted {
    Files(Vec<PathBuf>),
    Data(Vec<u8>),
}

impl State {
    pub fn plan_selected(&self) -> bool {
        self.attach
            .plans
            .contains(self.selected.as_deref().unwrap_or_default())
    }

    pub fn set_plan(&mut self, plan: bool) {
        let key = self.draft_key();
        if plan {
            self.attach.plans.insert(key);
        } else {
            self.attach.plans.remove(&key);
        }
        self.touch();
    }

    /// The key of the selected conversation's draft ("" on the home screen).
    pub fn draft_key(&self) -> String {
        self.selected.clone().unwrap_or_default()
    }

    /// `pendingAttachments`.
    pub fn pending_attachments(&self) -> &[ChatAttachment] {
        self.attach
            .drafts
            .get(&self.draft_key())
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// `attachmentImportError`.
    pub fn attachment_error(&self) -> Option<&String> {
        self.attach.errors.get(&self.draft_key())
    }

    pub fn importing_files(&self) -> bool {
        self.attach.import.is_some()
    }
    pub fn transcribing_files(&self) -> bool {
        self.attach.import.as_ref().is_some_and(|i| i.transcribing)
    }

    /// `hasDraftContent`.
    pub fn has_draft_content(&self) -> bool {
        !self.draft.text.trim().is_empty() || !self.pending_attachments().is_empty()
    }

    /// `canImportFiles`.
    pub fn can_import_files(&self) -> bool {
        !self.generating() && !self.importing_files()
    }

    /// `canImportImages`.
    pub fn can_import_images(&self) -> bool {
        self.ready_info().is_some_and(|i| i.images_supported)
            && self
                .selected_model()
                .is_some_and(|m| VISION_MODEL_TYPES.contains(&m.model_type.as_str()))
    }

    /// `conversationImages`: the draft's pictures and the conversation's, as (type, bytes).
    fn conversation_images(&self) -> Vec<(String, usize)> {
        let mut v: Vec<(String, usize)> = self
            .pending_attachments()
            .iter()
            .filter_map(|a| {
                a.image
                    .as_ref()
                    .map(|i| (i.mime_type.clone(), i.data.len()))
            })
            .collect();
        if let Some(c) = self.conversation() {
            v.extend(c.messages.iter().flat_map(message_images))
        }
        v
    }

    /// `imageInputWithinLimits`.
    pub fn image_input_within_limits(&self) -> bool {
        let images = self.conversation_images();
        images.len() <= att::MAX_FILES
            && images.iter().all(|(m, n)| {
                ["image/png", "image/jpeg", "image/webp"].contains(&m.as_str())
                    && *n > 0
                    && *n <= att::MAX_TOTAL_IMAGE_BYTES
            })
            && images.iter().map(|i| i.1).sum::<usize>() <= att::MAX_TOTAL_IMAGE_BYTES
    }

    /// The images a send would carry are fine for the loaded model.
    pub fn images_sendable(&self) -> bool {
        (self.conversation_images().is_empty() || self.can_import_images())
            && self.image_input_within_limits()
    }

    /// What keeps the composer's attachments from being sent (`sendBlockReason`, its
    /// attachment cases), in the app's order.
    pub fn attachment_block_reason(&self) -> Option<String> {
        if self.importing_files() {
            return Some(l("Import de fichiers en cours", "Importing files").into());
        }
        self.ready_info()?;
        if !self.conversation_images().is_empty() && !self.can_import_images() {
            let kind = self
                .selected_model()
                .map(|m| m.model_type.clone())
                .unwrap_or_default();
            return Some(match kind.as_str() {
                "lfm3_vl" => l("Mettez le moteur à jour pour envoyer des images avec LFM3-VL.", "Update the engine to send images with LFM3-VL."),
                "inkling2_loop" => l("Cette version d’Inkling 2 Mini n’a pas son encodeur vision. Téléchargez la dernière révision et mettez le moteur à jour.",
                    "This Inkling 2 Mini download has no vision encoder. Download the latest revision and update the engine."),
                _ => l("Cette conversation contient des images. Chargez LFM3-VL ou Inkling 2 Mini pour continuer.",
                    "This conversation contains images. Load LFM3-VL or Inkling 2 Mini to continue."),
            }.into());
        }
        if !self.image_input_within_limits() {
            return Some(l("Limite de 8 images et 8 Mio par conversation. Retirez des images ou ouvrez une nouvelle conversation.",
                "Limit of 8 images and 8 MiB per conversation. Remove images or start a new conversation.").into());
        }
        None
    }

    /// `chooseChatFiles`: the open panel, then the import.
    pub fn choose_chat_files(&mut self) {
        if !self.can_import_files() {
            return;
        }
        let images = self.can_import_images();
        let (title, message) = (
            l("Joindre des fichiers", "Attach files"),
            if images {
                l(
                    "PDF, texte, images PNG/JPEG/WebP et audio M4A/WAV/MP3 · 8 fichiers",
                    "PDF, text, PNG/JPEG/WebP images and M4A/WAV/MP3 audio · 8 files",
                )
            } else {
                l(
                    "PDF, texte et audio M4A/WAV/MP3 · 8 fichiers",
                    "PDF, text and M4A/WAV/MP3 audio · 8 files",
                )
            },
        );
        let types = att::content_types(images);
        let picked = crate::macos::pick_attachment_files(title, message, &types);
        if !picked.is_empty() {
            self.import_chat_files(picked.into_iter().map(PathBuf::from).collect())
        }
    }

    /// `importChatFiles`.
    pub fn import_chat_files(&mut self, paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        let audio = paths
            .iter()
            .any(|p| att::audio::supports(&p.to_string_lossy()));
        let recognize = self.attach.recognize.clone();
        let locale = if crate::i18n::french() {
            "fr-FR"
        } else {
            "en-US"
        }
        .to_string();
        self.start_import(audio, move |existing, allow, cancel| {
            let transcribe = |p: &Path| {
                att::audio::read(p, &|p: &Path| match &recognize {
                    Some(r) => r(p, &locale),
                    None => crate::speech::transcribe_file(p, &locale, cancel),
                })
            };
            att::load_chat_files(&paths, &existing, allow, cancel, &transcribe)
        });
    }

    /// `importPastedImage`.
    pub fn import_pasted_image(&mut self, data: Vec<u8>) {
        if !self.can_import_files() {
            return;
        }
        if !self.can_import_images() {
            let key = self.draft_key();
            self.attach.errors.insert(
                key,
                l(
                    "Chargez un modèle compatible avec les images.",
                    "Load a model that supports images.",
                )
                .into(),
            );
            return;
        }
        self.start_import(false, move |existing, _, _| {
            match att::read_pasted_image(&data).and_then(|a| att::adding(a, &existing)) {
                Ok(attachments) => Batch {
                    attachments,
                    errors: Vec::new(),
                },
                Err(e) => Batch {
                    attachments: existing,
                    errors: vec![e.message()],
                },
            }
        });
    }

    /// `ComposerPasteboard.importImage`.
    pub fn import_pasted(&mut self, pasted: Pasted) {
        match pasted {
            Pasted::Files(paths) => self.import_chat_files(paths),
            Pasted::Data(data) => self.import_pasted_image(data),
        }
    }

    /// `importChatAttachments`.
    fn start_import(
        &mut self,
        transcribing: bool,
        load: impl FnOnce(Vec<ChatAttachment>, bool, &AtomicBool) -> Batch + Send + 'static,
    ) {
        if !self.can_import_files() {
            return;
        }
        let conversation = self.draft_key();
        self.attach.ticket += 1;
        let token = self.attach.ticket;
        let cancel = Arc::new(AtomicBool::new(false));
        self.attach.import = Some(Import {
            token,
            conversation: conversation.clone(),
            transcribing,
            cancel: cancel.clone(),
        });
        self.attach.errors.remove(&conversation);
        let (existing, allow, inbox) = (
            self.pending_attachments().to_vec(),
            self.can_import_images(),
            self.inbox.clone(),
        );
        std::thread::spawn(move || {
            let batch = load(existing, allow, &cancel);
            if let Some(i) = inbox {
                i.push(crate::engine::Event::Attach(Done { token, batch }))
            }
        });
    }

    /// The import's result, kept only if it is still the current one and was not cancelled.
    pub fn attachments_receive(&mut self, done: Done) {
        let Some(import) = self.attach.import.take_if(|i| i.token == done.token) else {
            return;
        };
        if import.cancel.load(Ordering::Relaxed) {
            return;
        }
        let id = import.conversation;
        if !id.is_empty() && !self.ws.conversations.iter().any(|c| c.id == id) {
            return;
        }
        self.attach
            .drafts
            .insert(id.clone(), done.batch.attachments);
        self.touch();
        if done.batch.errors.is_empty() {
            self.attach.errors.remove(&id);
        } else {
            self.attach.errors.insert(id, done.batch.errors.join("\n"));
        }
    }

    /// `removeChatAttachment`.
    pub fn remove_chat_attachment(&mut self, id: &str) {
        if self.generating() || self.importing_files() {
            return;
        }
        let key = self.draft_key();
        if let Some(list) = self.attach.drafts.get_mut(&key) {
            list.retain(|a| a.id != id);
            self.touch();
        }
        if self.attach.preview.as_deref() == Some(id) {
            self.attach.preview = None
        }
    }

    /// `dismissAttachmentImportError`.
    pub fn dismiss_attachment_error(&mut self) {
        let key = self.draft_key();
        self.attach.errors.remove(&key);
    }

    /// `cancelChatFileImport`.
    pub fn cancel_chat_file_import(&mut self) {
        if let Some(i) = self.attach.import.take() {
            i.cancel.store(true, Ordering::Relaxed)
        }
    }

    /// The composer's text for a conversation (the open one's is in the composer).
    pub fn draft_text(&self, id: &str) -> &str {
        if self.draft_key() == id {
            &self.draft.text
        } else {
            self.attach.texts.get(id).map_or("", String::as_str)
        }
    }

    /// `drafts[previous] = draft; draft = drafts[id] ?? ""`: the composer follows the selection.
    pub fn switch_draft(&mut self, to: &str) {
        let from = self.draft_key();
        if from == to {
            return;
        }
        let text = std::mem::take(&mut self.draft.text);
        self.draft = rune::TextEdit::new(self.attach.texts.remove(to).unwrap_or_default());
        if text.is_empty() {
            self.attach.texts.remove(&from);
        } else {
            self.attach.texts.insert(from, text);
        }
    }

    /// `restore(from:)`: the saved drafts back in their conversations, the open one's in the composer.
    pub fn restore_drafts(&mut self) {
        self.attach.plans.clear();
        match crate::store::drafts(&self.ws) {
            Ok(saved) => {
                for d in saved {
                    let Some(id) = self
                        .ws
                        .conversations
                        .iter()
                        .find(|c| c.id.eq_ignore_ascii_case(&d.conversation))
                        .map(|c| c.id.clone())
                    else {
                        continue;
                    };
                    if d.plan {
                        self.attach.plans.insert(id.clone());
                    }
                    if !d.text.is_empty() {
                        self.attach.texts.insert(id.clone(), d.text);
                    }
                    if !d.attachments.is_empty() {
                        self.attach.drafts.insert(id, d.attachments);
                    }
                }
            }
            Err(_) => return,
        }
        if let Some(home) = self
            .ws
            .extra
            .get("trellisHomeDraft")
            .and_then(crate::store::Draft::from_json)
            && home.conversation.is_empty()
            && home.valid()
        {
            if home.plan {
                self.attach.plans.insert(String::new());
            }
            self.attach.texts.insert(String::new(), home.text);
            if !home.attachments.is_empty() {
                self.attach.drafts.insert(String::new(), home.attachments);
            }
        }
        let open = self.draft_key();
        self.draft = rune::TextEdit::new(self.attach.texts.remove(&open).unwrap_or_default());
    }

    /// `workspaceSnapshot`'s drafts: the open conversation's first, then the others in order;
    /// one past the limits is left out (never truncated). Returns whether one was left out.
    pub fn store_drafts(&mut self) -> bool {
        let open = self.draft_key();
        let mut order: Vec<&crate::store::Conversation> = self.ws.conversations.iter().collect();
        order.sort_by_key(|c| c.id != open);
        let (mut saved, mut bytes, mut omitted) = (vec![], 0usize, false);
        // A new task has no conversation ID until it is sent. Keep its draft
        // separate from v2's UUID-keyed list, under the same aggregate budget.
        let home = crate::store::Draft {
            plan: self.attach.plans.contains(""),
            conversation: String::new(),
            text: self.draft_text("").into(),
            attachments: self.attach.drafts.get("").cloned().unwrap_or_default(),
        };
        self.ws.extra.remove("trellisHomeDraft");
        let mut home_count = 0;
        if !home.text.is_empty() || !home.attachments.is_empty() {
            if home.valid() && crate::guidance::draft_fits(0, 0, home.byte_count()) {
                bytes = home.byte_count();
                home_count = 1;
                self.ws
                    .extra
                    .insert("trellisHomeDraft".into(), home.to_json());
            } else {
                omitted = true
            }
        }
        for c in order {
            let text = self.draft_text(&c.id).to_string();
            let attachments = self.attach.drafts.get(&c.id).cloned().unwrap_or_default();
            if text.is_empty() && attachments.is_empty() {
                continue;
            }
            let d = crate::store::Draft {
                plan: self.attach.plans.contains(&c.id),
                conversation: c.id.clone(),
                text,
                attachments,
            };
            if !d.valid()
                || !crate::guidance::draft_fits(saved.len() + home_count, bytes, d.byte_count())
            {
                omitted = true;
                continue;
            }
            bytes += d.byte_count();
            saved.push(d.to_json());
        }
        self.ws
            .extra
            .insert("drafts".into(), serde_json::Value::Array(saved));
        omitted
    }

    /// `clearAttachmentDraft`.
    pub fn clear_attachment_draft(&mut self, id: &str) {
        self.attach.drafts.remove(id);
        self.attach.errors.remove(id);
        if self
            .attach
            .import
            .as_ref()
            .is_some_and(|i| i.conversation == id)
        {
            self.cancel_chat_file_import()
        }
    }

    /// The home screen's draft goes with the conversation its message creates.
    pub fn adopt_home_attachments(&mut self, id: &str) {
        if let Some(list) = self.attach.drafts.remove("") {
            self.attach.drafts.insert(id.to_string(), list);
        }
        if let Some(e) = self.attach.errors.remove("") {
            self.attach.errors.insert(id.to_string(), e);
        }
        if let Some(i) = self
            .attach
            .import
            .as_mut()
            .filter(|i| i.conversation.is_empty())
        {
            i.conversation = id.to_string()
        }
    }
}

/// A message's attachments (`ChatMessage.attachments`, saved under `attachments`).
pub fn message_attachments(m: &crate::store::Message) -> Vec<ChatAttachment> {
    ChatAttachment::list_from_json(m.extra.get("attachments"))
}

/// A message's pictures as (type, size in bytes), read from the saved JSON without decoding
/// the data (base64: three bytes per four characters, less its padding).
fn message_images(m: &crate::store::Message) -> Vec<(String, usize)> {
    let Some(list) = m
        .extra
        .get("attachments")
        .and_then(serde_json::Value::as_array)
    else {
        return Vec::new();
    };
    list.iter()
        .filter_map(|a| {
            let image = a.get("image")?;
            let data = image.get("data")?.as_str()?;
            let padding = data.bytes().rev().take_while(|b| *b == b'=').count();
            Some((
                image.get("mimeType")?.as_str()?.to_string(),
                (data.len() / 4 * 3).saturating_sub(padding),
            ))
        })
        .collect()
}

/// `ChatMessage.promptContent` for a user message, and its pictures as data URLs.
pub fn prompt_parts(m: &crate::store::Message) -> (String, Vec<String>) {
    let list = message_attachments(m);
    (
        ChatAttachment::prompt_content(&m.content, &list),
        list.iter()
            .filter_map(|a| a.image.as_ref().map(ChatImage::data_url))
            .collect(),
    )
}

#[cfg(test)]
#[path = "attach_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "drafts_tests.rs"]
mod drafts_tests;
