//! On-device speech (`swift/Speech.swift` does the listening): audio files transcribed for the
//! composer, and dictation into the draft (`VoiceController`, `DictationDraft`).

use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

use crate::State;
use crate::attachment::{ImportError, audio};
use crate::engine::Inbox;
use crate::i18n::l;

unsafe extern "C" {
    fn mlxl3_transcribe_file(
        path: *const c_char,
        locale: *const c_char,
        cancel: *const u8,
        out: *mut *mut c_char,
    ) -> i32;
    fn mlxl3_dictation_start(
        token: u64,
        locale: *const c_char,
        callback: extern "C" fn(u64, i32, *const c_char),
    );
    fn mlxl3_dictation_stop();
    fn mlxl3_string_free(text: *mut c_char);
}

/// `AudioFileTranscription.recognize` and `transcript(from:)`: the file's final results, one
/// line each, stamped `[mm:ss]`.
pub fn transcribe_file(
    path: &Path,
    locale: &str,
    cancel: &AtomicBool,
) -> Result<String, ImportError> {
    let (Ok(p), Ok(loc)) = (
        CString::new(path.to_string_lossy().as_bytes()),
        CString::new(locale),
    ) else {
        return Err(ImportError::InvalidAudio);
    };
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: the flag outlives the call (it returns once recognition ends); `out` is freed below.
    let code = unsafe {
        mlxl3_transcribe_file(
            p.as_ptr(),
            loc.as_ptr(),
            cancel.as_ptr().cast_const().cast(),
            &mut out,
        )
    };
    let text = (!out.is_null()).then(|| {
        let t = unsafe { CStr::from_ptr(out) }
            .to_string_lossy()
            .into_owned();
        unsafe { mlxl3_string_free(out) };
        t
    });
    match code {
        0 => results(&text.unwrap_or_default())
            .ok_or(ImportError::InvalidAudio)
            .and_then(|r| audio::transcript(&r)),
        1 => Err(ImportError::InvalidAudio),
        2 => Err(ImportError::SpeechLanguageUnavailable),
        3 => Err(ImportError::SpeechAssetsUnavailable),
        4 => Err(ImportError::Cancelled),
        _ => Err(ImportError::Other(text.unwrap_or_default())),
    }
}

/// `[[seconds, text], …]`; a start that was not finite comes as null.
pub fn results(json: &str) -> Option<Vec<(f64, String)>> {
    let v: serde_json::Value = serde_json::from_str(json).ok()?;
    v.as_array()?
        .iter()
        .map(|pair| {
            let pair = pair.as_array()?;
            Some((
                pair.first()?.as_f64().unwrap_or(f64::NAN),
                pair.get(1)?.as_str()?.to_string(),
            ))
        })
        .collect()
}

/// `DictationDraft`: the text before dictation, then each phrase, a space between them unless
/// the phrase starts with closing punctuation (French also spaces `!?;:`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Draft {
    pub confirmed: String,
    pub french_spacing: bool,
}

impl Draft {
    pub fn receive(&mut self, phrase: &str, is_final: bool) -> String {
        if phrase.is_empty() {
            return self.confirmed.clone();
        }
        let needs_space = self
            .confirmed
            .chars()
            .last()
            .is_some_and(|c| !c.is_whitespace())
            && phrase.chars().next().is_some_and(|first| {
                !first.is_whitespace()
                    && !",.…)]}".contains(first)
                    && (self.french_spacing || !"!?;:".contains(first))
            });
        let draft = format!(
            "{}{}{phrase}",
            self.confirmed,
            if needs_space { " " } else { "" }
        );
        if is_final {
            self.confirmed = draft.clone()
        }
        draft
    }
}

/// What the dictation reports (`kind` as `swift/Speech.swift` sends it).
#[derive(Clone, Debug, PartialEq)]
pub struct Heard {
    pub token: u64,
    pub kind: i32,
    pub text: String,
}

/// `VoiceController`'s published state.
#[derive(Default)]
pub struct Voice {
    pub starting: bool,
    pub recording: bool,
    pub error: Option<String>,
    token: u64,
    draft: Draft,
    /// The conversation dictated into.
    conversation: Option<String>,
    /// Tests: no microphone, the start is only recorded.
    pub demo: bool,
}

static INBOX: Mutex<Option<Inbox>> = Mutex::new(None);

extern "C" fn heard(token: u64, kind: i32, text: *const c_char) {
    let text = if text.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    };
    if let Some(inbox) = INBOX.lock().unwrap().as_ref() {
        inbox.push(crate::engine::Event::Heard(Heard { token, kind, text }))
    }
}

impl State {
    /// `startDictation`.
    pub fn start_dictation(&mut self) {
        if self.generating() || self.voice.recording || self.voice.starting {
            return;
        }
        self.voice.error = None;
        self.voice.starting = true;
        self.voice.token += 1;
        self.voice.draft = Draft {
            confirmed: self.draft.text.clone(),
            french_spacing: false,
        };
        self.voice.conversation = self.selected.clone();
        if self.voice.demo {
            return;
        }
        crate::macos::stop_speaking();
        *INBOX.lock().unwrap() = self.inbox.clone();
        let locale = CString::new(if crate::i18n::french() {
            "fr-FR"
        } else {
            "en-US"
        })
        .unwrap();
        // SAFETY: on the main thread; the callback is a plain function.
        unsafe { mlxl3_dictation_start(self.voice.token, locale.as_ptr(), heard) }
    }

    /// `VoiceController.stop()`.
    pub fn stop_dictation(&mut self) {
        let was = self.voice.starting || self.voice.recording;
        self.voice.starting = false;
        self.voice.recording = false;
        self.voice.token += 1;
        if was && !self.voice.demo {
            unsafe { mlxl3_dictation_stop() }
        }
    }

    pub fn toggle_dictation(&mut self) {
        if self.voice.recording || self.voice.starting {
            self.stop_dictation()
        } else {
            self.start_dictation()
        }
    }

    /// An event from the dictation; a stale session's are ignored.
    pub fn dictation_receive(&mut self, h: Heard) {
        if h.token != self.voice.token {
            return;
        }
        match h.kind {
            0 | 1 => {
                let text = self.voice.draft.receive(&h.text, h.kind == 1);
                // The draft follows only while its conversation shows and nothing generates.
                if self.selected == self.voice.conversation && !self.generating() {
                    self.draft = rune::TextEdit::new(text)
                }
            }
            2 => {
                self.voice.starting = false;
                self.voice.recording = true;
                self.voice.draft.french_spacing = h.text == "fr";
            }
            3 => self.stop_dictation(),
            _ => {
                self.stop_dictation();
                self.voice.error = Some(h.text);
            }
        }
    }

    /// The current dictation session (scenes and tests answer as the recognizer would).
    pub fn voice_token(&self) -> u64 {
        self.voice.token
    }

    pub fn dictation_help(&self) -> &'static str {
        l("Dictée sur ce Mac uniquement", "On-device dictation only")
    }
}
