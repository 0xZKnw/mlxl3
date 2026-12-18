//! Trellis Desktop for macOS, built with Rune. Graphite and Aurora are available in Settings.
//!
//! - Engine: the installed `mlxl3` (or `MLXL3_EXECUTABLE`), driven over the same bridge protocol
//!   as the app; models from `mlxl3 list --json`, loaded at launch like the app does.
//! - History: the packaged app opens the existing Desktop workspace (see `store`).
//!
//! `cargo run --release` opens the window. Headless (debug builds): `cargo run -- --snap
//! target/s.png --scene chat --size 1180x780 --scale 2`, `--tree`, `--list-scenes`.
//! `MLXL3_RUNE_STATS=1` prints frame pacing every 5 s.

mod accel;
mod accel_view;
mod activity;
mod agent_store;
mod agent_studio;
mod agent_studio_view;
mod agent_usage;
mod attach_state;
mod attach_view;
mod attachment;
mod aurora;
mod aurora_gpu;
mod benchmark;
mod context;
mod decision;
mod decision_view;
mod deep_link;
mod defaults;
mod documents;
mod editor;
mod engine;
mod engine_store;
mod estampe;
mod first_model;
mod guidance;
mod history;
mod home_layer;
mod html_page;
mod i18n;
mod icons;
mod image;
mod image_store;
mod image_view;
mod lab_compare;
mod lab_usage;
mod lab_view;
mod launcher;
mod live_parts;
mod macos;
mod mcp;
mod mcp_view;
mod memories;
mod menus;
mod model_controls;
mod model_format;
mod models;
mod models_view;
mod nerd;
mod notify;
mod pi;
mod pi_screenshot;
mod prefs;
mod presets;
mod profiles;
mod projects;
mod projects_view;
mod quantize;
mod reasoning;
mod recovery;
mod search;
mod server;
mod server_view;
mod settings;
mod speech;
mod storage;
mod store;
mod streaming;
mod svg;
mod svg_view;
mod timeline;
mod tool_call;
mod turn_result;
mod updater;
mod view;
mod window_frame;
#[cfg(test)]
mod workspace_tests;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use rune::{App, AppSpec, KeyEvent, TextEdit, Tx};

use aurora::Look;
use aurora_gpu::{Aurora, AuroraState};
use engine::{Bridge, Event, Inbox, InboxGuard, LocalModel, Phase, Sampling};
use store::{Conversation, Message, Workspace};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Theme {
    System,
    Light,
    Dark,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
/// The unified app (2.1+): Agent is the conversation mode; a plain chat is a task without tools.
pub enum Page {
    Agent,
    Decision,
    Server,
    Image,
    Models,
    Settings,
    Lab,
    Projects,
    Mcp,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EngineState {
    Idle,
    Loading(String),
    Ready {
        model: String,
        context_limit: Option<u64>,
        info: Box<engine::ReadyInfo>,
    },
    Failed(String),
}

/// The generation in flight: where its text goes.
#[derive(Clone, Debug, PartialEq)]
pub struct Active {
    pub request_id: String,
    pub conversation: String,
    pub message: String,
    pub started: f64,
}

pub struct State {
    main_window: Option<rune::WindowHandle>,
    pub theme: Theme,
    /// Resolved from `theme` and the system appearance each frame.
    pub dark: bool,
    pub page: Page,
    pub ws: Workspace,
    pub path: Option<PathBuf>,
    /// The history file this run last wrote (`ConversationStore.written`).
    pub written: Option<store::Written>,
    pub recovery: Option<recovery::Dialog>,
    pub save_incomplete: bool,
    pub dirty_at: Option<f64>,
    pub warning: Option<String>,
    /// None: the home screen.
    pub selected: Option<String>,
    pub draft: TextEdit,
    pub search: TextEdit,
    pub activity: activity::Activity,
    pub quick_find: Option<TextEdit>,
    pub search_index: usize,
    pub match_message: Option<String>,
    /// The settings field; copied into `ws.system_prompt` as it changes.
    pub system_prompt: TextEdit,
    pub pinned_only: bool,
    /// The sidebar's project filter (`WorkspaceProject.id`); none: conversations without a project.
    pub project: Option<String>,
    /// `WorkspaceManagerView`'s state.
    pub projects_page: projects::Manager,
    /// The cited passage shown in a sheet (`citedSource`).
    pub cited: Option<documents::Excerpt>,
    /// Rune's LaTeX worker for Markdown math (ratex in a sandboxed wasm).
    pub math: rune_kit::math::Client,
    /// Agent folders whose tasks the sidebar hides.
    pub collapsed_folders: HashSet<String>,
    /// The folder the next task works in (`newAgentTask(in:)`, the header's folder menu); none: its own copy.
    pub draft_folder: Option<String>,
    /// Folders worked in recently, latest first (the header's folder menu).
    pub recent_folders: Vec<String>,
    pub models: Vec<LocalModel>,
    pub models_error: Option<String>,
    pub engine: EngineState,
    pub bridge: Option<Bridge>,
    pub inbox: Option<Inbox>,
    inbox_guard: Option<InboxGuard>,
    /// A message waits for the model to finish loading.
    pub pending_send: bool,
    pub active: Option<Active>,
    pub sampling: Sampling,
    pub inspector: bool,
    /// The saved preferences, shared with the SwiftUI app (`prefs`, `defaults`).
    pub prefs: prefs::Prefs,
    /// Settings: the open tab and its fields.
    pub settings: settings::Ui,
    /// The shared defaults domain; none in scenes and tests unless one is given.
    pub defaults: Option<defaults::Defaults>,
    /// What the defaults hold, so only changes are written.
    pub saved: prefs::Saved,
    /// The first model list since launch is still to come (`refreshModels(isStartup: true)`).
    pub startup: bool,
    /// Since when the loaded model has been idle (`ModelIdleUnloader`).
    pub idle_since: Option<f64>,
    /// The header's display popover (`ConversationDisplayControl`).
    pub display_open: bool,
    /// Message typefaces registered from the system (`.SF NS Rounded`, `.New York`).
    pub fonts_loaded: HashSet<prefs::MessageFont>,
    book_loaded: bool,
    pub sidebar: bool,
    /// Reasoning blocks the reader opened after they folded.
    pub expanded: HashSet<String>,
    /// How long each reply's reasoning took, this session.
    pub thought_for: HashMap<String, f64>,
    /// Bumped whenever a conversation's content changes, for `memo`.
    pub revision: u64,
    pub clock: f64,
    /// Bumped at 30 fps while the home texture shows (the app's SpriteKit rate).
    pub stats: Stats,
    pub autoload: bool,
    /// The copy button that just copied (its key) and until when it shows the checkmark.
    pub copied: Option<(String, f64)>,
    /// A code block shown over the whole window: (language, source).
    pub fullscreen_code: Option<(Option<String>, String)>,
    /// Reply and Lab pages (`InlineHTMLPreview`).
    pub html: html_page::Pages,
    /// Agent Studio over the window (`studioDocument`).
    pub studio: Option<agent_studio::Studio>,
    pub turns: turn_result::Turns,
    pub mcp: mcp_view::Mcp,
    pub lab: lab_view::Lab,
    /// Quantization Studio (`QuantizationModel`).
    pub quant: quantize::Quantizer,
    pub updates: updater::Updater,
    pub notifications: notify::Notifications,
    /// The window quits at the next frame (an app update restarts it).
    pub quit_requested: bool,
    /// `hubLinkWaitsForLab`: a link arrived during a Lab comparison; Models opens once it ends.
    pub hub_link_waits_for_lab: bool,
    pub deleted: Option<menus::Deleted>,
    pub tray: Option<rune::Tray>,
    pub tray_rows: Vec<String>,
    pub tray_can_eject: bool,
    pub tray_failed: bool,
    pub remember: Option<memories::Remember>,
    pub memory_edit: memories::Editing,
    /// Context length chosen per model (`studio.contextLengths`; 0: the model's maximum).
    pub context_lengths: HashMap<String, i64>,
    /// The inspector's token limit field (`contextLengthDraft`).
    pub context_draft: TextEdit,
    /// What the selected model's chat template says about reasoning (`reasoningSupport`).
    pub reasoning_support: Option<reasoning::Support>,
    /// The level chosen per model folder (`studio.reasoning.<path>`); none: the template's.
    pub reasoning_choices: HashMap<String, reasoning::Effort>,
    /// The inspector's « Détails du moteur » disclosure.
    pub engine_details: bool,
    /// MTP, DFlash2 and DSpark (`accel`).
    pub accel: accel::Accel,
    /// The Models page: library, Hugging Face, downloads (`ModelLibrary`).
    pub lib: models::Library,
    /// Its storage page (`ModelStorageView`).
    pub storage: storage::Storage,
    /// Whether the model list asked for loads the selected model (`refreshModels(autoLoad:)`).
    models_autoload: bool,
    /// The Decision mode (`DecisionStudio`).
    pub decision: decision::Studio,
    /// The last workspace page: Models and Settings return to it.
    pub mode: Page,
    /// The Server mode (`LocalServer`, `ServerWorkspaceView`).
    pub serve: server::Mode,
    /// The Agent runtime: pi and its model server.
    pub pi: pi::Pi,
    pub image: image::Studio,
    pub svg: svg::Vectorizer,
    /// The composer's attachments and their import.
    pub attach: attach_state::Attachments,
    /// Dictation into the composer.
    pub voice: speech::Voice,
    /// Bridges asked to stop whose process has not gone yet.
    pub retiring: Vec<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// The bridge's engine; none: the app's (`engine::executable`). Tests give a stand-in.
    pub bridge_executable: Option<PathBuf>,
}

impl Default for State {
    fn default() -> Self {
        State {
            main_window: None,
            theme: Theme::Dark,
            dark: true,
            page: Page::Agent,
            ws: Workspace::default(),
            path: None,
            written: None,
            recovery: None,
            save_incomplete: false,
            dirty_at: None,
            warning: None,
            selected: None,
            draft: TextEdit::new(""),
            search: TextEdit::new(""),
            activity: Default::default(),
            quick_find: None,
            search_index: 0,
            match_message: None,
            system_prompt: TextEdit::new(""),
            pinned_only: false,
            project: None,
            projects_page: projects::Manager::default(),
            cited: None,
            math: rune_kit::math::Client::default(),
            collapsed_folders: HashSet::new(),
            draft_folder: None,
            recent_folders: Vec::new(),
            models: Vec::new(),
            models_error: None,
            engine: EngineState::Idle,
            bridge: None,
            inbox: None,
            inbox_guard: None,
            pending_send: false,
            active: None,
            sampling: Sampling::default(),
            prefs: prefs::Prefs::default(),
            settings: settings::Ui::default(),
            defaults: None,
            saved: prefs::Saved::default(),
            startup: true,
            idle_since: None,
            display_open: false,
            fonts_loaded: HashSet::new(),
            book_loaded: false,
            inspector: false,
            sidebar: true,
            expanded: HashSet::new(),
            thought_for: HashMap::new(),
            revision: 0,
            clock: 0.0,
            stats: Stats::default(),
            autoload: true,
            copied: None,
            fullscreen_code: None,
            html: Default::default(),
            studio: None,
            turns: Default::default(),
            mcp: Default::default(),
            lab: Default::default(),
            quant: Default::default(),
            updates: Default::default(),
            notifications: Default::default(),
            quit_requested: false,
            hub_link_waits_for_lab: false,
            deleted: None,
            tray: None,
            tray_rows: Vec::new(),
            tray_can_eject: false,
            tray_failed: false,
            remember: None,
            memory_edit: Default::default(),
            context_lengths: HashMap::new(),
            context_draft: TextEdit::new("0"),
            reasoning_support: None,
            reasoning_choices: HashMap::new(),
            engine_details: false,
            accel: accel::Accel::new(),
            lib: models::Library::default(),
            storage: storage::Storage::default(),
            models_autoload: true,
            decision: decision::Studio::default(),
            mode: Page::Agent,
            serve: server::Mode::default(),
            pi: pi::Pi::default(),
            image: image::Studio::default(),
            svg: svg::Vectorizer::default(),
            attach: Default::default(),
            voice: Default::default(),
            retiring: Vec::new(),
            bridge_executable: None,
        }
    }
}

impl State {
    /// `isGenerating`: a reply, or a Tune (which owns the engine too).
    pub fn model_label(&self, raw: &str) -> String {
        self.models.iter().find(|m| m.name == raw).map_or_else(
            || engine::model_label(raw, None, false),
            engine::LocalModel::label,
        )
    }

    pub fn generating(&self) -> bool {
        self.active.is_some() || self.tuning()
    }

    /// The palette and light the style draws with.
    pub fn look(&self) -> Look {
        self.prefs.style.look()
    }

    /// `setStyle`: a style brings its accent unless a custom colour is chosen.
    pub fn set_style(&mut self, style: prefs::Style) {
        if style != self.prefs.style
            && (style == prefs::Style::Estampe || self.look() == Look::Estampe)
        {
            self.sidebar = style != prefs::Style::Estampe;
        }
        self.prefs.style = style;
        if self.prefs.accent != prefs::Accent::Custom {
            self.prefs.accent = style.accent()
        }
    }

    /// `setLanguage`: the whole interface switches at once.
    pub fn set_french(&mut self, french: bool) {
        self.prefs.french = french;
        i18n::set_french(french);
    }

    /// `resetAppearance`.
    pub fn reset_appearance(&mut self) {
        self.theme = Theme::Dark;
        self.set_style(prefs::Style::Estampe);
        self.sidebar = false;
        self.prefs.accent = prefs::Accent::Neutral;
        self.prefs.custom_accent = prefs::DEFAULT_CUSTOM_ACCENT.into();
        self.prefs.density = prefs::Density::Comfortable;
        self.prefs.sidebar_width = prefs::SidebarWidth::Standard;
        self.prefs.font = prefs::MessageFont::Standard;
        self.prefs.bubbles = prefs::Bubbles::Subtle;
        self.prefs.reading_width = prefs::ReadingWidth::Centered;
        self.prefs.text_size = prefs::TEXT_SIZE_DEFAULT;
    }

    /// Reads the shared preferences (the app's `init`); nothing is written back for them.
    pub fn load_preferences(&mut self, d: defaults::Defaults) {
        self.prefs = prefs::Prefs::load(&d);
        self.theme = prefs::load_theme(&d);
        self.sidebar = prefs::load_sidebar_visible(&d);
        self.collapsed_folders = prefs::load_collapsed(&d);
        self.context_lengths = d.int_map(prefs::key::CONTEXT_LENGTHS);
        // `MLXL3_LANGUAGE` (headless runs) wins for this launch without being saved.
        if let Ok(v) = std::env::var("MLXL3_LANGUAGE") {
            self.prefs.french = v != "en"
        }
        i18n::set_french(self.prefs.french);
        self.mark_preferences_saved();
        self.decision_load_preferences(&d);
        self.server_load_preferences(&d);
        self.image_load_preferences(&d);
        engine::set_qwen_profile(d.string("studio.nativeQwenProfile").as_deref());
        self.defaults = Some(d);
    }

    pub fn mark_preferences_saved(&mut self) {
        self.saved = prefs::Saved {
            prefs: self.prefs.clone(),
            theme: Some(self.theme),
            sidebar: Some(self.sidebar),
            inspector: self.inspector,
            collapsed: self.collapsed_folders.clone(),
        };
    }

    /// Writes the preferences that changed since the last call, as each app setter does.
    pub fn sync_preferences(&mut self) {
        let Some(d) = &self.defaults else { return };
        let changed = self.prefs != self.saved.prefs
            || Some(self.theme) != self.saved.theme
            || self.inspector != self.saved.inspector
            || Some(self.sidebar) != self.saved.sidebar
            || self.collapsed_folders != self.saved.collapsed;
        if !changed {
            return;
        }
        self.prefs.save_changes(&self.saved.prefs, d);
        if Some(self.theme) != self.saved.theme {
            d.set_string(
                prefs::key::THEME,
                prefs::Choice::raw(prefs::ThemeChoice::of(self.theme)),
            )
        }
        if Some(self.sidebar) != self.saved.sidebar
            || (self.prefs.style != self.saved.prefs.style
                && self.sidebar != prefs::load_sidebar_visible(d))
        {
            d.set_bool(prefs::key::SIDEBAR_VISIBLE, self.sidebar)
        }
        if self.prefs.resume_task != self.saved.prefs.resume_task
            || (self.prefs.resume_task && self.inspector != self.saved.inspector)
        {
            d.set_bool(
                prefs::key::INSPECTOR_VISIBLE,
                self.prefs.resume_task && self.inspector,
            );
        }
        if self.collapsed_folders != self.saved.collapsed {
            let mut v: Vec<String> = self.collapsed_folders.iter().cloned().collect();
            v.sort();
            d.set_strings(prefs::key::COLLAPSED_FOLDERS, &v);
        }
        self.mark_preferences_saved();
    }

    /// `ModelIdleUnloader`: a loaded model that nothing uses for the chosen delay is unloaded;
    /// generating restarts the count. Returns the seconds left, if it is counting.
    pub fn check_idle_unload(&mut self) -> Option<f64> {
        let idle = matches!(self.engine, EngineState::Ready { .. })
            && !self.generating()
            && !self.pending_send;
        let Some(delay) = self.prefs.idle_unload.seconds().filter(|_| idle) else {
            self.idle_since = None;
            return None;
        };
        let since = *self.idle_since.get_or_insert(self.clock);
        let left = delay - (self.clock - since);
        if left > 0.0 {
            return Some(left);
        }
        self.idle_since = None;
        self.eject();
        None
    }

    /// `savedContextLength`: the selected model's length, 0 (its maximum) by default.
    pub fn saved_context_length(&self) -> i64 {
        self.ws
            .model
            .as_ref()
            .and_then(|m| self.context_lengths.get(m))
            .copied()
            .unwrap_or(0)
    }

    /// `contextLengthDraft`: the field's whole number, -1 when it is not one.
    pub fn context_draft_value(&self) -> i64 {
        self.context_draft
            .text
            .trim()
            .parse::<i64>()
            .ok()
            .filter(|v| *v >= 0)
            .unwrap_or(-1)
    }

    pub fn selected_model(&self) -> Option<&LocalModel> {
        let name = self.ws.model.as_ref()?;
        self.models.iter().find(|m| &m.name == name)
    }

    /// `restoreReasoningPreference`: the selected model's template decides the levels.
    pub fn refresh_reasoning(&mut self) {
        self.reasoning_support = self.selected_model().and_then(|m| {
            if model_controls::is_nano(&m.model_type) {
                Some(reasoning::Support::nano())
            } else {
                reasoning::Support::detect_model(&m.path)
            }
        });
        let (Some(d), Some(path)) = (
            &self.defaults,
            self.selected_model().map(|m| m.path.clone()),
        ) else {
            return;
        };
        match d
            .string(&prefs::key::reasoning(&path))
            .and_then(|v| reasoning::Effort::parse(&v))
        {
            Some(e) => {
                self.reasoning_choices.insert(path, e);
            }
            None => {
                self.reasoning_choices.remove(&path);
            }
        }
    }

    /// `reasoningLevels`, empty unless the engine supports the control (`reasoningControlAvailable`).
    pub fn reasoning_levels(&self) -> Vec<reasoning::Effort> {
        let (Some(support), Some(info)) = (&self.reasoning_support, self.ready_info()) else {
            return Vec::new();
        };
        if !info.reasoning_supported {
            return Vec::new();
        }
        support.choices(
            &info
                .reasoning_levels
                .clone()
                .unwrap_or_else(reasoning::Effort::legacy),
        )
    }

    /// `effectiveReasoningChoice`: the saved level, or its native alias; obsolete ones fall back
    /// to the template default.
    pub fn effective_reasoning_choice(&self) -> Option<reasoning::Effort> {
        let choice = *self.reasoning_choices.get(&self.selected_model()?.path)?;
        let levels = self.reasoning_levels();
        if levels.contains(&choice) {
            return Some(choice);
        }
        self.reasoning_support
            .as_ref()?
            .aliases
            .get(&choice)
            .copied()
            .filter(|l| levels.contains(l))
    }

    pub fn reasoning_level(&self) -> Option<reasoning::Effort> {
        self.effective_reasoning_choice()
            .or_else(|| self.reasoning_support.as_ref().map(|s| s.default_level))
    }

    /// Nano sends its default explicitly so pi can return to Auto after a manual choice.
    pub fn request_reasoning_effort(&self) -> Option<&'static str> {
        if self.reasoning_levels().is_empty() {
            return None;
        }
        if model_controls::is_nano(&self.selected_model()?.model_type) {
            return self.reasoning_level().map(reasoning::Effort::raw);
        }
        self.effective_reasoning_choice()
            .map(reasoning::Effort::raw)
    }

    pub fn set_reasoning_level(&mut self, level: reasoning::Effort) {
        let Some(path) = self.selected_model().map(|m| m.path.clone()) else {
            return;
        };
        if !self.reasoning_levels().contains(&level) {
            return;
        }
        if let Some(d) = &self.defaults {
            d.set_string(&prefs::key::reasoning(&path), level.raw())
        }
        self.reasoning_choices.insert(path, level);
    }

    pub fn reset_reasoning_level(&mut self) {
        let Some(path) = self.selected_model().map(|m| m.path.clone()) else {
            return;
        };
        if let Some(d) = &self.defaults {
            d.remove(&prefs::key::reasoning(&path))
        }
        self.reasoning_choices.remove(&path);
    }

    /// `recommendedSamplingPresets`: the catalog model's official settings.
    pub fn sampling_presets(&self) -> &'static [presets::Preset] {
        match self.selected_model() {
            Some(m) if model_controls::is_nano(&m.model_type) => &[presets::NANO],
            Some(m) => presets::presets(&m.name, &m.path),
            None => &[],
        }
    }

    fn sampling_min_p(&self) -> Option<f64> {
        (model_controls::is_nano(&self.selected_model()?.model_type)
            && self.preset_active(&presets::NANO))
        .then_some(presets::NANO_MIN_P)
    }

    pub fn preset_active(&self, p: &presets::Preset) -> bool {
        let sp = &self.sampling;
        (sp.temperature - p.temperature).abs() < 1e-9
            && sp.top_k == p.top_k
            && (sp.top_p - p.top_p).abs() < 1e-9
            && (sp.repetition_penalty - p.repetition_penalty).abs() < 1e-9
            && (sp.presence_penalty - p.presence_penalty).abs() < 1e-9
    }

    /// `applySamplingPreset`: only a valid preset of this model, never mid-generation.
    pub fn apply_preset(&mut self, id: &str) {
        if self.generating() || self.sampling_locked() {
            return;
        }
        let Some(p) = self.sampling_presets().iter().find(|p| p.id == id).copied() else {
            return;
        };
        if !p.valid() {
            return;
        }
        let sp = &mut self.sampling;
        (
            sp.temperature,
            sp.top_k,
            sp.top_p,
            sp.repetition_penalty,
            sp.presence_penalty,
        ) = (
            p.temperature,
            p.top_k,
            p.top_p,
            p.repetition_penalty,
            p.presence_penalty,
        );
    }

    /// Keep a separate set of sampling controls for each registry entry. Never
    /// copy per-request token limits, project instructions or tools across models.
    fn switch_sampling_model(&mut self, next: Option<String>) {
        if self.ws.model == next {
            return;
        }
        let old = self.ws.model.take();
        if let Some(ref key) = old {
            let sp = &self.sampling;
            let fields = serde_json::json!([
                sp.temperature,
                sp.top_k,
                sp.top_p,
                sp.repetition_penalty,
                sp.presence_penalty
            ]);
            let entries = self
                .ws
                .extra
                .entry("modelSampling".to_string())
                .or_insert_with(|| serde_json::json!({}));
            if let Some(map) = entries.as_object_mut() {
                map.insert(key.clone(), fields);
            }
        }
        self.ws.model = next;
        let saved = self
            .ws
            .model
            .as_ref()
            .and_then(|key| self.ws.extra.get("modelSampling")?.get(key))
            .and_then(|v| serde_json::from_value::<(f64, i64, f64, f64, f64)>(v.clone()).ok())
            .map(
                |(temperature, top_k, top_p, repetition_penalty, presence_penalty)| {
                    presets::Preset {
                        id: "saved",
                        french: "",
                        english: "",
                        temperature,
                        top_k,
                        top_p,
                        repetition_penalty,
                        presence_penalty,
                    }
                },
            )
            .filter(presets::Preset::valid);
        if let Some(p) = saved {
            let sp = &mut self.sampling;
            (
                sp.temperature,
                sp.top_k,
                sp.top_p,
                sp.repetition_penalty,
                sp.presence_penalty,
            ) = (
                p.temperature,
                p.top_k,
                p.top_p,
                p.repetition_penalty,
                p.presence_penalty,
            );
        } else if old.is_some() {
            self.sampling = engine::Sampling::default();
        }
        self.sync_sampling();
        self.touch();
    }

    /// The sliders' values as the workspace file keeps them (`temperature`, `topK`,
    /// `repetitionPenalty`, `topP`, `presencePenalty`), so both apps share them.
    fn sync_sampling(&mut self) {
        let sp = self.sampling.clone();
        let f = |v: Option<&serde_json::Value>| v.and_then(serde_json::Value::as_f64);
        let same = self.ws.temperature == sp.temperature
            && self.ws.top_k == sp.top_k
            && self.ws.repetition_penalty == sp.repetition_penalty
            && f(self.ws.extra.get("topP")) == Some(sp.top_p)
            && f(self.ws.extra.get("presencePenalty")) == Some(sp.presence_penalty);
        if same {
            return;
        }
        (
            self.ws.temperature,
            self.ws.top_k,
            self.ws.repetition_penalty,
        ) = (sp.temperature, sp.top_k, sp.repetition_penalty);
        self.ws
            .extra
            .insert("topP".into(), serde_json::json!(sp.top_p));
        self.ws.extra.insert(
            "presencePenalty".into(),
            serde_json::json!(sp.presence_penalty),
        );
        self.touch();
    }

    /// The saved sliders, checked as `restore(snapshot)` does.
    fn restore_sampling(&mut self) {
        let f = |k: &str| self.ws.extra.get(k).and_then(serde_json::Value::as_f64);
        let sp = &mut self.sampling;
        sp.temperature = self.ws.temperature;
        sp.top_k = self.ws.top_k;
        sp.repetition_penalty = self.ws.repetition_penalty;
        sp.top_p = f("topP")
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
            .unwrap_or(1.0);
        sp.presence_penalty = f("presencePenalty")
            .filter(|v| v.is_finite() && (-2.0..=2.0).contains(v))
            .unwrap_or(0.0);
    }

    pub fn ready_info(&self) -> Option<&engine::ReadyInfo> {
        match &self.engine {
            EngineState::Ready { info, .. } => Some(info),
            _ => None,
        }
    }

    /// `contextUsed`: 0 for an empty task, the recorded usage when it is this model's.
    pub fn context_used(&self) -> Option<i64> {
        let c = self.conversation()?;
        if c.messages.is_empty() {
            return Some(0);
        }
        let u = c
            .context_usage
            .as_ref()
            .filter(|u| Some(&u.model) == self.ws.model.as_ref())?;
        Some(
            c.messages
                .last()
                .and_then(|m| m.stats.as_ref())
                .and_then(|st| u.finalized(st))
                .map_or(u.used, |f| f.used),
        )
    }

    /// `contextLabel`: "used / limit".
    pub fn context_label(&self) -> String {
        let used = self.context_used().map_or("—".to_string(), store::grouped);
        let active = match &self.engine {
            EngineState::Ready { context_limit, .. } => context_limit.map(|l| l as i64),
            _ => None,
        };
        let limit = active.or_else(|| {
            self.conversation()
                .and_then(|c| c.context_usage.as_ref())
                .filter(|u| Some(&u.model) == self.ws.model.as_ref())
                .map(|u| u.limit)
        });
        format!("{used} / {}", limit.map_or("—".to_string(), store::grouped))
    }

    /// `canSaveContext`.
    pub fn can_save_context(&self) -> bool {
        let max = self.ready_info().and_then(|i| i.model_context_limit);
        let v = self.context_draft_value();
        !self.generating()
            && self.ws.model.is_some()
            && max.is_some()
            && v >= 0
            && v as u64 <= max.unwrap_or(0)
            && v != self.saved_context_length()
    }

    /// `saveContextAndReload`: the length is kept for this model and the model reloads with it.
    pub fn save_context_and_reload(&mut self) {
        if !self.can_save_context() {
            return;
        }
        let Some(name) = self.ws.model.clone() else {
            return;
        };
        let value = self.context_draft_value();
        if let Some(d) = &self.defaults {
            prefs::save_context_length(d, &name, value)
        }
        self.context_lengths.insert(name, value);
        self.load_model();
    }

    /// `draftContextBytes`: the cache the field's length would take (0: the maximum).
    pub fn draft_context_bytes(&self) -> Option<f64> {
        let info = self.ready_info()?;
        let max = info.model_context_limit? as i64;
        let v = self.context_draft_value();
        if v < 0 || v > max {
            return None;
        }
        Some(
            info.context_memory
                .as_ref()?
                .bytes(if v == 0 { max } else { v }),
        )
    }

    /// `recommendedContextLength`: what fits the RAM with the model resident (or what the
    /// engine process takes now, if more).
    pub fn recommended_context_length(&self) -> Option<i64> {
        let info = self.ready_info()?;
        let resident = info.resident_gb? * 1e9;
        let observed = self
            .bridge
            .as_ref()
            .and_then(|b| context::footprint(b.pid()))
            .unwrap_or(0) as f64;
        info.context_memory.as_ref()?.recommended_tokens(
            info.model_context_limit? as i64,
            context::physical_memory(),
            resident.max(observed),
        )
    }

    /// `WorkspaceSnapshot.projects`: (id, name), as the SwiftUI app saved them.
    pub fn projects(&self) -> Vec<(String, String)> {
        self.ws
            .extra
            .get("projects")
            .and_then(serde_json::Value::as_array)
            .map_or_else(Vec::new, |list| {
                list.iter()
                    .filter_map(|p| {
                        Some((
                            p.get("id")?.as_str()?.to_string(),
                            p.get("name")?.as_str()?.to_string(),
                        ))
                    })
                    .collect()
            })
    }

    pub fn conversation(&self) -> Option<&Conversation> {
        let id = self.selected.as_ref()?;
        self.ws.conversations.iter().find(|c| &c.id == id)
    }

    fn conversation_mut(&mut self, id: &str) -> Option<&mut Conversation> {
        self.ws.conversations.iter_mut().find(|c| c.id == id)
    }

    pub fn on_home(&self) -> bool {
        self.page == Page::Agent && self.conversation().is_none()
    }

    /// The project's tasks in the sidebar order (`sidebarConversations`): pinned first, then by last activity.
    pub fn history(&self) -> Vec<usize> {
        let q = self.search.text.trim().to_lowercase();
        let mut v: Vec<usize> = (0..self.ws.conversations.len())
            .filter(|&i| {
                let c = &self.ws.conversations[i];
                (!self.pinned_only || c.pinned == Some(true))
                    && self.in_current_project(c)
                    && (q.is_empty()
                        || c.title.to_lowercase().contains(&q)
                        || c.messages
                            .iter()
                            .any(|m| m.content.to_lowercase().contains(&q)))
            })
            .collect();
        v.sort_by(|&a, &b| {
            let (a, b) = (&self.ws.conversations[a], &self.ws.conversations[b]);
            (b.pinned == Some(true))
                .cmp(&(a.pinned == Some(true)))
                .then_with(|| b.last_activity().cmp(a.last_activity()))
        });
        v
    }

    pub fn touch(&mut self) {
        self.revision += 1;
        if self.path.is_some() && self.dirty_at.is_none() {
            self.dirty_at = Some(self.clock)
        }
    }

    pub fn new_chat(&mut self) {
        self.new_task_in(None)
    }

    /// `newAgentTask(in:)`: the home screen, the next task working in `folder`.
    pub fn new_task_in(&mut self, folder: Option<String>) {
        if self.serve.transition() {
            return;
        }
        if self.image.shown {
            self.close_images();
        }
        self.search = TextEdit::new("");
        self.search_index = 0;
        // `newConversation` with a server running stays in the Server mode.
        if !self.serve.server.active() {
            self.page = Page::Agent
        }
        self.draft_folder = folder;
        self.switch_draft("");
        self.selected = None;
        self.ws.selected = None;
        if self.prefs.resume_task {
            self.touch();
        } else {
            self.revision += 1;
        }
    }

    /// The folder the open task (or the next one) works in.
    pub fn agent_folder(&self) -> Option<&str> {
        match self.conversation() {
            Some(c) => c.agent_folder.as_deref(),
            None => self.draft_folder.as_deref(),
        }
    }

    /// `workInAgentFolder`: a task that already has messages keeps its folder, so another choice
    /// starts a new task there; an empty task takes it.
    pub fn work_in_folder(&mut self, folder: Option<String>) {
        if let Some(f) = &folder {
            self.recent_folders.retain(|r| r != f);
            self.recent_folders.insert(0, f.clone());
            self.recent_folders.truncate(6)
        }
        let open = self.selected.clone();
        match open.and_then(|id| self.ws.conversations.iter_mut().find(|c| c.id == id)) {
            Some(c) if c.messages.is_empty() => {
                c.agent_folder = folder;
                self.touch()
            }
            Some(_) => self.new_task_in(folder),
            None => self.draft_folder = folder,
        }
    }

    /// Where the open task's files are: the user's folder it works in, else its own copy next
    /// to the history (`agentWorkspaceURL`).
    pub fn task_workspace(&self) -> Option<PathBuf> {
        let c = self.conversation()?;
        if let Some(f) = &c.agent_folder {
            return Some(PathBuf::from(f));
        }
        Some(self.agent_task_directory(&c.id)?.join("files"))
    }

    /// `agentTaskDirectory`: a task's own data beside the history.
    pub fn agent_task_directory(&self, id: &str) -> Option<PathBuf> {
        if id.is_empty() || id == "." || id == ".." || id.contains('/') {
            return None;
        }
        let history = self.path.clone()?;
        let dir = history
            .parent()?
            .canonicalize()
            .unwrap_or_else(|_| history.parent().unwrap().to_path_buf());
        Some(dir.join("agent-workspaces").join(id))
    }

    /// The active model's context limit (`activeContextLimit`).
    pub fn context_limit(&self) -> Option<u64> {
        match &self.engine {
            EngineState::Ready { context_limit, .. } => *context_limit,
            _ => None,
        }
    }

    /// The engine's failure, or that it is not ready.
    fn engine_error(&self) -> String {
        match &self.engine {
            EngineState::Failed(e) => e.clone(),
            _ => i18n::l(
                "Le moteur Trellis n’est pas prêt.",
                "The Trellis engine is not ready.",
            )
            .into(),
        }
    }

    /// Bind context to the turn, even if the sidebar filter changes while loading.
    fn project_instructions(&self, conversation: &str) -> String {
        let Some(c) = self.ws.conversations.iter().find(|c| c.id == conversation) else {
            return String::new();
        };
        let Some(id) = &c.project_id else {
            return String::new();
        };
        let Some(project) = self
            .project_objects()
            .into_iter()
            .find(|p| p["id"].as_str().is_some_and(|v| v.eq_ignore_ascii_case(id)))
        else {
            return String::new();
        };
        let mut instructions = project["instructions"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        if let Some(question) = c.messages.iter().rev().find(|m| m.user()) {
            instructions.push_str(&projects::related_notes(
                project["trellisNotes"].as_str().unwrap_or_default(),
                &question.content,
            ));
        }
        instructions
    }

    fn planning(&self, a: &Active) -> bool {
        self.pi_question(a).is_some_and(Message::is_plan)
    }

    fn plan_instruction(&self, a: &Active) -> String {
        if self.planning(a) {
            "For this turn only, propose a concise plan in the user's language. List steps, assumptions and checks. Do not execute actions or claim to have changed anything. Wait for the user's next message.".into()
        } else {
            String::new()
        }
    }

    fn context_action(&self) -> Option<bool> {
        if self.generating()
            || self.has_draft_content()
            || self.importing_files()
            || self.server_holds_model()
            || self.serve.transition()
        {
            return None;
        }
        let c = self.conversation()?;
        let reply = c.messages.last()?;
        if reply.user()
            || reply.error.is_some()
            || reply.was_streaming
            || reply.extra.contains_key("interrupted")
        {
            return None;
        }
        if c.messages.iter().rev().nth(1).is_some_and(|q| {
            q.is_plan() && q.extra.get("summaryRequest").and_then(|v| v.as_bool()) == Some(true)
        }) {
            return (!reply.content.trim().is_empty()
                && reply.content.len() <= 65536
                && self.draft_text("").is_empty()
                && self.attach.drafts.get("").is_none_or(Vec::is_empty)
                && !self.attach.plans.contains(""))
            .then_some(true);
        }
        guidance::summary_due(self.context_used()?, self.context_limit()?).then_some(false)
    }

    fn summary_request() -> &'static str {
        i18n::l(
            "Résume cette conversation pour une nouvelle tâche. Conserve les objectifs, décisions, contraintes, fichiers concernés et prochaines étapes. Signale les incertitudes. Ne lance aucune action.",
            "Summarize this conversation for a new task. Keep the goals, decisions, constraints, relevant files and next steps. Flag uncertainties. Take no actions.",
        )
    }

    fn prepare_summary(&mut self) {
        match self.context_action() {
            Some(false) => {
                self.set_plan(true);
                self.draft = TextEdit::new(Self::summary_request());
            }
            Some(true) => {
                let Some(c) = self.conversation() else { return };
                let Some(reply) = c.messages.last() else {
                    return;
                };
                let summary = reply.content.clone();
                let folder = c.agent_folder.clone();
                self.project = c.project_id.clone();
                self.new_task_in(folder);
                // Review the handoff in Plan. No messages, file copies or commands are replayed.
                self.set_plan(true);
                self.draft = TextEdit::new(summary);
            }
            None => {}
        }
    }

    pub fn resume_interrupted(&mut self, message: &str) {
        if self.generating()
            || !self.draft.text.trim().is_empty()
            || !self.pending_attachments().is_empty()
        {
            return;
        }
        if self
            .conversation()
            .and_then(|c| c.messages.last())
            .is_some_and(|m| {
                m.id == message
                    && m.extra.get("interrupted").and_then(|v| v.as_bool()) == Some(true)
            })
        {
            if self
                .conversation()
                .and_then(|c| c.messages.iter().rev().find(|m| m.user()))
                .is_some_and(Message::is_plan)
            {
                self.set_plan(true);
                self.draft = TextEdit::new(i18n::l(
                    "Reprends le plan interrompu sans exécuter d’action.",
                    "Resume the interrupted plan without taking any actions.",
                ));
                return;
            }
            self.draft = TextEdit::new(i18n::l(
                "Reprends la tâche interrompue. Vérifie d’abord les fichiers et les actions déjà effectuées avant de continuer.",
                "Resume the interrupted task. Check the files and previous actions before continuing.",
            ));
        }
    }

    /// The turn's user message (the one before the reply).
    fn pi_question(&self, a: &Active) -> Option<&Message> {
        let c = self
            .ws
            .conversations
            .iter()
            .find(|c| c.id == a.conversation)?;
        let at = c.messages.iter().position(|m| m.id == a.message)?;
        c.messages[..at].iter().rev().find(|m| m.user())
    }

    /// `user.promptContent`.
    fn pi_prompt(&self, a: &Active) -> String {
        self.pi_question(a)
            .map(|m| {
                attach_state::prompt_parts(m).0
                    + &documents::context(&projects_view::message_sources(m))
            })
            .unwrap_or_default()
    }

    /// `user.attachments.compactMap(\.image)` in pi's form.
    fn pi_images(&self, a: &Active) -> Vec<serde_json::Value> {
        self.pi_question(a).map(|m| attach_state::message_attachments(m).into_iter().filter_map(|x| x.image)
            .map(|i| serde_json::json!({"type": "image", "data": decision::base64(&i.data), "mimeType": i.mime_type})).collect()).unwrap_or_default()
    }

    /// `openAgentWorkspace`: the task's own copy is created (0700) before it shows; a user's
    /// folder is never created or re-permissioned.
    pub fn open_task_workspace(&mut self) {
        let Some(dir) = self.task_workspace() else {
            return;
        };
        let own = self
            .conversation()
            .is_some_and(|c| c.agent_folder.is_none());
        if own {
            use std::os::unix::fs::DirBuilderExt;
            if let Err(e) = std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&dir)
            {
                self.warning = Some(e.to_string());
                return;
            }
        }
        macos::reveal(&dir.display().to_string());
    }

    pub fn select(&mut self, id: String) {
        if self.server_holds_model() {
            return;
        }
        self.match_message = None;
        self.switch_draft(&id);
        self.page = Page::Agent;
        self.ws.selected = Some(id.clone());
        self.selected = Some(id);
        if self.prefs.resume_task {
            self.touch();
        } else {
            self.revision += 1;
        }
    }

    /// `deleteConversation`: kept for « Rétablir la conversation supprimée »; the last one is
    /// replaced by an empty conversation of the same kind and project.
    pub fn delete(&mut self, id: &str) {
        if self.tuning() || self.server_holds_model() || self.serve.transition() {
            return;
        }
        let Some(removed) = self.ws.conversations.iter().find(|c| c.id == id).cloned() else {
            return;
        };
        let attachments = self.attach.drafts.get(id).cloned().unwrap_or_default();
        let text = self.draft_text(id).to_string();
        self.attach.texts.remove(id);
        if self.active.as_ref().is_some_and(|a| a.conversation == id) {
            self.stop()
        }
        self.ws.conversations.retain(|c| c.id != id);
        self.clear_attachment_draft(id);
        let mut replacement = None;
        if self.ws.conversations.is_empty() {
            let mut c = store::Conversation::new(
                i18n::l("Nouvelle conversation", "New conversation").to_string(),
            );
            c.project_id = removed.project_id.clone();
            c.agent = removed.agent;
            replacement = Some(c.id.clone());
            self.ws.conversations.push(c);
        }
        self.deleted = Some(menus::Deleted {
            plan: self.attach.plans.remove(id),
            conversation: removed,
            text,
            attachments,
            replacement,
        });
        if self.selected.as_deref() == Some(id) {
            self.draft = TextEdit::new(self.attach.texts.remove("").unwrap_or_default());
            self.selected = None;
            self.ws.selected = None;
        }
        self.touch();
    }

    pub fn toggle_pin(&mut self, id: &str) {
        if let Some(c) = self.conversation_mut(id) {
            c.pinned = if c.pinned == Some(true) {
                None
            } else {
                Some(true)
            }
        }
        self.touch();
    }

    /// `branchConversation(at:includeMessage:)`: a new task with the messages up to this one
    /// (or before it), the same project, folder and memories; the original is untouched.
    pub fn branch_at(&mut self, message_id: &str, include: bool) -> bool {
        if self.generating() || self.server_holds_model() {
            return false;
        }
        let Some(original) = self.conversation().cloned() else {
            return false;
        };
        let Some(index) = original.messages.iter().position(|m| m.id == message_id) else {
            return false;
        };
        let mut branch = Conversation::new(format!(
            "{}{}",
            original.title,
            i18n::l(" · branche", " · branch")
        ));
        branch.agent = original.agent;
        branch.project_id = original.project_id.clone();
        branch.agent_folder = original.agent_folder.clone();
        branch.extra.insert(
            "parentConversationID".into(),
            serde_json::Value::String(original.id.clone()),
        );
        if let Some(memories) = original.extra.get("memoryIDs") {
            branch.extra.insert("memoryIDs".into(), memories.clone());
        }
        branch.messages = original.messages[..index + usize::from(include)].to_vec();
        for m in &mut branch.messages {
            m.was_streaming = false
        }
        // The branch keeps the summary only while it still holds the message it starts at.
        if let Some(summary) = original.extra.get("contextSummary")
            && let Some(first) = summary.get("firstKept").and_then(serde_json::Value::as_str)
            && branch.messages.iter().any(|m| m.id == first)
        {
            branch
                .extra
                .insert("contextSummary".into(), summary.clone());
        }
        // Direct folders deliberately stay shared. Private tasks fork the exact
        // checkpoint, including when Edit or Retry excludes the question.
        if original.agent_folder.is_none()
            && let Some(source) = self.agent_store()
            && (source.workspace.exists() || source.metadata.exists())
        {
            let Some(dest) = self.agent_task_directory(&branch.id) else {
                return false;
            };
            let retained = branch
                .messages
                .iter()
                .map(|m| m.id.clone())
                .collect::<Vec<_>>();
            if let Err(error) = source.fork(&dest.join("files"), message_id, &retained) {
                self.warning = Some(error);
                return false;
            }
        }
        let id = branch.id.clone();
        self.ws.conversations.insert(0, branch);
        self.select(id);
        self.touch();
        true
    }

    /// `editMessage`: a branch before the question, with the question back in the composer.
    pub fn edit_message(&mut self, id: &str) -> bool {
        let Some((content, plan)) = self
            .conversation()
            .and_then(|c| c.messages.iter().find(|m| m.id == id && m.user()))
            .map(|m| (m.content.clone(), m.is_plan()))
        else {
            return false;
        };
        if !self.branch_at(id, false) {
            return false;
        }
        self.set_plan(plan);
        self.draft = TextEdit::new(content);
        true
    }

    /// `regenerate`: the question before this reply, asked again in a new branch.
    pub fn regenerate(&mut self, id: &str, tx: &mut Tx) {
        let Some(c) = self.conversation() else { return };
        let Some(index) = c.messages.iter().position(|m| m.id == id && !m.user()) else {
            return;
        };
        let Some(question) = c.messages[..index]
            .iter()
            .rev()
            .find(|m| m.user())
            .map(|m| m.id.clone())
        else {
            return;
        };
        if self.edit_message(&question) {
            self.send(tx)
        }
    }

    pub fn has_chat_model(&self) -> bool {
        self.ws.model.is_some()
            || matches!(
                self.engine,
                EngineState::Ready { .. } | EngineState::Loading(_)
            )
    }

    /// Shared by the send button, keyboard submission and retries.
    pub fn composer_action(&self) -> model_controls::ComposerAction {
        model_controls::ComposerAction::for_draft(
            self.composer_busy(),
            self.server_holds_model(),
            self.has_draft_content(),
            self.importing_files() || (self.ready_info().is_some() && !self.images_sendable()),
            self.has_chat_model(),
        )
    }

    pub fn send(&mut self, tx: &mut Tx) {
        use model_controls::ComposerAction;
        match self.composer_action() {
            ComposerAction::Disabled | ComposerAction::Stop => return,
            ComposerAction::ChooseModel => return self.open_models(),
            ComposerAction::Send => {}
        }
        let trimmed = self.draft.text.trim().to_string();
        // Chat wins over automatic tuning: stop it, then send once the engine acknowledges.
        if self.preempt_auto_tune_for_send() {
            return;
        }
        let plan = self.attach.plans.remove(&self.draft_key());
        self.stop_dictation();
        let prompt = if trimmed.is_empty() {
            i18n::l(
                "Analyse les fichiers joints.",
                "Analyze the attached files.",
            )
            .to_string()
        } else {
            trimmed.clone()
        };
        let first_file = self
            .pending_attachments()
            .first()
            .map(|a| a.file_name.clone());
        let title = if trimmed.is_empty() {
            first_file.clone().unwrap_or_else(|| prompt.clone())
        } else {
            prompt.clone()
        };
        let id = match self
            .selected
            .clone()
            .filter(|id| self.ws.conversations.iter().any(|c| &c.id == id))
        {
            Some(id) => id,
            None => {
                let mut c = Conversation::new(store::title_for(&title));
                c.agent_folder = self.draft_folder.take();
                c.project_id = self.project.clone();
                let id = c.id.clone();
                self.ws.conversations.insert(0, c);
                self.adopt_home_attachments(&id);
                // The text goes with its message, not to the home screen's draft.
                self.draft.clear();
                self.select(id.clone());
                id
            }
        };
        let attachments = self.attach.drafts.get(&id).cloned().unwrap_or_default();
        self.clear_attachment_draft(&id);
        self.freeze_memories(&id);
        if trimmed.is_empty()
            && let Some(name) = first_file
            && let Some(c) = self.conversation_mut(&id)
            && c.messages.is_empty()
        {
            c.title = store::title_for(&name)
        }
        let mut question = Message::new("user", prompt);
        if plan {
            if question.content == Self::summary_request() {
                question.extra.insert("summaryRequest".into(), true.into());
            }
            question.extra.insert("trellisPlan".into(), true.into());
        }
        if !attachments.is_empty() {
            question.extra.insert(
                "attachments".into(),
                serde_json::Value::Array(
                    attachments
                        .iter()
                        .map(attachment::ChatAttachment::to_json)
                        .collect(),
                ),
            );
        }
        let mut reply = Message::new("assistant", "");
        // The project's passages that match the question (`documentSearchWorker.search`).
        let project = self
            .ws
            .conversations
            .iter()
            .find(|c| c.id == id)
            .and_then(|c| c.project_id.clone());
        let sources = self.sources_for(project.as_deref(), &question.content);
        if !sources.is_empty() {
            let list =
                serde_json::Value::Array(sources.iter().map(documents::Excerpt::to_json).collect());
            question.extra.insert("sources".into(), list.clone());
            reply.extra.insert("sources".into(), list);
        }
        reply.was_streaming = true;
        let reply_id = reply.id.clone();
        let now = store::now_iso8601();
        let c = self.conversation_mut(&id).unwrap();
        c.messages.push(question);
        c.messages.push(reply);
        c.updated_at = Some(now);
        self.active = Some(Active {
            request_id: store::uuid(),
            conversation: id,
            message: reply_id,
            started: self.clock,
        });
        self.accel.dflash_active = None;
        self.draft.clear();
        self.touch();
        // Commit the question and interruption marker before dispatching tools.
        if self.path.is_some() {
            self.save_now();
        }
        tx.scroll_to_bottom("messages");
        match &self.engine {
            EngineState::Ready { .. } => self.dispatch(),
            EngineState::Loading(_) => self.pending_send = true,
            _ => {
                // The load must not end the turn it starts for (`load_model` ends a running one).
                self.pending_send = true;
                if !(self.ws.model.is_some() && self.load_model()) {
                    self.pending_send = false;
                    let msg = self.models_error.clone().unwrap_or_else(|| {
                        i18n::l(
                            "Aucun modèle chargé. Choisissez un modèle dans la barre du haut.",
                            "No model loaded. Choose a model in the top bar.",
                        )
                        .into()
                    });
                    self.fail_active(msg);
                }
            }
        }
    }

    /// The request for the active turn: system prompt, then the conversation so far.
    pub fn request_messages(&self) -> Vec<(String, String)> {
        self.request_turns()
            .into_iter()
            .map(|(r, c, _)| (r, c))
            .collect()
    }

    /// `request_messages` with each user message's documents in its text (`promptContent`)
    /// and its pictures as data URLs.
    pub fn request_turns(&self) -> Vec<(String, String, Vec<String>)> {
        let Some(a) = &self.active else {
            return Vec::new();
        };
        let Some(c) = self
            .ws
            .conversations
            .iter()
            .find(|c| c.id == a.conversation)
        else {
            return Vec::new();
        };
        let mut v = Vec::new();
        // `systemPrompt`, then the conversation's memories.
        let cited = c
            .messages
            .iter()
            .find(|m| m.id == a.message)
            .is_some_and(|m| !projects_view::message_sources(m).is_empty());
        let system = [
            self.ws.system_prompt.clone(),
            self.memory_block(&a.conversation),
            self.project_instructions(&a.conversation),
            self.plan_instruction(a),
            if cited {
                documents::INSTRUCTION.to_string()
            } else {
                String::new()
            },
        ]
        .into_iter()
        .filter(|x| !x.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
        if !system.is_empty() {
            v.push(("system".into(), system, Vec::new()))
        }
        for m in &c.messages {
            if m.id == a.message || m.role == "system" {
                continue;
            }
            if !m.user() && m.content.trim().is_empty() {
                continue;
            }
            if m.user() {
                let (content, images) = attach_state::prompt_parts(m);
                v.push((
                    m.role.clone(),
                    content + &documents::context(&projects_view::message_sources(m)),
                    images,
                ));
            } else {
                v.push((m.role.clone(), m.content.clone(), Vec::new()));
            }
        }
        v
    }

    /// The bridge's `generate` request for the turn `a`.
    pub fn generate_request(&mut self, a: &Active) -> serde_json::Value {
        self.sampling.reasoning_effort = self.request_reasoning_effort();
        let turns = self.request_turns();
        let pairs: Vec<(String, String)> = turns
            .iter()
            .map(|(r, c, _)| (r.clone(), c.clone()))
            .collect();
        let mut request =
            engine::generate_request(&a.request_id, &a.conversation, &pairs, &self.sampling);
        if let Some(min_p) = self.sampling_min_p() {
            request["min_p"] = min_p.into();
        }
        // `PromptMessage.images`: only when a message has some.
        for (i, (_, _, images)) in turns.iter().enumerate() {
            if !images.is_empty() {
                request["messages"][i]["images"] = serde_json::json!(images)
            }
        }
        // `memorySaverEnabled && memorySaverSupported`.
        request["memory_saver"] = serde_json::json!(
            self.prefs.memory_saver && self.ready_info().is_some_and(|i| i.memory_saver_supported)
        );
        // The user's MCP switch (the Agent registry comes with the agent runtime).
        if self.planning(a) {
            request["mcp_enabled"] = false.into();
            request["allowed_tools"] = serde_json::json!([]);
        } else {
            request["mcp_enabled"] = (self.prefs.mcp && self.mcp_available()).into();
        }
        self.apply_acceleration(&mut request);
        request
    }

    fn dispatch(&mut self) {
        self.pending_send = false;
        if self.pi.active {
            return self.send_to_pi();
        }
        let Some(a) = self.active.clone() else { return };
        let request = self.generate_request(&a);
        let sent = match self.bridge.as_mut() {
            Some(b) => b.send(&request),
            None => Err(i18n::l(
                "Le moteur Trellis n’est pas prêt.",
                "The Trellis engine is not ready.",
            )
            .into()),
        };
        if let Err(e) = sent {
            self.fail_active(e)
        }
    }

    pub fn stop(&mut self) {
        // The composer's stop never targets a background automatic Tune.
        if self.tuning() {
            if !self.auto_tune_active() {
                self.cancel_tuning()
            }
            return;
        }
        if self.active.is_none() {
            return;
        }
        if self.pi.saving {
            return self.finish_active(None, None);
        }
        if self.pi.active
            && !self.pending_send
            && let Some(request) = self.pi.translator.as_ref().map(|t| t.request_id.clone())
        {
            return self.stop_pi_turn(&request);
        }
        if self.pending_send || !self.bridge.as_ref().is_some_and(|b| b.cancel()) {
            // Nothing running in the engine yet: end the turn here.
            self.pending_send = false;
            self.finish_active(None, None);
        }
    }

    fn active_message(&mut self) -> Option<&mut Message> {
        let a = self.active.clone()?;
        self.conversation_mut(&a.conversation)?
            .messages
            .iter_mut()
            .find(|m| m.id == a.message)
    }

    fn finish_active(&mut self, stats: Option<serde_json::Value>, answer: Option<String>) {
        if self.snapshot_reply(&stats, &answer) {
            return;
        }
        let (started, clock) = (self.active.as_ref().map(|a| a.started), self.clock);
        let mut thought = None;
        if let Some(m) = self.active_message() {
            m.was_streaming = false;
            live_parts::finish(m, answer.as_deref(), clock);
            if stats.is_some() {
                m.stats = stats
            }
            if !m.thinking.is_empty()
                && let Some(t0) = started
            {
                thought = Some((m.id.clone(), clock - t0))
            }
        }
        if let Some((id, t)) = thought {
            self.thought_for.entry(id).or_insert(t);
        }
        self.active = None;
        self.touch();
        // `restoreReadyState`: an interrupted automatic Tune is retried once chat is idle.
        if self.bridge.is_some() && matches!(self.engine, EngineState::Ready { .. }) {
            self.schedule_auto_tune(Some(accel::AUTO_TUNE_IDLE_DELAY))
        }
    }

    fn fail_active(&mut self, message: String) {
        let clock = self.clock;
        if let Some(m) = self.active_message() {
            m.error = Some(message);
            live_parts::fail(m, clock)
        }
        self.finish_active(None, None);
    }

    pub fn choose_model(&mut self, name: &str) {
        if (self.composer_busy() && self.tuning()) || self.server_holds_model() {
            return;
        }
        if self.ws.model.as_deref() == Some(name)
            && matches!(
                self.engine,
                EngineState::Ready { .. } | EngineState::Loading(_)
            )
        {
            return;
        }
        self.switch_sampling_model(Some(name.to_string()));
        self.refresh_reasoning();
        self.touch();
        self.load_model();
    }

    pub fn eject(&mut self) {
        self.stop();
        self.stop_pi_agent();
        self.retire_bridge();
        self.engine = EngineState::Idle;
        self.accel_eject();
    }

    pub fn unload_control(&self) -> model_controls::Unload {
        model_controls::Unload::control(
            self.can_eject(),
            self.composer_busy(),
            self.server_holds_model(),
        )
    }

    /// Starts `mlxl3 bridge` for the chosen model; false when there is nothing to load.
    pub fn load_model(&mut self) -> bool {
        if self.server_holds_model() {
            return false;
        }
        if self.ws.model.is_some() {
            self.accel_model_load()
        }
        let (Some(name), Some(inbox)) = (self.ws.model.clone(), self.inbox.clone()) else {
            return false;
        };
        if self.active.is_some() && !self.pending_send {
            self.finish_active(None, None)
        }
        // `selectedMode == .agent && PiRuntime.available`: the model is served for pi.
        if self.uses_pi() {
            let context = self.saved_context_length().max(0);
            self.start_pi_model(name, context);
            return true;
        }
        self.stop_pi_agent();
        self.retire_bridge();
        let context = self.saved_context_length().max(0) as u32;
        let started = match &self.bridge_executable {
            Some(exe) => Bridge::launch(
                exe,
                &[
                    "bridge".into(),
                    name.clone(),
                    "--context-length".into(),
                    context.to_string(),
                ],
                &inbox,
            ),
            None => Bridge::start(&name, context, &inbox),
        };
        match started {
            Ok(b) => {
                self.bridge = Some(b);
                self.engine = EngineState::Loading(name);
                true
            }
            Err(e) => {
                self.engine = EngineState::Failed(e);
                false
            }
        }
    }

    /// Stops the bridge; `retiring` keeps it until its process has gone (`stopAndWait`).
    pub fn retire_bridge(&mut self) {
        if let Some(b) = self.bridge.take() {
            self.retiring.push(b.stop())
        }
    }

    /// No stopped bridge is still running.
    pub fn bridges_gone(&mut self) -> bool {
        self.retiring
            .retain(|gone| !gone.load(std::sync::atomic::Ordering::SeqCst));
        self.retiring.is_empty()
    }

    pub fn refresh_models(&mut self) {
        self.refresh_models_with(true)
    }

    /// `refreshModels(autoLoad:)`.
    pub fn refresh_models_with(&mut self, auto_load: bool) {
        self.models_autoload = auto_load;
        if let Some(inbox) = &self.inbox {
            engine::list_models(inbox)
        }
    }

    /// One engine event, applied as the app's `handle(_ event:)` does for chat.
    pub fn apply(&mut self, event: Event) {
        let ours = |s: &State, rid: &str| s.active.as_ref().is_some_and(|a| a.request_id == rid);
        if self.compare_event(&event) {
            return;
        }
        match event {
            Event::Models(Ok(models)) => {
                self.models_error = None;
                let changed = self.models != models;
                self.models = models;
                self.note_decision_models();
                self.decision_refresh();
                if changed {
                    self.storage_changed()
                }
                let auto_load = std::mem::replace(&mut self.models_autoload, true);
                let startup = std::mem::replace(&mut self.startup, false);
                // Decision models stay out of the chat selection and its automatic loading.
                let chat: Vec<(String, String)> = self
                    .chat_models()
                    .map(|m| (m.name.clone(), m.path.clone()))
                    .collect();
                if chat.is_empty() {
                    if self.bridge.is_some() {
                        self.eject()
                    }
                    self.switch_sampling_model(None);
                    self.engine = EngineState::Idle;
                    return;
                }
                if startup && !self.prefs.startup_model.is_empty() {
                    // Never silently load a different large model when the chosen one is missing.
                    let Some(name) = chat
                        .iter()
                        .find(|(_, path)| *path == self.prefs.startup_model)
                        .map(|(n, _)| n.clone())
                    else {
                        self.engine = EngineState::Idle;
                        return;
                    };
                    self.switch_sampling_model(Some(name));
                }
                if !chat.iter().any(|(n, _)| Some(n) == self.ws.model.as_ref()) {
                    if self.bridge.is_some() {
                        self.eject()
                    }
                    self.switch_sampling_model(Some(chat[0].0.clone()));
                }
                self.refresh_reasoning();
                if self.autoload
                    && auto_load
                    && (!startup || self.prefs.load_on_startup)
                    && self.bridge.is_none()
                    && !self.generating()
                {
                    self.load_model();
                }
            }
            Event::Models(Err(e)) => {
                self.models_error = Some(e.clone());
                self.engine = EngineState::Failed(e)
            }
            Event::Loading(model) => {
                self.engine = EngineState::Loading(if model.is_empty() {
                    self.ws.model.clone().unwrap_or_default()
                } else {
                    model
                })
            }
            Event::Ready {
                model,
                context_limit,
                info,
                ..
            } => {
                let caps = info.accel.clone();
                self.engine = EngineState::Ready {
                    model,
                    context_limit,
                    info: Box::new(info),
                };
                self.context_draft = TextEdit::new(self.saved_context_length().to_string());
                self.accel_ready(caps);
                if self.prefs.mcp && !self.pi.active {
                    self.mcp_update()
                }
                if self.pending_send {
                    self.dispatch()
                }
            }
            Event::Delta {
                request_id,
                phase,
                text,
            } if ours(self, &request_id) => {
                let (started, clock) = (
                    self.active.as_ref().map(|a| a.started).unwrap_or(0.0),
                    self.clock,
                );
                let mut fold = None;
                let wall = store::now_iso8601();
                if let Some(m) = self.active_message() {
                    live_parts::append(m, &text, phase == Phase::Thinking, clock, &wall);
                    // The reasoning folds as the answer starts: remember how long it took.
                    if phase == Phase::Answer && !m.thinking.is_empty() {
                        fold = Some(m.id.clone())
                    }
                }
                if let Some(id) = fold {
                    self.thought_for.entry(id).or_insert(clock - started);
                }
                // Coalesce deltas using the same bounded save timer as draft edits.
                self.touch();
            }
            Event::Status {
                request_id,
                text,
                phase,
            } if ours(self, &request_id) => {
                let (clock, wall) = (self.clock, store::now_iso8601());
                let label = if text.is_empty() {
                    i18n::l("Préparation de la réponse", "Preparing response").to_string()
                } else {
                    text
                };
                if let Some(m) = self.active_message() {
                    live_parts::processing(m, &label, phase.as_deref(), false, clock, &wall)
                }
                self.revision += 1;
            }
            Event::ToolStart {
                request_id,
                id,
                server,
                name,
                arguments,
            } if ours(self, &request_id) => {
                let (clock, wall) = (self.clock, store::now_iso8601());
                if let Some(m) = self.active_message() {
                    live_parts::start_tool(
                        m,
                        &id,
                        server.as_deref(),
                        &name,
                        arguments.as_deref(),
                        clock,
                        &wall,
                    )
                }
                self.revision += 1;
            }
            Event::ToolResult {
                request_id,
                id,
                result,
                error,
            } if ours(self, &request_id) => {
                let clock = self.clock;
                if let Some(m) = self.active_message() {
                    live_parts::finish_tool(m, &id, result.as_deref(), error, clock)
                }
                self.revision += 1;
            }
            Event::McpStatus {
                request_id,
                servers,
                tools,
                errors,
                catalog,
            } => self.mcp_status(request_id, servers, tools, errors, catalog),
            Event::ContextUsage {
                request_id,
                used,
                limit,
            } if ours(self, &request_id) => {
                let (Some(model), Some(a)) = (self.ws.model.clone(), self.active.clone()) else {
                    return;
                };
                if let Some(c) = self.conversation_mut(&a.conversation) {
                    c.context_usage = Some(store::ContextUsage {
                        used: used.max(0),
                        limit,
                        model,
                    })
                }
            }
            Event::Complete {
                request_id,
                stats,
                answer,
                context_full,
                ..
            } if ours(self, &request_id) => {
                if let (Some(st), Some(a)) = (&stats, self.active.clone()) {
                    self.lab_record(&a.message, st, context_full)
                }
                // The finished turn's exact usage replaces the running count (`finalized(with:)`).
                if let (Some(st), Some(model), Some(a)) =
                    (&stats, self.ws.model.clone(), self.active.clone())
                {
                    let active_limit = match &self.engine {
                        EngineState::Ready { context_limit, .. } => context_limit.map(|l| l as i64),
                        _ => None,
                    };
                    if let Some(c) = self.conversation_mut(&a.conversation)
                        && let Some(limit) = st
                            .get("context_limit")
                            .and_then(serde_json::Value::as_i64)
                            .or(c.context_usage.as_ref().map(|u| u.limit))
                            .or(active_limit)
                        && let Some(u) = (store::ContextUsage {
                            used: 0,
                            limit,
                            model,
                        })
                        .finalized(st)
                    {
                        c.context_usage = Some(u);
                    }
                }
                let active = self.active.clone();
                self.finish_active(stats, answer);
                // `notifyGenerationFinished`: a complete reply only, not a failure or a full context.
                if let Some(a) = active
                    && !context_full
                    && self
                        .ws
                        .conversations
                        .iter()
                        .find(|c| c.id == a.conversation)
                        .and_then(|c| c.messages.iter().find(|m| m.id == a.message))
                        .is_some_and(|m| m.error.is_none() && !m.content.is_empty())
                {
                    self.notify_generation_finished(&request_id, false);
                }
            }
            Event::Cancelled { request_id } if ours(self, &request_id) => {
                self.finish_active(None, None)
            }
            Event::Cancelled { request_id } => {
                self.accel_tune_cancelled(&request_id);
            }
            Event::TuneProgress {
                request_id,
                depth,
                phase,
                completed,
                total,
            } => {
                self.accel_tune_progress(&request_id, depth, phase.as_deref(), completed, total);
            }
            Event::TuneComplete {
                request_id,
                rows,
                best_depth,
                tuning_key,
            } => {
                self.accel_tune_complete(&request_id, rows, best_depth, tuning_key.as_deref());
            }
            Event::MtpStatus { request_id, active } => {
                self.accel_acknowledge(&request_id, Some(active), None, true);
            }
            Event::DFlashStatus { request_id, active } => {
                self.accel_acknowledge(&request_id, Some(active), None, false);
            }
            Event::GenerationMode {
                request_id,
                dflash_active,
                mtp_active,
                mtp_reason,
            } if ours(self, &request_id) => {
                self.accel_generation_mode(dflash_active, mtp_active, mtp_reason)
            }
            Event::InstallProgress {
                op,
                completed,
                total,
                phase,
            } => {
                if op.starts_with("hub:") {
                    self.hub_progress(&op, completed, total, phase.as_deref())
                } else {
                    self.accel_progress(&op, completed, total)
                }
            }
            Event::InstallDone { op, result } => {
                if op.starts_with("hub:") {
                    self.hub_done(&op, result);
                } else if op == "mcp:check" {
                    self.mcp_check_done(result)
                } else if op.starts_with("lab:card:") {
                    self.lab_card_done(&op, result)
                } else if op.starts_with("lab:compare:") {
                    self.compare_signal(&op)
                } else {
                    self.accel_command_done(&op, result)
                }
            }
            Event::InstallCancelled { op } => self.hub_cancelled(&op),
            Event::Storage(report) => self.storage_report(report),
            Event::Decision(m) => self.decision_event(m),
            Event::Server(m) => match m.which {
                server::Which::Decision => self.decision.server.receive(m),
                server::Which::Chat => self.serve.server.receive(m),
                server::Which::Pi => self.pi_server_receive(m),
            },
            Event::Image(m) => self.image_receive(m),
            Event::Svg(m) => self.svg_receive(m),
            Event::Quantize(m) => self.quantize_receive(m),
            Event::Update(m) => self.update_receive(m),
            Event::Notify(m) => self.notify_receive(m),
            Event::Tray(id) => self.tray_receive(&id),
            Event::Attach(done) => self.attachments_receive(done),
            Event::Heard(h) => self.dictation_receive(h),
            Event::Studio(m) => self.studio_receive(m),
            Event::Pi(m) => self.pi_receive(m),
            Event::PageShown { key, error } => self.html.shown(&key, error),
            Event::PiFetched(f) => self.pi_fetched(f),
            Event::Turn(m) => self.turn_receive(m),
            // A configuration's own failure is answered there, not by the conversation.
            Event::Error {
                request_id: Some(rid),
                message,
            } if !rid.is_empty()
                && (self.accel_acknowledge(&rid, None, Some(&message), false)
                    || self.accel_acknowledge(&rid, None, Some(&message), true)
                    || self.accel_tune_error(Some(&rid), &message)) => {}
            Event::Error {
                request_id: Some(rid),
                message,
            } if ours(self, &rid) => self.fail_active(message),
            Event::Error {
                request_id,
                message,
            } if request_id.as_deref().is_none_or(str::is_empty) => {
                self.accel_uncorrelated_error(&message);
                if self.accel_tune_error(None, &message) {
                    return;
                }
                if self.active.is_some() {
                    self.fail_active(message)
                } else {
                    self.warning = Some(message)
                }
            }
            // The bridge stopped for a model switch: its replacement stays.
            Event::Exited { pid, .. } if self.bridge.as_ref().is_some_and(|b| b.pid() != pid) => {}
            Event::RuntimeFallback { pid }
                if self.bridge.as_ref().is_some_and(|b| b.pid() != pid) => {}
            Event::RuntimeFallback { .. } => {
                self.bridge = None;
                (self.mcp.updating, self.mcp.servers, self.mcp.tools) = (false, 0, 0);
                self.mcp.errors.clear();
                self.accel_eject();
                self.load_model();
                self.warning = Some(
                    i18n::l(
                        "Le moteur installé est incompatible. Le moteur intégré est utilisé.",
                        "The managed engine is incompatible. Using the bundled engine.",
                    )
                    .into(),
                );
                let u = &mut self.updates;
                u.engine_version = engine_store::installed_version(
                    &u.current_version,
                    &u.paths.engines,
                    &u.bundled_version(),
                );
            }
            Event::Exited { message, .. } => {
                self.bridge = None;
                (self.mcp.updating, self.mcp.servers, self.mcp.tools) = (false, 0, 0);
                self.mcp.errors.clear();
                self.accel_eject();
                if let Some(msg) = message {
                    if self.active.is_some() {
                        self.fail_active(msg.clone())
                    }
                    self.engine = EngineState::Failed(msg);
                } else if !matches!(self.engine, EngineState::Loading(_)) {
                    self.engine = EngineState::Idle;
                }
            }
            _ => {}
        }
    }

    fn power_changed(&mut self, event: rune::PowerEvent) {
        match event {
            rune::PowerEvent::WillSleep => {
                self.sync_preferences();
                if self.dirty_at.is_some() || self.generating() || self.prefs.resume_task {
                    self.save_now();
                }
            }
            rune::PowerEvent::DidWake { user: true } | rune::PowerEvent::ScreenUnlocked => {
                window_frame::fit(self.main_window.as_ref());
            }
            _ => {}
        }
    }

    pub fn save_now(&mut self) {
        self.try_save_history();
    }

    /// True only when the entire workspace, including drafts, is safe to leave.
    pub fn try_save_history(&mut self) -> bool {
        if self.recovery.is_some() {
            return false;
        }
        self.sync_sampling();
        self.dirty_at = None;
        let Some(path) = self.path.clone() else {
            return true;
        };
        self.ws.system_prompt = self.system_prompt.text.clone();
        let omitted = self.store_drafts();
        self.save_incomplete = true;
        match store::save(&path, &self.ws, &mut self.written) {
            Err(e) => { self.warning = Some(i18n::ls(format!("Échec de sauvegarde : {e}"), format!("Save failed: {e}"))); return false },
            Ok(_) if omitted => self.warning = Some(i18n::l("Certains brouillons dépassent la limite de sauvegarde (64 Kio de texte par conversation, 128 brouillons, 16 Mio au total). Ils restent ouverts mais ne seront pas restaurés.", "Some drafts exceed the save limit (64 KiB text per conversation, 128 drafts, 16 MiB total). They remain open but will not be restored.").into()),
            Ok(_) => {}
        }
        self.save_incomplete = omitted;
        !omitted
    }
}

impl Drop for State {
    fn drop(&mut self) {
        if self.dirty_at.is_some() {
            self.save_now()
        }
        if let Some(b) = self.bridge.take() {
            b.stop();
        }
    }
}

impl AuroraState for State {
    fn generating(&self) -> bool {
        self.generating()
    }
    fn look(&self) -> Look {
        State::look(self)
    }
    fn soft_light(&self) -> bool {
        self.prefs.style == prefs::Style::Aurora
    }
    fn aurora_opacity(&self) -> f32 {
        match (State::look(self), self.dark) {
            (Look::Estampe, _) => 1.0,
            (Look::GraphiteHome, true) => 0.16,
            (Look::GraphiteHome, false) => 0.13,
            (Look::AuroraAscii, true) => 0.20,
            (Look::AuroraAscii, false) => 0.14,
        }
    }
    fn tint(&self) -> [f32; 3] {
        view::components(view::graphite_ink(
            view::DARK.load(std::sync::atomic::Ordering::Relaxed),
        ))
    }
    /// Both looks move; Graphite draws its texture only on the home screen (its effect slot).
    fn animated(&self) -> bool {
        true
    }
    fn canvas(&self) -> [f32; 3] {
        view::components(view::graphite_canvas(self.dark))
    }
}

/// Engine events and history saves.
fn poll(s: &mut State, now: f64, tx: &mut Tx) -> bool {
    let previous_second = s.clock.floor();
    s.clock = now;
    s.stats.frame(now);
    let mut changed = false;
    // A formula finished rendering on Rune's math worker (`SwiftMath`'s `MTMathUILabel`).
    if s.math.changed() {
        changed = true
    }
    if let Some(inbox) = &s.inbox {
        let events = inbox.drain();
        changed |= !events.is_empty();
        for e in events {
            s.apply(e)
        }
    }
    if s.page == Page::Agent
        && s.active
            .as_ref()
            .is_some_and(|a| Some(&a.conversation) == s.selected.as_ref())
    {
        // Prefill and tool calls can be silent for seconds between engine events.
        tx.wake_after(Duration::from_secs_f64(1.0 - now.fract()));
        changed |= previous_second != now.floor();
    }
    if s.quit_requested {
        s.quit_requested = false;
        tx.quit()
    }
    changed |= activity::poll(s, now, tx);
    s.tray_sync();
    // After every event of the frame: the editor already holds the text its edits carried.
    s.studio_follow_preview();
    s.studio_sync_native();
    s.poll_library();
    s.sync_project_fields();
    s.pages_sync();
    s.mcp_sync();
    s.mcp_check_deadline();
    s.request_turn_results();
    if s.take_resend() {
        s.send(tx)
    }
    let watch = (s.inspector, s.tuning());
    if s.accel.scroll_watch != Some(watch) {
        s.accel.scroll_watch = Some(watch);
        if s.inspector
            && let Some(target) = s.inspector_tuning_target()
        {
            tx.scroll_into_view_in("inspector", target)
        }
    }
    s.sync_sampling();
    settings::sync(s);
    s.sync_preferences();
    load_message_font(s, tx);
    if let Some(left) = s.check_idle_unload() {
        tx.wake_after(Duration::from_secs_f64(left.clamp(0.05, 60.0)))
    }
    if let Some(left) = s.accel_tick() {
        tx.wake_after(Duration::from_secs_f64(left.clamp(0.05, 60.0)))
    }
    if let Some(left) = s.models_tick() {
        tx.wake_after(Duration::from_secs_f64(left.clamp(0.01, 1.0)))
    }
    s.server_follow_page();
    s.image_follow_page();
    s.svg_follow_page();
    s.image.sync_seed();
    s.decision_follow_page();
    s.quantize_follow_input();
    s.decision_sync_preferences();
    s.server_sync_preferences();
    if let Some(left) = s.decision_tick() {
        tx.wake_after(Duration::from_secs_f64(left.clamp(0.05, 60.0)))
    }
    if let Some(left) = s.server_tick() {
        tx.wake_after(Duration::from_secs_f64(left.clamp(0.02, 60.0)))
    }
    changed |= s.poll_pi(tx);
    if let Some(id) = s.storage.reveal.take() {
        tx.scroll_into_view_in("storage", format!("storage-row-{id}"))
    }
    if s.system_prompt.text != s.ws.system_prompt {
        s.ws.system_prompt = s.system_prompt.text.clone();
        s.touch();
    }
    if s.recovery.is_none() && s.dirty_at.is_some_and(|t| now - t >= 1.0) {
        s.save_now()
    } else if s.dirty_at.is_some() {
        tx.wake_after(Duration::from_millis(1000))
    }
    changed
}

/// ⌘N, ⌘K, ⌘1–3, ⌘, and Escape, as in the app.
fn on_key(s: &mut State, key: &KeyEvent, tx: &mut Tx) -> bool {
    let shortcut = |spec: &str| {
        spec.parse::<rune::Chord>()
            .is_ok_and(|sc| sc.matches_tx(key, tx))
    };
    if s.recovery.is_some() {
        if shortcut("escape") {
            recovery::close(s);
            return true;
        }
        return false;
    }
    if s.activity.open {
        if shortcut("escape") || shortcut("mod+shift+j") {
            activity::close(s);
            return true;
        }
        return false;
    }
    if shortcut("mod+shift+j") {
        activity::open(s);
        return true;
    }
    if s.quick_find.is_some() {
        if shortcut("escape") || shortcut("mod+k") {
            search::close(s);
            return true;
        }
        return false;
    }
    if shortcut("mod+n") {
        s.new_chat();
        tx.focus("composer", false);
        return true;
    }
    if shortcut("mod+k") {
        search::open(s, tx);
        return true;
    }
    if shortcut("mod+,") {
        s.page = Page::Settings;
        return true;
    }
    if shortcut("ctrl+mod+s") {
        s.sidebar = !s.sidebar;
        return true;
    }
    for (i, page) in [Page::Agent, Page::Decision, Page::Server]
        .into_iter()
        .enumerate()
    {
        // The Images page covers the window: its sidebar shortcuts are out of reach.
        if s.page == Page::Image {
            break;
        }
        if shortcut(&format!("mod+{}", i + 1)) {
            s.select_mode(page);
            return true;
        }
    }
    if shortcut("mod+shift+o") && matches!(s.page, Page::Agent) {
        s.choose_chat_files();
        return true;
    }
    if shortcut("escape") && s.attach.preview.is_some() {
        s.attach.preview = None;
        return true;
    }
    if shortcut("escape") && s.display_open {
        s.display_open = false;
        return true;
    }
    if shortcut("escape") && s.accel.open.is_some() {
        s.accel.open = None;
        return true;
    }
    if shortcut("escape") && s.fullscreen_code.is_some() {
        s.close_fullscreen_code();
        return true;
    }
    if shortcut("escape") && s.html.sites.is_some() {
        s.html.sites = None;
        return true;
    }
    if s.studio.is_some() && !matches!(s.page, Page::Settings | Page::Models | Page::Image) {
        if shortcut("escape") {
            s.studio_escape();
            return true;
        }
        // The Save button's ⌘S (`keyboardShortcut("s")`), when it is shown and enabled.
        if shortcut("mod+s") {
            if s.studio
                .as_ref()
                .is_some_and(|m| m.tab == agent_studio::Tab::Code)
                && !s.studio_mutating()
            {
                s.studio_save();
            }
            return true;
        }
    }
    if shortcut("escape") && s.page == Page::Agent && !s.search.text.is_empty() {
        s.search = TextEdit::new("");
        return true;
    }
    if shortcut("escape") && s.page == Page::Settings {
        s.page = s.base_page();
        return true;
    }
    if shortcut("escape") && s.cited.is_some() {
        s.cited = None;
        return true;
    }
    if shortcut("escape") && s.page == Page::Projects {
        if s.projects_page.source.take().is_none() {
            s.page = Page::Agent
        }
        return true;
    }
    if shortcut("escape") && s.page == Page::Image {
        s.image_back();
        return true;
    }
    if shortcut("escape") && s.page == Page::Lab {
        if s.lab.card.is_some() {
            s.lab_card_close()
        } else {
            s.lab_close()
        }
        return true;
    }
    if shortcut("mod+enter") && s.page == Page::Image && s.image.tab == image::Tab::Generate {
        if s.image.can_start() {
            s.image_generate()
        }
        return true;
    }
    if shortcut("mod+enter") && s.page == Page::Image && s.image.tab == image::Tab::Svg {
        if s.svg.can_run() {
            s.svg_run()
        }
        return true;
    }
    if shortcut("mod+enter")
        && s.page == Page::Decision
        && s.decision.tab == decision::Tab::Playground
    {
        if s.decision_can_run() {
            s.decision_run()
        }
        return true;
    }
    if shortcut("escape") && s.page == Page::Models && s.lib.downloads_open {
        s.lib.downloads_open = false;
        return true;
    }
    if shortcut("escape") && s.page == Page::Models && s.storage.requested.is_some() {
        s.storage.requested = None;
        return true;
    }
    if shortcut("escape") && s.page == Page::Models {
        s.close_models();
        return true;
    }
    if shortcut("escape") && s.generating() {
        s.stop();
        return true;
    }
    false
}

/// The rounded and serif message typefaces are the system's own designs (`Font.Design`);
/// their files are registered the first time the setting asks for them.
fn load_message_font(s: &mut State, tx: &mut Tx) {
    if s.look() == Look::Estampe && !s.book_loaded {
        s.book_loaded = true;
        if let Ok(bytes) = std::fs::read("/System/Library/Fonts/Supplemental/Baskerville.ttc") {
            tx.add_font(bytes);
        }
    }
    let file = match s.prefs.font {
        prefs::MessageFont::Rounded => "/System/Library/Fonts/SFNSRounded.ttf",
        prefs::MessageFont::Serif => "/System/Library/Fonts/NewYork.ttf",
        _ => return,
    };
    if !s.fonts_loaded.insert(s.prefs.font) {
        return;
    }
    if let Ok(bytes) = std::fs::read(file) {
        tx.add_font(bytes);
    }
}

fn setup(s: &mut State, waker: rune::Waker) {
    s.math.set_waker(waker.clone());
    let inbox = Inbox::new(Arc::new(move || waker()));
    s.inbox_guard = Some(InboxGuard(inbox.clone()));
    s.inbox = Some(inbox);
    // Demo scenes (applied before setup, `dry_run`) keep their models and run no command.
    if !s.accel.dry_run {
        s.refresh_models();
        s.mcp_prepare();
        s.updates_launch()
    }
}

#[derive(Default)]
pub struct Stats {
    enabled: Option<bool>,
    last: Option<f64>,
    since: f64,
    intervals: Vec<f64>,
}

impl Stats {
    fn frame(&mut self, now: f64) {
        if !*self
            .enabled
            .get_or_insert_with(|| std::env::var_os("MLXL3_RUNE_STATS").is_some())
        {
            return;
        }
        if let Some(last) = self.last {
            self.intervals.push(now - last)
        }
        self.last = Some(now);
        if now - self.since >= 5.0 && !self.intervals.is_empty() {
            let mut v = std::mem::take(&mut self.intervals);
            v.sort_by(f64::total_cmp);
            let at = |q: f64| v[((v.len() - 1) as f64 * q) as usize] * 1e3;
            eprintln!(
                "frames: {} in {:.1} s, interval p50 {:.2} ms, p95 {:.2} ms, p99 {:.2} ms, max {:.2} ms",
                v.len(),
                now - self.since,
                at(0.5),
                at(0.95),
                at(0.99),
                at(1.0)
            );
            self.since = now;
        }
    }
}

// Scenes: fixed states for headless snapshots and tests; no engine, no file.

const DEMO_ANSWER: &str = include_str!("../bench/answer.md");

fn demo_workspace(s: &mut State) {
    let titles = [
        "EXL3 4bpw on the M5",
        "Prefill sub-blocks",
        "Windows installer",
        "MTP draft tuning",
        "LoRA adapters at runtime",
        "Release notes 2.5.20",
        "Qwen3.6 vision",
        "KV cache budget",
        "Sidebar density",
        "Bridge smoke test",
        "Speculative decoding",
        "Chat template tags",
        "Kani harness for router",
    ];
    // Demo data never reaches a file, nor the shared preferences (`MLXL3_PREFERENCES_DOMAIN`
    // gives a scene a disposable domain to read).
    s.path = None;
    s.recovery = None;
    s.dirty_at = None;
    s.defaults = None;
    s.prefs = prefs::Prefs::default();
    // Keep established Beta 9 fixtures independent of the new default.
    s.prefs.style = prefs::Style::Minimal;
    // The Decision and Server settings read at launch are the user's too.
    s.decision = decision::Studio::default();
    s.serve = server::Mode::default();
    s.image = image::Studio::default();
    s.image.demo = true;
    s.theme = Theme::System;
    s.sidebar = true;
    s.collapsed_folders.clear();
    s.context_lengths.clear();
    s.reasoning_choices.clear();
    s.prefs.french = std::env::var("MLXL3_LANGUAGE").map_or(true, |v| v != "en");
    i18n::set_french(s.prefs.french);
    let scene_domain = std::env::var("MLXL3_PREFERENCES_DOMAIN")
        .ok()
        .filter(|d| d.starts_with("io.mlxl3.rune."));
    if let Some(d) = scene_domain.and_then(|d| defaults::Defaults::open(&d)) {
        s.load_preferences(d)
    }
    s.startup = false;
    s.ws = Workspace::default();
    let mut c = Conversation::new("Rune for Trellis Desktop");
    c.updated_at = Some(store::iso8601(1_796_900_000));
    c.messages.push(Message::new(
        "user",
        "Could Rune replace SwiftUI and the Tauri webview for Trellis Desktop?",
    ));
    let mut a = Message::new("assistant", DEMO_ANSWER);
    a.thinking = "Compare rendering, text, memory and the cost of two front ends.".into();
    a.stats = Some(
        serde_json::json!({"decode_tps": 61.4, "prefill_tps": 1840.2, "generated_tokens": 642, "ttft_seconds": 0.21,
        "prompt_tokens": 38, "cached_prompt_tokens": 0, "evaluated_prompt_tokens": 38, "elapsed_seconds": 10.7,
        "memory": {"native_metal_allocated_bytes": 19_840_000_000u64, "process_footprint_bytes": 21_120_000_000u64}}),
    );
    c.messages.push(a);
    let selected = c.id.clone();
    s.ws.conversations.push(c);
    for (i, t) in titles.iter().enumerate() {
        let mut c = Conversation::new(*t);
        c.updated_at = Some(store::iso8601(1_796_800_000 - i as i64 * 7_200));
        if i == 1 {
            c.pinned = Some(true)
        }
        c.messages.push(Message::new("user", *t));
        c.messages.push(Message::new("assistant", "…"));
        s.ws.conversations.push(c);
    }
    s.ws.selected = Some(selected.clone());
    s.selected = Some(selected);
    s.models = vec![LocalModel {
        name: "Qwen3.6-35B-A3B-EXL3-4bpw".into(),
        path: "/m".into(),
        model_type: "qwen3_5_moe".into(),
        format: "exl3".into(),
        bits: Some(4.0),
        size_bytes: 19_600_000_000,
        size: "19.6 GB".into(),
        modules: 40,
        installation_id: None,
    }];
    s.ws.model = Some(s.models[0].name.clone());
    s.engine = EngineState::Ready {
        model: s.models[0].name.clone(),
        context_limit: Some(32768),
        info: Box::new(engine::ReadyInfo {
            model_context_limit: Some(262_144),
            resident_gb: Some(19.2),
            modules: Some(40),
            runtime: "mlxl3 · 2.5.20 · MLX 0.31.0".into(),
            context_memory: Some(context::ContextMemory {
                layers: vec![context::Layer {
                    bytes_per_token: 20_480,
                    max_tokens: None,
                    step: 256,
                }],
                fixed_bytes: 0,
                draft_bytes_per_token: None,
            }),
            reasoning_supported: true,
            reasoning_levels: None,
            memory_saver_supported: true,
            images_supported: false,
            accel: demo_caps(),
            version: Some("2.5.20".into()),
            agent_loop: true,
        }),
    };
    s.accel = accel::Accel::new();
    s.accel.caps = demo_caps();
    s.accel.dry_run = true;
    s.accel.load_id += 1;
    s.context_draft = TextEdit::new("32768");
    s.context_lengths.insert(s.models[0].name.clone(), 32768);
    s.autoload = false;
}

/// What an engine with every acceleration reports for the demo model.
fn demo_caps() -> accel::Caps {
    accel::Caps {
        mtp_supported: Some(true),
        mtp_sampling_supported: Some(true),
        mtp_auto_download_supported: Some(true),
        mtp_configure_supported: true,
        mtp_max_depth: 3,
        mtp_tune_supported: true,
        mtp_tuning_key: Some("demo".into()),
        dflash_supported: Some(true),
        dflash_configure_supported: true,
        dflash_tune_supported: true,
        dflash_tuning_key: Some("demo".into()),
        ..accel::Caps::default()
    }
}

fn scene_home(s: &mut State) {
    demo_workspace(s);
    s.selected = None
}
fn scene_estampe(s: &mut State) {
    scene_home(s);
    s.set_style(prefs::Style::Estampe);
}
fn scene_estampe_qwen(s: &mut State) {
    scene_estampe(s);
    let name = "Qwen4-35B-A3B-EXL3-v2-12GB-0989dd0c".to_owned();
    s.models[0].name = name.clone();
    s.models[0].model_type = "qwen4_moe".into();
    s.models[0].bits = Some(2.13);
    s.ws.model = Some(name.clone());
    if let EngineState::Ready { model, .. } = &mut s.engine {
        *model = name;
    }
}
fn scene_estampe_light(s: &mut State) {
    scene_light_home(s);
    s.set_style(prefs::Style::Estampe);
}
fn scene_estampe_first(s: &mut State) {
    scene_first_launch(s);
    s.set_style(prefs::Style::Estampe);
}
fn scene_first_launch(s: &mut State) {
    scene_home(s);
    s.ws.conversations.clear();
    s.ws.model = None;
    s.models.clear();
    s.engine = EngineState::Idle;
    s.accel = Default::default();
    s.accel.dry_run = true;
}
fn scene_recommendations(s: &mut State) {
    scene_first_launch(s);
    s.page = Page::Models;
}
fn scene_home_draft(s: &mut State) {
    scene_home(s);
    demo_vision(s);
    s.prefs.sidebar_width = prefs::SidebarWidth::Wide;
    s.draft = TextEdit::new(
        (1..=30)
            .map(|n| format!("Line {n} of the draft."))
            .collect::<Vec<_>>()
            .join("\n"),
    );
    s.attach.drafts.insert(s.draft_key(), demo_attachments());
}
fn scene_chat(s: &mut State) {
    demo_workspace(s)
}
/// An Agent reply saved by the app: reasoning, tool calls (one open, one failed), context reading, answers.
fn scene_agent_transcript(s: &mut State) {
    demo_workspace(s);
    let c = &mut s.ws.conversations[0];
    c.agent = Some(true);
    let a = &mut c.messages[1];
    a.thinking = "Read the stats script first, then run the tests to see what fails.".into();
    a.content =
        "The failing test came from an off-by-one in `mean`. I fixed it and the suite passes now."
            .into();
    let extra = serde_json::json!({
    "toolActivities": [
        {"id": "t1", "serverName": "sandbox", "toolName": "read_file", "state": "complete", "arguments": "{\"path\":\"src/stats.pl\"}", "result": "sub mean {\n  my @x = @_;\n  return sum(@x) / (@x - 1);\n}"},
        {"id": "t2", "serverName": "sandbox", "toolName": "bash", "state": "complete", "arguments": "{\"command\":\"sh test.sh\"}", "result": "not ok 3 - mean\n[exit code: 1]"},
        {"id": "t3", "serverName": "sandbox", "toolName": "edit", "state": "complete", "arguments": "{\"file_path\":\"src/stats.pl\",\"old_string\":\"(@x - 1)\",\"new_string\":\"scalar(@x)\"}"},
        {"id": "t4", "serverName": "exa", "toolName": "web_search_exa", "state": "failed", "arguments": "{\"query\":\"perl mean of list\"}", "result": "network disabled"},
        {"id": "t5", "serverName": "sandbox", "toolName": "javascript", "state": "running", "arguments": "// check\nconst r = run('sh test.sh');\nreturn r"}
    ],
    "parts": [
        {"id": "p0", "kind": "processing", "text": "Reading context", "elapsed": 2.4},
        {"id": "p1", "kind": "thinking", "text": "Read the stats script first, then run the tests to see what fails.", "elapsed": 4.2},
        {"id": "p2", "kind": "tool", "text": "", "toolID": "t1", "elapsed": 0.2},
        {"id": "p3", "kind": "tool", "text": "", "toolID": "t2", "elapsed": 3.1},
        {"id": "p4", "kind": "tool", "text": "", "toolID": "t3"},
        {"id": "p5", "kind": "tool", "text": "", "toolID": "t4", "elapsed": 1.4},
        {"id": "p6", "kind": "answer", "text": "The failing test came from an off-by-one in `mean`. I fixed it and the suite passes now."}
    ]});
    if let serde_json::Value::Object(o) = extra {
        a.extra.extend(o)
    }
    let id = a.id.clone();
    s.expanded.insert(format!("open:{id}-p2"));
    s.expanded.insert(format!("stats-{id}"));
    a.stats = Some(
        serde_json::json!({"decode_tps":32.44,"prefill_tps":348.97,"ttft_seconds":19.659,
        "elapsed_seconds":33.412,"prompt_tokens":22157,"generated_tokens":308,
        "cached_prompt_tokens":13312,"evaluated_prompt_tokens":8845,
        "first_prompt_tokens":7096,"first_cached_tokens":0,"agent_timing":"client"}),
    );
}
fn scene_agent_transcript_light(s: &mut State) {
    scene_agent_transcript(s);
    s.theme = Theme::Light;
    s.dark = false;
    crate::i18n::set_french(false)
}
fn scene_streaming(s: &mut State) {
    demo_workspace(s);
    s.draft = TextEdit::new("Write the summary for the team.");
    s.engine = EngineState::Loading(s.ws.model.clone().unwrap());
    s.send(&mut Tx::default());
    let a = s.active.clone().unwrap();
    s.apply(Event::Delta {
        request_id: a.request_id.clone(),
        phase: Phase::Thinking,
        text: "The team wants the decision first. ".into(),
    });
    let cut = DEMO_ANSWER
        .char_indices()
        .nth(700)
        .map_or(DEMO_ANSWER.len(), |(i, _)| i);
    s.apply(Event::Delta {
        request_id: a.request_id,
        phase: Phase::Answer,
        text: DEMO_ANSWER[..cut].into(),
    });
}
fn scene_long(s: &mut State) {
    demo_workspace(s);
    let c = &mut s.ws.conversations[0];
    let (q, a) = (c.messages[0].clone(), c.messages[1].clone());
    c.messages = (0..200)
        .map(|i| {
            let mut m = if i % 2 == 0 { q.clone() } else { a.clone() };
            m.id = store::uuid();
            m
        })
        .collect();
}
fn scene_light(s: &mut State) {
    scene_chat(s);
    s.theme = Theme::Light;
    s.dark = false
}
fn scene_light_home(s: &mut State) {
    scene_home(s);
    s.theme = Theme::Light;
    s.dark = false
}
fn scene_aurora(s: &mut State) {
    scene_chat(s);
    s.set_style(prefs::Style::Aurora)
}
fn scene_graphite_home(s: &mut State) {
    scene_home(s);
    s.set_style(prefs::Style::Graphite)
}
fn scene_aurora_ascii(s: &mut State) {
    scene_chat(s);
    s.set_style(prefs::Style::AuroraAscii)
}
fn scene_settings(s: &mut State) {
    scene_chat(s);
    s.page = Page::Settings
}
fn scene_settings_tab(s: &mut State, tab: settings::Tab) {
    scene_settings(s);
    s.settings.tab = tab
}
fn scene_settings_appearance(s: &mut State) {
    scene_settings_tab(s, settings::Tab::Appearance)
}
fn scene_settings_models(s: &mut State) {
    scene_settings_tab(s, settings::Tab::Models)
}
fn scene_settings_conversations(s: &mut State) {
    scene_settings_tab(s, settings::Tab::Conversations);
    s.prefs.memories = true;
    for m in [
        "I code in Rust and Swift; answer in French.",
        "Prefer short answers with the command first.",
        "My Mac is an M5 Max with 128 GB.",
    ] {
        s.add_memory(m);
    }
    let second = s.memories()[1].id.clone();
    s.memory_edit.row = Some((
        second,
        TextEdit::new("Prefer short answers with the command first, then why."),
    ));
}
fn scene_settings_connections(s: &mut State) {
    scene_settings_tab(s, settings::Tab::Connections);
    s.prefs.mcp = true;
    (s.mcp.servers, s.mcp.tools) = (2, 7);
    s.mcp
        .errors
        .insert("github".into(), "spawn failed: npx not found".into());
}
/// `MCPManagerView` on a scene's own `mcp.json` (in the temporary folder, never the user's).
fn scene_mcp(s: &mut State) {
    demo_workspace(s);
    let dir = std::env::temp_dir().join(format!("mlxl3-rune-scene-mcp-{}", std::process::id()));
    let path = dir.join("mcp.json");
    let _ = std::fs::remove_file(&path);
    let _ = mcp::ensure_exa(&path);
    let _ = mcp::save_server(
        "github",
        Some(
            r#"{"command":"npx","args":["-y","@modelcontextprotocol/server-github"],"env":{"GITHUB_TOKEN":"…"},"enabled":true}"#,
        ),
        &path,
    );
    let _ = mcp::save_server(
        "filesystem",
        Some(
            r#"{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","~/Documents"],"enabled":false}"#,
        ),
        &path,
    );
    s.mcp.path = Some(path);
    s.mcp_open();
    s.mcp_select("github");
    s.mcp.catalog = vec![
        mcp::Tool {
            name: "web_search_exa".into(),
            description: Some("Search the web with Exa.".into()),
        },
        mcp::Tool {
            name: "create_issue".into(),
            description: Some("Open an issue in a GitHub repository.".into()),
        },
    ];
}
fn scene_mcp_light_en(s: &mut State) {
    scene_mcp(s);
    s.theme = Theme::Light;
    s.dark = false;
    crate::i18n::set_french(false);
    s.mcp_new();
    s.mcp.advanced = true
}
/// « Mémoriser » over a conversation.
fn scene_remember(s: &mut State) {
    demo_workspace(s);
    s.prefs.memories = true;
    let text_ = s.ws.conversations[0].messages[0].content.clone();
    s.remember_open(&text_);
}
fn scene_settings_privacy(s: &mut State) {
    scene_settings_tab(s, settings::Tab::Privacy)
}
fn scene_settings_updates(s: &mut State) {
    scene_settings_tab(s, settings::Tab::Updates)
}
fn demo_release(tag: &str, asset: &str) -> updater::Release {
    updater::Release { version: tag.trim_start_matches("engine-").trim_start_matches('v').into(), tag: tag.into(), title: format!("Trellis {tag}"),
        notes: "## What's new\n- Faster prefill on long prompts\n- Fix: the menu bar shows the last decode speed".into(),
        page_url: format!("https://github.com/0xZKnw/trellis/releases/tag/{tag}"),
        asset: updater::Asset { name: asset.into(), download_url: String::new(), size: 412_000_000, digest: None } }
}
/// A verified DMG waiting for Restart and install; the engine is current. The sidebar shows its badge.
fn scene_settings_updates_ready(s: &mut State) {
    scene_settings_updates(s);
    let r = demo_release("v2.5.21", "MLXL3-Desktop-v2.5.21-b14-Apple-Silicon.dmg");
    s.updates.latest = Some(r.clone());
    s.updates.state = updater::Phase::Ready(r, "/tmp/x.dmg".into());
    s.updates.engine_state = updater::Phase::UpToDate {
        checked_at: "14:32".into(),
    };
    s.updates.engine_version = "2.5.20".into();
}
fn scene_settings_updates_downloading(s: &mut State) {
    scene_settings_updates(s);
    let r = demo_release("v2.5.21", "MLXL3-Desktop-v2.5.21-b14-Apple-Silicon.dmg");
    s.updates.latest = Some(r.clone());
    s.updates.state = updater::Phase::Downloading(r);
    s.updates.progress = Some(updater::Progress {
        completed: 173_000_000,
        total: 412_000_000,
        verifying: false,
        rate: Some(38_500_000.0),
    });
    let e = demo_release("engine-v2.6.0", "MLXL3-Engine-v2.6.0-arm64.tar.gz");
    s.updates.engine_release = Some(e.clone());
    s.updates.engine_state = updater::Phase::Downloading(e);
    s.updates.engine_progress = Some(updater::Progress {
        completed: 0,
        total: 96_000_000,
        verifying: true,
        rate: None,
    });
}
/// The installer's failure record of the last attempt, and a GitHub error on this check.
fn scene_settings_updates_failed(s: &mut State) {
    scene_settings_updates(s);
    s.updates.failure = updater::InstallFailure::from_record("2.5.21 14 22");
    s.updates.state = updater::Phase::Failed(updater::Error::ReleaseLookupFailed.message());
    s.updates.engine_state = updater::Phase::Failed(updater::Error::ReleaseLookupFailed.message());
}
/// The chat with a verified update waiting: the sidebar's badge.
fn scene_update_badge(s: &mut State) {
    scene_chat(s);
    let r = demo_release("v2.5.21", "MLXL3-Desktop-v2.5.21-b14-Apple-Silicon.dmg");
    s.updates.latest = Some(r.clone());
    s.updates.state = updater::Phase::Ready(r, "/tmp/x.dmg".into());
}
fn scene_models_link(s: &mut State) {
    scene_models_detail(s);
    s.lib.linked_repo = s.lib.detail.as_ref().map(|d| d.id.clone());
}
/// The reading settings away from their defaults: serif 18 pt, wide, spacious, tinted rose bubbles.
fn scene_reading(s: &mut State) {
    scene_chat(s);
    s.prefs.font = prefs::MessageFont::Serif;
    s.prefs.text_size = 18.0;
    s.prefs.reading_width = prefs::ReadingWidth::Wide;
    s.prefs.density = prefs::Density::Spacious;
    s.prefs.bubbles = prefs::Bubbles::Tinted;
    s.prefs.accent = prefs::Accent::Rose;
    s.prefs.sidebar_width = prefs::SidebarWidth::Compact;
}
fn scene_display(s: &mut State) {
    scene_chat(s);
    s.display_open = true
}
/// A project with instructions, a profile and documents, on the Projects page (no file is read).
fn scene_projects_with(s: &mut State, tab: usize) {
    scene_chat(s);
    let id = "8F1A2C3D-0000-4000-8000-00000000A001".to_string();
    s.ws.extra.insert("profiles".into(), serde_json::json!([{"id": "8F1A2C3D-0000-4000-8000-00000000B001", "name": "Précis", "model": "Qwen3.6-35B-A3B-EXL3", "systemPrompt": "", "temperature": 0.3,
        "topK": 20, "repetitionPenalty": 1.0, "contextLength": 32768, "responseSchema": ""}]));
    s.ws.extra.insert("projects".into(), serde_json::json!([{"id": id, "name": "Thèse", "instructions": "Réponds en français et cite les documents.", "profileID": "8F1A2C3D-0000-4000-8000-00000000B001", "allowedTools": []},
        {"id": "8F1A2C3D-0000-4000-8000-00000000A002", "name": "Site web", "instructions": "", "allowedTools": []}]));
    s.ws.extra.insert("documents".into(), serde_json::Value::Array(["chapitre-1.pdf", "notes-terrain.md", "bibliographie.txt"].iter().enumerate().map(|(i, n)| documents::Document {
        id: format!("8F1A2C3D-0000-4000-8000-00000000C00{i}"), project: id.clone(), file_name: n.to_string(), original_path: format!("/demo/{n}"),
        text: "[Page 1]\nLes aurores boréales apparaissent quand le vent solaire rencontre la magnétosphère.\n".into() }.to_json()).collect()));
    s.project = Some(id);
    s.page = Page::Projects;
    s.projects_page.tab = tab;
    s.sync_project_fields();
}
fn scene_projects(s: &mut State) {
    scene_projects_with(s, 0)
}
fn scene_math(s: &mut State) {
    scene_chat(s);
    s.ws.conversations[0].messages[1].content = "La somme vaut $\\sum_{k=1}^{n} k = \\frac{n(n+1)}{2}$, et le prix reste $5 ou $6.\n\nL'intégrale de Gauss :\n\n$$\n\\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2}\n$$\n\nEt \\(\\sqrt{a^2 + b^2}\\) en ligne ; `echo $HOME` reste du code.".into();
}
fn scene_projects_documents(s: &mut State) {
    scene_projects_with(s, 1);
    s.projects_page.query = TextEdit::new("aurores vent")
}
fn scene_projects_profiles(s: &mut State) {
    scene_projects_with(s, 2)
}
fn demo_rows() -> Vec<accel::Row> {
    [
        (0, 61.2, 0, 0),
        (1, 84.9, 118, 160),
        (2, 92.4, 171, 260),
        (3, 88.1, 196, 330),
    ]
    .into_iter()
    .map(|(depth, tps, accepted, proposed)| accel::Row {
        depth,
        decode_tps: tps,
        decode_tokens: 256,
        decode_seconds: 256.0 / tps,
        accepted_tokens: accepted,
        proposed_tokens: proposed,
        eligible: true,
        reason: None,
        token_hashes: vec!["a1".into(), "b2".into()],
        near_ties: None,
        sampled: None,
    })
    .collect()
}
fn scene_accel(s: &mut State) {
    scene_chat(s);
    s.accel.mtp_head_path = "/heads/qwen3.6-35b-mtp".into();
    s.accel.mtp_enabled = true;
    s.accel.mtp_remembered = true;
    s.accel.mtp_active = Some(true);
    s.accel.mtp_depth = 2;
    s.accel.mtp_rows = demo_rows();
    s.accel.mtp_tuned_at = Some(786_000_000.0);
    s.accel.advanced_mtp = true;
    s.accel.open = Some(accel::Popover::Mtp);
}
fn scene_accel_light_en(s: &mut State) {
    scene_accel(s);
    s.theme = Theme::Light;
    s.dark = false;
    s.set_french(false);
    s.accel.mtp_error = Some("Head shape mismatch".into())
}
fn scene_tune(s: &mut State) {
    scene_inspector(s);
    s.accel.mtp_head_path = "/heads/qwen3.6-35b-mtp".into();
    s.accel.mtp_enabled = true;
    s.accel.mtp_remembered = true;
    s.demo_tune(false, false);
}
fn scene_tune_popover(s: &mut State) {
    scene_accel(s);
    s.accel.mtp_rows.clear();
    s.accel.mtp_tuned_at = None;
    s.accel.advanced_mtp = false
}
fn scene_accel_dflash(s: &mut State) {
    scene_chat(s);
    s.accel.dflash_downloading = true;
    s.accel.dflash_stage = Some(accel::Stage::Download);
    s.accel.dflash_progress = (1.4e9, 3.2e9);
    s.accel.open = Some(accel::Popover::DFlash);
}
fn scene_accel_inspector(s: &mut State) {
    scene_inspector(s);
    s.accel.mtp_head_path = "/heads/qwen3.6-35b-mtp".into();
    s.accel.mtp_enabled = true;
    s.accel.mtp_remembered = true;
    s.accel.mtp_active = Some(true);
    s.accel.dflash_error = Some("Impossible de préparer le draft DFlash2 : offline".into());
    s.accel.caps.mtp_sampling_supported = None;
}
fn scene_minimal_home(s: &mut State) {
    scene_home(s);
    s.set_style(prefs::Style::Minimal)
}
/// The Models page with demo data only: no command runs (`dry_run`) and nothing is scanned.
fn scene_models(s: &mut State) {
    scene_chat(s);
    s.models.push(LocalModel {
        name: "LFM3-1.7B-EXL3-8bpw".into(),
        path: "/demo/LFM3-1.7B-EXL3-8bpw".into(),
        model_type: "lfm3".into(),
        bits: Some(8.0),
        size_bytes: 1_840_000_000,
        size: "1.8 GB".into(),
        modules: 16,
        ..s.models[0].clone()
    });
    s.models.push(LocalModel {
        name: "d1-2B-EXL3-8bpw".into(),
        path: "/demo/d1-2B-EXL3-8bpw".into(),
        model_type: "lfm3_vl".into(),
        bits: Some(8.0),
        size_bytes: 2_310_000_000,
        size: "2.3 GB".into(),
        modules: 16,
        ..s.models[0].clone()
    });
    s.lib.decision_paths.insert("/demo/d1-2B-EXL3-8bpw".into());
    s.lib.pending = vec![models::PendingDownload {
        id: "p1".into(),
        repo: "Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw".into(),
        size_bytes: 14_200_000_000,
        retained_bytes: 6_480_000_000,
    }];
    s.page = Page::Models;
}
/// The Server page with the demo model loaded: nothing runs.
fn scene_server(s: &mut State) {
    scene_chat(s);
    s.page = Page::Server;
    s.mode = Page::Server
}
fn scene_server_online(s: &mut State) {
    scene_server(s);
    // The served model left the chat engine (`startServer` ejects it).
    s.engine = EngineState::Idle;
    s.serve.network = true;
    s.serve.context = TextEdit::new("32768");
    s.serve.server = server::LocalServer::demo(
        8000,
        "6F1C2A9E-4B7D-4E21-9A3C-5D8E7F102B44",
        "Trellis serve: Qwen3.6-35B-A3B-EXL3-4bpw, context 32768\n{\"type\":\"ready\",\"port\":8000}\n",
    );
    s.serve.server.which = server::Which::Chat;
    s.serve.show_log = true;
}
fn scene_server_error(s: &mut State) {
    scene_server(s);
    s.serve.port = TextEdit::new("80");
    s.serve.server.error = Some("Le serveur s’est arrêté avant d’être prêt (3).".into());
}
/// The Images page with Turbo installed; demo scenes look nothing up on disk.
fn scene_images(s: &mut State) {
    scene_chat(s);
    s.image.supported = true;
    s.image.looked_up = Some(image::Variant::Turbo);
    s.image.history_shown = true;
    s.image.availability = image::Availability::Installed("/Users/demo/Library/Application Support/io.mlxl3.desktop/ImageModels/Qwen-Image-2.1-Turbo-EXL3-4bit".into());
    s.image.set_seed(1_234_567);
    s.image.prompt =
        TextEdit::new("A blue ceramic teapot on a linen tablecloth, soft morning light");
    s.open_images();
}
fn scene_images_running(s: &mut State) {
    scene_images(s);
    s.image.running = true;
    s.image.status = "Étape 3 sur 8".into();
}
fn scene_images_base(s: &mut State) {
    scene_images(s);
    s.image.variant = image::Variant::Base;
    s.image.looked_up = Some(image::Variant::Base);
    s.image.base_steps = 24;
    s.image.availability = image::Availability::Downloading {
        completed: 3_412_000_000,
        total: 12_874_000_000,
    };
}
fn scene_images_edit(s: &mut State) {
    scene_images(s);
    s.image.reference = Some(image::Reference {
        name: "teapot-photo.jpg".into(),
        png: include_bytes!("../../../docs/images/studio-image21-m5.png").to_vec(),
    });
    s.image.prompt = TextEdit::new("Make the teapot green");
    s.image.error = Some("Le moteur image a dépassé le délai.".into());
}
fn scene_images_history(s: &mut State) {
    scene_images(s);
    s.image.tab = image::Tab::History;
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/images/studio-image21-m5.png");
    let prompts = [
        Some("A blue ceramic teapot on a linen tablecloth, soft morning light"),
        Some("Make the teapot green"),
        None,
        Some("Isometric diagram of a Mac mini cluster, pastel colours"),
        Some("Watercolour fox in a snowy forest"),
    ];
    s.image.history = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| image::Record {
            file: file.clone(),
            created_at: 786_700_000.0 - i as f64 * 90_000.0,
            prompt: p.map(String::from),
            model_name: p.map(|_| "Qwen-Image-2.1-Turbo-EXL3-4bit".into()),
            variant: p.map(|_| image::Variant::Turbo),
            width: 1024,
            height: 1024,
            steps: p.map(|_| 8),
            seed: Some(1_000 + i as u32),
            is_edit: i == 1,
        })
        .collect();
}
fn scene_images_detail(s: &mut State) {
    scene_images_history(s);
    s.image.selected = s.image.history.first().map(|r| r.file.clone());
}
fn scene_images_light_en(s: &mut State) {
    scene_images(s);
    s.theme = Theme::Light;
    s.dark = false;
    s.set_french(false)
}
/// A teapot drawn in SVG, as the model would write one.
const DEMO_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><defs><linearGradient id="b" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3b5fc4"/><stop offset="1" stop-color="#1d2f73"/></linearGradient></defs><rect width="256" height="256" fill="#f3ece4"/><rect y="176" width="256" height="80" fill="#e8c9b8"/><ellipse cx="128" cy="200" rx="70" ry="10" fill="#c9a593"/><path d="M78 120 Q70 196 128 200 Q186 196 178 120 Z" fill="url(#b)"/><path d="M178 132 Q214 120 206 92 L198 96 Q204 116 176 124 Z" fill="#2a438f"/><path d="M80 136 Q52 140 40 108 L48 104 Q58 128 82 126 Z" fill="#2a438f"/><ellipse cx="128" cy="118" rx="52" ry="12" fill="#30509f"/><circle cx="128" cy="100" r="8" fill="#30509f"/></svg>"##;
fn scene_svg(s: &mut State) {
    scene_images(s);
    s.image.tab = image::Tab::Svg;
    s.svg.demo = true;
    s.svg.availability = svg::Availability::Installed("/Users/demo/Library/Application Support/io.mlxl3.desktop/ImageModels/Unlimited-SVG-EXL3-8bpw".into());
    s.svg.source = Some(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/images/studio-image21-m5.png"),
    );
}
fn scene_svg_empty(s: &mut State) {
    scene_svg(s);
    s.svg.source = None;
    s.svg.availability = svg::Availability::Missing
}
fn scene_svg_running(s: &mut State) {
    scene_svg(s);
    s.svg.running = true;
    s.svg.status = "Écriture du SVG…".into();
    s.svg.generated_tokens = 416;
    s.svg.live_text = DEMO_SVG[..DEMO_SVG.find("<rect").unwrap()].to_string();
}
fn scene_svg_drawing(s: &mut State) {
    scene_svg_running(s);
    s.svg.generated_tokens = 1_184;
    let text = DEMO_SVG[..DEMO_SVG.find("<ellipse cx=\"128\" cy=\"118\"").unwrap()].to_string();
    s.svg.live_preview = svg::drawn(&svg::renderable(&text).unwrap());
    s.svg.live_text = text;
}
fn scene_svg_result(s: &mut State) {
    scene_svg(s);
    let source = s.svg.source.clone().unwrap();
    s.svg.result = Some(svg::Vectorization {
        svg: DEMO_SVG.into(),
        complete: true,
        repeated: false,
        tokens: 1_412,
        seconds: 21.7,
        decode_seconds: 19.4,
        source,
    });
    s.svg.result_preview = Some(svg::drawn(DEMO_SVG));
    s.svg.generated_tokens = 1_412;
}
fn scene_svg_code(s: &mut State) {
    scene_svg_result(s);
    s.svg.shows_code = true
}
fn scene_svg_download(s: &mut State) {
    scene_svg(s);
    s.svg.availability = svg::Availability::Downloading(1_204_000_000, svg::total_bytes())
}
fn scene_svg_error(s: &mut State) {
    scene_svg(s);
    s.svg.style = svg::Style::Photo;
    s.svg.availability = svg::Availability::Failed(
        "La somme de contrôle de model.safetensors ne correspond pas.".into(),
    );
    s.svg.error = Some("Le modèle n’a pas produit de SVG.".into());
}
/// The composer's demo attachments: a PDF's text, a transcript, a picture (one of the repo's
/// screenshots, read as bytes), never an import.
fn demo_attachments() -> Vec<attachment::ChatAttachment> {
    let picture = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/images/studio-agent-conversation.png"),
    )
    .unwrap_or_default();
    vec![
        attachment::ChatAttachment::new(
            "Rapport trimestriel Q3.pdf",
            "[Page 1]\nRésultats du troisième trimestre\n\nLe débit de décodage moyen passe de 54 à 61 tok/s sur le M5.\n\n[Page 2]\nPrefill : 1 840 tok/s à 8k de contexte.",
            182_441,
            None,
        ),
        attachment::ChatAttachment::new(
            "réunion produit.m4a",
            "[00:00] Bonjour à tous.\n[00:04] On commence par le portage Rune.",
            1_204_224,
            None,
        ),
        attachment::ChatAttachment::new(
            "studio-agent-conversation.png",
            "",
            picture.len() as i64,
            Some(attachment::ChatImage {
                mime_type: "image/png".into(),
                data: picture,
            }),
        ),
    ]
}
fn demo_vision(s: &mut State) {
    if let Some(m) = s.models.first_mut() {
        m.model_type = "lfm3_vl".into()
    }
    if let EngineState::Ready { info, .. } = &mut s.engine {
        info.images_supported = true
    }
}
fn scene_attachments(s: &mut State) {
    scene_chat(s);
    demo_vision(s);
    let list = demo_attachments();
    let key = s.draft_key();
    s.attach.drafts.insert(key.clone(), list);
    s.attach.errors.insert(
        key,
        i18n::ls(
            format!(
                "budget.xlsx: {}",
                attachment::ImportError::Unsupported.message()
            ),
            format!(
                "budget.xlsx: {}",
                attachment::ImportError::Unsupported.message()
            ),
        ),
    );
    s.draft = TextEdit::new("Résume ces documents pour l’équipe.");
}
fn scene_attachments_importing(s: &mut State) {
    scene_chat(s);
    let list = demo_attachments().into_iter().take(1).collect();
    let key = s.draft_key();
    s.attach.drafts.insert(key.clone(), list);
    s.attach.demo_import(key, true);
}
fn scene_attachments_sent(s: &mut State) {
    scene_chat(s);
    demo_vision(s);
    let list = demo_attachments();
    let c = &mut s.ws.conversations[0];
    let mut q = Message::new("user", "Que montre cette capture, et que dit le rapport ?");
    q.extra.insert(
        "attachments".into(),
        serde_json::Value::Array(
            list.iter()
                .map(attachment::ChatAttachment::to_json)
                .collect(),
        ),
    );
    c.messages.push(q);
    c.messages.push(Message::new("assistant", "La capture montre une conversation de l’Agent ; le rapport annonce 61 tok/s en décodage sur le M5."));
    s.revision += 1;
}
fn scene_attachment_preview(s: &mut State) {
    scene_attachments(s);
    s.attach.preview = s.pending_attachments().first().map(|a| a.id.clone());
}
fn scene_attachments_dictation(s: &mut State) {
    scene_chat(s);
    s.voice.demo = true;
    s.start_dictation();
    s.dictation_receive(speech::Heard {
        token: s.voice_token(),
        kind: 2,
        text: "fr".into(),
    });
    s.dictation_receive(speech::Heard {
        token: s.voice_token(),
        kind: 0,
        text: "Bonjour, peux-tu résumer".into(),
    });
}
fn scene_studio(s: &mut State) {
    scene_chat(s);
    agent_studio::demo(s, agent_studio::Tab::Code)
}
fn scene_studio_history(s: &mut State) {
    scene_chat(s);
    agent_studio::demo(s, agent_studio::Tab::History)
}
fn scene_studio_diff(s: &mut State) {
    scene_chat(s);
    agent_studio::demo(s, agent_studio::Tab::Diff)
}
fn scene_studio_permissions(s: &mut State) {
    scene_studio(s);
    let st = s.studio.as_mut().unwrap();
    st.permissions_open = true;
    st.state.permissions.internet = true;
    st.state.permissions.internet_hosts = vec!["example.com".into(), "*.cdn.net".into()];
    st.hosts_draft = TextEdit::new("example.com, *.cdn.net");
}
fn scene_studio_confirm(s: &mut State) {
    scene_studio(s);
    s.studio.as_mut().unwrap().confirm = Some(agent_studio::Confirm::Edits)
}
fn scene_studio_empty(s: &mut State) {
    scene_chat(s);
    agent_studio::demo(s, agent_studio::Tab::Code);
    let st = s.studio.as_mut().unwrap();
    st.paths.clear();
    st.selected.clear();
    st.versions.clear();
    st.revision.clear();
    st.code.clear();
    st.saved_code.clear();
    st.file_exists = false;
}
/// Aperçu over a page the scene writes into a temporary folder (no history, no git).
fn scene_studio_preview(s: &mut State) {
    scene_studio(s);
    let root = std::env::temp_dir().join("mlxl3-rune-studio-preview");
    let page = "<!doctype html><html><head><link rel=stylesheet href=style.css></head><body><h1>Landing page</h1><p>Rendered by WebKit inside Rune.</p></body></html>";
    let _ = std::fs::create_dir_all(&root);
    let _ = std::fs::write(root.join("index.html"), page);
    let _ = std::fs::write(
        root.join("style.css"),
        "body{font:16px -apple-system;margin:40px;color:#222;background:#f5f1ea}h1{color:#383836}",
    );
    let st = s.studio.as_mut().unwrap();
    st.tab = agent_studio::Tab::Preview;
    st.selected = "index.html".into();
    st.saved_code = page.into();
    st.code = page.into();
    st.preview_key = Some(format!("{}/{}/{}", st.selected, st.revision, st.loading));
    st.preview_root = Some(root);
}
fn scene_studio_light_en(s: &mut State) {
    scene_studio_history(s);
    s.theme = Theme::Light;
    s.dark = false;
    s.set_french(false)
}
fn scene_attachments_light_en(s: &mut State) {
    scene_attachments(s);
    s.theme = Theme::Light;
    s.dark = false;
    s.set_french(false)
}
fn scene_svg_light_en(s: &mut State) {
    scene_svg_result(s);
    s.theme = Theme::Light;
    s.dark = false;
    s.set_french(false)
}
fn scene_server_light_en(s: &mut State) {
    scene_server_online(s);
    s.theme = Theme::Light;
    s.dark = false;
    s.set_french(false)
}
fn scene_decision_empty(s: &mut State) {
    scene_chat(s);
    s.page = Page::Decision;
    s.mode = Page::Decision
}
fn demo_decision(s: &mut State) {
    scene_decision_empty(s);
    s.decision.models = vec![
        decision::Entry {
            name: "d1-2B-EXL3-8bpw".into(),
            path: "/demo/d1-2B-EXL3-8bpw".into(),
            audio: false,
            custom: false,
        },
        decision::Entry {
            name: "d1-Omni-3B-EXL3-6bpw".into(),
            path: "/demo/d1-Omni-3B-EXL3-6bpw".into(),
            audio: true,
            custom: false,
        },
    ];
    s.decision.selected = Some("/demo/d1-2B-EXL3-8bpw".into());
    s.decision.engine = decision::Engine::Ready;
    s.decision.capabilities = Some(decision::Capabilities {
        model: "d1-2B-EXL3-8bpw".into(),
        images: true,
        audio: false,
        set_size: 64,
    });
    s.decision.draft = decision::Draft::example();
}
fn scene_decision(s: &mut State) {
    demo_decision(s);
    let line = br#"{"type":"result","id":1,"elapsed_ms":182.4,"result":{"answers":{"refund":{"type":"noul","noul":0.962},
        "team":{"type":"choice","choice":"billing","probabilities":{"billing":0.874,"shipping":0.109,"technical":0.017}},
        "urgency":{"type":"score","score":1.0,"confidence":0.58,"probabilities":{"0":0.21,"1":0.58,"2":0.21},"legend":{"0":"low","1":"medium","2":"high"}}},"usage":{"input_tokens":143}}}"#;
    s.decision.outcome = decision::parse(line).ok();
}
fn scene_decision_server(s: &mut State) {
    demo_decision(s);
    s.decision.engine = decision::Engine::Idle;
    s.decision.tab = decision::Tab::Server;
    s.decision.server = server::LocalServer::demo(
        8100,
        "8D1F3C0A-6E2B-4C55-9A7D-2F4B8E61C0D3",
        "decide-serve: loading d1-2B-EXL3-8bpw\nready on 127.0.0.1:8100\n",
    );
    s.decision.show_log = true;
}
fn scene_decision_light_en(s: &mut State) {
    scene_decision(s);
    s.theme = Theme::Light;
    s.dark = false;
    s.set_french(false)
}
fn demo_results() -> Vec<models::HubModel> {
    [
        ("turboderp/Qwen3.8-27B-exl3", 48_211, false),
        ("UnstableLlama/Qwen3.6-35B-A3B-exl3-2.49bpw", 12_904, false),
        ("0xzknw/LFM3-1.7B-EXL3-8bpw", 3_310, false),
        ("org/Gated-Model-EXL3-4bpw", 911, true),
    ]
    .into_iter()
    .map(|(id, downloads, gated)| models::HubModel {
        id: id.into(),
        downloads,
        likes: 0,
        gated,
    })
    .collect()
}
fn scene_models_hub(s: &mut State) {
    scene_models(s);
    s.lib.tab = models::Tab::Hub;
    s.lib.results = demo_results()
}
fn scene_models_detail(s: &mut State) {
    scene_models_hub(s);
    let preview = models::HubModelPreview {
        model_type: Some("lfm3".into()),
        architecture_supported: true,
        maximum_context: Some(131_072),
        kv_bytes_per_token: Some(49_152),
        recurrent_bytes: Some(4_194_304),
    };
    s.lib.detail = Some(models::HubDetails { id: "0xzknw/LFM3-1.7B-EXL3-8bpw".into(), revision: "19aa14c461813d7a5abc462bdf2af2d90f7b771f".into(),
        commit: "19aa14c461813d7a5abc462bdf2af2d90f7b771f".into(), branches: vec!["main".into()],
        variants: vec![models::HubVariant { id: String::new(), label: "8 bpw".into(), size_bytes: 1_840_000_000, preview: Some(preview) }],
        readme: "---\nlicense: other\n---\n# LFM3 1.7B EXL3\n\nAn **8 bpw** EXL3 build for Trellis.\n\n| Variant | Size |\n|---|---|\n| 8 bpw | 1.8 GB |\n\nSee the [original model](https://huggingface.co/LiquidAI) and [files](config.json).".into(),
        gated: false, downloads: 3_310, likes: 12 });
    s.lib.variant_id = String::new();
    s.lib.advice_open = true;
}
fn scene_models_downloads(s: &mut State) {
    scene_models(s);
    s.lib.downloading = Some("Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw".into());
    s.lib.last_repo = s.lib.downloading.clone();
    s.lib.status = models::DownloadStatus::Transferring;
    s.lib.progress = models::Progress::new(14_200_000_000.0);
    s.lib.progress.completed = 9_120_000_000.0;
    s.lib.progress.bytes_per_second = Some(84_300_000.0);
    s.lib.downloads_open = true;
}
fn scene_models_storage(s: &mut State) {
    scene_models(s);
    s.lib.tab = models::Tab::Storage;
    use storage::{Kind, demo_item};
    let items = vec![
        demo_item(
            "Qwen3.6-35B-A3B-EXL3-4bpw",
            "/demo/models/Qwen3.6-35B-A3B-EXL3-4bpw",
            Kind::ManagedModel,
            Some("Qwen3.6-35B-A3B-EXL3-4bpw"),
            None,
            (19_600_000_000, 0),
            &[],
        ),
        demo_item(
            "LFM3-1.7B-EXL3-8bpw",
            "/demo/models/LFM3-1.7B-EXL3-8bpw",
            Kind::ManagedModel,
            Some("LFM3-1.7B-EXL3-8bpw"),
            None,
            (1_840_000_000, 410_000_000),
            &["d1-2B-EXL3-8bpw"],
        ),
        demo_item(
            "d1-2B-EXL3-8bpw",
            "/Volumes/Models/d1-2B-EXL3-8bpw",
            Kind::ExternalModel,
            Some("d1-2B-EXL3-8bpw"),
            None,
            (2_310_000_000, 410_000_000),
            &["LFM3-1.7B-EXL3-8bpw"],
        ),
        demo_item(
            "Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw",
            "/demo/downloads/p1",
            Kind::PartialDownload,
            None,
            Some("p1"),
            (6_480_000_000, 0),
            &[],
        ),
        demo_item(
            "Cache Hugging Face",
            "/demo/hub",
            Kind::SharedCache,
            None,
            None,
            (912_000_000, 0),
            &[],
        ),
    ];
    let selected = items[1].id.clone();
    s.storage.inventory = Some(storage::Inventory {
        unregistered: Vec::new(),
        total_bytes: items.iter().map(|i| i.allocated_bytes).sum::<i64>() - 410_000_000,
        shared_bytes: 410_000_000,
        items,
    });
    s.storage.selected = Some(selected);
}
fn scene_models_removal(s: &mut State) {
    scene_models_storage(s);
    let item = s.storage.inventory.as_ref().unwrap().items[1].clone();
    s.storage.requested = Some(storage::Removal { item, files: true });
}
fn scene_models_light_en(s: &mut State) {
    scene_models(s);
    s.theme = Theme::Light;
    s.dark = false;
    s.set_french(false)
}
fn scene_passages(s: &mut State) {
    demo_workspace(s);
    s.quick_find = Some(TextEdit::new("memoire"));
    let c = &mut s.ws.conversations[0];
    c.messages[0].content = "Comment vérifier la mémoire disponible avant un chargement ?".into();
    c.messages[1].content = "La pression mémoire dépend aussi des autres applications.".into();
    s.ws.extra.insert("documents".into(),serde_json::json!([{"id":"demo","fileName":"Notes de test.md","text":"Budget mémoire du modèle et du contexte."}]));
}
fn scene_quick_find(s: &mut State) {
    scene_home(s);
    s.quick_find = Some(TextEdit::new(""));
}
fn scene_search(s: &mut State) {
    scene_chat(s);
    s.search = TextEdit::new("tuning")
}
fn scene_error(s: &mut State) {
    scene_chat(s);
    s.engine = EngineState::Failed(
        "Trellis runtime not found. Install Trellis Desktop or set MLXL3_EXECUTABLE.".into(),
    );
    s.ws.conversations[0].messages[1].error =
        Some("The Trellis engine stopped unexpectedly.".into());
}

/// A reply with an HTML block showing « Aperçu » (the page itself needs a window: white here).
fn scene_code_preview(s: &mut State) {
    demo_workspace(s);
    let source = "<!doctype html>\n<html>\n  <body>\n    <h1>Bonjour</h1>\n  </body>\n</html>";
    let c =
        s.ws.conversations
            .iter_mut()
            .find(|c| Some(&c.id) == s.selected.as_ref())
            .unwrap();
    let mut a = Message::new(
        "assistant",
        format!(
            "Voici une page :\n\n```html\n{source}\n```\n\nEt la même en code :\n\n```html\n{source}\n```"
        ),
    );
    a.id = "page-demo".into();
    c.messages
        .push(Message::new("user", "Une page HTML minimale ?"));
    c.messages.push(a);
    s.code_preview("code-page-demo-0", Some(source.into()));
}
fn scene_lab_sites(s: &mut State) {
    scene_lab_compare_done(s);
    let c = &mut s.lab.compare;
    for (i, run) in c.runs.iter_mut().enumerate() {
        run.phase = lab_compare::RunPhase::Complete;
        run.error = None;
        run.html_document = Some(format!("<!doctype html><h1>Site {}</h1>", i + 1));
    }
    s.html.sites = Some(html_page::Viewport::Desktop);
}
fn scene_code_fullscreen(s: &mut State) {
    scene_chat(s);
    s.fullscreen_code = Some((
        Some("rust".into()),
        "fn main() {\n    println!(\"Trellis\");\n}\n".into(),
    ));
}

/// The generation inspector over a task with a recorded context and a catalog model.
fn scene_inspector(s: &mut State) {
    scene_chat(s);
    s.models[0].path = "/m/Qwen3.6-35B-A3B-exl3-2.49bpw".into();
    s.reasoning_support = reasoning::Support::detect(
        "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>{% endif %}",
    );
    s.inspector = true;
    // A lighter model so the recommended limit fits this Mac's memory too.
    if let EngineState::Ready { info, .. } = &mut s.engine {
        info.resident_gb = Some(4.2)
    }
    let model = s.ws.model.clone().unwrap_or_default();
    if let Some(c) = s.conversation_mut(&s.selected.clone().unwrap_or_default()) {
        c.context_usage = Some(store::ContextUsage {
            used: 6214,
            limit: 32768,
            model,
        })
    }
}

/// The Lab over 30 days of demo replies (fixed day; nothing read or written).
fn scene_lab(s: &mut State) {
    demo_workspace(s);
    let today = 20_797; // 2026-12-10
    s.lab.today = Some(today);
    let models = [
        ("Qwen3.6-35B-A3B-exl3-2.49bpw", 2.49, 61.4),
        ("LFM2-24B-A2B-exl3-4bpw", 4.0, 118.2),
        ("Gemma-4-12B-exl3-6bpw", 6.0, 42.7),
    ];
    let mut samples = vec![];
    for i in 0..64i64 {
        let day = today - (i * 7 % 29);
        let (model, bits, speed) = models[(i % 3) as usize];
        let prompt = 600 + (i * 977) % 4200;
        let generated = 120 + (i * 331) % 900;
        let epoch = day * 86_400 + 9 * 3600 + i * 431;
        samples.push(serde_json::json!({"id": format!("C0000000-0000-0000-0000-{i:012}"), "date": store::iso8601(epoch), "localDay": day, "model": model,
            "modelPath": format!("/m/{model}"), "bits": bits, "mode": "agent", "runtime": "mlx · 2.5.20 · qwen35 · 9f2c1ab · mlx 0.30.1",
            "system": "Version 27.2 (Build 27C54)", "hardware": "Mac17,2 · Apple M5 Pro · 51539607552 B", "context": 32768, "temperature": 0.6, "topK": 20,
            "mtp": i % 3 == 0, "dflash": false, "stats": {"ttft_seconds": 0.18 + (i % 5) as f64 * 0.04, "end_to_end_ttft_seconds": 0.24 + (i % 7) as f64 * 0.05,
            "prefill_tps": 1500.0 + (i % 9) as f64 * 70.0, "decode_tps": speed + (i % 4) as f64 * 1.3, "prompt_tokens": prompt, "generated_tokens": generated,
            "cached_prompt_tokens": prompt / 2, "evaluated_prompt_tokens": prompt - prompt / 2, "elapsed_seconds": 6.2 + (i % 6) as f64,
            "mtp_blocks": if i % 3 == 0 { 40 } else { 0 }, "mtp_proposed_tokens": 120, "mtp_accepted_tokens": 87,
            "memory": {"native_metal_allocated_bytes": 19_840_000_000u64, "process_footprint_bytes": 21_120_000_000u64}}}));
    }
    s.ws.extra
        .insert("labSamples".into(), serde_json::Value::Array(samples));
    s.lab_restore();
    s.page = Page::Lab;
}
fn scene_lab_today(s: &mut State) {
    scene_lab(s);
    s.lab.period = lab_usage::Period::Today
}
fn scene_lab_empty(s: &mut State) {
    demo_workspace(s);
    s.lab.today = Some(20_797);
    s.lab_restore();
    s.page = Page::Lab
}
fn scene_lab_generations(s: &mut State) {
    scene_lab(s);
    s.lab.page = lab_view::LabPage::Generations;
    s.lab
        .expanded
        .insert("C0000000-0000-0000-0000-000000000000".into());
}
fn scene_lab_hardware(s: &mut State) {
    scene_lab(s);
    s.lab.page = lab_view::LabPage::Hardware
}
fn scene_lab_images(s: &mut State) {
    scene_lab(s);
    s.lab.page = lab_view::LabPage::Images;
    s.lab.images = Some(Ok(image_store::UsageSummary {
        base: (4, 31),
        turbo: (12, 88),
        unclassified: 2,
        history_unavailable: false,
    }));
}
fn scene_lab_light_en(s: &mut State) {
    scene_lab(s);
    s.prefs.french = false;
    i18n::set_french(false);
    s.theme = Theme::Light;
}
/// Quantization Studio: an inspected Qwen 3.5 source, Simple mode; nothing runs.
fn scene_quantize(s: &mut State) {
    scene_models(s);
    s.lib.tab = models::Tab::Quantize;
    let q = &mut s.quant;
    q.input = TextEdit::new("Qwen/Qwen3.5-9B");
    q.input_seen = q.input.text.clone();
    q.source = Some(quantize::Source {
        source: "Qwen/Qwen3.5-9B".into(),
        revision: "c0ffee1234567890abcdef".into(),
        fingerprint: "f".into(),
        model_type: "qwen3_5".into(),
        inference_supported: true,
        conversion_supported: true,
        reason: "Dense Qwen 3.5: every linear projection converts to EXL3.".into(),
        source_bytes: 18_400_000_000,
        parameters: 9_000_000_000,
        modules: (0..32).map(|i| format!("model.layers.{i}")).collect(),
        header_checked: false,
        tied_head: false,
    });
}
fn scene_quantize_expert(s: &mut State) {
    scene_quantize(s);
    s.quant.expert = true;
    s.quant.validate = true;
    s.quant.show_modules = true;
    s.quant.exclusions = TextEdit::new("model.layers.0\nmodel.layers.31");
}
fn scene_quantize_running(s: &mut State) {
    scene_quantize(s);
    let q = &mut s.quant;
    q.converting = true;
    q.progress = Some(0.42);
    q.phase = "Quantize · layer 14 of 32 · mlp.down_proj".into();
    q.logs = (0..14)
        .map(|i| format!("layer {i}: 7 projections, LDLQ 1024 rows, 0.{i:02} s\n"))
        .collect();
    q.show_log = true;
}
fn scene_quantize_done(s: &mut State) {
    scene_quantize(s);
    let q = &mut s.quant;
    q.output = Some("/demo/Qwen3.5-9B-EXL3-4.0bpw".into());
    q.progress = Some(1.0);
    q.phase = i18n::l(
        "Conversion EXL3 terminée et fichiers vérifiés",
        "EXL3 conversion complete; checkpoint files verified",
    )
    .into();
    q.quality = Some("PPL 7.4213 · Source 7.2981 · KL 0.012345 · 256 tokens".into());
    q.publish_repo = TextEdit::new("me/Qwen3.5-9B-EXL3-4.0bpw");
    q.published = Some("https://huggingface.co/me/Qwen3.5-9B-EXL3-4.0bpw".into());
}
fn scene_quantize_confirm(s: &mut State) {
    scene_quantize_done(s);
    s.quant.published = None;
    s.quant.token_saved = true;
    s.quant.confirm_publish = true;
}
fn scene_quantize_light_en(s: &mut State) {
    scene_quantize_expert(s);
    s.prefs.french = false;
    i18n::set_french(false);
    s.theme = Theme::Light;
}
/// The card alone, as the headless renderer draws it for the PNG (`MLXL3_BENCHMARK_CARD`).
fn scene_benchmark_card(s: &mut State) {
    scene_lab(s);
    let card = std::env::var("MLXL3_BENCHMARK_CARD")
        .ok()
        .and_then(|j| serde_json::from_str(&j).ok())
        .and_then(|v| benchmark::Card::from_json(&v))
        .unwrap_or_else(|| {
            benchmark::generation(&s.lab.samples[s.lab.samples.len() - 1], None, None)
        });
    s.lab.card_only = Some(card);
}
fn scene_lab_card(s: &mut State) {
    scene_lab_generations(s);
    let last = s.lab.samples.len() - 1;
    s.lab_show_card(last);
    // The scene draws the PNG this executable renders headless, as the app does on open.
    let json = s
        .lab
        .card
        .as_ref()
        .map(|c| c.to_json().to_string())
        .unwrap_or_default();
    s.lab.card_png = Some(lab_view::render_card(&json));
}

fn compare_models(s: &mut State) {
    let m = |name: &str, kind: &str, bits: f64| -> engine::LocalModel {
        serde_json::from_value(serde_json::json!({"name": name, "path": format!("/demo/{name}"), "model_type": kind, "format": "EXL3", "bits": bits})).unwrap()
    };
    s.models = vec![
        m("Qwen3.6-35B-A3B-exl3-2.49bpw", "qwen3_5_moe", 2.49),
        m("LFM2-24B-A2B-exl3-4bpw", "lfm2_moe", 4.0),
        m("Gemma-4-12B-exl3-6bpw", "gemma4", 6.0),
    ];
}
/// Lab › Compare, its setup filled in (nothing runs).
fn scene_lab_compare(s: &mut State) {
    scene_lab(s);
    compare_models(s);
    s.lab.page = lab_view::LabPage::Compare;
    s.compare_sync_draft();
    s.lab.compare.draft.prompt = TextEdit::new(
        "Explique pourquoi la Lune présente toujours la même face à la Terre, en trois phrases.",
    );
    s.lab.compare.draft.budget = 512;
}
/// Lab › Compare after a comparison: one answer complete, the other still generating.
fn scene_lab_compare_runs(s: &mut State) {
    scene_lab_compare(s);
    use lab_compare::{Run, RunPhase, StopReason};
    let c = &mut s.lab.compare;
    c.prompt = c.draft.prompt.text.clone();
    c.budget = 512;
    let mut a = Run { model: s.models[0].clone(), target: None, phase: RunPhase::Complete, answer: "La Lune tourne sur elle-même en **27,3 jours**, exactement le temps d’une orbite.\n\nCette *rotation synchrone* vient des marées : la Terre a freiné la rotation lunaire jusqu’à l’accrocher à son orbite.\n\nOn voit donc toujours le même hémisphère, à la libration près (environ 59 %).".into(),
        first_text_seconds: Some(0.212), decode_tps: Some(63.4), total_seconds: Some(9.84), generated_tokens: Some(96), error: None, stop_reason: Some(StopReason::Eos),
        target_reduced_by_context: false, is_thinking: false, stats: Some(serde_json::json!({"decode_tps": 63.4, "generated_tokens": 96, "prompt_tokens": 31, "prefill_tps": 820.0, "ttft_seconds": 0.21})), engine_version: Some("2.5.20".into()), html_document: None };
    let mut b = a.clone();
    b.model = s.models[1].clone();
    (
        b.phase,
        b.answer,
        b.first_text_seconds,
        b.decode_tps,
        b.total_seconds,
        b.generated_tokens,
        b.stop_reason,
    ) = (
        RunPhase::Generating,
        "La Lune est en rotation synchrone : sa période de rotation".into(),
        Some(0.118),
        None,
        None,
        None,
        None,
    );
    a.target = None;
    c.runs = vec![a, b];
    c.running = true;
}
fn scene_lab_compare_done(s: &mut State) {
    scene_lab_compare_runs(s);
    use lab_compare::{RunPhase, StopReason};
    let c = &mut s.lab.compare;
    c.running = false;
    let b = &mut c.runs[1];
    (
        b.phase,
        b.stop_reason,
        b.decode_tps,
        b.total_seconds,
        b.generated_tokens,
    ) = (
        RunPhase::Failed,
        Some(StopReason::TimedOut),
        None,
        Some(300.4),
        None,
    );
    b.error = Some(
        i18n::l(
            "Le moteur a dépassé le délai de réponse.",
            "The engine timed out.",
        )
        .into(),
    );
}
fn scene_lab_compare_empty(s: &mut State) {
    scene_lab(s);
    s.models.clear();
    s.lab.page = lab_view::LabPage::Compare
}

#[cfg(test)]
fn open_history(path: PathBuf, import: bool) -> State {
    open_session(path, import, None)
}

fn open_session(path: PathBuf, import: bool, prefs: Option<defaults::Defaults>) -> State {
    let mut s = State::default();
    let (ws, warning) = store::open(&path, import);
    s.recovery = recovery::startup(&path, warning.is_some());
    s.system_prompt = TextEdit::new(ws.system_prompt.clone());
    s.ws = ws;
    s.lab_restore();
    s.restore_sampling();
    s.warning = warning;
    s.path = Some(path);
    // A durable in-flight reply marks an unclean shutdown. Reopen just that task
    // before restoring drafts, even if the last selected task was different.
    let interrupted =
        s.ws.conversations
            .iter()
            .filter(|c| {
                c.messages
                    .last()
                    .is_some_and(|m| m.was_streaming && !m.user())
            })
            .max_by_key(|c| c.last_activity())
            .map(|c| c.id.clone());
    if s.recovery.is_none() && s.warning.is_none() {
        s.selected = interrupted;
        if s.selected.is_none()
            && let Some(d) = &prefs
            && d.bool(prefs::key::RESUME_TASK) == Some(true)
        {
            s.selected =
                s.ws.selected
                    .take()
                    .filter(|id| s.ws.conversations.iter().any(|c| c.id == *id));
            s.inspector =
                s.selected.is_some() && d.bool(prefs::key::INSPECTOR_VISIBLE) == Some(true);
        }
    }
    s.ws.selected = s.selected.clone();
    s.project = s.conversation().and_then(|c| c.project_id.clone());
    s.restore_drafts();
    // The unified app keeps every conversation as an Agent task (`StudioModel.adopted`).
    for c in &mut s.ws.conversations {
        c.agent = Some(true);
        // Keep the partial answer. Never reissue a tool request on launch.
        for m in &mut c.messages {
            if m.was_streaming && !m.user() {
                m.was_streaming = false;
                m.extra
                    .insert("interrupted".into(), serde_json::Value::Bool(true));
            }
        }
    }
    let mut seen = HashSet::new();
    s.recent_folders = s
        .history()
        .iter()
        .filter_map(|&i| s.ws.conversations[i].agent_folder.clone())
        .filter(|f| seen.insert(f.clone()))
        .take(6)
        .collect();
    if let Some(d) = prefs {
        s.load_preferences(d);
    }
    s
}

fn initial() -> State {
    let path = store::default_path();
    let import =
        std::env::var_os("MLXL3_CONVERSATIONS_PATH").is_none() && path != store::app_history_path();
    let mut s = open_session(path, import, defaults::Defaults::app());
    s.autoload = std::env::var_os("MLXL3_RUNE_NO_AUTOLOAD").is_none();
    s.accel_launch();
    s
}

fn main() {
    editor::agent_screenshot_mode(&std::env::args().collect::<Vec<_>>());
    i18n::init_from_env();
    let spec = AppSpec {
        min_size: Some(window_frame::MIN_SIZE),
        poll: Some(poll),
        setup: Some(setup),
        on_key: Some(on_key),
        scenes: &[
            ("home", scene_home),
            ("activity", |s| {
                scene_estampe(s);
                activity::open(s);
            }),
            ("estampe", scene_estampe),
            ("estampe-qwen", scene_estampe_qwen),
            ("estampe-light", scene_estampe_light),
            ("estampe-first", scene_estampe_first),
            ("home-draft", scene_home_draft),
            ("first-launch", scene_first_launch),
            ("recommendations", scene_recommendations),
            ("chat", scene_chat),
            ("streaming", scene_streaming),
            ("long", scene_long),
            ("light", scene_light),
            ("light-home", scene_light_home),
            ("aurora-ascii", scene_aurora_ascii),
            ("aurora", scene_aurora),
            ("graphite-home", scene_graphite_home),
            ("inspector", scene_inspector),
            ("inspector-nano", |s| {
                scene_inspector(s);
                s.models[0].model_type = "mistral_large5".into();
                s.models[0].name = "NemoChonk-Nano-95B-A7B-Preview".into();
                s.models[0].bits = Some(2.045);
                s.ws.model = Some(s.models[0].name.clone());
                if let EngineState::Ready { model, .. } = &mut s.engine {
                    model.clone_from(&s.models[0].name);
                }
                s.refresh_reasoning();
                s.apply_preset("nano");
            }),
            ("settings", scene_settings),
            ("settings-appearance", scene_settings_appearance),
            ("settings-models", scene_settings_models),
            ("settings-conversations", scene_settings_conversations),
            ("settings-connections", scene_settings_connections),
            ("settings-privacy", scene_settings_privacy),
            ("settings-updates", scene_settings_updates),
            ("settings-updates-ready", scene_settings_updates_ready),
            (
                "settings-updates-downloading",
                scene_settings_updates_downloading,
            ),
            ("settings-updates-failed", scene_settings_updates_failed),
            ("models-link", scene_models_link),
            ("update-badge", scene_update_badge),
            ("models", scene_models),
            ("models-hub", scene_models_hub),
            ("models-detail", scene_models_detail),
            ("server", scene_server),
            ("server-online", scene_server_online),
            ("server-error", scene_server_error),
            ("server-light-en", scene_server_light_en),
            ("images", scene_images),
            ("images-running", scene_images_running),
            ("images-base", scene_images_base),
            ("images-edit", scene_images_edit),
            ("images-history", scene_images_history),
            ("images-detail", scene_images_detail),
            ("images-light-en", scene_images_light_en),
            ("svg", scene_svg),
            ("svg-empty", scene_svg_empty),
            ("svg-running", scene_svg_running),
            ("svg-drawing", scene_svg_drawing),
            ("svg-result", scene_svg_result),
            ("svg-code", scene_svg_code),
            ("svg-download", scene_svg_download),
            ("svg-error", scene_svg_error),
            ("svg-light-en", scene_svg_light_en),
            ("studio", scene_studio),
            ("studio-history", scene_studio_history),
            ("studio-diff", scene_studio_diff),
            ("studio-permissions", scene_studio_permissions),
            ("studio-confirm", scene_studio_confirm),
            ("studio-empty", scene_studio_empty),
            ("studio-light-en", scene_studio_light_en),
            ("studio-preview", scene_studio_preview),
            ("agent-transcript", scene_agent_transcript),
            ("agent-transcript-light", scene_agent_transcript_light),
            ("mcp", scene_mcp),
            ("mcp-light-en", scene_mcp_light_en),
            ("remember", scene_remember),
            ("lab", scene_lab),
            ("lab-today", scene_lab_today),
            ("lab-empty", scene_lab_empty),
            ("lab-generations", scene_lab_generations),
            ("lab-hardware", scene_lab_hardware),
            ("lab-images", scene_lab_images),
            ("lab-light-en", scene_lab_light_en),
            ("benchmark-card", scene_benchmark_card),
            ("lab-card", scene_lab_card),
            ("quantize", scene_quantize),
            ("quantize-expert", scene_quantize_expert),
            ("quantize-running", scene_quantize_running),
            ("quantize-done", scene_quantize_done),
            ("quantize-confirm", scene_quantize_confirm),
            ("quantize-light-en", scene_quantize_light_en),
            ("lab-compare", scene_lab_compare),
            ("lab-compare-runs", scene_lab_compare_runs),
            ("lab-compare-done", scene_lab_compare_done),
            ("lab-compare-empty", scene_lab_compare_empty),
            ("attachments", scene_attachments),
            ("attachments-importing", scene_attachments_importing),
            ("attachments-sent", scene_attachments_sent),
            ("attachment-preview", scene_attachment_preview),
            ("attachments-dictation", scene_attachments_dictation),
            ("attachments-light-en", scene_attachments_light_en),
            ("decision", scene_decision),
            ("decision-empty", scene_decision_empty),
            ("decision-server", scene_decision_server),
            ("decision-light-en", scene_decision_light_en),
            ("models-downloads", scene_models_downloads),
            ("models-storage", scene_models_storage),
            ("models-removal", scene_models_removal),
            ("models-light-en", scene_models_light_en),
            ("search", scene_search),
            ("quick-find", scene_quick_find),
            ("history-recovery", recovery::scene),
            ("search-passages", scene_passages),
            ("error", scene_error),
            ("code-fullscreen", scene_code_fullscreen),
            ("code-preview", scene_code_preview),
            ("lab-sites", scene_lab_sites),
            ("reading", scene_reading),
            ("display", scene_display),
            ("minimal-home", scene_minimal_home),
            ("accel", scene_accel),
            ("accel-light-en", scene_accel_light_en),
            ("tune", scene_tune),
            ("tune-popover", scene_tune_popover),
            ("accel-dflash", scene_accel_dflash),
            ("accel-inspector", scene_accel_inspector),
            ("projects", scene_projects),
            ("projects-documents", scene_projects_documents),
            ("projects-profiles", scene_projects_profiles),
            ("math", scene_math),
        ],
        fonts: &[
            include_bytes!("../../../apps/MLXL3Studio/Resources/Fonts/SchibstedGrotesk.ttf"),
            include_bytes!("../../../apps/MLXL3Studio/Resources/Fonts/OpenMono-Regular.ttf"),
            include_bytes!("../../../apps/MLXL3Studio/Resources/Fonts/SchibstedGrotesk-Italic.ttf"),
            include_bytes!("../../../apps/MLXL3Studio/Resources/Fonts/OpenMono-Medium.ttf"),
            include_bytes!("../../../apps/MLXL3Studio/Resources/Fonts/OpenMono-SemiBold.ttf"),
            include_bytes!("../../../apps/MLXL3Studio/Resources/Fonts/OpenMono-Bold.ttf"),
            include_bytes!("../../../apps/MLXL3Studio/Resources/Fonts/OpenMono-MediumItalic.ttf"),
            include_bytes!("../../../apps/MLXL3Studio/Resources/Fonts/OpenMono-BoldItalic.ttf"),
            include_bytes!("../../../apps/MLXL3Studio/Resources/Fonts/OpenMonoNerd-Regular.ttf"),
        ],
        families: ("Schibsted Grotesk", "OpenMono"),
        ..AppSpec::new("Trellis", (1180.0, 780.0), initial, view::view)
    };
    // Unsteered motion (the textures, a growing reply) at most 30 fps, as SwiftUI's Graphite
    // texture; input keeps the display's rate. (UI-RUNE-FIX F1: the environment variable is
    // for A/B runs only.)
    let ambient = std::env::var("MLXL3_RUNE_AMBIENT_FPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30.0);
    // Transparent: on the Graphite home the root has no fill and the native texture layer shows
    // through (UI-RUNE-FIX F5); everywhere else the root is opaque as before.
    let mut app = App::new(spec)
        .compositor(Aurora::default())
        .ambient_fps(ambient)
        .window_options(rune::WindowOptions::default().transparent(true))
        .on_open_url(|s: &mut State, url: &str, _: &mut Tx| s.handle_open_url(url))
        .on_quit(|s: &mut State, _: &mut Tx| s.will_terminate());
    // Only the main window participates. Tooling must keep its requested viewport.
    if !std::env::args_os().any(|arg| {
        matches!(
            arg.to_str(),
            Some("--scene" | "--snap" | "--size" | "--tree" | "--list-scenes")
        )
    }) {
        if let Some(frame) = defaults::Defaults::app()
            .as_ref()
            .and_then(window_frame::restore)
        {
            app = app.window_placement(frame);
        }
        let ready = app.handle();
        let screens = app.handle();
        app = app
            .on_ready(move |window| {
                let window = window.clone();
                ready.update(move |s, _| {
                    s.main_window = Some(window);
                    window_frame::fit(s.main_window.as_ref());
                });
            })
            .on_displays(move |_, _| {
                screens.update(|s, _| window_frame::fit(s.main_window.as_ref()));
            })
            .on_power(|s, event, _| s.power_changed(event))
            .on_placement(|state, frame, _| {
                if let Some(d) = &state.defaults {
                    window_frame::save(d, frame);
                }
                false
            });
    }
    for item in menus::items() {
        app = app.menu_item(item)
    }
    launcher::run(app);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready() -> State {
        let mut s = State::default();
        scene_chat(&mut s);
        s.new_chat();
        s
    }

    fn rid(s: &State) -> String {
        s.active.as_ref().unwrap().request_id.clone()
    }

    #[test]
    fn a_send_from_home_opens_a_conversation_and_streams_into_it() {
        let mut s = ready();
        let mut tx = Tx::default();
        let before = s.ws.conversations.len();
        s.draft = TextEdit::new("   ");
        s.send(&mut tx);
        assert!(
            !s.generating() && s.ws.conversations.len() == before,
            "a blank draft sends nothing"
        );
        s.draft = TextEdit::new("Explain EXL3\nin detail");
        s.send(&mut tx);
        assert_eq!(s.ws.conversations.len(), before + 1);
        let c = s.conversation().unwrap();
        assert_eq!(c.title, "Explain EXL3");
        assert_eq!(c.messages.len(), 2);
        assert!(s.draft.text.is_empty());
        // Ready but no bridge in tests: the send fails into the reply and the turn ends.
        assert!(!s.generating());
        let reply = &s.conversation().unwrap().messages[1];
        assert!(reply.error.is_some() && !reply.was_streaming);
    }

    #[test]
    fn deltas_fill_reasoning_then_answer_and_complete_keeps_the_stats() {
        let mut s = ready();
        s.engine = EngineState::Loading("m".into());
        s.draft = TextEdit::new("Hello");
        s.send(&mut Tx::default());
        assert!(s.pending_send, "a send during loading waits for ready");
        let r = rid(&s);
        s.apply(Event::Delta {
            request_id: r.clone(),
            phase: Phase::Thinking,
            text: "hmm ".into(),
        });
        s.apply(Event::Delta {
            request_id: "other".into(),
            phase: Phase::Answer,
            text: "LOST".into(),
        });
        s.clock = 2.5;
        s.apply(Event::Delta {
            request_id: r.clone(),
            phase: Phase::Answer,
            text: "Hi".into(),
        });
        s.apply(Event::Delta {
            request_id: r.clone(),
            phase: Phase::Answer,
            text: " there".into(),
        });
        let m = s.conversation().unwrap().messages[1].clone();
        assert_eq!(
            (m.thinking.as_str(), m.content.as_str()),
            ("hmm ", "Hi there"),
            "another request's text is ignored"
        );
        assert_eq!(s.thought_for.get(&m.id), Some(&2.5));
        s.apply(Event::Complete {
            request_id: r,
            stats: Some(serde_json::json!({"decode_tps": 50.0})),
            answer: Some("Hi there".into()),
            stop_reason: None,
            context_full: false,
        });
        let m = &s.conversation().unwrap().messages[1];
        assert!(!s.generating() && !m.was_streaming && m.stats.is_some() && m.error.is_none());
    }

    #[test]
    fn a_complete_reply_in_the_background_notifies_and_a_failed_or_full_one_does_not() {
        let posted = Arc::new(std::sync::Mutex::new(Vec::new()));
        let turn = |answer: &str, context_full: bool| {
            let mut s = ready();
            s.engine = EngineState::Loading("m".into());
            s.draft = TextEdit::new("Hello");
            s.send(&mut Tx::default());
            let r = rid(&s);
            s.accel.dry_run = false;
            s.inbox = Some(engine::Inbox::new(Arc::new(|| {})));
            s.prefs.notify = true;
            s.notifications.client = Some(notify::tests::fake(
                notify::Answer::Allowed(true),
                false,
                posted.clone(),
            ));
            s.apply(Event::Delta {
                request_id: r.clone(),
                phase: Phase::Answer,
                text: answer.into(),
            });
            s.apply(Event::Complete {
                request_id: r.clone(),
                stats: None,
                answer: Some(answer.into()),
                stop_reason: None,
                context_full,
            });
            r
        };
        let complete = turn("Hi", false);
        let full = turn("Hi", true);
        let empty = turn("", false);
        let start = std::time::Instant::now();
        while posted.lock().unwrap().is_empty() {
            assert!(start.elapsed().as_secs() < 5);
            std::thread::sleep(std::time::Duration::from_millis(5))
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(
            *posted.lock().unwrap(),
            vec![complete],
            "not {full} (context full) nor {empty} (empty)"
        );
    }

    #[test]
    fn stop_before_the_engine_runs_ends_the_turn_and_keeps_the_partial_text() {
        let mut s = ready();
        s.engine = EngineState::Loading("m".into());
        s.draft = TextEdit::new("Hello");
        s.send(&mut Tx::default());
        let r = rid(&s);
        s.apply(Event::Delta {
            request_id: r.clone(),
            phase: Phase::Answer,
            text: "partial".into(),
        });
        s.stop();
        assert!(!s.generating() && !s.pending_send);
        assert_eq!(s.conversation().unwrap().messages[1].content, "partial");
        s.apply(Event::Delta {
            request_id: r,
            phase: Phase::Answer,
            text: " late".into(),
        });
        assert_eq!(
            s.conversation().unwrap().messages[1].content,
            "partial",
            "late deltas after stop are dropped"
        );
    }

    #[test]
    fn an_engine_crash_marks_the_reply_and_the_engine() {
        let mut s = ready();
        s.engine = EngineState::Loading("m".into());
        s.draft = TextEdit::new("Hello");
        s.send(&mut Tx::default());
        s.apply(Event::Exited {
            pid: 0,
            message: Some("boom".into()),
        });
        assert_eq!(s.engine, EngineState::Failed("boom".into()));
        assert_eq!(
            s.conversation().unwrap().messages[1].error.as_deref(),
            Some("boom")
        );
        assert!(!s.generating());
    }

    #[test]
    fn the_request_holds_the_system_prompt_and_history_but_not_the_empty_reply() {
        let mut s = ready();
        s.ws.system_prompt = "Be brief.".into();
        s.engine = EngineState::Loading("m".into());
        s.draft = TextEdit::new("first");
        s.send(&mut Tx::default());
        let r = rid(&s);
        s.apply(Event::Complete {
            request_id: r,
            stats: None,
            answer: Some("one".into()),
            stop_reason: None,
            context_full: false,
        });
        s.draft = TextEdit::new("second");
        s.send(&mut Tx::default());
        assert_eq!(
            s.request_messages(),
            vec![
                ("system".into(), "Be brief.".into()),
                ("user".into(), "first".into()),
                ("assistant".into(), "one".into()),
                ("user".into(), "second".into())
            ]
        );
    }

    #[test]
    fn models_pick_the_saved_one_or_the_first_and_history_sorts_pinned_first() {
        let mut s = State::default();
        s.autoload = false;
        let m = |n: &str| LocalModel {
            name: n.into(),
            path: String::new(),
            model_type: String::new(),
            format: String::new(),
            bits: None,
            size_bytes: 0,
            size: String::new(),
            modules: 0,
            installation_id: None,
        };
        s.ws.model = Some("gone".into());
        s.apply(Event::Models(Ok(vec![m("a"), m("b")])));
        assert_eq!(s.ws.model.as_deref(), Some("a"));
        s.ws.model = Some("b".into());
        s.apply(Event::Models(Ok(vec![m("a"), m("b")])));
        assert_eq!(s.ws.model.as_deref(), Some("b"));
        scene_chat(&mut s);
        let order = s.history();
        assert_eq!(s.ws.conversations[order[0]].pinned, Some(true));
        s.search = TextEdit::new("TUNING");
        assert_eq!(s.history().len(), 1, "search ignores case");
        s.search = TextEdit::new("");
        s.pinned_only = true;
        assert_eq!(s.history().len(), 1);
    }

    #[test]
    fn agent_conversations_from_the_unified_app_are_listed() {
        let mut s = State::default();
        scene_chat(&mut s);
        for c in &mut s.ws.conversations {
            c.agent = Some(true)
        }
        assert_eq!(s.history().len(), s.ws.conversations.len());
        s.search = TextEdit::new("tuning");
        assert_eq!(s.history().len(), 1);
    }

    #[test]
    fn settings_back_and_escape_leave_the_page() {
        let mut s = State::default();
        scene_settings_privacy(&mut s);
        assert_eq!(
            (s.page, s.settings.tab),
            (Page::Settings, settings::Tab::Privacy)
        );
        assert_eq!(settings::sidebar_width(&s), 232.0);
        s.prefs.sidebar_width = prefs::SidebarWidth::Wide;
        assert_eq!(settings::sidebar_width(&s), 280.0);
    }

    #[test]
    fn the_sidebar_lists_the_projects_tasks_and_groups_them_by_folder() {
        let mut s = State::default();
        scene_chat(&mut s);
        let n = s.history().len();
        assert!(n > 2);
        // A project filter: only its tasks; none: the tasks without a project.
        let moved = s.ws.conversations[0].id.clone();
        s.ws.conversations[0].project_id = Some("P1".into());
        assert_eq!(s.history().len(), n - 1);
        s.project = Some("P1".into());
        assert_eq!(
            s.history()
                .iter()
                .map(|&i| s.ws.conversations[i].id.clone())
                .collect::<Vec<_>>(),
            vec![moved]
        );
        s.project = None;
        // Folders: a group per folder in sidebar order, the tasks without a folder last; two
        // folders with the same name show their parent.
        let ids: Vec<usize> = s.history();
        s.ws.conversations[ids[1]].agent_folder = Some("/a/app".into());
        s.ws.conversations[ids[2]].agent_folder = Some("/b/app".into());
        let groups = view::folder_groups(&s, &s.history());
        assert_eq!(
            groups.iter().map(|g| g.1.clone()).collect::<Vec<_>>(),
            vec!["a/app", "b/app", i18n::l("Sans dossier", "No folder")]
        );
        assert_eq!(groups.iter().map(|g| g.2.len()).sum::<usize>(), n - 1);
        assert_eq!(groups.last().unwrap().0, None);
    }

    #[test]
    fn a_folder_choice_goes_to_an_empty_task_or_starts_a_new_one() {
        let mut s = ready();
        // Home: the next task takes the folder, and keeps it once sent.
        s.work_in_folder(Some("/tmp/x".into()));
        assert_eq!(s.agent_folder(), Some("/tmp/x"));
        let mut tx = Tx::default();
        s.draft = TextEdit::new("Go");
        s.send(&mut tx);
        let id = s.selected.clone().unwrap();
        assert_eq!(
            s.conversation().unwrap().agent_folder.as_deref(),
            Some("/tmp/x")
        );
        // A task with messages keeps its folder: another choice opens a new task there.
        s.stop();
        s.work_in_folder(Some("/tmp/y".into()));
        assert!(s.selected.is_none());
        assert_eq!(s.agent_folder(), Some("/tmp/y"));
        assert_eq!(
            s.ws.conversations
                .iter()
                .find(|c| c.id == id)
                .unwrap()
                .agent_folder
                .as_deref(),
            Some("/tmp/x")
        );
        assert_eq!(
            s.recent_folders,
            vec!["/tmp/y".to_string(), "/tmp/x".to_string()]
        );
    }

    #[test]
    fn a_tasks_own_copy_sits_next_to_the_history_and_a_users_folder_is_used_as_is() {
        let root = std::env::temp_dir().join(format!("rune-ws-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut s = ready();
        assert_eq!(s.task_workspace(), None);
        s.path = Some(root.join("conversations.json"));
        let id = s.ws.conversations[0].id.clone();
        s.select(id.clone());
        let own = s.task_workspace().unwrap();
        assert_eq!(
            own,
            root.canonicalize()
                .unwrap()
                .join("agent-workspaces")
                .join(&id)
                .join("files")
        );
        s.ws.conversations[0].agent_folder = Some("/Users/someone/app".into());
        assert_eq!(
            s.task_workspace(),
            Some(PathBuf::from("/Users/someone/app"))
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_branch_copies_the_messages_up_to_its_point_and_keeps_the_original() {
        let mut s = ready();
        let id = s.ws.conversations[0].id.clone();
        s.select(id.clone());
        s.ws.conversations[0].project_id = Some("P".into());
        s.ws.conversations[0]
            .extra
            .insert("memoryIDs".into(), serde_json::json!(["M1"]));
        let before = s.ws.conversations[0].clone();
        let msgs: Vec<String> = before.messages.iter().map(|m| m.id.clone()).collect();
        assert!(msgs.len() >= 2);
        assert!(s.branch_at(&msgs[1], true));
        let branch = s.conversation().unwrap().clone();
        assert_ne!(branch.id, id);
        assert_eq!(
            branch
                .messages
                .iter()
                .map(|m| m.id.clone())
                .collect::<Vec<_>>(),
            msgs[..2].to_vec()
        );
        assert_eq!(branch.project_id.as_deref(), Some("P"));
        assert_eq!(
            branch.extra.get("parentConversationID"),
            Some(&serde_json::json!(id))
        );
        assert_eq!(
            branch.extra.get("memoryIDs"),
            Some(&serde_json::json!(["M1"]))
        );
        assert!(branch.title.ends_with(i18n::l(" · branche", " · branch")));
        assert_eq!(
            s.ws.conversations.iter().find(|c| c.id == id).unwrap(),
            &before
        );
        // Unknown message or a generation in flight: nothing happens.
        let n = s.ws.conversations.len();
        assert!(!s.branch_at("nope", true));
        assert_eq!(s.ws.conversations.len(), n);
    }

    #[test]
    fn edit_puts_the_question_back_and_regenerate_asks_it_again() {
        let mut s = ready();
        let id = s.ws.conversations[0].id.clone();
        s.select(id.clone());
        let c = s.conversation().unwrap().clone();
        let question = c.messages.iter().find(|m| m.user()).unwrap().clone();
        let reply = c
            .messages
            .iter()
            .skip_while(|m| m.id != question.id)
            .find(|m| !m.user())
            .unwrap()
            .clone();
        // Edit: a branch before the question, its text in the composer.
        assert!(s.edit_message(&question.id));
        let branch = s.conversation().unwrap();
        assert!(!branch.messages.iter().any(|m| m.id == question.id));
        assert_eq!(s.draft.text, question.content);
        // A reply cannot be edited.
        assert!(!s.edit_message(&reply.id));
        // Regenerate: from the original, a branch that sends the same question at once.
        s.select(id.clone());
        s.draft = TextEdit::new("");
        s.engine = EngineState::Loading("m".into());
        let mut tx = Tx::default();
        s.regenerate(&reply.id, &mut tx);
        let regenerated = s.conversation().unwrap();
        assert_ne!(regenerated.id, id);
        let last_user = regenerated
            .messages
            .iter()
            .rev()
            .find(|m| m.user())
            .unwrap();
        assert_eq!(last_user.content, question.content);
        assert!(s.generating() && s.pending_send);
        assert!(s.draft.text.is_empty());
    }

    #[test]
    fn the_stats_row_follows_the_app_and_needs_the_core_fields() {
        let full = serde_json::json!({"decode_tps": 61.44, "prefill_tps": 1840.2, "ttft_seconds": 0.2104, "prompt_tokens": 38,
            "generated_tokens": 5, "cached_prompt_tokens": 12, "evaluated_prompt_tokens": 36, "elapsed_seconds": 10.71,
            "mtp_accepted_tokens": 30, "mtp_proposed_tokens": 40, "memory": {"mlx_peak_bytes": 2_500_000_000u64}});
        let chips = view::stat_chips(&full).unwrap();
        let values: Vec<&str> = chips.iter().map(|c| c.0.as_str()).collect();
        assert_eq!(
            values,
            [
                "61.4 tok/s",
                "1840.2 tok/s",
                "210 ms",
                "10.7 s",
                "2.50 GB",
                "30/40",
                "12/48"
            ]
        );
        assert_eq!(chips[4].1, i18n::l("pic MLX", "MLX peak"));
        assert_eq!(chips[5].1, "MTP 75%");
        assert_eq!(chips[6].1, "cache 25.0%");
        // Disk size when no memory block; nothing at all without the core fields.
        let disk = serde_json::json!({"decode_tps": 1.0, "prefill_tps": 1.0, "ttft_seconds": 0.0, "prompt_tokens": 0, "generated_tokens": 0, "model_size_gb": 19.0});
        let chips = view::stat_chips(&disk).unwrap();
        assert_eq!(chips[3].0, "19.00 GB");
        assert_eq!(chips.len(), 4);
        let mut agent = full.clone();
        agent["first_prompt_tokens"] = serde_json::json!(34);
        agent["first_cached_tokens"] = serde_json::json!(0);
        let chips = view::stat_chips(&agent).unwrap();
        assert_eq!(chips[7].0, "0.0%");
        assert_eq!(chips[8].0, "85.7%");
        agent["cached_prompt_tokens"] = serde_json::json!(i64::MAX);
        assert_eq!(view::stat_chips(&agent).unwrap().len(), 6);
        assert!(view::stat_chips(&serde_json::json!({"decode_tps": 50.0})).is_none());
    }

    #[test]
    fn context_usage_follows_the_turn_and_the_stats_finalize_it() {
        let mut s = ready();
        assert_eq!(s.context_used(), None, "home has no task");
        s.new_task_in(None);
        if s.conversation().is_some() {
            assert_eq!(s.context_used(), Some(0), "an empty task uses nothing")
        }
        s.engine = EngineState::Loading("m".into());
        s.draft = TextEdit::new("Hello");
        s.send(&mut Tx::default());
        let r = rid(&s);
        let id = s.selected.clone().unwrap();
        s.apply(Event::ContextUsage {
            request_id: "other".into(),
            used: 99,
            limit: 100,
        });
        assert!(
            s.conversation().unwrap().context_usage.is_none(),
            "another request's usage is ignored"
        );
        s.apply(Event::ContextUsage {
            request_id: r.clone(),
            used: -5,
            limit: 32768,
        });
        assert_eq!(
            s.conversation()
                .unwrap()
                .context_usage
                .as_ref()
                .unwrap()
                .used,
            0,
            "negative counts clamp"
        );
        s.apply(Event::ContextUsage {
            request_id: r.clone(),
            used: 1200,
            limit: 32768,
        });
        assert_eq!(s.context_used(), Some(1200));
        s.apply(Event::Complete {
            request_id: r,
            stats: Some(serde_json::json!({"prompt_tokens": 1200, "generated_tokens": 300})),
            answer: None,
            stop_reason: None,
            context_full: false,
        });
        let u =
            s.ws.conversations
                .iter()
                .find(|c| c.id == id)
                .unwrap()
                .context_usage
                .clone()
                .unwrap();
        assert_eq!(
            (u.used, u.limit),
            (1500, 32768),
            "prompt + output once the turn ends"
        );
        // Another model's usage is not this model's.
        s.ws.model = Some("other".into());
        assert_eq!(s.context_used(), None);
        // The exact count wins; tool rounds without one cannot be told; the limit caps.
        let base = store::ContextUsage {
            used: 0,
            limit: 1000,
            model: "m".into(),
        };
        assert_eq!(
            base.finalized(&serde_json::json!({"context_used": 5000, "prompt_tokens": 1}))
                .unwrap()
                .used,
            1000
        );
        assert!(
            base.finalized(
                &serde_json::json!({"tool_rounds": 2, "prompt_tokens": 1, "generated_tokens": 1})
            )
            .is_none()
        );
        assert!(
            base.finalized(&serde_json::json!({"prompt_tokens": i64::MAX, "generated_tokens": 1}))
                .is_none(),
            "overflow is no usage"
        );
        assert_eq!(
            store::grouped(262_144),
            if i18n::french() {
                "262\u{202F}144"
            } else {
                "262,144"
            }
        );
    }

    #[test]
    fn the_token_limit_is_checked_saved_per_model_and_estimated() {
        let mut s = ready();
        let model = s.ws.model.clone().unwrap();
        assert_eq!(s.saved_context_length(), 32768);
        assert!(!s.can_save_context(), "the saved value is not a change");
        for bad in ["-1", "abc", "262145", ""] {
            s.context_draft = TextEdit::new(bad);
            assert!(!s.can_save_context(), "{bad:?} is refused");
            assert!(s.draft_context_bytes().is_none());
        }
        s.context_draft = TextEdit::new("0");
        // 0 is the model maximum: 262144 tokens of 20480 bytes.
        assert_eq!(s.draft_context_bytes(), Some(262_144.0 * 20_480.0));
        s.context_draft = TextEdit::new("8192");
        assert!(s.can_save_context());
        s.save_context_and_reload();
        assert_eq!(s.context_lengths.get(&model), Some(&8192));
        assert_eq!(
            s.saved_context_length(),
            8192,
            "the next load starts the bridge with it"
        );
        s.engine = EngineState::Loading("m".into());
        assert!(!s.can_save_context(), "no model maximum before ready");
    }

    /// A disposable defaults domain for one test, removed when dropped.
    struct Scratch(defaults::Defaults);
    impl Scratch {
        fn new(tag: &str) -> Scratch {
            Scratch(
                defaults::Defaults::open(&format!(
                    "io.mlxl3.rune.test.{}.{tag}",
                    std::process::id()
                ))
                .unwrap(),
            )
        }
        fn handle(&self) -> defaults::Defaults {
            defaults::Defaults::open(&self.0.domain).unwrap()
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            self.0.remove_domain()
        }
    }

    /// A bridge that records what the window sends (`tee`) and answers nothing.
    fn recorder(s: &mut State) -> (std::path::PathBuf, engine::Inbox) {
        let file = std::env::temp_dir().join(format!("rune-sent-{}.jsonl", store::uuid()));
        let inbox = engine::Inbox::new(std::sync::Arc::new(|| {}));
        // SIGUSR1 (cancel) is ignored, as the engine handles it: the recorder keeps recording.
        s.bridge = Some(
            engine::Bridge::launch(
                std::path::Path::new("/bin/sh"),
                &[
                    "-c".into(),
                    "trap '' USR1; exec /usr/bin/tee \"$0\"".into(),
                    file.display().to_string(),
                ],
                &inbox,
            )
            .unwrap(),
        );
        // tee creates the file once it runs, the trap already set: a cancel can no longer kill it.
        let t = std::time::Instant::now();
        while !file.exists() && t.elapsed().as_secs() < 3 {
            std::thread::sleep(std::time::Duration::from_millis(2))
        }
        assert!(file.exists(), "the recorder did not start");
        (file, inbox)
    }

    /// The requests the recorder received so far.
    fn sent(file: &std::path::Path) -> Vec<serde_json::Value> {
        let t = std::time::Instant::now();
        loop {
            let text = std::fs::read_to_string(file).unwrap_or_default();
            if text.ends_with('\n') || t.elapsed().as_secs() > 2 {
                return text
                    .lines()
                    .filter_map(|l| serde_json::from_str(l).ok())
                    .collect();
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn sent_count(file: &std::path::Path, n: usize) -> Vec<serde_json::Value> {
        let t = std::time::Instant::now();
        loop {
            let v = sent(file);
            if v.len() >= n || t.elapsed().as_secs() > 3 {
                return v;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn installed(path: &str) -> Result<Vec<u8>, String> {
        Ok(format!(r#"{{"type":"installed","path":"{path}"}}"#).into_bytes())
    }

    #[test]
    fn mtp_prepares_its_head_then_waits_for_the_engine() {
        let mut s = ready();
        let (file, _inbox) = recorder(&mut s);
        s.set_mtp_enabled(true);
        assert_eq!(
            s.accel.commands.last().unwrap(),
            &["mtp-head", "--target", "/m"]
        );
        assert!(s.accel.mtp_downloading && s.accel.mtp_remembered && !s.accel.mtp_enabled);
        assert_eq!(s.mtp_status(), "Préparation en cours…");
        let op = s.accel.mtp_op.clone();
        s.apply(Event::InstallProgress {
            op: op.clone(),
            completed: Some(5.0),
            total: Some(10.0),
            phase: None,
        });
        s.apply(Event::InstallProgress {
            op: op.clone(),
            completed: Some(6.0),
            total: None,
            phase: None,
        });
        s.apply(Event::InstallProgress {
            op: "stale".into(),
            completed: Some(9.0),
            total: Some(9.0),
            phase: None,
        });
        assert_eq!(s.accel.mtp_progress, (6.0, 10.0));
        s.apply(Event::InstallDone {
            op: op.clone(),
            result: installed("/heads/q"),
        });
        assert_eq!(
            (
                s.accel.mtp_head_path.as_str(),
                s.accel.mtp_enabled,
                s.accel.mtp_pending
            ),
            ("/heads/q", true, true)
        );
        let request = &sent_count(&file, 1)[0];
        assert_eq!(
            request,
            &serde_json::json!({"type": "set_mtp", "request_id": op, "enabled": true, "mtp_head_path": "/heads/q"})
        );
        // An acknowledgement for another operation changes nothing.
        s.apply(Event::MtpStatus {
            request_id: "other".into(),
            active: Some(false),
        });
        assert!(s.accel.mtp_pending);
        s.apply(Event::MtpStatus {
            request_id: op,
            active: Some(true),
        });
        assert!(!s.accel.mtp_pending && !s.accel.mtp_downloading);
        assert_eq!(
            (s.accel.mtp_active, s.mtp_status().as_str()),
            (Some(true), "Prêt")
        );
        // The request carries it; this engine samples with MTP, so the settings stay.
        s.new_chat();
        s.draft = TextEdit::new("hi");
        s.send(&mut Tx::default());
        let a = s.active.clone().unwrap();
        let r = s.generate_request(&a);
        assert_eq!(
            (
                r["mtp"].as_bool(),
                r["mtp_head_path"].as_str(),
                r["mtp_depth"].as_i64(),
                r["dflash2"].as_bool(),
                r["dspark"].as_bool()
            ),
            (
                Some(true),
                Some("/heads/q"),
                Some(1),
                Some(false),
                Some(false)
            )
        );
        assert_eq!(r["temperature"], serde_json::json!(s.sampling.temperature));
        // An engine that cannot sample with MTP decodes greedily, the saved settings untouched.
        s.accel.caps.mtp_sampling_supported = None;
        let r = s.generate_request(&a);
        assert_eq!(
            (
                r["temperature"].as_f64(),
                r["top_k"].as_i64(),
                r["top_p"].as_f64(),
                r["repetition_penalty"].as_f64(),
                r["presence_penalty"].as_f64()
            ),
            (Some(0.0), Some(1), Some(1.0), Some(1.0), Some(0.0))
        );
        assert!(s.sampling.temperature > 0.0);
        s.apply(Event::GenerationMode {
            request_id: a.request_id.clone(),
            dflash_active: None,
            mtp_active: Some(false),
            mtp_reason: Some("cache full".into()),
        });
        assert_eq!(
            (s.accel.mtp_active, s.accel.mtp_error.as_deref()),
            (Some(false), Some("cache full"))
        );
        s.apply(Event::Cancelled {
            request_id: a.request_id,
        });
        // Off waits 30 s for the engine, then gives up.
        s.accel.mtp_error = None;
        s.set_mtp_enabled(false);
        assert!(!s.accel.mtp_remembered && !s.accel.mtp_enabled && s.accel.mtp_pending);
        let configs: Vec<_> = sent_count(&file, 3)
            .into_iter()
            .filter(|r| r["type"] == "set_mtp")
            .collect();
        assert_eq!(
            (configs.len(), &configs[1]["enabled"]),
            (2, &serde_json::json!(false))
        );
        s.clock += 29.0;
        assert!(s.accel_tick().is_some_and(|left| (left - 1.0).abs() < 1e-9));
        s.clock += 1.0;
        assert_eq!(s.accel_tick(), None);
        assert_eq!(
            s.accel.mtp_error.as_deref(),
            Some("La configuration MTP ne répond pas.")
        );
        assert!(!s.accel.mtp_pending);
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn a_head_that_does_not_inspect_is_downloaded_and_a_silent_engine_fails_the_activation() {
        let mut s = ready();
        let (file, _inbox) = recorder(&mut s);
        s.accel.mtp_head_path = "/old".into();
        s.set_mtp_enabled(true);
        assert_eq!(
            s.accel.commands.last().unwrap(),
            &["mtp-head", "--inspect", "/old", "--target", "/m"]
        );
        let op = s.accel.mtp_op.clone();
        s.apply(Event::InstallDone {
            op: op.clone(),
            result: Err("not a head".into()),
        });
        assert_eq!(
            s.accel.commands.last().unwrap(),
            &["mtp-head", "--target", "/m"]
        );
        s.apply(Event::InstallDone {
            op: op.clone(),
            result: Ok(b"{\"type\":\"progress\"}".to_vec()),
        });
        assert_eq!(
            s.accel.mtp_error.as_deref(),
            Some("La commande mlxl3 a renvoyé une réponse illisible.")
        );
        assert!(!s.accel.mtp_enabled && s.accel.mtp_active == Some(false));
        // The failure also turns the engine's MTP off.
        assert_eq!(sent_count(&file, 1)[0]["enabled"], serde_json::json!(false));
        // A silent engine fails the activation after 30 s.
        s.accel.mtp_pending = false;
        s.set_mtp_enabled(true);
        let op = s.accel.mtp_op.clone();
        s.apply(Event::InstallDone {
            op: op.clone(),
            result: Err("x".into()),
        });
        s.apply(Event::InstallDone {
            op,
            result: installed("/heads/new"),
        });
        assert!(s.accel.mtp_pending && s.accel.mtp_enabled);
        s.clock += 30.0;
        s.accel_tick();
        assert_eq!(
            s.accel.mtp_error.as_deref(),
            Some("Le chargement MTP ne répond pas.")
        );
        assert!(
            !s.accel.mtp_enabled && s.accel.mtp_remembered,
            "the choice is kept for the next load"
        );
        // Without automatic downloads, a head that does not inspect is an error.
        s.accel.caps.mtp_auto_download_supported = None;
        s.cancel_preparations_for_tests();
        s.set_mtp_enabled(true);
        let op = s.accel.mtp_op.clone();
        s.apply(Event::InstallDone {
            op,
            result: Err("not a head".into()),
        });
        assert_eq!(s.accel.mtp_error.as_deref(), Some("not a head"));
        s.accel.mtp_head_path.clear();
        s.cancel_preparations_for_tests();
        s.set_mtp_enabled(true);
        assert_eq!(
            s.accel.mtp_error.as_deref(),
            Some("Choisis la tête MTP de ce modèle.")
        );
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn dflash_downloads_its_draft_turns_mtp_off_and_is_greedy_on_older_engines() {
        let mut s = ready();
        let (file, _inbox) = recorder(&mut s);
        s.accel.mtp_enabled = true;
        s.accel.mtp_remembered = true;
        s.set_dflash_enabled(true, false);
        assert_eq!(
            s.accel.commands.last().unwrap(),
            &["dflash-draft", "--target", "/m"]
        );
        let op = s.accel.dflash_op.clone();
        s.apply(Event::InstallDone {
            op: op.clone(),
            result: installed("/drafts/d"),
        });
        assert_eq!(s.accel.dflash_draft_path, "/drafts/d");
        assert!(
            !s.accel.mtp_enabled
                && !s.accel.mtp_remembered
                && !s.accel.dflash_enabled
                && s.accel.dflash_pending
        );
        assert_eq!(
            sent_count(&file, 1)[0],
            serde_json::json!({"type": "set_dflash", "request_id": op, "enabled": true, "dflash_draft_path": "/drafts/d"})
        );
        s.apply(Event::DFlashStatus {
            request_id: op,
            active: Some(true),
        });
        assert!(s.accel.dflash_enabled && !s.accel.dflash_downloading);
        assert_eq!(s.dflash_status(), "Prêt");
        s.accel.dflash_mode = 3;
        s.new_chat();
        s.draft = TextEdit::new("hi");
        s.send(&mut Tx::default());
        let a = s.active.clone().unwrap();
        assert_eq!(
            s.accel.dflash_active, None,
            "a new turn forgets the previous mode"
        );
        let r = s.generate_request(&a);
        assert_eq!(
            (
                r["dflash2"].as_bool(),
                r["dflash_draft_path"].as_str(),
                r["dflash_mode"].as_i64(),
                r["mtp"].as_bool()
            ),
            (Some(true), Some("/drafts/d"), Some(3), Some(false))
        );
        // This engine does not sample with DFlash2.
        assert_eq!(
            (r["temperature"].as_f64(), r["top_k"].as_i64()),
            (Some(0.0), Some(1))
        );
        // Nothing changes while a turn runs.
        s.set_dflash_enabled(false, false);
        assert!(s.accel.dflash_enabled);
        s.apply(Event::Cancelled {
            request_id: a.request_id,
        });
        // Re-enabling inspects the saved draft first; an error answer fails it without a prefix.
        s.set_dflash_enabled(true, false);
        assert_eq!(
            s.accel.commands.last().unwrap(),
            &["dflash-draft", "--target", "/m", "--inspect", "/drafts/d"]
        );
        let op = s.accel.dflash_op.clone();
        s.apply(Event::InstallDone {
            op: op.clone(),
            result: installed("/drafts/d"),
        });
        s.apply(Event::Error {
            request_id: Some(op),
            message: "draft mismatch".into(),
        });
        assert_eq!(
            (
                s.accel.dflash_error.as_deref(),
                s.accel.dflash_enabled,
                s.accel.dflash_active
            ),
            (Some("draft mismatch"), false, Some(false))
        );
        assert!(
            s.active.is_none() && s.warning.is_none(),
            "a configuration error is not the conversation's"
        );
        // A saved draft that no longer inspects is downloaded again (`try?`).
        s.set_dflash_enabled(true, false);
        let op = s.accel.dflash_op.clone();
        s.apply(Event::InstallDone {
            op,
            result: Err("stale draft".into()),
        });
        assert_eq!(
            s.accel.commands.last().unwrap(),
            &["dflash-draft", "--target", "/m"]
        );
        assert!(s.accel.dflash_downloading && s.accel.dflash_error.is_none());
        s.set_dflash_enabled(false, false);
        assert!(!s.accel.dflash_downloading);
        // The compatible download names what failed.
        s.download_compatible_dflash_draft();
        let op = s.accel.dflash_op.clone();
        s.apply(Event::InstallDone {
            op,
            result: Err("offline".into()),
        });
        assert_eq!(
            s.accel.dflash_error.as_deref(),
            Some("Impossible de préparer le draft DFlash2 : offline")
        );
        // Flash Next needs a draft chosen or downloaded first.
        s.models[0].model_type = "qwen4_exp".into();
        s.accel.dflash_draft_path.clear();
        s.set_dflash_enabled(true, false);
        assert_eq!(
            s.accel.dflash_error.as_deref(),
            Some(
                "Télécharge le draft compatible avec le bouton ci-dessous, ou choisis son dossier local."
            )
        );
        assert!(!s.accel.dflash_downloading);
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn dspark_downloads_its_drafter_once_and_follows_the_engine() {
        let scratch = Scratch::new("dspark");
        let mut s = ready();
        s.defaults = Some(scratch.handle());
        s.models[0].model_type = "inkling2_loop".into();
        let caps = accel::Caps {
            dspark_supported: Some(true),
            dspark_default: Some(false),
            ..accel::Caps::default()
        };
        s.accel_ready(caps.clone());
        assert!(s.dspark_visible() && !s.accel.dspark_enabled && s.accel.dspark_downloading);
        assert_eq!(
            s.accel.commands.last().unwrap(),
            &["dflash-draft", "--target", "/m"]
        );
        // MTP's disabled badge gives way to DFlash2 on a model without a head.
        s.accel.caps.mtp_supported = Some(false);
        assert!(!s.mtp_visible());
        // Only the DFlash2 drafter is ever requested: none is installed yet.
        s.accel.dspark_enabled = true;
        assert!(!s.dspark_requested());
        let op = s.accel.dspark_op.clone();
        s.apply(Event::InstallDone {
            op,
            result: installed("/drafter"),
        });
        assert!(s.accel.dspark_enabled && !s.accel.dspark_downloading && s.dspark_requested());
        s.set_dspark_enabled(false);
        assert!(!s.dspark_requested());
        // Turned off, the drafter is never fetched again; an error offers a retry.
        s.accel_ready(caps.clone());
        assert!(!s.accel.dspark_downloading);
        assert!(!accel::dspark_drafter_wanted(
            "inkling2_loop",
            Some(true),
            Some(false),
            Some(false)
        ));
        s.set_dspark_enabled(true);
        let op = s.accel.dspark_op.clone();
        s.apply(Event::InstallDone {
            op,
            result: Err("disk full".into()),
        });
        assert_eq!(
            (s.accel.dspark_error.as_deref(), s.accel.dspark_downloading),
            (Some("disk full"), false)
        );
        // The latest answer's acceptance, as the card words it.
        s.ws.conversations[0].messages[1].stats = Some(
            serde_json::json!({"dspark_accepted_tokens": 30, "dspark_proposed_tokens": 40, "dspark_blocks": 10}),
        );
        s.selected = Some(s.ws.conversations[0].id.clone());
        assert_eq!(
            s.dspark_latest_text().as_deref(),
            Some("Dernière réponse : 30/40 propositions acceptées (75 %) · 4.00 tokens par bloc")
        );
    }

    #[test]
    fn acceleration_choices_are_shared_with_the_app() {
        let scratch = Scratch::new("accel-shared");
        let mut s = ready();
        s.defaults = Some(scratch.handle());
        let d = scratch.handle();
        // The old global switch is claimed once, for the model selected at launch.
        d.set_bool("studio.mtpEnabled", true);
        d.set_bool("studio.dflash2Enabled", true);
        s.accel_launch();
        assert!(
            !d.flag("studio.dflash2Enabled"),
            "a remembered DFlash2 without a draft is turned off"
        );
        s.accel_model_load();
        assert!(s.accel.mtp_remembered && s.accel.mtp_enabled);
        assert_eq!(d.bool_entry("studio.mtpEnabledByModel", "/m"), Some(true));
        // A depth the app saved for this head and engine comes back at ready.
        d.set_string("studio.mtpHead./m", "/heads/q");
        s.accel_model_load();
        let key = accel::configuration_key("/m", "/heads/q", "demo", false);
        accel::save_selection(
            &d,
            accel::Selection {
                key: key.clone(),
                depth: 3,
                rows: Vec::new(),
                tuned_at: Some(1.0),
            },
            accel::MTP_SELECTIONS,
        );
        s.engine = EngineState::Idle;
        s.accel_ready(demo_caps());
        assert_eq!((s.accel.mtp_depth, s.accel.mtp_tuned_at), (3, Some(1.0)));
        assert!(
            !s.accel.mtp_downloading,
            "a remembered choice prepares again only once the engine is ready"
        );
        s.cancel_preparations_for_tests();
        s.set_mtp_depth(2);
        assert_eq!(
            accel::load_selection(&d, &key, accel::MTP_SELECTIONS).map(|x| x.depth),
            Some(2)
        );
        s.set_mtp_depth(4);
        assert_eq!(s.accel.mtp_depth, 2);
        // Off is remembered per model, and saved as depth 0.
        s.set_mtp_enabled(false);
        assert_eq!(d.bool_entry("studio.mtpEnabledByModel", "/m"), Some(false));
        assert_eq!(
            accel::load_selection(&d, &key, accel::MTP_SELECTIONS).map(|x| x.depth),
            Some(0)
        );
        // Another model does not inherit the global head.
        s.models.push(LocalModel {
            name: "Other".into(),
            path: "/o".into(),
            ..s.models[0].clone()
        });
        d.set_string("studio.mtpHeadPath", "/heads/global");
        s.ws.model = Some("Other".into());
        s.accel_model_load();
        assert_eq!(
            (s.accel.mtp_head_path.as_str(), s.accel.mtp_remembered),
            ("", false)
        );
        // DSpark's switch is saved as the app saves it.
        s.set_dspark_enabled(false);
        assert_eq!(d.bool("studio.inklingDFlash2Enabled"), Some(false));
    }

    #[test]
    fn an_old_bridges_exit_leaves_the_new_one_running() {
        let mut s = ready();
        let (file, _inbox) = recorder(&mut s);
        let pid = s.bridge.as_ref().unwrap().pid();
        s.apply(Event::Exited {
            pid: pid + 1,
            message: None,
        });
        assert!(s.bridge.is_some() && matches!(s.engine, EngineState::Ready { .. }));
        s.apply(Event::Exited {
            pid,
            message: Some("crash".into()),
        });
        assert!(s.bridge.is_none() && matches!(s.engine, EngineState::Failed(_)));
        assert_eq!(
            s.accel.caps,
            accel::Caps::default(),
            "a stopped engine's capabilities are forgotten"
        );
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn an_error_without_a_request_fails_a_waiting_configuration() {
        let mut s = ready();
        let (file, _inbox) = recorder(&mut s);
        s.accel.mtp_head_path = "/heads/q".into();
        s.set_mtp_enabled(true);
        let op = s.accel.mtp_op.clone();
        s.apply(Event::InstallDone {
            op,
            result: installed("/heads/q"),
        });
        assert!(s.accel.mtp_pending);
        s.apply(Event::Error {
            request_id: None,
            message: "head shape mismatch".into(),
        });
        assert_eq!(
            (
                s.accel.mtp_error.as_deref(),
                s.accel.mtp_enabled,
                s.accel.mtp_pending
            ),
            (Some("head shape mismatch"), false, false)
        );
        assert_eq!(s.warning.as_deref(), Some("head shape mismatch"));
        let _ = std::fs::remove_file(file);
    }

    /// A model with an external head, MTP on, ready to tune.
    fn tunable(tag: &str) -> (State, std::path::PathBuf, engine::Inbox, Scratch) {
        let scratch = Scratch::new(tag);
        let mut s = ready();
        s.defaults = Some(scratch.handle());
        s.accel.dry_run = false;
        let (file, inbox) = recorder(&mut s);
        s.accel.mtp_head_path = "/heads/q".into();
        s.accel.mtp_enabled = true;
        s.accel.mtp_remembered = true;
        (s, file, inbox, scratch)
    }

    fn tunes(file: &std::path::Path, n: usize) -> Vec<serde_json::Value> {
        let t = std::time::Instant::now();
        loop {
            let v: Vec<_> = sent(file)
                .into_iter()
                .filter(|r| r["type"].as_str().is_some_and(|t| t.starts_with("tune_")))
                .collect();
            if v.len() >= n || t.elapsed().as_secs() > 3 {
                return v;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn complete(s: &mut State, best: i64, key: &str) {
        let request_id = s.accel.tune.as_ref().unwrap().request_id.clone();
        let mut rows = demo_rows();
        rows.reverse();
        s.apply(Event::TuneComplete {
            request_id,
            rows: Some(rows),
            best_depth: Some(best),
            tuning_key: Some(key.into()),
        });
    }

    #[test]
    fn a_manual_tune_measures_with_the_chat_settings_and_saves_its_winner() {
        let (mut s, file, _inbox, scratch) = tunable("tune-manual");
        assert_eq!(accel::winner(&demo_rows()), Some(2));
        s.accel.open = Some(accel::Popover::Mtp);
        s.sampling.temperature = 0.7;
        s.sampling.top_k = 20;
        s.sampling.top_p = 0.9;
        s.sampling.repetition_penalty = 1.05;
        s.sampling.presence_penalty = 0.5;
        assert!(s.can_tune_mtp());
        s.tune_mtp();
        let t = s.accel.tune.clone().unwrap();
        assert!(!t.automatic && !t.dflash && s.generating() && s.composer_busy());
        assert_eq!(
            (s.accel.open, s.mtp_status().as_str()),
            (None, "Préparation du test…"),
            "a manual Tune closes the popover"
        );
        assert_eq!(
            tunes(&file, 1)[0],
            serde_json::json!({"type": "tune_mtp", "request_id": t.request_id, "mtp_head_path": "/heads/q",
            "memory_saver": false, "temperature": 0.7, "top_k": 20, "top_p": 0.9, "repetition_penalty": 1.05, "presence_penalty": 0.5})
        );
        // The engine is busy: no message, no depth, no other model, no deletion.
        let before = s.ws.conversations[0].messages.len();
        s.draft = TextEdit::new("hi");
        s.send(&mut Tx::default());
        assert_eq!(
            (s.ws.conversations[0].messages.len(), s.draft.text.as_str()),
            (before, "hi")
        );
        s.set_mtp_depth(3);
        assert_eq!(s.accel.mtp_depth, 1);
        let id = s.ws.conversations[0].id.clone();
        s.delete(&id);
        assert!(s.ws.conversations.iter().any(|c| c.id == id));
        s.models.push(LocalModel {
            name: "Other".into(),
            path: "/o".into(),
            ..s.models[0].clone()
        });
        s.choose_model("Other");
        assert_eq!(s.ws.model.as_deref(), Some(s.models[0].name.as_str()));
        // Progress, worded as the app words it; another request's events change nothing.
        let r = t.request_id.clone();
        s.apply(Event::TuneProgress {
            request_id: r.clone(),
            depth: Some(0),
            phase: Some("warmup".into()),
            completed: Some(0),
            total: Some(8),
        });
        assert_eq!(s.mtp_status(), "Échauffement · Baseline");
        s.apply(Event::TuneProgress {
            request_id: r.clone(),
            depth: Some(2),
            phase: Some("measure".into()),
            completed: Some(3),
            total: Some(8),
        });
        assert_eq!(
            (
                s.mtp_status().as_str(),
                s.accel.tune.as_ref().unwrap().progress
            ),
            ("Mesure · MTP2", 0.375)
        );
        s.apply(Event::TuneProgress {
            request_id: r.clone(),
            depth: None,
            phase: Some("loading_head".into()),
            completed: Some(9),
            total: Some(0),
        });
        assert_eq!(
            (
                s.mtp_status().as_str(),
                s.accel.tune.as_ref().unwrap().progress
            ),
            ("Chargement de la tête MTP…", 0.375)
        );
        s.apply(Event::TuneProgress {
            request_id: "other".into(),
            depth: Some(1),
            phase: None,
            completed: Some(8),
            total: Some(8),
        });
        assert_eq!(s.accel.tune.as_ref().unwrap().progress, 0.375);
        // The winner becomes the setting, rows sorted, saved for this head and engine.
        scratch.handle().set_bool("studio.dflash2Enabled", true);
        complete(&mut s, 2, "demo");
        assert!(s.accel.tune.is_none() && !s.generating() && s.accel.mtp_error.is_none());
        assert_eq!(
            (
                s.accel.mtp_depth,
                s.accel.mtp_enabled,
                s.accel.mtp_remembered
            ),
            (2, true, true)
        );
        assert_eq!(
            s.accel.mtp_rows.iter().map(|r| r.depth).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        let key = accel::configuration_key("/m", "/heads/q", "demo", false);
        let saved = accel::load_selection(&scratch.handle(), &key, accel::MTP_SELECTIONS).unwrap();
        assert_eq!((saved.depth, saved.rows.len()), (2, 4));
        assert!(saved.tuned_at.is_some_and(|t| t > 786_000_000.0));
        assert_eq!(scratch.handle().bool("studio.dflash2Enabled"), Some(false));
        assert_eq!(
            s.auto_tune_decision(),
            accel::Decision::Reuse,
            "a tuned head is not tuned again"
        );
        // A baseline winner turns MTP off and is saved as depth 0.
        s.tune_mtp();
        let mut rows = demo_rows();
        for r in &mut rows[1..] {
            r.decode_tps = 50.0;
            r.decode_seconds = 256.0 / 50.0
        }
        let request_id = s.accel.tune.as_ref().unwrap().request_id.clone();
        s.apply(Event::TuneComplete {
            request_id,
            rows: Some(rows),
            best_depth: Some(0),
            tuning_key: Some("demo".into()),
        });
        assert_eq!(
            (
                s.accel.mtp_enabled,
                s.accel.mtp_remembered,
                s.accel.mtp_depth
            ),
            (false, false, 1)
        );
        assert_eq!(
            accel::load_selection(&scratch.handle(), &key, accel::MTP_SELECTIONS).map(|x| x.depth),
            Some(0)
        );
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn a_tune_that_does_not_check_out_keeps_the_setting() {
        let (mut s, file, _inbox, _scratch) = tunable("tune-checks");
        let incomplete = "Test incomplet ou annulé. Réglage conservé.";
        type Bad = fn(&mut State, String);
        let cases: [(&str, Bad); 5] = [
            ("engine", |s, r| {
                s.apply(Event::TuneComplete {
                    request_id: r,
                    rows: Some(demo_rows()),
                    best_depth: Some(2),
                    tuning_key: Some("other".into()),
                })
            }),
            ("winner", |s, r| {
                s.apply(Event::TuneComplete {
                    request_id: r,
                    rows: Some(demo_rows()),
                    best_depth: Some(3),
                    tuning_key: Some("demo".into()),
                })
            }),
            ("rows", |s, r| {
                s.apply(Event::TuneComplete {
                    request_id: r,
                    rows: None,
                    best_depth: Some(2),
                    tuning_key: Some("demo".into()),
                })
            }),
            ("no winner", |s, r| {
                s.apply(Event::TuneComplete {
                    request_id: r,
                    rows: Some(Vec::new()),
                    best_depth: None,
                    tuning_key: Some("demo".into()),
                })
            }),
            ("head", |s, r| {
                s.accel.mtp_head_path = "/heads/other".into();
                s.apply(Event::TuneComplete {
                    request_id: r,
                    rows: Some(demo_rows()),
                    best_depth: Some(2),
                    tuning_key: Some("demo".into()),
                })
            }),
        ];
        for (name, bad) in cases {
            s.accel.mtp_head_path = "/heads/q".into();
            s.accel.mtp_error = None;
            s.tune_mtp();
            let r = s
                .accel
                .tune
                .as_ref()
                .unwrap_or_else(|| panic!("{name}: not started"))
                .request_id
                .clone();
            bad(&mut s, r);
            assert_eq!(
                (
                    s.accel.mtp_error.as_deref(),
                    s.accel.mtp_depth,
                    s.accel.mtp_rows.len()
                ),
                (Some(incomplete), 1, 0),
                "{name}"
            );
            assert!(s.accel.tune.is_none(), "{name}");
        }
        s.accel.mtp_head_path = "/heads/q".into();
        // Events of another request leave it running; its own cancel, error or a stray error end it.
        s.tune_mtp();
        let r = s.accel.tune.as_ref().unwrap().request_id.clone();
        s.apply(Event::TuneComplete {
            request_id: "other".into(),
            rows: Some(demo_rows()),
            best_depth: Some(2),
            tuning_key: Some("demo".into()),
        });
        s.apply(Event::Cancelled {
            request_id: "other".into(),
        });
        assert!(s.tuning());
        s.apply(Event::Cancelled { request_id: r });
        assert_eq!(
            s.accel.mtp_error.as_deref(),
            Some("Test arrêté. Réglage conservé.")
        );
        s.tune_mtp();
        let r = s.accel.tune.as_ref().unwrap().request_id.clone();
        s.apply(Event::Error {
            request_id: Some(r),
            message: String::new(),
        });
        assert_eq!(
            s.accel.mtp_error.as_deref(),
            Some("Le test MTP a échoué. Réglage conservé.")
        );
        s.tune_mtp();
        s.apply(Event::Error {
            request_id: None,
            message: "engine panic".into(),
        });
        assert_eq!(
            (
                s.accel.mtp_error.as_deref(),
                s.warning.as_deref(),
                s.tuning()
            ),
            (Some("engine panic"), None, false)
        );
        // The test's own request is what failed to reach the engine.
        s.bridge = None;
        s.engine = EngineState::Ready {
            model: s.models[0].name.clone(),
            context_limit: None,
            info: Box::new(engine::ReadyInfo {
                accel: demo_caps(),
                ..Default::default()
            }),
        };
        s.tune_mtp();
        assert_eq!(
            (s.tuning(), s.accel.mtp_error.as_deref()),
            (false, Some("Le moteur Trellis n’est pas prêt."))
        );
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn stopping_a_tune_waits_three_seconds_then_replaces_the_engine() {
        let (mut s, file, _inbox, _scratch) = tunable("tune-stop");
        s.tune_mtp();
        let r = s.accel.tune.as_ref().unwrap().request_id.clone();
        // The composer's stop is the Tune's stop.
        s.stop();
        assert_eq!(s.mtp_status(), "Arrêt du test…");
        s.apply(Event::TuneProgress {
            request_id: r,
            depth: Some(1),
            phase: None,
            completed: Some(4),
            total: Some(8),
        });
        assert_eq!(
            (
                s.mtp_status().as_str(),
                s.accel.tune.as_ref().unwrap().progress
            ),
            ("Arrêt du test…", 0.0),
            "a stopping Tune ignores progress"
        );
        s.clock += 2.9;
        assert!(s.accel_tick().is_some_and(|left| left > 0.0 && left < 0.2));
        assert!(s.bridge.is_some());
        s.clock += 0.2;
        s.accel_tick();
        assert!(s.bridge.is_none() && matches!(s.engine, EngineState::Idle) && !s.tuning());
        assert_eq!(
            s.accel.mtp_error.as_deref(),
            Some("Test arrêté. Réglage conservé.")
        );
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn the_automatic_tune_runs_once_idle_yields_to_chat_and_gives_up() {
        let (mut s, file, _inbox, _scratch) = tunable("tune-auto");
        let key = accel::configuration_key("/m", "/heads/q", "demo", false);
        s.schedule_auto_tune(None);
        s.clock += 2.9;
        s.accel_tick();
        assert!(!s.tuning());
        s.clock += 0.2;
        s.accel_tick();
        let t = s.accel.tune.clone().expect("started after 3 s");
        assert!(t.automatic && s.generating() && !s.composer_busy());
        assert_eq!(s.mtp_status(), "Réglage automatique…");
        assert_eq!(
            tunes(&file, 1)[0]["request_id"],
            serde_json::json!(t.request_id)
        );
        s.apply(Event::TuneProgress {
            request_id: t.request_id.clone(),
            depth: Some(1),
            phase: None,
            completed: Some(1),
            total: Some(8),
        });
        assert_eq!(s.mtp_status(), "Auto · Mesure · MTP1");
        // The composer's stop leaves it alone; a message preempts it and waits.
        s.stop();
        assert!(!s.accel.tune.as_ref().unwrap().cancel_requested);
        let count = |s: &State| {
            s.ws.conversations
                .iter()
                .map(|c| c.messages.len())
                .sum::<usize>()
        };
        let before = count(&s);
        s.draft = TextEdit::new("hello");
        let mut tx = Tx::default();
        s.send(&mut tx);
        let tune = s.accel.tune.clone().unwrap();
        assert!(
            tune.cancel_requested
                && tune.interrupting
                && count(&s) == before
                && s.draft.text == "hello"
        );
        assert_eq!(s.mtp_status(), "Réglage automatique suspendu…");
        s.apply(Event::Cancelled {
            request_id: t.request_id.clone(),
        });
        assert!(
            !s.tuning() && s.accel.mtp_error.is_none(),
            "an interruption is not an error"
        );
        assert!(s.take_resend());
        s.send(&mut tx);
        assert_eq!(count(&s), before + 2);
        let r = rid(&s);
        assert!(!s.take_resend());
        // Idle again: retried after 20 s; the third interruption is the last.
        s.apply(Event::Complete {
            request_id: r,
            stats: None,
            answer: Some("ok".into()),
            stop_reason: None,
            context_full: false,
        });
        for n in 1..=2 {
            assert_eq!(
                s.accel.auto_at.map(|(t, _)| t - s.clock),
                Some(if n == 1 { 20.0 } else { 3.0 }),
                "try {n}"
            );
            s.clock += 20.0;
            s.accel_tick();
            let t = s.accel.tune.clone().unwrap_or_else(|| panic!("try {n}"));
            s.draft = TextEdit::new("again");
            s.send(&mut tx);
            // Edited, or another conversation chosen, meanwhile: the held message is not sent.
            let selected = s.selected.clone();
            if n == 1 {
                s.draft = TextEdit::new("again, edited")
            } else {
                s.selected = Some("elsewhere".into())
            }
            s.apply(Event::Cancelled {
                request_id: t.request_id,
            });
            assert!(!s.take_resend(), "try {n}");
            s.selected = selected;
            s.schedule_auto_tune(None);
        }
        s.clock += 20.0;
        s.accel_tick();
        assert!(!s.tuning(), "three interruptions: not tried again this run");
        assert_eq!(
            s.accel.ledger.decide(Some(&key), None, true),
            accel::Decision::Skip
        );
        // Another head starts fresh; unloading interrupts it without an error.
        s.accel.mtp_head_path = "/heads/r".into();
        s.schedule_auto_tune(None);
        s.clock += 3.0;
        s.accel_tick();
        assert!(s.auto_tune_active());
        s.eject();
        assert!(
            !s.tuning() && s.accel.mtp_error.is_none(),
            "an unload interrupts without an error"
        );
        assert_eq!(
            s.accel.ledger.decide(
                Some(&accel::configuration_key("/m", "/heads/r", "demo", false)),
                None,
                true
            ),
            accel::Decision::Tune
        );
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn a_failed_automatic_tune_is_not_retried_and_says_so() {
        let (mut s, file, _inbox, scratch) = tunable("tune-auto-fail");
        s.schedule_auto_tune(None);
        s.clock += 3.0;
        s.accel_tick();
        let r = s.accel.tune.as_ref().unwrap().request_id.clone();
        s.apply(Event::Error {
            request_id: Some(r),
            message: "out of memory".into(),
        });
        assert_eq!(
            s.accel.mtp_error.as_deref(),
            Some("Réglage automatique impossible. Réglage conservé. out of memory")
        );
        assert_eq!(s.auto_tune_decision(), accel::Decision::Skip);
        // Each condition alone keeps it from starting.
        s.accel.ledger = accel::Ledger::default();
        s.accel.mtp_error = None;
        assert_eq!(s.auto_tune_decision(), accel::Decision::Tune);
        type Change = fn(&mut State);
        let blockers: [(&str, Change); 6] = [
            ("mtp off", |s| s.accel.mtp_enabled = false),
            ("dflash on", |s| s.accel.dflash_enabled = true),
            ("preview", |s| s.accel.dry_run = true),
            ("no tune", |s| s.accel.caps.mtp_tune_supported = false),
            ("waiting send", |s| s.pending_send = true),
            ("preference", |s| {
                s.defaults
                    .as_ref()
                    .unwrap()
                    .set_bool(accel::AUTO_TUNE_PREFERENCE, false)
            }),
        ];
        for (name, change) in blockers {
            let (enabled, dflash, dry, caps, pending) = (
                s.accel.mtp_enabled,
                s.accel.dflash_enabled,
                s.accel.dry_run,
                s.accel.caps.clone(),
                s.pending_send,
            );
            change(&mut s);
            assert_eq!(s.auto_tune_decision(), accel::Decision::Skip, "{name}");
            (
                s.accel.mtp_enabled,
                s.accel.dflash_enabled,
                s.accel.dry_run,
                s.accel.caps,
                s.pending_send,
            ) = (enabled, dflash, dry, caps, pending);
            scratch.handle().remove(accel::AUTO_TUNE_PREFERENCE);
        }
        scratch
            .handle()
            .set_bool(accel::AUTO_TUNE_PREFERENCE, false);
        s.schedule_auto_tune(None);
        assert_eq!(
            s.accel.auto_at, None,
            "off in the preferences: never scheduled"
        );
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn a_dflash_tune_measures_greedy_here_and_a_baseline_winner_turns_it_off() {
        let (mut s, file, _inbox, scratch) = tunable("tune-dflash");
        s.accel.dflash_enabled = true;
        s.accel.dflash_draft_path = "/drafts/d".into();
        s.accel.open = Some(accel::Popover::DFlash);
        assert!(s.sampling_locked() && s.can_tune_dflash());
        s.tune_dflash();
        let t = s.accel.tune.clone().unwrap();
        assert!(t.dflash && s.tuning_dflash() && !s.tuning_mtp() && s.accel.open.is_none());
        let request = &tunes(&file, 1)[0];
        assert_eq!(
            (
                request["type"].as_str(),
                request["dflash_draft_path"].as_str(),
                request["temperature"].as_f64(),
                request["top_k"].as_i64()
            ),
            (Some("tune_dflash"), Some("/drafts/d"), Some(0.0), Some(1))
        );
        s.apply(Event::TuneProgress {
            request_id: t.request_id.clone(),
            depth: Some(3),
            phase: None,
            completed: None,
            total: None,
        });
        // A Tune owns the engine: MTP's line reads as during a reply, as in the app.
        assert_eq!(
            (s.dflash_status().as_str(), s.mtp_status().as_str()),
            ("Mesure · 7 tokens", "Décodage normal")
        );
        let mut rows = demo_rows();
        for r in &mut rows[1..] {
            r.decode_tps = 50.0;
            r.decode_seconds = 256.0 / 50.0
        }
        s.apply(Event::TuneComplete {
            request_id: t.request_id,
            rows: Some(rows),
            best_depth: Some(0),
            tuning_key: Some("demo".into()),
        });
        assert_eq!(
            (
                s.accel.dflash_enabled,
                s.accel.dflash_mode,
                s.accel.mtp_enabled,
                s.accel.mtp_remembered
            ),
            (false, 1, false, false)
        );
        assert_eq!(scratch.handle().bool("studio.dflash2Enabled"), Some(false));
        let off: Vec<_> = sent_count(&file, 2)
            .into_iter()
            .filter(|r| r["type"] == "set_dflash")
            .collect();
        assert_eq!(
            (off.len(), &off[0]["enabled"], &off[0]["dflash_draft_path"]),
            (1, &serde_json::json!(false), &serde_json::json!(""))
        );
        let key = accel::configuration_key("/m", "/drafts/d", "demo", true);
        assert_eq!(
            accel::load_selection(&scratch.handle(), &key, accel::DFLASH_SELECTIONS)
                .map(|x| (x.depth, x.rows.len())),
            Some((1, 4))
        );
        assert_eq!(s.inspector_tuning_target(), Some("dflash-tuning"));
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn a_model_switch_interrupts_an_automatic_tune_but_not_a_manual_one() {
        let (mut s, file, _inbox, _scratch) = tunable("tune-switch");
        s.models.push(LocalModel {
            name: "Other".into(),
            path: "/o".into(),
            ..s.models[0].clone()
        });
        s.schedule_auto_tune(None);
        s.clock += 3.0;
        s.accel_tick();
        let key = s.accel.tune.as_ref().unwrap().key.clone();
        s.inbox = None;
        s.choose_model("Other");
        assert!(
            !s.tuning() && s.accel.mtp_error.is_none() && s.ws.model.as_deref() == Some("Other")
        );
        assert_eq!(
            s.accel.ledger.decide(Some(&key), None, true),
            accel::Decision::Tune,
            "one interruption, retried later"
        );
        // A pending automatic Tune belongs to its load.
        s.ws.model = Some(s.models[0].name.clone());
        s.accel_model_load();
        s.engine = EngineState::Ready {
            model: s.models[0].name.clone(),
            context_limit: None,
            info: Box::new(engine::ReadyInfo {
                accel: demo_caps(),
                ..Default::default()
            }),
        };
        s.accel_ready(demo_caps());
        s.accel.mtp_enabled = true;
        s.accel.mtp_head_path = "/heads/q".into();
        let (at, _) = s.accel.auto_at.unwrap();
        assert_eq!(
            s.auto_tune_decision(),
            accel::Decision::Tune,
            "it would start for this load"
        );
        s.accel.load_id += 1;
        s.clock = at;
        s.accel_tick();
        assert!(
            !s.tuning() && s.accel.mtp_error.is_none(),
            "a Tune scheduled for an earlier load never starts"
        );
        let _ = std::fs::remove_file(file);
    }

    fn models(paths: &[(&str, &str)]) -> Vec<LocalModel> {
        paths
            .iter()
            .map(|(name, path)| LocalModel {
                name: name.to_string(),
                path: path.to_string(),
                model_type: String::new(),
                format: String::new(),
                bits: None,
                size_bytes: 0,
                size: String::new(),
                modules: 0,
                installation_id: None,
            })
            .collect()
    }

    /// Differential check against the app's own readers (`DesktopPreferences.swift` & co.):
    /// writes `MLXL3_ORACLE_CASES` seeded states into `<MLXL3_ORACLE_DOMAIN>.<i>` through the
    /// window's saving path and prints what the app must read back, one line per case.
    #[test]
    #[ignore]
    fn write_preference_cases_for_the_swift_oracle() {
        use prefs::Choice;
        let base = std::env::var("MLXL3_ORACLE_DOMAIN").unwrap();
        assert!(base.starts_with("io.mlxl3.rune."));
        let n: usize = std::env::var("MLXL3_ORACLE_CASES").map_or(200, |v| v.parse().unwrap());
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |m: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m as u64) as usize
        };
        fn pick<T: Choice>(r: usize) -> T {
            T::ALL[r % T::ALL.len()]
        }
        let mut out = String::new();
        for i in 0..n {
            let d = defaults::Defaults::open(&format!("{base}.{i}")).unwrap();
            let mut s = State::default();
            s.load_preferences(defaults::Defaults::open(&format!("{base}.{i}")).unwrap());
            // Some cases change nothing: the app must still read its defaults.
            let changes = next(4);
            for _ in 0..changes * 6 {
                match next(20) {
                    0 => s.theme = pick::<prefs::ThemeChoice>(next(9)).theme(),
                    1 => s.set_style(pick(next(9))),
                    2 => s.prefs.accent = pick(next(9)),
                    3 => s.settings.custom_hex = TextEdit::new(format!("{:06x}", next(0x100_0000))),
                    4 => s.prefs.density = pick(next(9)),
                    5 => s.prefs.sidebar_width = pick(next(9)),
                    6 => s.prefs.font = pick(next(9)),
                    7 => s.prefs.bubbles = pick(next(9)),
                    8 => s.prefs.reading_width = pick(next(9)),
                    9 => {
                        s.prefs.text_size =
                            prefs::normalized_text_size(next(30) as f64 + next(100) as f64 / 100.0)
                    }
                    10 => s.prefs.french = next(2) == 0,
                    11 => s.prefs.notify = next(2) == 0,
                    12 => s.prefs.load_on_startup = next(2) == 0,
                    13 => s.prefs.startup_model = ["", "/m/Qwen3.6 é", "/x"][next(3)].into(),
                    14 => s.prefs.idle_unload = pick(next(9)),
                    15 => {
                        s.prefs.memory_saver = next(2) == 0;
                        s.prefs.mcp = next(2) == 0
                    }
                    16 => {
                        s.prefs.memories = next(2) == 0;
                        s.prefs.autosave_images = next(2) == 0
                    }
                    17 => s.prefs.channel = pick(next(9)),
                    18 => {
                        s.sidebar = next(2) == 0;
                        let f = ["/a", "/b c", ""][next(3)].to_string();
                        if !s.collapsed_folders.remove(&f) {
                            s.collapsed_folders.insert(f);
                        }
                    }
                    _ => {
                        s.ws.model = Some(["Qwen", "LFM é"][next(2)].into());
                        s.context_lengths.clear();
                        prefs::save_context_length(
                            &d,
                            s.ws.model.as_ref().unwrap(),
                            next(300_000) as i64,
                        )
                    }
                }
                settings::sync(&mut s);
                s.sync_preferences();
            }
            let p = &s.prefs;
            let mut folders: Vec<&String> = s.collapsed_folders.iter().collect();
            folders.sort();
            let mut lengths: Vec<String> = d
                .int_map(prefs::key::CONTEXT_LENGTHS)
                .into_iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            lengths.sort();
            out += &[
                prefs::ThemeChoice::of(s.theme).raw().to_string(),
                p.style.raw().into(),
                p.accent.raw().into(),
                p.custom_accent.clone(),
                p.density.raw().into(),
                p.sidebar_width.raw().into(),
                p.font.raw().into(),
                p.bubbles.raw().into(),
                p.reading_width.raw().into(),
                (p.text_size as i64).to_string(),
                (if p.french { "fr" } else { "en" }).into(),
                p.notify.to_string(),
                p.load_on_startup.to_string(),
                p.startup_model.clone(),
                p.idle_unload.raw().into(),
                p.memory_saver.to_string(),
                p.mcp.to_string(),
                p.memories.to_string(),
                p.autosave_images.to_string(),
                p.channel.raw().into(),
                folders
                    .iter()
                    .map(|f| f.as_str())
                    .collect::<Vec<_>>()
                    .join(","),
                s.sidebar.to_string(),
                lengths.join(","),
            ]
            .join("|");
            out.push('\n');
            // The window's own reader agrees with what it saved.
            let mut back = State::default();
            back.load_preferences(defaults::Defaults::open(&format!("{base}.{i}")).unwrap());
            assert_eq!(
                (
                    &back.prefs,
                    back.theme,
                    back.sidebar,
                    &back.collapsed_folders
                ),
                (&s.prefs, s.theme, s.sidebar, &s.collapsed_folders),
                "case {i}"
            );
        }
        std::fs::write(std::env::var("MLXL3_ORACLE_OUT").unwrap(), out).unwrap();
        i18n::set_french(true);
    }

    #[test]
    fn estampe_defaults_and_explicit_style_survive_relaunch() {
        let scratch = Scratch::new("estampe");
        let mut s = State::default();
        s.load_preferences(scratch.handle());
        assert_eq!((s.look(), s.sidebar), (Look::Estampe, false));
        s.prefs.accent = prefs::Accent::Custom;
        s.set_style(prefs::Style::Graphite);
        s.sidebar = false;
        s.sync_preferences();
        s.load_preferences(scratch.handle());
        assert_eq!((s.prefs.style, s.sidebar), (prefs::Style::Graphite, false));
        s.set_style(prefs::Style::Estampe);
        s.sidebar = true;
        s.sync_preferences();
        s.load_preferences(scratch.handle());
        assert_eq!(
            (s.look(), s.sidebar, s.prefs.accent),
            (Look::Estampe, true, prefs::Accent::Custom)
        );
        s.reset_appearance();
        assert!(!s.sidebar && s.look() == Look::Estampe);
    }

    #[test]
    fn preferences_load_without_writing_and_save_only_what_changes() {
        let scratch = Scratch::new("state");
        let d = scratch.handle();
        d.set_string(prefs::key::THEME, "sand");
        d.set_string(prefs::key::STYLE, "minimal");
        d.set_bool(prefs::key::SIDEBAR_VISIBLE, false);
        d.set_strings(prefs::key::COLLAPSED_FOLDERS, &["/b".into(), "/a".into()]);
        d.set_int_map(
            prefs::key::CONTEXT_LENGTHS,
            &HashMap::from([("Qwen".into(), 8192)]),
        );
        let mut s = State::default();
        s.load_preferences(scratch.handle());
        assert_eq!(
            (s.theme, s.prefs.style, s.sidebar, s.look()),
            (
                Theme::Light,
                prefs::Style::Minimal,
                false,
                Look::GraphiteHome
            )
        );
        assert_eq!(
            (s.collapsed_folders.len(), s.context_lengths.get("Qwen")),
            (2, Some(&8192))
        );
        s.sync_preferences();
        assert_eq!(
            d.string(prefs::key::THEME).as_deref(),
            Some("sand"),
            "loading writes nothing back, legacy values stay"
        );
        assert_eq!(d.string(prefs::key::ACCENT), None);
        // A style brings its accent; a custom colour survives a style change.
        s.set_style(prefs::Style::AuroraAscii);
        s.theme = Theme::Dark;
        s.sidebar = true;
        s.collapsed_folders.remove("/a");
        s.sync_preferences();
        // (The app's setter rewrites an unchanged accent; here an equal value is not rewritten,
        // which loads the same.)
        assert_eq!(
            (
                d.string(prefs::key::STYLE).as_deref(),
                prefs::Prefs::load(&d).accent,
                d.string(prefs::key::THEME).as_deref()
            ),
            (Some("auroraASCII"), prefs::Accent::Neutral, Some("dark"))
        );
        assert_eq!(
            (
                d.bool(prefs::key::SIDEBAR_VISIBLE),
                d.strings(prefs::key::COLLAPSED_FOLDERS)
            ),
            (Some(true), Some(vec!["/b".to_string()]))
        );
        s.prefs.accent = prefs::Accent::Custom;
        s.set_style(prefs::Style::Graphite);
        assert_eq!(s.prefs.accent, prefs::Accent::Custom);
        // The custom field: a complete colour becomes the accent; anything else waits.
        s.settings.custom_hex = TextEdit::new("#12ab");
        settings::sync(&mut s);
        assert_eq!(s.prefs.custom_accent, prefs::DEFAULT_CUSTOM_ACCENT);
        s.prefs.accent = prefs::Accent::Rose;
        s.settings.custom_hex = TextEdit::new("#12abEF");
        settings::sync(&mut s);
        assert_eq!(
            (
                s.prefs.custom_accent.as_str(),
                s.prefs.accent,
                s.settings.custom_hex.text.as_str()
            ),
            ("12ABEF", prefs::Accent::Custom, "")
        );
        s.sync_preferences();
        assert_eq!(
            d.string(prefs::key::CUSTOM_ACCENT).as_deref(),
            Some("12ABEF")
        );
        // Reset: the app's defaults, written as values.
        s.prefs.text_size = 21.0;
        s.sync_preferences();
        assert_eq!(d.number(prefs::key::TEXT_SIZE), Some(21.0));
        s.reset_appearance();
        s.sync_preferences();
        assert_eq!(
            (
                d.string(prefs::key::ACCENT).as_deref(),
                d.number(prefs::key::TEXT_SIZE),
                d.string(prefs::key::CUSTOM_ACCENT).as_deref()
            ),
            (Some("neutral"), Some(15.0), Some("808080"))
        );
        // A second window state reading the domain sees the same choices.
        let mut other = State::default();
        other.load_preferences(scratch.handle());
        assert_eq!(
            (other.prefs.clone(), other.theme, other.sidebar),
            (s.prefs.clone(), s.theme, s.sidebar)
        );
        i18n::set_french(true);
    }

    #[test]
    fn the_language_switches_at_once_and_is_saved() {
        let scratch = Scratch::new("language");
        let mut s = State::default();
        s.load_preferences(scratch.handle());
        if std::env::var_os("MLXL3_LANGUAGE").is_some() {
            return;
        }
        s.set_french(false);
        assert_eq!(settings::Tab::Models.title(), "Models & memory");
        s.sync_preferences();
        assert_eq!(
            scratch.0.string(prefs::key::LANGUAGE).as_deref(),
            Some("en")
        );
        s.set_french(true);
        assert_eq!(settings::Tab::Models.title(), "Modèles & mémoire");
    }

    #[test]
    fn the_startup_model_is_loaded_never_replaced() {
        let mut s = State::default();
        s.prefs.startup_model = "/m/b".into();
        s.ws.model = Some("A".into());
        s.apply(Event::Models(Ok(models(&[("A", "/m/a"), ("B", "/m/b")]))));
        assert_eq!(
            (s.ws.model.as_deref(), s.startup),
            (Some("B"), false),
            "the chosen model, at launch only"
        );
        let mut s = State::default();
        s.prefs.startup_model = "/m/gone".into();
        s.ws.model = Some("A".into());
        s.engine = EngineState::Loading("x".into());
        s.apply(Event::Models(Ok(models(&[("A", "/m/a")]))));
        assert!(
            matches!(s.engine, EngineState::Idle),
            "a missing startup model loads nothing"
        );
        assert_eq!(s.ws.model.as_deref(), Some("A"));
        // Later refreshes ignore the startup choice.
        s.apply(Event::Models(Ok(models(&[("A", "/m/a"), ("B", "/m/b")]))));
        assert_eq!(s.ws.model.as_deref(), Some("A"));
    }

    #[test]
    fn an_idle_model_unloads_after_the_chosen_delay() {
        let mut s = ready();
        s.clock = 100.0;
        s.prefs.idle_unload = prefs::IdleUnload::OneMinute;
        assert_eq!(s.check_idle_unload(), Some(60.0));
        s.clock = 130.0;
        assert_eq!(s.check_idle_unload(), Some(30.0));
        // Work restarts the count.
        s.active = Some(Active {
            request_id: "r".into(),
            conversation: "c".into(),
            message: "m".into(),
            started: 130.0,
        });
        assert_eq!(s.check_idle_unload(), None);
        s.active = None;
        s.clock = 140.0;
        assert_eq!(s.check_idle_unload(), Some(60.0));
        s.prefs.idle_unload = prefs::IdleUnload::Never;
        s.clock = 1000.0;
        assert_eq!(s.check_idle_unload(), None);
        assert!(
            matches!(s.engine, EngineState::Ready { .. }),
            "never: kept loaded"
        );
        s.prefs.idle_unload = prefs::IdleUnload::OneMinute;
        assert_eq!(s.check_idle_unload(), Some(60.0));
        s.clock = 1060.0;
        assert_eq!(s.check_idle_unload(), None);
        assert!(
            matches!(s.engine, EngineState::Idle),
            "unloaded once the delay passed"
        );
    }

    #[test]
    fn memory_saving_is_sent_only_when_the_engine_supports_it() {
        let mut s = ready();
        let conversation = s.ws.conversations[0].id.clone();
        let a = Active {
            request_id: "r".into(),
            conversation,
            message: "m".into(),
            started: 0.0,
        };
        let set = |s: &mut State, on: bool| {
            if let EngineState::Ready { info, .. } = &mut s.engine {
                info.memory_saver_supported = on
            }
        };
        for (enabled, supported, sent) in [
            (false, true, false),
            (true, false, false),
            (true, true, true),
        ] {
            s.prefs.memory_saver = enabled;
            set(&mut s, supported);
            assert_eq!(
                s.generate_request(&a)["memory_saver"],
                serde_json::json!(sent),
                "{enabled} {supported}"
            );
        }
    }

    #[test]
    fn reasoning_choices_and_token_limits_are_shared_with_the_app() {
        let scratch = Scratch::new("model");
        let mut s = ready();
        s.defaults = Some(scratch.handle());
        let (path, model) = (s.models[0].path.clone(), s.ws.model.clone().unwrap());
        s.reasoning_support = reasoning::Support::detect(
            "{% set effort_map = {'none': 0, 'low': 0.3, 'high': 0.9} %}{{ reasoning_effort }}",
        );
        s.set_reasoning_level(reasoning::Effort::Low);
        assert_eq!(
            scratch.0.string(&prefs::key::reasoning(&path)).as_deref(),
            Some("low")
        );
        s.reasoning_choices.clear();
        s.refresh_reasoning();
        assert_eq!(
            s.reasoning_choices.get(&path),
            Some(&reasoning::Effort::Low),
            "read back from the shared key"
        );
        s.reset_reasoning_level();
        assert_eq!(scratch.0.string(&prefs::key::reasoning(&path)), None);
        scratch.0.set_int_map(
            prefs::key::CONTEXT_LENGTHS,
            &HashMap::from([("Other".into(), 4096)]),
        );
        s.context_draft = TextEdit::new("8192");
        s.save_context_and_reload();
        assert_eq!(
            scratch.0.int_map(prefs::key::CONTEXT_LENGTHS),
            HashMap::from([("Other".into(), 4096), (model, 8192)]),
            "the other models' lengths are kept"
        );
    }

    #[test]
    fn reasoning_follows_the_template_and_the_engine() {
        let mut s = ready();
        let path = s.models[0].path.clone();
        // A template with two names for one native effort; the engine accepts most names.
        s.reasoning_support = reasoning::Support::detect(
            "{% set effort_map = {'none': 0, 'low': 0.3, 'high': 0.9, 'max': 0.9} %}{% set e = effort_map[reasoning_effort] if reasoning_effort else 0.9 %}",
        );
        use reasoning::Effort::*;
        assert_eq!(s.reasoning_levels(), vec![None, Low, Max]);
        assert_eq!(
            (s.reasoning_level(), s.request_reasoning_effort()),
            (Some(Max), Option::None),
            "the template default is not sent"
        );
        s.set_reasoning_level(Medium);
        assert!(
            s.reasoning_choices.is_empty(),
            "a level the template lacks is refused"
        );
        s.set_reasoning_level(Low);
        assert_eq!(s.request_reasoning_effort(), Some("low"));
        // A saved alias maps to the level the engine knows.
        s.reasoning_choices.insert(path.clone(), High);
        assert_eq!(s.effective_reasoning_choice(), Some(Max));
        s.reset_reasoning_level();
        assert_eq!(s.effective_reasoning_choice(), Option::None);
        // An engine without the control: no menu, nothing sent.
        s.reasoning_choices.insert(path, Low);
        if let EngineState::Ready { info, .. } = &mut s.engine {
            info.reasoning_supported = false
        }
        assert!(s.reasoning_levels().is_empty());
        assert_eq!(s.request_reasoning_effort(), Option::None);
    }

    #[test]
    fn presets_apply_to_catalog_models_and_the_sliders_persist() {
        let mut s = ready();
        assert!(s.sampling_presets().is_empty(), "outside the catalog");
        s.models[0].path = "/m/Qwen3.6-35B-A3B-exl3-2.49bpw".into();
        assert_eq!(s.sampling_presets().len(), 3);
        s.apply_preset("instruct");
        let sp = s.sampling.clone();
        assert_eq!(
            (sp.temperature, sp.top_k, sp.top_p, sp.presence_penalty),
            (0.7, 20, 0.8, 1.5)
        );
        assert!(
            s.preset_active(&s.sampling_presets()[2]) && !s.preset_active(&s.sampling_presets()[0])
        );
        s.apply_preset("nope");
        assert_eq!(s.sampling.temperature, 0.7);
        s.sync_sampling();
        assert_eq!((s.ws.temperature, s.ws.top_k), (0.7, 20));
        assert_eq!(
            s.ws.extra.get("topP").and_then(serde_json::Value::as_f64),
            Some(0.8)
        );
        // A reopened workspace gets them back; invalid saved values fall back.
        let mut t = State::default();
        t.ws = s.ws.clone();
        t.ws.extra
            .insert("presencePenalty".into(), serde_json::json!(9.0));
        t.restore_sampling();
        assert_eq!(
            (
                t.sampling.temperature,
                t.sampling.top_p,
                t.sampling.presence_penalty
            ),
            (0.7, 0.8, 0.0)
        );
        // A generation in progress keeps the settings.
        s.engine = EngineState::Loading("m".into());
        s.draft = TextEdit::new("Hi");
        s.send(&mut Tx::default());
        s.apply_preset("thinking");
        assert_eq!(s.sampling.temperature, 0.7);
    }

    #[test]
    fn delete_and_pin_change_the_history() {
        let mut s = ready();
        let id = s.ws.conversations[0].id.clone();
        s.select(id.clone());
        s.toggle_pin(&id);
        assert_eq!(s.ws.conversations[0].pinned, Some(true));
        s.toggle_pin(&id);
        assert_eq!(s.ws.conversations[0].pinned, None);
        s.delete(&id);
        assert!(s.selected.is_none() && !s.ws.conversations.iter().any(|c| c.id == id));
    }

    #[test]
    fn nano_thinking_and_recommended_settings_follow_the_active_model() {
        let mut s = ready();
        s.models[0].model_type = "mistral_large5".into();
        s.refresh_reasoning();
        use reasoning::Effort::*;
        if let EngineState::Ready { info, .. } = &mut s.engine {
            info.reasoning_supported = true;
            info.reasoning_levels = Some(vec![None, Low, High, Max]);
        }
        assert_eq!(s.reasoning_levels(), [None, Low, High, Max]);
        assert_eq!(s.request_reasoning_effort(), Some("high"));
        s.set_reasoning_level(Max);
        s.set_reasoning_level(Medium);
        assert_eq!(s.request_reasoning_effort(), Some("max"));
        s.set_reasoning_level(None);
        assert_eq!(s.request_reasoning_effort(), Some("none"));
        assert_eq!(s.sampling_presets(), &[presets::NANO]);
        s.apply_preset("nano");
        let sp = &s.sampling;
        assert_eq!(
            (
                sp.temperature,
                sp.top_k,
                sp.top_p,
                sp.repetition_penalty,
                sp.presence_penalty
            ),
            (1., 0, 1., 1., 0.)
        );
        assert_eq!(s.sampling_min_p(), Some(0.005));
        assert_eq!(s.request_reasoning_effort(), Some("none"));
        s.reset_reasoning_level();
        assert_eq!(s.request_reasoning_effort(), Some("high"));
        s.sampling.top_k = 80;
        assert!(s.sampling_min_p().is_none());
        s.apply_preset("nano");
        if let EngineState::Ready { info, .. } = &mut s.engine {
            info.reasoning_supported = false;
        }
        assert!(s.request_reasoning_effort().is_none());
        s.models[0].model_type = "qwen3".into();
        assert!(s.sampling_min_p().is_none());
    }

    fn nano_loading_with_mcp(name: String) -> State {
        let mut s = ready();
        s.models[0].name = name.clone();
        s.models[0].model_type = "mistral_large5".into();
        s.ws.model = Some(name.clone());
        s.engine = EngineState::Loading(name);
        s.prefs.mcp = true;
        s.draft = TextEdit::new("salut tu vas bien ?");
        s.send(&mut Tx::default());
        assert!(s.pending_send);
        s
    }

    #[test]
    fn nano_chat_keeps_mcp_for_other_models_only() {
        let mut s = nano_loading_with_mcp("nano".into());
        let (file, _inbox) = recorder(&mut s);
        s.mcp.updating = true;
        s.mcp.update_id = Some("old".into());
        s.mcp.tools = 3;
        s.apply(
            engine::parse(r#"{"type":"ready","model":"nano","context_limit":131072}"#).unwrap(),
        );
        let requests = sent_count(&file, 1);
        s.retire_bridge();
        let _ = std::fs::remove_file(file);
        assert_eq!(requests.len(), 1);
        let r = &requests[0];
        assert_eq!(r["type"], "generate");
        assert_eq!(r["mcp_enabled"], false);
        assert_eq!(r["mtp"], false);
        assert_eq!(
            r["messages"].as_array().unwrap().last().unwrap()["content"],
            "salut tu vas bien ?"
        );
        assert!(s.prefs.mcp && !s.mcp.updating && s.mcp.update_id.is_none());
        assert_eq!(s.mcp.tools, 0);
        let active = s.active.clone().unwrap();
        s.prefs.mcp = false;
        assert_eq!(s.generate_request(&active)["mcp_enabled"], false);
        s.prefs.mcp = true;
        s.models[0].model_type = "qwen4_moe".into();
        assert_eq!(s.generate_request(&active)["mcp_enabled"], true);
        s.prefs.mcp = false;
        assert_eq!(s.generate_request(&active)["mcp_enabled"], false);
    }

    #[test]
    #[ignore = "requires an Apple GPU, MLXL3_TEST_DESKTOP_APP and a registered Nano MLXL3_TEST_CHECKPOINT"]
    fn packaged_nano_chat_with_mcp_preference() {
        use std::time::{Duration, Instant};
        let name = std::env::var("MLXL3_TEST_CHECKPOINT").unwrap();
        let mut s = nano_loading_with_mcp(name);
        s.sampling.temperature = 0.;
        s.sampling.max_tokens = 96;
        let exe = std::path::PathBuf::from(std::env::var_os("MLXL3_TEST_DESKTOP_APP").unwrap())
            .join("Contents/Resources/runtime/mlxl3");
        let inbox = engine::Inbox::new(std::sync::Arc::new(|| {}));
        let _guard = engine::InboxGuard(inbox.clone());
        s.inbox = Some(inbox.clone());
        s.bridge_executable = Some(exe);
        assert!(s.load_model());
        let deadline = Instant::now() + Duration::from_secs(120);
        while s.generating() && Instant::now() < deadline {
            for event in inbox.drain() {
                s.apply(event);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        s.retire_bridge();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !s.bridges_gone() {
            assert!(Instant::now() < deadline, "engine still running");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!s.generating() && s.prefs.mcp);
        let reply = s.conversation().unwrap().messages.last().unwrap();
        assert!(reply.error.is_none(), "{:?}", reply.error);
        assert!(matches!(
            s.engine,
            EngineState::Ready {
                context_limit: Some(131072),
                ..
            }
        ));
        assert_eq!(reply.role, "assistant");
        assert!(!reply.content.trim().is_empty() && !reply.was_streaming);
        println!("{}", reply.content);
    }

    #[test]
    fn a_turn_streams_its_tools_and_carries_mcp_and_memories() {
        let mut s = ready();
        let (file, _inbox) = recorder(&mut s);
        s.prefs.memories = true;
        assert!(s.add_memory("  I code in Rust \n and Swift  ").is_none());
        assert_eq!(s.memories()[0].text, "I code in Rust and Swift");
        assert_eq!(s.add_memory(" \n "), Some("Le souvenir est vide.".into()));
        s.prefs.mcp = true;
        s.new_chat();
        s.draft = TextEdit::new("hi");
        s.send(&mut Tx::default());
        // A memory added after the first message stays out of this conversation's prompt.
        assert!(s.add_memory("Later").is_none());
        let a = s.active.clone().unwrap();
        let r = s.generate_request(&a);
        assert_eq!(r["mcp_enabled"], serde_json::json!(true));
        assert_eq!(r["messages"][0]["role"], "system");
        assert_eq!(
            r["messages"][0]["content"].as_str().unwrap(),
            format!("{}\n- I code in Rust and Swift", memories::INSTRUCTION)
        );
        // An edit applies everywhere; memories off: no block.
        let first = s.memories()[0].id.clone();
        assert!(s.update_memory(&first, "Rust only").is_none());
        assert!(
            s.generate_request(&a)["messages"][0]["content"]
                .as_str()
                .unwrap()
                .ends_with("- Rust only")
        );
        s.prefs.memories = false;
        assert_ne!(s.generate_request(&a)["messages"][0]["role"], "system");
        assert_eq!(sent_count(&file, 1)[0]["type"], "generate");
        // The live parts, as `ChatMessage` keeps them.
        let rid = a.request_id.clone();
        s.apply(Event::Status {
            request_id: rid.clone(),
            text: "Lecture du contexte · 4 / 8".into(),
            phase: Some("prefill".into()),
        });
        s.apply(Event::Delta {
            request_id: rid.clone(),
            phase: Phase::Thinking,
            text: "plan".into(),
        });
        s.apply(Event::ToolStart {
            request_id: rid.clone(),
            id: "t1".into(),
            server: Some("exa".into()),
            name: "web_search_exa".into(),
            arguments: Some("{\"query\":\"x\"}".into()),
        });
        s.apply(Event::ToolStart {
            request_id: "other".into(),
            id: "t9".into(),
            server: None,
            name: "bash".into(),
            arguments: None,
        });
        s.apply(Event::ToolResult {
            request_id: rid.clone(),
            id: "t1".into(),
            result: Some("found".into()),
            error: false,
        });
        s.apply(Event::Delta {
            request_id: rid.clone(),
            phase: Phase::Answer,
            text: "done".into(),
        });
        s.apply(Event::Complete {
            request_id: rid,
            stats: None,
            answer: None,
            stop_reason: None,
            context_full: false,
        });
        let m = s.conversation().unwrap().messages.last().unwrap().clone();
        let kinds: Vec<_> = timeline::parts(&m, None)
            .into_iter()
            .map(|p| p.kind)
            .collect();
        use timeline::PartKind::*;
        assert_eq!(kinds, [Processing, Thinking, Tool, Answer]);
        assert_eq!(
            (
                m.content.as_str(),
                m.thinking.as_str(),
                timeline::activities(&m).len()
            ),
            ("done", "plan", 1),
            "another turn's tool is not ours"
        );
        assert!(!serde_json::to_string(&m).unwrap().contains("_clock"));
        // MCP: the switch sends `set_mcp`; only the status that answers it counts.
        s.prefs.mcp = false;
        s.mcp_set_enabled(true);
        let set = sent_count(&file, 2)[1].clone();
        assert_eq!(
            (set["type"].as_str(), set["enabled"].as_bool()),
            (Some("set_mcp"), Some(true))
        );
        assert!(s.mcp.updating);
        s.apply(Event::McpStatus {
            request_id: Some("stale".into()),
            servers: 9,
            tools: 9,
            errors: Default::default(),
            catalog: None,
        });
        assert!(s.mcp.updating && s.mcp.servers == 0);
        s.apply(Event::McpStatus {
            request_id: set["request_id"].as_str().map(String::from),
            servers: 2,
            tools: 5,
            errors: [("exa".to_string(), "down".to_string())].into(),
            catalog: None,
        });
        assert!(!s.mcp.updating);
        assert_eq!(
            (
                s.mcp.servers,
                s.mcp.tools,
                mcp_view::status_line(&s).as_str()
            ),
            (2, 5, "2 serveur(s) connecté(s) · 5 outil(s)")
        );
        s.mcp_set_enabled(true);
        assert_eq!(sent(&file).len(), 2, "no request when nothing changes");
        let _ = std::fs::remove_file(&file);
    }
}
