//! The preferences the window keeps, with the SwiftUI app's keys, raw values, defaults and
//! legacy mappings (`DesktopPreferences.swift`, `DesktopExperience.swift`,
//! `ModelIdleUnload.swift`, `StudioModel` setters at main 62754f63a). They load from and save
//! to the shared defaults domain (`defaults.rs`), one key per changed value, as the setters do.

use std::collections::{HashMap, HashSet};

use rune::Color;

use crate::Theme;
use crate::defaults::Defaults;
use crate::i18n::l;

/// A stored enumeration: its raw value in the defaults and its title in the menus.
pub trait Choice: Sized + Copy + PartialEq + 'static {
    const ALL: &'static [Self];
    fn raw(self) -> &'static str;
    fn title(self) -> &'static str;
    fn parse(raw: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|c| c.raw() == raw)
    }
    fn index(self) -> usize {
        Self::ALL.iter().position(|c| *c == self).unwrap_or(0)
    }
}

macro_rules! choice {
    ($(#[$m:meta])* $name:ident { $($case:ident = $raw:literal : $fr:literal / $en:literal),+ $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
        pub enum $name { $($case),+ }
        impl Choice for $name {
            const ALL: &'static [Self] = &[$(Self::$case),+];
            fn raw(self) -> &'static str { match self { $(Self::$case => $raw),+ } }
            fn title(self) -> &'static str { match self { $(Self::$case => l($fr, $en)),+ } }
        }
    };
}

choice!(
    /// Keep existing style indices stable for the settings tiles.
    Style { Graphite = "graphite": "Graphite" / "Graphite", Minimal = "minimal": "Épuré" / "Minimal",
        AuroraAscii = "auroraASCII": "Aurora ASCII" / "Aurora ASCII", Aurora = "aurora": "Aurora" / "Aurora",
        Estampe = "estampe": "Estampe" / "Woodcut" });
choice!(
    /// `AppAccent`.
    Accent { Neutral = "neutral": "Neutre" / "Neutral", Rose = "rose": "Rose" / "Rose", Amber = "amber": "Ambre" / "Amber",
        Custom = "custom": "Personnalisée" / "Custom" });
choice!(
    /// `ConversationDensity`: the gap between messages.
    Density { Tight = "tight": "Serré" / "Tight", Compact = "compact": "Compact" / "Compact",
        Comfortable = "comfortable": "Confort" / "Comfortable", Spacious = "spacious": "Aéré" / "Spacious",
        ExtraSpacious = "extraSpacious": "Très aéré" / "Extra spacious" });
choice!(
    /// `SidebarWidth`.
    SidebarWidth { Compact = "compact": "Étroite" / "Narrow", Standard = "standard": "Normale" / "Standard", Wide = "wide": "Large" / "Wide" });
choice!(
    /// `ConversationFont`: the messages' typeface.
    MessageFont { Standard = "standard": "Schibsted Grotesk" / "Schibsted Grotesk", Rounded = "rounded": "Arrondie" / "Rounded",
        Serif = "serif": "Avec empattements" / "Serif", Monospaced = "monospaced": "OpenMono" / "OpenMono" });
choice!(
    /// `MessageBubbleStyle`: your messages' bubble.
    Bubbles { Subtle = "subtle": "Discrète" / "Subtle", Outlined = "outlined": "Contour" / "Outline", Tinted = "tinted": "Colorée" / "Tinted" });
choice!(
    /// `ConversationReadingWidth`.
    ReadingWidth { Narrow = "narrow": "Étroite" / "Narrow", Centered = "centered": "Centrée" / "Centered", Wide = "wide": "Large" / "Wide" });
choice!(
    /// `ModelIdleUnloadDelay`.
    IdleUnload { Never = "never": "Jamais" / "Never", OneMinute = "1m": "1 minute" / "1 minute", FiveMinutes = "5m": "5 minutes" / "5 minutes",
        TenMinutes = "10m": "10 minutes" / "10 minutes", FifteenMinutes = "15m": "15 minutes" / "15 minutes",
        ThirtyMinutes = "30m": "30 minutes" / "30 minutes", OneHour = "1h": "1 heure" / "1 hour", TwoHours = "2h": "2 heures" / "2 hours" });
choice!(
    /// `UpdateChannel`.
    Channel { Stable = "stable": "Stable" / "Stable", Beta = "beta": "Bêta" / "Beta" });
choice!(
    /// `AppTheme`'s titles; the raw values are `Theme`'s.
    ThemeChoice { System = "system": "Système" / "System", Light = "light": "Clair" / "Light", Dark = "dark": "Sombre" / "Dark" });

impl Style {
    pub fn is_graphite(self) -> bool {
        matches!(self, Style::Graphite | Style::Minimal | Style::Estampe)
    }
    /// The accent a style is designed around; choosing the style applies it.
    pub fn accent(self) -> Accent {
        Accent::Neutral
    }
    pub fn detail(self) -> &'static str {
        match self {
            Style::Estampe => l(
                "Montagnes en caractères, reflets sur le lac et barre latérale repliable.",
                "Mountains in type, lake reflections and a collapsible sidebar.",
            ),
            Style::Graphite => l(
                "Neutres chauds et trame de caractères monochrome sur l’accueil.",
                "Warm neutrals and a monochrome character texture on the home screen.",
            ),
            Style::Minimal => l(
                "Graphite sans aucun fond, pour la concentration.",
                "Graphite with nothing behind the work.",
            ),
            Style::AuroraAscii => l(
                "Une trame de caractères en nuances de gris.",
                "A background of characters in shades of grey.",
            ),
            Style::Aurora => l(
                "Une lumière douce en nuances de gris, sans caractères.",
                "Soft monochrome light without characters.",
            ),
        }
    }
    /// The palette and light family the window draws with.
    pub fn look(self) -> crate::aurora::Look {
        if self == Style::Estampe {
            crate::aurora::Look::Estampe
        } else if self.is_graphite() {
            crate::aurora::Look::GraphiteHome
        } else {
            crate::aurora::Look::AuroraAscii
        }
    }
}

impl Density {
    pub fn spacing(self) -> f32 {
        match self {
            Density::Tight => 12.0,
            Density::Compact => 22.0,
            Density::Comfortable => 38.0,
            Density::Spacious => 54.0,
            Density::ExtraSpacious => 72.0,
        }
    }
}

impl SidebarWidth {
    pub fn points(self) -> f32 {
        match self {
            SidebarWidth::Compact => 208.0,
            SidebarWidth::Standard => 232.0,
            SidebarWidth::Wide => 280.0,
        }
    }
}

impl ReadingWidth {
    pub fn message_maximum(self) -> f32 {
        match self {
            ReadingWidth::Narrow => 620.0,
            ReadingWidth::Centered => 820.0,
            ReadingWidth::Wide => f32::INFINITY,
        }
    }
    pub fn composer_maximum(self) -> f32 {
        match self {
            ReadingWidth::Narrow => 590.0,
            ReadingWidth::Centered => 790.0,
            ReadingWidth::Wide => f32::INFINITY,
        }
    }
}

impl IdleUnload {
    pub fn seconds(self) -> Option<f64> {
        match self {
            IdleUnload::Never => None,
            IdleUnload::OneMinute => Some(60.0),
            IdleUnload::FiveMinutes => Some(300.0),
            IdleUnload::TenMinutes => Some(600.0),
            IdleUnload::FifteenMinutes => Some(900.0),
            IdleUnload::ThirtyMinutes => Some(1800.0),
            IdleUnload::OneHour => Some(3600.0),
            IdleUnload::TwoHours => Some(7200.0),
        }
    }
}

impl ThemeChoice {
    pub fn of(t: Theme) -> ThemeChoice {
        match t {
            Theme::System => ThemeChoice::System,
            Theme::Light => ThemeChoice::Light,
            Theme::Dark => ThemeChoice::Dark,
        }
    }
    pub fn theme(self) -> Theme {
        match self {
            ThemeChoice::System => Theme::System,
            ThemeChoice::Light => Theme::Light,
            ThemeChoice::Dark => Theme::Dark,
        }
    }
}

/// `CustomAccent`: six hexadecimal digits, upper case; anything else is the default.
pub const DEFAULT_CUSTOM_ACCENT: &str = "808080";

pub fn normalized_hex(value: Option<&str>) -> String {
    match value {
        Some(v) if v.len() == 6 && v.bytes().all(|b| b.is_ascii_hexdigit()) => {
            v.to_ascii_uppercase()
        }
        _ => DEFAULT_CUSTOM_ACCENT.into(),
    }
}

fn hex_color(v: u32) -> Color {
    rune::color::hex(&format!("#{v:06x}")).unwrap()
}

/// `AppAccent.color` (light, dark), or the custom colour; `Neutral` is the style's own accent.
pub fn accent_color(accent: Accent, custom: &str, dark: bool, neutral: Color) -> Color {
    let pick = |light: u32, dark_v: u32| hex_color(if dark { dark_v } else { light });
    match accent {
        Accent::Rose => pick(0x97345D, 0xE89BB9),
        Accent::Amber => pick(0x8E4B18, 0xF0B782),
        Accent::Neutral => neutral,
        Accent::Custom => {
            hex_color(u32::from_str_radix(&normalized_hex(Some(custom)), 16).unwrap_or(0x808080))
        }
    }
}

/// `ResponseTextSize`: 12…24 pt in whole points, 15 by default.
pub const TEXT_SIZE_DEFAULT: f32 = 15.0;
pub fn normalized_text_size(v: f64) -> f32 {
    if !v.is_finite() {
        return TEXT_SIZE_DEFAULT;
    }
    v.round().clamp(12.0, 24.0) as f32
}

pub mod key {
    pub const THEME: &str = "studio.theme";
    pub const STYLE: &str = "studio.style";
    pub const ACCENT: &str = "studio.accent";
    pub const CUSTOM_ACCENT: &str = "studio.customAccent";
    pub const DENSITY: &str = "studio.conversationDensity";
    pub const SIDEBAR_WIDTH: &str = "studio.sidebarWidth";
    pub const SIDEBAR_VISIBLE: &str = "studio.sidebarVisible";
    pub const FONT: &str = "studio.conversationFont";
    pub const BUBBLES: &str = "studio.messageBubbleStyle";
    pub const READING_WIDTH: &str = "studio.readingWidth";
    pub const TEXT_SIZE: &str = "studio.responseTextSize";
    pub const LANGUAGE: &str = "studio.language";
    pub const NOTIFY: &str = "studio.completionNotificationsEnabled";
    pub const RESUME_TASK: &str = "trellis.resumeTask";
    pub const INSPECTOR_VISIBLE: &str = "trellis.inspectorVisible";
    pub const LOAD_ON_STARTUP: &str = "studio.loadModelOnStartup";
    pub const STARTUP_MODEL: &str = "studio.startupModelPath";
    pub const IDLE_UNLOAD: &str = "studio.modelIdleUnloadDelay";
    pub const MEMORY_SAVER: &str = "studio.memorySaverEnabled";
    pub const MCP: &str = "studio.mcpEnabled";
    pub const MEMORIES: &str = "studio.memoriesEnabled";
    pub const AUTOSAVE_IMAGES: &str = "image21AutoSaveGeneratedImages";
    pub const CHANNEL: &str = "updates.channel";
    pub const COLLAPSED_FOLDERS: &str = "studio.agentFolders.collapsed";
    pub const CONTEXT_LENGTHS: &str = "studio.contextLengths";
    pub fn reasoning(model_path: &str) -> String {
        format!("studio.reasoning.{model_path}")
    }
}

/// Everything the window saves, but the theme, the sidebar's visibility and the collapsed
/// folders, which `State` keeps as before.
#[derive(Clone, PartialEq, Debug)]
pub struct Prefs {
    pub style: Style,
    pub accent: Accent,
    pub custom_accent: String,
    pub density: Density,
    pub sidebar_width: SidebarWidth,
    pub font: MessageFont,
    pub bubbles: Bubbles,
    pub reading_width: ReadingWidth,
    pub text_size: f32,
    pub french: bool,
    pub notify: bool,
    pub resume_task: bool,
    pub load_on_startup: bool,
    pub startup_model: String,
    pub idle_unload: IdleUnload,
    pub memory_saver: bool,
    pub mcp: bool,
    pub memories: bool,
    pub autosave_images: bool,
    pub channel: Channel,
}

impl Default for Prefs {
    /// A fresh install: every key absent.
    fn default() -> Self {
        Prefs {
            style: Style::Estampe,
            accent: Accent::Neutral,
            custom_accent: DEFAULT_CUSTOM_ACCENT.into(),
            density: Density::Comfortable,
            sidebar_width: SidebarWidth::Standard,
            font: MessageFont::Standard,
            bubbles: Bubbles::Subtle,
            reading_width: ReadingWidth::Centered,
            text_size: TEXT_SIZE_DEFAULT,
            french: true,
            notify: false,
            resume_task: false,
            load_on_startup: true,
            startup_model: String::new(),
            idle_unload: IdleUnload::FifteenMinutes,
            memory_saver: false,
            mcp: false,
            memories: false,
            autosave_images: false,
            channel: Channel::Stable,
        }
    }
}

/// `AppTheme.load`: the retired paper, sand and lavender themes were light; dark by default.
pub fn load_theme(d: &Defaults) -> Theme {
    match d.string(key::THEME).as_deref() {
        Some("paper" | "sand" | "lavender") => Theme::Light,
        Some(v) => ThemeChoice::parse(v).map_or(Theme::Dark, ThemeChoice::theme),
        None => Theme::Dark,
    }
}

/// A stored boolean (or 0/1) takes precedence over the style's initial layout.
pub fn load_sidebar_visible(d: &Defaults) -> bool {
    d.bool(key::SIDEBAR_VISIBLE)
        .or_else(|| {
            d.number(key::SIDEBAR_VISIBLE)
                .filter(|n| *n == 0.0 || *n == 1.0)
                .map(|n| n != 0.0)
        })
        .unwrap_or_else(|| parsed(d, key::STYLE, Style::Estampe) != Style::Estampe)
}

pub fn load_collapsed(d: &Defaults) -> HashSet<String> {
    d.strings(key::COLLAPSED_FOLDERS)
        .unwrap_or_default()
        .into_iter()
        .collect()
}

fn parsed<T: Choice>(d: &Defaults, k: &str, default: T) -> T {
    d.string(k).and_then(|v| T::parse(&v)).unwrap_or(default)
}

impl Prefs {
    pub fn load(d: &Defaults) -> Prefs {
        let accent = match d.string(key::ACCENT).as_deref() {
            Some("sage" | "mint" | "violet") => Accent::Neutral,
            Some("coral") => Accent::Rose,
            Some(v) => Accent::parse(v).unwrap_or(Accent::Neutral),
            None => Accent::Neutral,
        };
        Prefs {
            style: parsed(d, key::STYLE, Style::Estampe),
            accent,
            custom_accent: match normalized_hex(d.string(key::CUSTOM_ACCENT).as_deref()) {
                // Older resets saved the old swatch even when it was not selected.
                hex if hex == "BBA4F3" && accent != Accent::Custom => DEFAULT_CUSTOM_ACCENT.into(),
                hex => hex,
            },
            density: parsed(d, key::DENSITY, Density::Comfortable),
            sidebar_width: parsed(d, key::SIDEBAR_WIDTH, SidebarWidth::Standard),
            font: parsed(d, key::FONT, MessageFont::Standard),
            bubbles: parsed(d, key::BUBBLES, Bubbles::Subtle),
            reading_width: parsed(d, key::READING_WIDTH, ReadingWidth::Centered),
            text_size: d
                .number(key::TEXT_SIZE)
                .map_or(TEXT_SIZE_DEFAULT, normalized_text_size),
            french: d.string(key::LANGUAGE).as_deref() != Some("en"),
            notify: d.flag(key::NOTIFY),
            resume_task: d.bool(key::RESUME_TASK) == Some(true),
            load_on_startup: d.bool(key::LOAD_ON_STARTUP).unwrap_or(true),
            startup_model: d.string(key::STARTUP_MODEL).unwrap_or_default(),
            idle_unload: parsed(d, key::IDLE_UNLOAD, IdleUnload::FifteenMinutes),
            memory_saver: d.flag(key::MEMORY_SAVER),
            mcp: d.flag(key::MCP),
            memories: d.flag(key::MEMORIES),
            autosave_images: d.flag(key::AUTOSAVE_IMAGES),
            channel: parsed(d, key::CHANNEL, Channel::Stable),
        }
    }

    /// Writes the keys whose value differs from `old`, with the types the app writes.
    pub fn save_changes(&self, old: &Prefs, d: &Defaults) {
        macro_rules! raw { ($($f:ident => $k:expr),+) => { $(if self.$f != old.$f { d.set_string($k, self.$f.raw()) })+ } }
        macro_rules! flag { ($($f:ident => $k:expr),+) => { $(if self.$f != old.$f { d.set_bool($k, self.$f) })+ } }
        raw!(style => key::STYLE, accent => key::ACCENT, density => key::DENSITY, sidebar_width => key::SIDEBAR_WIDTH, font => key::FONT,
            bubbles => key::BUBBLES, reading_width => key::READING_WIDTH, idle_unload => key::IDLE_UNLOAD, channel => key::CHANNEL);
        flag!(resume_task => key::RESUME_TASK, notify => key::NOTIFY, load_on_startup => key::LOAD_ON_STARTUP, memory_saver => key::MEMORY_SAVER, mcp => key::MCP,
            memories => key::MEMORIES, autosave_images => key::AUTOSAVE_IMAGES);
        if self.custom_accent != old.custom_accent {
            d.set_string(key::CUSTOM_ACCENT, &self.custom_accent)
        }
        if self.text_size != old.text_size {
            d.set_f64(key::TEXT_SIZE, self.text_size as f64)
        }
        if self.french != old.french {
            d.set_string(key::LANGUAGE, if self.french { "fr" } else { "en" })
        }
        if self.startup_model != old.startup_model {
            d.set_string(key::STARTUP_MODEL, &self.startup_model)
        }
    }
}

/// What was last written, to write only changes (and nothing at launch).
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Saved {
    pub prefs: Prefs,
    pub theme: Option<Theme>,
    pub sidebar: Option<bool>,
    pub inspector: bool,
    pub collapsed: HashSet<String>,
}

/// `studio.contextLengths[name] = value`, keeping the other models' entries as stored.
pub fn save_context_length(d: &Defaults, name: &str, value: i64) {
    let mut all: HashMap<String, i64> = d.int_map(key::CONTEXT_LENGTHS);
    all.insert(name.to_string(), value);
    d.set_int_map(key::CONTEXT_LENGTHS, &all)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> Defaults {
        Defaults::open(&format!("io.mlxl3.rune.test.{}.{tag}", std::process::id())).unwrap()
    }

    #[test]
    fn a_fresh_domain_loads_the_apps_defaults() {
        let d = scratch("fresh");
        assert_eq!(Prefs::load(&d), Prefs::default());
        assert_eq!(
            (
                load_theme(&d),
                load_sidebar_visible(&d),
                load_collapsed(&d).len()
            ),
            (Theme::Dark, false, 0)
        );
        d.remove_domain();
    }

    #[test]
    fn stored_values_legacy_names_and_garbage_load_as_the_app_loads_them() {
        let d = scratch("legacy");
        for (stored, theme) in [
            ("paper", Theme::Light),
            ("sand", Theme::Light),
            ("lavender", Theme::Light),
            ("system", Theme::System),
            ("light", Theme::Light),
            ("dark", Theme::Dark),
            ("Dark", Theme::Dark),
            ("", Theme::Dark),
        ] {
            d.set_string(key::THEME, stored);
            assert_eq!(load_theme(&d), theme, "{stored}");
        }
        for (stored, accent) in [
            ("violet", Accent::Neutral),
            ("sage", Accent::Neutral),
            ("mint", Accent::Neutral),
            ("coral", Accent::Rose),
            ("amber", Accent::Amber),
            ("custom", Accent::Custom),
            ("teal", Accent::Neutral),
        ] {
            d.set_string(key::ACCENT, stored);
            assert_eq!(Prefs::load(&d).accent, accent, "{stored}");
        }
        d.set_string(key::ACCENT, "violet");
        d.set_string(key::CUSTOM_ACCENT, "BBA4F3");
        let retired = Prefs::load(&d);
        assert_eq!(retired.accent, Accent::Neutral);
        assert_eq!(retired.custom_accent, DEFAULT_CUSTOM_ACCENT);
        d.set_string(key::ACCENT, "custom");
        for (stored, hex) in [
            ("bba4f3", "BBA4F3"),
            ("12abEF", "12ABEF"),
            ("12345", DEFAULT_CUSTOM_ACCENT),
            ("12345G", DEFAULT_CUSTOM_ACCENT),
            ("1234567", DEFAULT_CUSTOM_ACCENT),
            ("ÉÉÉ", DEFAULT_CUSTOM_ACCENT),
        ] {
            d.set_string(key::CUSTOM_ACCENT, stored);
            assert_eq!(Prefs::load(&d).custom_accent, hex, "{stored}");
        }
        // Text size: a number only (a boolean is not one), rounded and clamped to 12…24.
        for (v, size) in [
            (17.4, 17.0),
            (17.5, 18.0),
            (3.0, 12.0),
            (99.0, 24.0),
            (f64::NAN, 15.0),
        ] {
            d.set_f64(key::TEXT_SIZE, v);
            assert_eq!(Prefs::load(&d).text_size, size, "{v}");
        }
        d.remove(key::TEXT_SIZE);
        d.set_bool(key::TEXT_SIZE, true);
        assert_eq!(Prefs::load(&d).text_size, 15.0);
        d.set_string(key::TEXT_SIZE, "20");
        assert_eq!(Prefs::load(&d).text_size, 15.0);
        // Load on startup: only a stored boolean counts (`StartupModelPreference`).
        d.set_bool(key::LOAD_ON_STARTUP, false);
        assert!(!Prefs::load(&d).load_on_startup);
        // (`setObject:` keeps the stored object when the new one is equal, `@NO == 0.0`.)
        d.remove(key::LOAD_ON_STARTUP);
        d.set_f64(key::LOAD_ON_STARTUP, 0.0);
        assert!(Prefs::load(&d).load_on_startup);
        // Unknown raw values fall back to the defaults.
        d.set_string(key::STYLE, "aurora");
        d.set_string(key::DENSITY, "huge");
        d.set_string(key::IDLE_UNLOAD, "3m");
        d.set_string(key::LANGUAGE, "de");
        let p = Prefs::load(&d);
        assert_eq!(
            (p.style, p.density, p.idle_unload, p.french),
            (
                Style::Aurora,
                Density::Comfortable,
                IdleUnload::FifteenMinutes,
                true
            )
        );
        d.set_string(key::LANGUAGE, "en");
        assert!(!Prefs::load(&d).french);
        d.set_f64(key::SIDEBAR_VISIBLE, 0.0);
        assert!(!load_sidebar_visible(&d));
        d.remove(key::SIDEBAR_VISIBLE);
        d.set_bool(key::SIDEBAR_VISIBLE, true);
        assert!(load_sidebar_visible(&d));
        d.remove_domain();
    }

    #[test]
    fn only_changed_values_are_written_and_they_load_back() {
        let d = scratch("save");
        let old = Prefs::default();
        old.save_changes(&old, &d);
        assert_eq!(
            d.string(key::STYLE),
            None,
            "nothing changed, nothing written"
        );
        let mut p = old.clone();
        p.style = Style::AuroraAscii;
        p.accent = Accent::Custom;
        p.custom_accent = "12ABEF".into();
        p.text_size = 19.0;
        p.french = false;
        p.load_on_startup = false;
        p.idle_unload = IdleUnload::Never;
        p.reading_width = ReadingWidth::Wide;
        p.startup_model = "/models/Qwen".into();
        p.save_changes(&old, &d);
        assert_eq!(Prefs::load(&d), p);
        assert_eq!(
            (
                d.string(key::STYLE).as_deref(),
                d.string(key::IDLE_UNLOAD).as_deref(),
                d.string(key::LANGUAGE).as_deref()
            ),
            (Some("auroraASCII"), Some("never"), Some("en"))
        );
        assert_eq!(
            (d.number(key::TEXT_SIZE), d.bool(key::LOAD_ON_STARTUP)),
            (Some(19.0), Some(false))
        );
        assert_eq!(
            d.string(key::DENSITY),
            None,
            "an unchanged value stays unwritten"
        );
        save_context_length(&d, "LFM", 4096);
        save_context_length(&d, "Qwen", 8192);
        assert_eq!(
            d.int_map(key::CONTEXT_LENGTHS),
            HashMap::from([("LFM".into(), 4096), ("Qwen".into(), 8192)])
        );
        d.remove_domain();
    }

    #[test]
    fn choices_match_the_apps_tables() {
        assert_eq!(
            Density::ALL.iter().map(|d| d.spacing()).collect::<Vec<_>>(),
            [12.0, 22.0, 38.0, 54.0, 72.0]
        );
        assert_eq!(
            SidebarWidth::ALL
                .iter()
                .map(|w| w.points())
                .collect::<Vec<_>>(),
            [208.0, 232.0, 280.0]
        );
        assert_eq!(
            IdleUnload::ALL.iter().map(|i| i.raw()).collect::<Vec<_>>(),
            ["never", "1m", "5m", "10m", "15m", "30m", "1h", "2h"]
        );
        assert_eq!(
            IdleUnload::ALL
                .iter()
                .map(|i| i.seconds())
                .collect::<Vec<_>>(),
            [
                None,
                Some(60.0),
                Some(300.0),
                Some(600.0),
                Some(900.0),
                Some(1800.0),
                Some(3600.0),
                Some(7200.0)
            ]
        );
        assert_eq!(
            (
                Style::Graphite.accent(),
                Style::Minimal.accent(),
                Style::AuroraAscii.accent(),
                Style::Aurora.accent()
            ),
            (
                Accent::Neutral,
                Accent::Neutral,
                Accent::Neutral,
                Accent::Neutral
            )
        );
        assert_eq!(
            (
                ReadingWidth::Narrow.message_maximum(),
                ReadingWidth::Centered.composer_maximum()
            ),
            (620.0, 790.0)
        );
        let n = Color::WHITE;
        assert_eq!(accent_color(Accent::Neutral, "", false, n), n);
        assert_eq!(
            accent_color(Accent::Amber, "", false, n),
            hex_color(0x8E4B18)
        );
        assert_eq!(
            accent_color(Accent::Custom, "zz", true, n),
            hex_color(0x808080)
        );
        assert_eq!(accent_color(Accent::Neutral, "", true, n), n);
    }
}
