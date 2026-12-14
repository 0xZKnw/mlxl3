//! The window, after the Mac app at main 62754f63a (`StudioView.swift`, `ChatComponents.swift`,
//! `MarkdownResponseView.swift`, `GenerationInspector.swift`), Graphite style.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use rune::tok::TextStyle;
use rune::{
    Color, Cx, El, Family, GrowthSpec, PopupItem, PopupMenu, ScrollSpec, TextEdit, Tx, col, el,
    memo, row, text, text_input,
};
use rune_kit::{Kit, Markdown, MarkdownStyle, Slider};

use crate::aurora::Look;
use crate::aurora_gpu::SLOT;
use crate::i18n::{l, ls};
use crate::store::Message;
use crate::{EngineState, Page, State, Theme};

/// The resolved appearance, for the compositor (which sees `State`, not `Cx`).
pub static DARK: AtomicBool = AtomicBool::new(true);
/// The accent (`Accent` index << 24 | the custom colour), set from the preferences each frame.
static ACCENT: AtomicU32 = AtomicU32::new(0);
/// The messages' typeface (`MessageFont` index << 16) and text size in quarter points.
static READING: AtomicU32 = AtomicU32::new(60);

/// Publishes the preferences that `palette` and `kit` read.
pub fn set_appearance(prefs: &crate::prefs::Prefs) {
    use crate::prefs::Choice;
    let custom = u32::from_str_radix(
        &crate::prefs::normalized_hex(Some(&prefs.custom_accent)),
        16,
    )
    .unwrap_or(0x808080);
    ACCENT.store(
        ((prefs.accent.index() as u32) << 24) | custom,
        Ordering::Relaxed,
    );
    READING.store(
        ((prefs.font.index() as u32) << 16) | (prefs.text_size * 4.0).round() as u32,
        Ordering::Relaxed,
    );
}

/// `textScale`: the response text size over its 15 pt default.
pub fn text_scale() -> f32 {
    (READING.load(Ordering::Relaxed) & 0xFFFF) as f32 / 4.0 / 15.0
}

fn message_font() -> crate::prefs::MessageFont {
    use crate::prefs::Choice;
    crate::prefs::MessageFont::ALL[((READING.load(Ordering::Relaxed) >> 16) as usize).min(3)]
}

/// `ConversationFont.font(size:weight:)`: messages in the chosen typeface.
pub(crate) fn message_style(size: f32, weight: f32) -> TextStyle {
    use crate::prefs::MessageFont;
    let family = match message_font() {
        MessageFont::Standard => "Schibsted Grotesk",
        MessageFont::Rounded => ".SF NS Rounded",
        MessageFont::Serif => ".New York",
        MessageFont::Monospaced => "OpenMono",
    };
    TextStyle::new(size, weight).family(Family::Named(family))
}

// Shared with the native texture layer to avoid seams at the window edges.
pub fn graphite_canvas(dark: bool) -> u32 {
    if dark { 0x1C1C1B } else { 0xFCFBF9 }
}
pub fn graphite_ink(dark: bool) -> u32 {
    if dark { 0xF2F1EE } else { 0x21211F }
}

/// Graphite uses neutral surfaces. Aurora ASCII keeps the 2.0 greys.
#[derive(Clone, Copy)]
pub struct Palette {
    pub canvas: Color,
    pub sidebar: Color,
    pub composer: Color,
    pub ink: Color,
    pub on_accent: Color,
    pub contrast: Color,
    pub quiet: f32,
    pub secondary: f32,
    pub live: Color,
    pub graphite: bool,
    pub dark: bool,
    /// `accentColor`: the chosen accent (the style's own neutral for « Neutre »).
    pub tint: Color,
}

/// Rune colours are linear sRGB; the tokens are sRGB-encoded, so go through `hex`.
pub fn srgb(r: f32, g: f32, b: f32) -> Color {
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    rune::color::hex(&format!("#{:02x}{:02x}{:02x}", byte(r), byte(g), byte(b))).unwrap()
}

fn rgb(value: u32) -> Color {
    rune::color::hex(&format!("#{value:06x}")).unwrap()
}

fn gray(v: f32) -> Color {
    srgb(v, v, v)
}

pub fn components(value: u32) -> [f32; 3] {
    [
        (value >> 16) as f32 / 255.0,
        ((value >> 8) & 255) as f32 / 255.0,
        (value & 255) as f32 / 255.0,
    ]
}

pub fn palette(dark: bool, look: Look) -> Palette {
    use crate::prefs::Choice;
    let mut p = base_palette(dark, look);
    let a = ACCENT.load(Ordering::Relaxed);
    let accent = crate::prefs::Accent::ALL
        .get((a >> 24) as usize)
        .copied()
        .unwrap_or(crate::prefs::Accent::Neutral);
    p.tint =
        crate::prefs::accent_color(accent, &format!("{:06X}", a & 0xFF_FFFF), dark, p.accent());
    p
}

fn base_palette(dark: bool, look: Look) -> Palette {
    match (look, dark) {
        (Look::GraphiteHome | Look::Estampe, true) => Palette {
            canvas: rgb(graphite_canvas(dark)),
            sidebar: rgb(0x151514),
            composer: rgb(if look == Look::Estampe {
                0x212120
            } else {
                0x262625
            }),
            ink: rgb(graphite_ink(dark)),
            on_accent: rgb(0x161514),
            contrast: rgb(0xFAF9F6),
            quiet: 0.63,
            secondary: 0.78,
            live: rgb(0xE3A25F),
            graphite: true,
            dark,
            tint: Color::TRANSPARENT,
        },
        (Look::GraphiteHome | Look::Estampe, false) => Palette {
            canvas: rgb(graphite_canvas(dark)),
            sidebar: rgb(0xF2F1EE),
            composer: rgb(0xFFFFFF),
            ink: rgb(graphite_ink(dark)),
            on_accent: rgb(0xFFFFFF),
            contrast: rgb(0x191917),
            quiet: 0.66,
            secondary: 0.74,
            live: rgb(0xB4661C),
            graphite: true,
            dark,
            tint: Color::TRANSPARENT,
        },
        (Look::AuroraAscii, true) => Palette {
            canvas: gray(0.071),
            sidebar: gray(0.047),
            composer: gray(0.107),
            ink: gray(0.91),
            on_accent: Color::BLACK,
            contrast: Color::WHITE,
            quiet: 0.58,
            secondary: 0.72,
            live: gray(0.86),
            graphite: false,
            dark,
            tint: Color::TRANSPARENT,
        },
        (Look::AuroraAscii, false) => Palette {
            canvas: gray(0.97),
            sidebar: gray(0.93),
            composer: Color::WHITE,
            ink: gray(0.10),
            on_accent: Color::WHITE,
            contrast: Color::BLACK,
            quiet: 0.58,
            secondary: 0.72,
            live: gray(0.18),
            graphite: false,
            dark,
            tint: Color::TRANSPARENT,
        },
    }
}

impl Palette {
    pub fn c(&self, a: f32) -> Color {
        self.contrast.alpha(a)
    }
    pub(crate) fn surface(&self) -> Color {
        if self.graphite {
            self.composer
        } else {
            self.panel()
        }
    }
    pub(crate) fn panel(&self) -> Color {
        self.c(if self.graphite { 0.04 } else { 0.035 })
    }
    // A custom accent can be white on light or black on dark.
    pub(crate) fn signal(&self) -> Color {
        let y = self.tint.luminance();
        if (self.dark && y < 0.30) || (!self.dark && y > 0.14) {
            self.ink
        } else {
            self.tint
        }
    }
    pub(crate) fn edge(&self) -> Color {
        self.c(0.085)
    }
    pub(crate) fn quiet(&self) -> Color {
        self.c(self.quiet)
    }
    pub(crate) fn secondary(&self) -> Color {
        self.c(self.secondary)
    }
    /// `StudioTheme.accent`: Graphite's warm greys, else the plain grey.
    pub(crate) fn accent(&self) -> Color {
        match (self.graphite, self.dark) {
            (true, true) => rgb(0xDDD8D0),
            (true, false) => rgb(0x2B2926),
            (false, true) => gray(0.86),
            (false, false) => gray(0.18),
        }
    }
}

/// rune-kit's neutral kit recoloured with the palette, and the markdown style the app uses
/// (body 15/24, headings 23/19/16.5/14.5 semibold, code 12.5 OpenMono in a 12 pt card).
pub(crate) fn kit(p: &Palette) -> (Kit, MarkdownStyle) {
    type Key = (bool, bool, [u32; 4], u32);
    let t = [p.tint.r, p.tint.g, p.tint.b, p.tint.a];
    thread_local! { static CACHE: RefCell<Option<(Key, Kit, MarkdownStyle)>> = const { RefCell::new(None) } }
    CACHE.with(|cell| {
        let key = (
            p.dark,
            p.graphite,
            t.map(f32::to_bits),
            READING.load(Ordering::Relaxed),
        );
        if let Some((k, kit, md)) = &*cell.borrow()
            && *k == key
        {
            return (kit.clone(), md.clone());
        }
        let mut k = Kit::neutral(p.dark);
        k.c.page = p.canvas;
        k.c.bg_base = p.canvas;
        k.c.layer_01 = p.c(0.03);
        k.c.layer_02 = p.c(0.05);
        k.c.text_base = p.ink;
        k.c.text_muted = p.secondary();
        k.c.text_faint = p.quiet();
        k.c.icon_base = p.ink;
        k.c.icon_muted = p.secondary();
        k.c.border_base = p.edge();
        k.c.border_muted = p.edge();
        k.c.hover = p.c(0.045);
        k.c.pressed = p.c(0.11);
        // `.tint(accentColor)`: switches, sliders and selections.
        k.c.bg_accent = p.tint;
        // Replies follow the reading settings: the message typeface, sizes × `textScale`.
        let sc = text_scale();
        let mono = TextStyle::new(12.5 * sc, 400.0)
            .family(Family::Named("OpenMono"))
            .lh(19.0 * sc);
        let md = MarkdownStyle::from_kit(&k)
            .body_font(message_style(15.0 * sc, 400.0).lh(24.0 * sc))
            .heading_font(1, message_style(23.0 * sc, 600.0).lh(30.0 * sc))
            .heading_font(2, message_style(19.0 * sc, 600.0).lh(26.0 * sc))
            .heading_font(3, message_style(16.5 * sc, 600.0).lh(24.0 * sc))
            .heading_font(4, message_style(14.5 * sc, 600.0).lh(22.0 * sc))
            .text(p.ink)
            .muted(p.secondary())
            // The card's fill, hairline and corners belong to `code_card` around it (`CodeBlockView`).
            .code_block_font(mono)
            .code_block(Color::TRANSPARENT, Color::TRANSPARENT)
            .code_block_radius(0.0)
            .code_block_padding(16.0, 17.0)
            .inline_code_bg(p.c(0.07))
            .rule(p.edge())
            .quote_rule(p.c(0.18))
            .strong_weight(600.0);
        *cell.borrow_mut() = Some((key, k.clone(), md.clone()));
        (k, md)
    })
}

const ICONS: Family = Family::Named("OpenMono Nerd");

pub(crate) fn style(size: f32, weight: f32) -> TextStyle {
    TextStyle::new(size, weight).family(Family::Named("Schibsted Grotesk"))
}

/// Shared control keys. The vector catalog also serves page-local aliases.
pub(crate) mod icon {
    pub const AGENT: char = '\u{EA85}';
    pub const DECISION: char = '\u{EAB3}';
    pub const SERVER: char = '\u{EB50}';
    pub const IMAGE: char = '\u{F0976}';
    pub const SEARCH: char = '\u{EA6D}';
    pub const NEW: char = '\u{EA7F}';
    pub const MODELS: char = '\u{EBD2}';
    pub const MORE: char = '\u{EA7C}';
    pub const SETTINGS: char = '\u{EAF8}';
    pub const SIDEBAR: char = '\u{EBF3}';
    pub const SLIDERS: char = '\u{EB52}';
    pub const PLUS: char = '\u{EA60}';
    pub const TOOLS: char = '\u{EB6D}';
    pub const UP: char = '\u{EAA1}';
    pub const CHEVRON: char = '\u{EAB4}';
    pub const RIGHT: char = '\u{EAB6}';
    pub const CODE: char = '\u{EAC4}';
    pub const COLLAPSE: char = '\u{EB4D}';
    pub const COPY: char = '\u{EBCC}';
    pub const CHECK: char = '\u{EAB2}';
    pub const EDIT: char = '\u{EA73}';
    pub const REFRESH: char = '\u{EB37}';
    pub const SPEAKER: char = '\u{EB75}';
    pub const MUTE: char = '\u{EB24}';
    pub const BRANCH: char = '\u{EA68}';
    pub const EXPAND: char = '\u{EB4C}';
    pub const PLAY: char = '\u{EB2C}';
    pub const WARNING: char = '\u{EA6C}';
    pub const DOWNLOAD: char = '\u{F01A}';
    pub const EJECT: char = '\u{F052}';
    pub const FOLDER: char = '\u{EA83}';
    pub const FOLDER_ADD: char = '\u{EAF7}';
    pub const CLOSE: char = '\u{EA76}';
    pub const REMEMBER: char = '\u{EA61}';
    pub const STUDIO: char = '\u{EBF4}';
    pub const DIAL: char = '\u{F062E}';
    pub const SHIELD: char = '\u{EB53}';
    pub const CHIP: char = '\u{F061A}';
    pub const COMMAND: char = '\u{F0633}';
    pub const TO_TOP: char = '\u{EAA1}';
}

/// Align vector marks with their labels. Preserve the font for language logos and unmapped glyphs.
pub(crate) fn glyph(c: char, size: f32, color: Color) -> El {
    if let Some(mark) = crate::icons::lookup(c) {
        return rune::icon(mark.icon(), (size * 1.3).round()).color(color);
    }
    text(c.to_string())
        .font(TextStyle::new((size * 1.2).round(), 400.0).family(ICONS))
        .color(color)
}

/// `StudioRowStyle`: hover 4.5 %, selected 8.5 % (Graphite) / 7.5 %, pressed 11 %.
pub(crate) fn row_button(key: String, p: &Palette, selected: bool, radius: f32) -> El {
    let on = p.signal().alpha(if p.dark { 0.10 } else { 0.08 });
    let b = row()
        .key(key)
        .role("button")
        .focusable(true)
        .center_y()
        .radius(radius)
        .focus_ring(2., -2., p.signal())
        .hover_fill(p.c(0.065))
        .press_fill(p.c(0.11));
    if selected {
        b.fill(on).hover_fill(on)
    } else {
        b
    }
}

/// `StudioControlStyle`: a square icon button.
fn control(key: &str, label: &str, c: char, size: f32, p: &Palette) -> El {
    el().key(key.to_string())
        .role("button")
        .label(label.to_string())
        .help(label.to_string())
        .focusable(true)
        .size(30.0, 30.0)
        .radius(8.0)
        .center()
        .focus_ring(2., -1., p.signal())
        .press_scale(0.94)
        .hover_fill(p.c(0.075))
        .press_fill(p.c(0.11))
        .child(glyph(c, size, p.secondary()))
}

pub fn view(s: &State, cx: &mut Cx<State>) -> El {
    let root = window_contents(s, cx);
    if let Some(d) = &s.recovery {
        root.child(crate::recovery::dialog(
            d,
            &palette(DARK.load(Ordering::Relaxed), s.look()),
        ))
    } else if s.activity.open {
        root.child(crate::activity::dialog(
            s,
            &palette(DARK.load(Ordering::Relaxed), s.look()),
        ))
    } else if let Some(edit) = &s.quick_find {
        root.child(crate::search::dialog(
            s,
            edit,
            &palette(DARK.load(Ordering::Relaxed), s.look()),
        ))
    } else {
        root
    }
}

fn window_contents(s: &State, cx: &mut Cx<State>) -> El {
    let dark = match s.theme {
        Theme::System => cx.system_dark(),
        Theme::Light => false,
        Theme::Dark => true,
    };
    DARK.store(dark, Ordering::Relaxed);
    set_appearance(&s.prefs);
    let p = palette(dark, s.look());
    // The Graphite home leaves the canvas to the native texture layer under Rune's (F5); Minimal
    // has no texture.
    let motion = !cx.system_reduced_motion();
    let aurora = motion && !s.prefs.style.is_graphite();
    let texture = motion
        && matches!(
            s.prefs.style,
            crate::prefs::Style::Graphite | crate::prefs::Style::Estampe
        );
    let native_home =
        texture && s.look() == Look::GraphiteHome && s.on_home() && crate::home_layer::available();
    let mut root = el().key("root").w_full().h_full();
    if !native_home {
        root = root.fill(p.canvas)
    }
    // Settings takes the whole window, with its own sidebar (`AppSettingsView`).
    if s.page == Page::Settings {
        return root.child(crate::settings::window(s, &p));
    }
    // MCP too (`MCPManagerView` replaces the window's content), over the Aurora.
    if let Some(card) = &s.lab.card_only {
        return root.child(crate::benchmark::view(card));
    }
    if s.page == Page::Lab {
        if aurora {
            root = root.child(
                rune::effect(SLOT)
                    .key("aurora")
                    .absolute(0.0, 0.0)
                    .w_full()
                    .h_full(),
            )
        }
        return root.child(crate::lab_view::window(s, &p));
    }
    if s.page == Page::Projects {
        if aurora {
            root = root.child(
                rune::effect(SLOT)
                    .key("aurora")
                    .absolute(0.0, 0.0)
                    .w_full()
                    .h_full(),
            )
        }
        return root.child(crate::projects_view::window(s, &p));
    }
    if s.page == Page::Mcp {
        if aurora {
            root = root.child(
                rune::effect(SLOT)
                    .key("aurora")
                    .absolute(0.0, 0.0)
                    .w_full()
                    .h_full(),
            )
        }
        return root.child(crate::mcp_view::window(s, &p));
    }
    // Models too (`ModelManagerView` in its own window state), with its popover and alert.
    if s.page == Page::Models {
        let mut root = root.child(crate::models_view::window(s, &p, cx.window_size().0));
        for o in crate::models_view::overlays(s, &p) {
            root = root.child(o)
        }
        return root;
    }
    // Images covers the window too (`ImageGenerationView`), over the Aurora when it is on.
    if s.page == Page::Image {
        if aurora {
            root = root.child(
                rune::effect(SLOT)
                    .key("aurora")
                    .absolute(0.0, 0.0)
                    .w_full()
                    .h_full(),
            )
        }
        return root.child(crate::image_view::window(s, &p, cx.window_size()));
    }
    // Agent Studio covers the window, over the Aurora (`studioDocument`'s overlay).
    if s.studio.is_some() {
        if aurora {
            root = root.child(
                rune::effect(SLOT)
                    .key("aurora")
                    .absolute(0.0, 0.0)
                    .w_full()
                    .h_full(),
            )
        }
        root = root.child(crate::agent_studio_view::window(s, &p, cx.window_size().0));
        for e in crate::agent_studio_view::overlays(s, &p) {
            root = root.child(e)
        }
        return root;
    }
    // Aurora ASCII lights every view from behind; Graphite prints its texture on the home screen only.
    if aurora {
        root = root.child(
            rune::effect(SLOT)
                .key("aurora")
                .absolute(0.0, 0.0)
                .w_full()
                .h_full(),
        );
    }
    let mut window = row().key("window").absolute(0.0, 0.0).w_full().h_full();
    if s.sidebar {
        // Cached layers (UI-RUNE-FIX F4): a moving texture or a streaming reply redraws the frame,
        // not the parts that did not change, as Core Animation layers in the SwiftUI app.
        let side = sidebar(s, &p);
        let side = if motion {
            side.transition(rune::Transition::offset(-8., 0.).combined(rune::Transition::opacity()))
                .transition_motion(
                    rune::Curve::tween(0.15, rune::Easing::EASE_OUT),
                    rune::Curve::tween(0.09, rune::Easing::EASE_OUT),
                )
        } else {
            side
        };
        window = window.child(layer(side)).child(
            el().w(if p.graphite { 0.5 } else { 1.0 })
                .h_full()
                .fill(p.edge().alpha(if p.graphite { 0.085 * 0.7 } else { 0.085 })),
        );
    }
    if rail_visible(s) {
        window = window.child(layer(rail(s, &p)));
    }
    // The inspector sits beside the conversation from 1280 pt wide, over it below.
    let width = cx.window_size().0;
    let narrow = width < 1280.0;
    let inspecting = s.inspector && s.page == Page::Agent;
    let sidebar = if s.sidebar {
        crate::settings::sidebar_width(s) as u32
    } else if rail_visible(s) {
        RAIL as u32
    } else {
        0
    };
    let compact = s.page == Page::Agent
        && crate::guidance::compact_toolbar(width as u32, sidebar, inspecting && !narrow);
    window = window.child(workspace(s, &p, compact, texture));
    if inspecting && !narrow {
        window = window.child(
            el().h_full()
                .padding(8.0)
                .child(inspector_panel(s, &p, false)),
        )
    }
    root = root.child(window);
    if inspecting && narrow {
        root = root.child(
            row()
                .key("inspector-overlay")
                .absolute(0.0, 0.0)
                .w_full()
                .h_full()
                .child(
                    el().key("inspector-scrim")
                        .h_full()
                        .grow(1.0)
                        .fill(Color::BLACK.alpha(0.28))
                        .on_press(|s: &mut State| s.inspector = false),
                )
                .child(
                    el().h_full()
                        .padding(8.0)
                        .fill(Color::BLACK.alpha(0.28))
                        .child(inspector_panel(s, &p, true)),
                ),
        );
    }
    for e in crate::settings::display_popover(s, &p) {
        root = root.child(e)
    }
    for e in crate::attach_view::preview_popover(s, &p) {
        root = root.child(e)
    }
    for e in crate::accel_view::popovers(s, &p) {
        root = root.child(e)
    }
    if let Some((language, source)) = &s.fullscreen_code {
        root = root.child(fullscreen_code(s, language.as_deref(), source, &p))
    }
    if let Some(a) = crate::turn_result::alert(s, &p) {
        root = root.child(a)
    }
    if let Some(r) = crate::memories::remember_sheet(s, &p) {
        root = root.child(r)
    }
    if let Some(source) = &s.cited {
        root = root.child(crate::projects_view::source_sheet(source, &p, None))
    }
    root
}

/// The modes the sidebar offers in ⌘-number order (`StudioMode.navigation(unified: true)`, Lab
/// in the footer menu).
const MODES: [(&str, &str, char, Page); 3] = [
    ("Agent", "Agent", icon::AGENT, Page::Agent),
    ("Décision", "Decision", icon::DECISION, Page::Decision),
    ("Serveur", "Server", icon::SERVER, Page::Server),
];

pub(crate) fn nav_row(key: String, c: char, title: &str, selected: bool, p: &Palette) -> El {
    row_button(key, p, selected, 7.0)
        .w_full()
        .label(title.to_string())
        .checked(selected)
        .h(32.0)
        .pl(9.0)
        .pr(10.0)
        .gap(9.0)
        .child(el().w(18.0).center().child(glyph(
            c,
            13.0,
            if selected { p.signal() } else { p.secondary() },
        )))
        .child(
            text(title.to_string())
                .font(style(13.0, if selected { 500.0 } else { 400.0 }))
                .color(if selected { p.ink } else { p.secondary() })
                .grow(1.)
                .truncate(),
        )
}

/// A cached layer; `MLXL3_RUNE_NO_CACHE=1` draws it live (UI-RUNE-FIX F4 A/B only).
fn layer(e: El) -> El {
    static LIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *LIVE.get_or_init(|| std::env::var_os("MLXL3_RUNE_NO_CACHE").is_some()) {
        e
    } else {
        e.cache()
    }
}

/// The last path component, as `lastPathComponent`.
pub(crate) fn folder_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map_or(path.to_string(), |n| n.to_string_lossy().into_owned())
}

/// `AgentFolderGroup.groups`: tasks under the folder they work in, in sidebar order; a group
/// stands where its first task does; tasks without a folder last; two folders with the same
/// name also show their parent.
pub(crate) fn folder_groups(
    s: &State,
    rows: &[usize],
) -> Vec<(Option<String>, String, Vec<usize>)> {
    let mut order: Vec<String> = Vec::new();
    let mut members: HashMap<String, Vec<usize>> = HashMap::new();
    let mut loose = Vec::new();
    for &i in rows {
        match &s.ws.conversations[i].agent_folder {
            Some(f) => {
                if !members.contains_key(f) {
                    order.push(f.clone())
                }
                members.entry(f.clone()).or_default().push(i)
            }
            None => loose.push(i),
        }
    }
    let mut groups: Vec<_> = order
        .iter()
        .map(|f| {
            let name = folder_name(f);
            let shared = order.iter().filter(|o| folder_name(o) == name).count() > 1;
            let parent = std::path::Path::new(f)
                .parent()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned());
            let title = match parent {
                Some(pa) if shared && !pa.is_empty() => format!("{pa}/{name}"),
                _ => name,
            };
            (
                Some(f.clone()),
                title,
                members.remove(f).unwrap_or_default(),
            )
        })
        .collect();
    if !loose.is_empty() {
        groups.push((None, l("Sans dossier", "No folder").to_string(), loose))
    }
    groups
}

/// One sidebar line: a section or folder heading, or a task.
#[derive(Clone, PartialEq)]
enum Line {
    Section(&'static str, bool),
    Folder(Option<String>, String, bool, bool),
    Task(usize),
}

fn sidebar_lines(s: &State) -> Vec<Line> {
    let rows = s.history();
    let searching = !s.search.text.trim().is_empty();
    let groups = folder_groups(s, &rows);
    let mut lines = Vec::new();
    if groups.iter().any(|g| g.0.is_some()) {
        for (n, (folder, title, tasks)) in groups.into_iter().enumerate() {
            // A search shows every match: a closed group would hide results.
            let collapsed = !searching
                && s.collapsed_folders
                    .contains(folder.as_deref().unwrap_or(""));
            lines.push(Line::Folder(folder, title, collapsed, n == 0));
            if !collapsed {
                lines.extend(tasks.into_iter().map(Line::Task))
            }
        }
    } else {
        let pinned = rows
            .iter()
            .position(|&i| s.ws.conversations[i].pinned == Some(true));
        let recent = pinned.and_then(|_| {
            rows.iter()
                .position(|&i| s.ws.conversations[i].pinned != Some(true))
        });
        for (n, &i) in rows.iter().enumerate() {
            if Some(n) == pinned {
                lines.push(Line::Section(l("Épinglées", "Pinned"), true))
            }
            if Some(n) == recent {
                lines.push(Line::Section(l("Récentes", "Recent"), false))
            }
            lines.push(Line::Task(i));
        }
    }
    lines
}

fn line_key(s: &State, line: &Line) -> String {
    match line {
        Line::Section(t, _) => format!("section-{t}"),
        Line::Folder(f, ..) => format!("folder-{}", f.as_deref().unwrap_or("")),
        Line::Task(i) => format!("task-{}", s.ws.conversations[*i].id),
    }
}

fn section_header(title: &str, first: bool, p: &Palette) -> El {
    let t = if p.graphite {
        text(title.to_string()).font(style(11.0, 600.0))
    } else {
        text(title.to_uppercase()).font(style(9.5, 600.0).tracking(0.8))
    };
    row()
        .w_full()
        .pl(10.0)
        .pt(if first { 4.0 } else { 14.0 })
        .pb(4.0)
        .role("heading")
        .child(t.color(p.quiet()))
}

fn folder_header(
    folder: Option<String>,
    title: &str,
    collapsed: bool,
    first: bool,
    p: &Palette,
    busy: bool,
) -> El {
    let key = folder.clone().unwrap_or_default();
    let (toggle, add, menu_folder) = (key.clone(), folder.clone(), folder.clone());
    row()
        .key(format!("folder-row-{key}"))
        .w_full()
        .pt(if first { 2.0 } else { 12.0 })
        .center_y()
        .child(
            row()
                .key(format!("folder-{key}"))
                .role("button")
                .label(title.to_string())
                .help(folder.clone().unwrap_or_else(|| {
                    l(
                        "Tâches sur leur propre copie, dans les données de l’app",
                        "Tasks on their own copy, in the app’s data",
                    )
                    .into()
                }))
                .grow(1.0)
                .h(28.0)
                .pl(10.0)
                .gap(6.0)
                .center_y()
                .child(
                    text(title.to_string())
                        .font(style(12.5, 500.0))
                        .color(p.quiet())
                        .truncate_middle()
                        .shrink(),
                )
                .child(glyph(
                    if collapsed {
                        icon::RIGHT
                    } else {
                        icon::CHEVRON
                    },
                    8.0,
                    p.quiet(),
                ))
                .on_press(move |s: &mut State| {
                    if !s.collapsed_folders.remove(&toggle) {
                        s.collapsed_folders.insert(toggle.clone());
                    }
                })
                .on_secondary_press(
                    move |s: &mut State, press: rune::PointerPress, tx: &mut Tx| {
                        let mut menu = PopupMenu::new().item(
                            PopupItem::new("new", l("Nouvelle tâche ici", "New task here"))
                                .enabled(!s.generating()),
                        );
                        if menu_folder.is_some() {
                            menu = menu.item(PopupItem::new(
                                "finder",
                                l("Afficher dans le Finder", "Show in Finder"),
                            ))
                        }
                        let f = menu_folder.clone();
                        tx.popup_menu(menu, press, move |s: &mut State, picked, tx| match picked {
                            Some("new") => {
                                s.new_task_in(f.clone());
                                tx.focus("composer", false)
                            }
                            Some("finder") => {
                                if let Some(f) = &f {
                                    crate::macos::reveal(f)
                                }
                            }
                            _ => {}
                        });
                    },
                ),
        )
        .child(
            el().key(format!("folder-add-{key}"))
                .role("button")
                .label(l(
                    "Nouvelle tâche dans ce dossier",
                    "New task in this folder",
                ))
                .help(if folder.is_none() {
                    l("Nouvelle tâche sans dossier", "New task without a folder")
                } else {
                    l("Nouvelle tâche dans ce dossier", "New task in this folder")
                })
                .size(24.0, 22.0)
                .mr(3.0)
                .radius(6.0)
                .center()
                .hover_fill(p.c(0.075))
                .disabled(busy)
                .child(glyph(icon::PLUS, 11.0, p.quiet()))
                .on_press(move |s: &mut State, tx: &mut Tx| {
                    s.new_task_in(add.clone());
                    tx.focus("composer", false)
                }),
        )
}

/// The task's actions: "…" on hover, or a secondary click.
fn task_actions(s: &State, id: &str) -> PopupMenu {
    let pinned =
        s.ws.conversations
            .iter()
            .any(|c| c.id == id && c.pinned == Some(true));
    PopupMenu::new()
        .item(PopupItem::new(
            "pin",
            if pinned {
                l("Désépingler", "Unpin")
            } else {
                l("Épingler", "Pin")
            },
        ))
        .separator()
        .item(PopupItem::new("delete", l("Supprimer", "Delete")))
}

fn pick_task_action(id: String) -> impl Fn(&mut State, Option<&str>, &mut Tx) + 'static {
    move |s: &mut State, picked, _| match picked {
        Some("pin") => s.toggle_pin(&id),
        Some("delete") => s.delete(&id),
        _ => {}
    }
}

fn task_menu(id: String) -> impl Fn(&mut State, rune::PointerPress, &mut Tx) + 'static {
    move |s: &mut State, press: rune::PointerPress, tx: &mut Tx| {
        tx.popup_menu(task_actions(s, &id), press, pick_task_action(id.clone()))
    }
}

fn task_menu_at(id: String, anchor: String) -> impl Fn(&mut State, &mut Tx) + 'static {
    move |s: &mut State, tx: &mut Tx| {
        tx.popup_menu(
            task_actions(s, &id),
            anchor.as_str(),
            pick_task_action(id.clone()),
        )
    }
}

/// `SidebarConversationItem`: the title fades out at the edge; an untouched draft recedes.
fn conversation_row(
    id: String,
    title: &str,
    empty: bool,
    on: bool,
    live: bool,
    draft: bool,
    p: &Palette,
) -> El {
    let sel_id = id.clone();
    let shown = if empty && (title == "Nouvelle conversation" || title == "New conversation") {
        l("Nouvelle tâche", "New task").to_string()
    } else {
        title.to_string()
    };
    let draft_label = l("Brouillon", "Draft");
    let label = if draft {
        format!("{shown} · {draft_label}")
    } else {
        shown.clone()
    };
    let more_key = format!("more-{id}");
    let more = el()
        .key(more_key.clone())
        .role("button")
        .label(l("Actions de la conversation", "Conversation actions"))
        .size(22.0, 22.0)
        .radius(6.0)
        .center()
        .hover_fill(p.c(0.075))
        .group_opacity(0.0, 1.0)
        .child(glyph(icon::MORE, 11.0, p.secondary()))
        .on_press(task_menu_at(id.clone(), more_key));
    let mut r = row_button(format!("conversation-{id}"), p, on, 7.0)
        .w_full()
        .label(label.clone())
        .checked(on)
        .help(label)
        .h(31.0)
        .pl(10.0)
        .pr(4.0)
        .gap(6.0)
        .hover_group_pointer()
        .on_press(move |s: &mut State| s.select(sel_id.clone()))
        .on_secondary_press(task_menu(id))
        .child(
            text(shown)
                .font(style(13.0, if on { 500.0 } else { 400.0 }))
                .color(if on {
                    p.ink
                } else if empty {
                    p.quiet()
                } else {
                    p.secondary()
                })
                .grow(1.0)
                .truncate_fade(),
        );
    if live {
        r = r.child(el().size(6.0, 6.0).radius(3.0).fill(p.live))
    }
    if draft {
        r = r.child(
            glyph(icon::EDIT, 11.0, p.secondary())
                .label(draft_label)
                .help(draft_label),
        );
    }
    r.child(more)
}

/// `SidebarScopeMenu`: the list's title is also its project filter.
fn scope_menu(s: &State, p: &Palette) -> El {
    let project = s
        .project
        .as_ref()
        .and_then(|id| {
            s.projects()
                .into_iter()
                .find(|(pid, _)| pid.eq_ignore_ascii_case(id))
        })
        .map(|(_, n)| n);
    let title = project
        .clone()
        .unwrap_or_else(|| l("Tâches", "Tasks").to_string());
    let mut r = row()
        .key("scope")
        .role("button")
        .label(l("Projet", "Project"))
        .help(l(
            "Choisir le projet de la conversation",
            "Choose the conversation project",
        ))
        .h(26.0)
        .px(10.0)
        .gap(6.0)
        .center_y()
        .radius(7.0)
        .hover_fill(p.c(0.045));
    if project.is_some() {
        r = r.child(glyph(icon::FOLDER, 11.0, p.secondary()))
    }
    r.child(
        text(title)
            .font(style(12.5, 600.0))
            .color(p.secondary())
            .truncate(),
    )
    .child(glyph(icon::CHEVRON, 8.0, p.quiet()))
    .disabled(s.generating())
    .on_press(|s: &mut State, tx: &mut Tx| {
        let mut menu = PopupMenu::new().item(
            PopupItem::new("none", l("Sans projet", "No project")).checked(s.project.is_none()),
        );
        for (id, name) in s.projects() {
            menu = menu.item(
                PopupItem::new(format!("p:{id}"), name).checked(
                    s.project
                        .as_ref()
                        .is_some_and(|p| id.eq_ignore_ascii_case(p)),
                ),
            );
        }
        menu = menu.separator().item(PopupItem::new(
            "manage",
            l("Gérer les projets…", "Manage projects…"),
        ));
        tx.popup_menu(menu, "scope", |s: &mut State, picked, _| match picked {
            Some("none") => s.project = None,
            Some("manage") => s.page = Page::Projects,
            Some(id) if id.starts_with("p:") => s.project = Some(id[2..].to_string()),
            _ => {}
        });
    })
}

const RAIL: f32 = 56.;
fn rail_visible(s: &State) -> bool {
    !s.sidebar && s.look() == Look::Estampe && s.page == Page::Agent
}

fn book(size: f32) -> TextStyle {
    TextStyle::new(size, 400.).family(Family::Named("Baskerville"))
}

fn rail(s: &State, p: &Palette) -> El {
    let mut bar = col()
        .key("rail")
        .role("navigation")
        .label("Trellis")
        .w(RAIL)
        .h_full()
        .items_center()
        .gap(10.)
        .pt(38.)
        .pb(14.)
        .fill(p.canvas)
        .child(trellis_mark(p.dark).size(28., 28.))
        .child(
            control(
                "toggle-sidebar",
                l("Afficher la barre latérale", "Show sidebar"),
                icon::SIDEBAR,
                14.,
                p,
            )
            .on_press(|s: &mut State| s.sidebar = true),
        )
        .child(
            control(
                "new-chat",
                l("Nouvelle tâche · ⌘N", "New task · ⌘N"),
                icon::PLUS,
                15.,
                p,
            )
            .on_press(|s: &mut State, tx: &mut Tx| {
                s.new_chat();
                tx.focus("composer", false)
            }),
        )
        .child(
            control(
                "home-find",
                l("Rechercher partout · ⌘K", "Search everywhere · ⌘K"),
                icon::SEARCH,
                13.,
                p,
            )
            .on_press(crate::search::open),
        )
        .child(
            control(
                "rail-projects",
                l("Projets et profils", "Projects and profiles"),
                icon::FOLDER,
                13.,
                p,
            )
            .on_press(|s: &mut State| s.page = Page::Projects),
        )
        .child(
            control(
                "rail-history",
                l("Tâches récentes", "Recent tasks"),
                '\u{EA82}',
                14.,
                p,
            )
            .on_press(|s: &mut State, tx: &mut Tx| {
                let mut menu = PopupMenu::new();
                for &idx in s.history().iter().take(12) {
                    let c = &s.ws.conversations[idx];
                    menu = menu.item(
                        PopupItem::new(format!("task:{}", c.id), c.title.clone())
                            .checked(s.selected.as_ref() == Some(&c.id)),
                    );
                }
                menu = menu
                    .separator()
                    .item(PopupItem::new("all", l("Toutes les tâches", "All tasks")));
                tx.popup_menu(menu, "rail-history", |s: &mut State, id, _| match id {
                    Some("all") => s.sidebar = true,
                    Some(id) => {
                        if let Some(task) = id.strip_prefix("task:") {
                            s.select(task.to_owned())
                        }
                    }
                    None => {}
                });
            }),
        )
        .child(el().grow(1.));
    bar = bar.child(
        control(
            "activity-open",
            l("Activité · ⌘⇧J", "Activity · ⌘⇧J"),
            icon::DIAL,
            14.,
            p,
        )
        .fill(if s.activity.pressure {
            p.live.alpha(0.18)
        } else if crate::activity::busy(s) {
            p.c(0.08)
        } else {
            Color::TRANSPARENT
        })
        .on_press(crate::activity::open),
    );
    if s.updates.has_available_update() {
        bar = bar.child(
            control(
                "update-badge",
                l("Mise à jour disponible", "Update available"),
                '\u{EBFC}',
                13.,
                p,
            )
            .on_press(|s: &mut State| s.open_update_settings()),
        );
    }
    row()
        .h_full()
        .child(
            bar.child(el().w(28.).h(1.).fill(p.edge())).child(
                control(
                    "settings",
                    l("Réglages · ⌘,", "Settings · ⌘,"),
                    icon::SETTINGS,
                    14.,
                    p,
                )
                .on_press(|s: &mut State| s.page = Page::Settings),
            ),
        )
        .child(
            col()
                .w(1.)
                .h_full()
                .pt(crate::guidance::rail_divider_top(s.on_home()) as f32)
                .child(el().key("rail-divider").w_full().grow(1.).fill(p.edge())),
        )
}

fn sidebar(s: &State, p: &Palette) -> El {
    let top = row()
        .key("sidebar-top")
        .w_full()
        .h(30.0)
        .px(8.0)
        .mt(14.0)
        .gap(2.0)
        .window_drag()
        .child(el().grow(1.0))
        .child(crate::models_view::downloads_button(s, p));
    let new_task = row_button("new-chat".into(), p, false, 9.0)
        .w_full()
        .h(35.0)
        .px(11.0)
        .gap(9.0)
        .fill(p.composer)
        .border(1., p.edge())
        .hover_fill(p.c(0.115))
        .label(l("Nouvelle tâche", "New task"))
        .help(l("Nouvelle tâche · ⌘N", "New task · ⌘N"))
        .child(glyph(icon::NEW, 14.0, p.signal()))
        .child(
            text(l("Nouvelle tâche", "New task"))
                .font(style(13.0, 500.0))
                .color(p.ink),
        )
        .child(el().grow(1.0))
        .child(text("⌘N").font(style(11.0, 400.0)).color(p.quiet()))
        .on_press(|s: &mut State, tx: &mut Tx| {
            s.new_chat();
            tx.focus("composer", false)
        });
    let mut search = row()
        .w_full()
        .h(32.0)
        .px(11.0)
        .gap(9.0)
        .center_y()
        .radius(8.0)
        .fill(p.panel())
        .child(glyph(icon::SEARCH, 12.0, p.quiet()))
        .child(
            text_input(&s.search, style(13.0, 400.0))
                .key("search")
                .label(l("Rechercher partout", "Search everywhere"))
                .placeholder(l("Rechercher", "Search"), p.quiet())
                .color(p.ink)
                .grow(1.0)
                .single_line()
                .on_edit(|s: &mut State| &mut s.search)
                .on_input_change(crate::search::changed)
                .on_input_key(crate::search::navigate)
                .on_submit(|s: &mut State, tx: &mut Tx| crate::search::submit(s, tx)),
        );
    search = if s.search.text.is_empty() {
        search.child(text("⌘K").font(style(11.0, 400.0)).color(p.quiet()))
    } else {
        search.child(
            el().key("clear-search")
                .role("button")
                .label(l("Effacer la recherche", "Clear search"))
                .size(18.0, 18.0)
                .center()
                .child(glyph(icon::CLOSE, 10.0, p.quiet()))
                .on_press(|s: &mut State| s.search = TextEdit::new("")),
        )
    };
    let mut nav = col()
        .key("modes")
        .role("tablist")
        .label("Modes")
        .w_full()
        .gap(1.0)
        .px(8.0)
        .mt(10.0);
    for (i, (fr, en, c, page)) in MODES.into_iter().enumerate() {
        let title = l(fr, en);
        nav = nav.child(
            nav_row(format!("mode-{i}"), c, title, s.page == page, p)
                .disabled(s.generating())
                .help(format!("{title} · ⌘{}", i + 1))
                .on_press(move |s: &mut State| s.select_mode(page)),
        );
    }
    // Images open their own page, where the hardware runs the model.
    if s.image.supported {
        nav = nav.child(
            nav_row("image".into(), icon::IMAGE, "Image", s.image.shown, p)
                .help(l("Générer une image", "Generate an image"))
                .on_press(|s: &mut State| s.open_images()),
        );
    }
    let footer = row()
        .key("sidebar-footer")
        .w_full()
        .px(8.0)
        .pt(4.0)
        .pb(10.0)
        .gap(2.0)
        .center_y()
        .child(
            row_button("models".into(), p, s.page == Page::Models, 7.0)
                .label(l("Modèles", "Models"))
                .help(l(
                    "Gérer et télécharger des modèles",
                    "Manage and download models",
                ))
                .grow(1.0)
                .h(30.0)
                .pl(9.0)
                .pr(10.0)
                .gap(9.0)
                .on_press(|s: &mut State| s.open_models())
                .child(
                    el().w(18.0)
                        .center()
                        .child(glyph(icon::MODELS, 13.0, p.quiet())),
                )
                .child(
                    text(l("Modèles", "Models"))
                        .font(style(13.0, 400.0))
                        .color(p.secondary()),
                ),
        )
        .children(s.updates.has_available_update().then(|| {
            control(
                "update-badge",
                l("Mise à jour disponible", "Update available"),
                '\u{EBFC}',
                13.0,
                p,
            )
            .label(l("Mise à jour disponible", "Update available"))
            .on_press(|s: &mut State, _: &mut Tx| s.open_update_settings())
        }))
        .child(
            control(
                "more",
                l(
                    "Lab, projets et serveurs MCP",
                    "Lab, projects and MCP servers",
                ),
                icon::MORE,
                13.0,
                p,
            )
            .label(l("Plus", "More"))
            .on_press(|s: &mut State, tx: &mut Tx| {
                let menu = PopupMenu::new()
                    .item(
                        PopupItem::new("lab", "Lab")
                            .checked(s.page == Page::Lab)
                            .enabled(!s.generating()),
                    )
                    .separator()
                    .item(PopupItem::new(
                        "projects",
                        l("Projets et profils", "Projects and profiles"),
                    ))
                    .item(PopupItem::new("mcp", l("Serveurs MCP", "MCP servers")));
                tx.popup_menu(menu, "more", |s: &mut State, picked, _| {
                    if picked == Some("mcp") {
                        return s.mcp_open();
                    }
                    if picked == Some("lab") {
                        return s.lab_open();
                    }
                    s.page = match picked {
                        Some("projects") => Page::Projects,
                        _ => return,
                    };
                });
            }),
        )
        .child(
            control(
                "settings",
                l("Réglages · ⌘,", "Settings · ⌘,"),
                icon::SETTINGS,
                14.0,
                p,
            )
            .label(l("Réglages", "Settings"))
            .on_press(|s: &mut State| s.page = Page::Settings),
        );
    let searching = s.quick_find.is_none() && !s.search.text.trim().is_empty();
    let lines = if searching { vec![] } else { sidebar_lines(s) };
    let list = if searching {
        crate::search::results(s, p)
    } else if lines.is_empty() {
        col()
            .w_full()
            .px(10.0)
            .pt(10.0)
            .gap(4.0)
            .child(
                text(l("Aucune tâche", "No tasks yet"))
                    .font(style(12.5, 500.0))
                    .color(p.secondary()),
            )
            .child(
                text(l(
                    "Vos échanges apparaîtront ici.",
                    "Your chats will appear here.",
                ))
                .font(style(12.0, 400.0))
                .color(p.quiet()),
            )
    } else {
        col()
            .key("conversations")
            .w_full()
            .growth(GrowthSpec::default())
            .virtual_rows(
                lines.len(),
                31.0,
                move |s: &State, i| {
                    sidebar_lines(s)
                        .get(i)
                        .map_or(format!("row-{i}"), |line| line_key(s, line))
                        .into()
                },
                |s: &State, i| {
                    let p = palette(DARK.load(Ordering::Relaxed), s.look());
                    match sidebar_lines(s).get(i).cloned() {
                        Some(Line::Section(t, first)) => section_header(t, first, &p),
                        Some(Line::Folder(f, title, collapsed, first)) => {
                            folder_header(f, &title, collapsed, first, &p, s.generating())
                        }
                        Some(Line::Task(ci)) => {
                            let c = &s.ws.conversations[ci];
                            let on = s.selected.as_deref() == Some(c.id.as_str())
                                && s.page == Page::Agent;
                            let live = s.active.as_ref().is_some_and(|a| a.conversation == c.id);
                            let empty = c.messages.is_empty();
                            let draft = !on
                                && (!s.draft_text(&c.id).trim().is_empty()
                                    || s.attach
                                        .drafts
                                        .get(&c.id)
                                        .is_some_and(|items| !items.is_empty()));
                            memo(
                                format!("conversation-{}", c.id),
                                (
                                    on,
                                    live,
                                    draft,
                                    empty,
                                    &c.title,
                                    p.dark,
                                    p.graphite,
                                    ACCENT.load(Ordering::Relaxed),
                                    crate::i18n::french(),
                                ),
                                || {
                                    conversation_row(
                                        c.id.clone(),
                                        &c.title,
                                        empty,
                                        on,
                                        live,
                                        draft,
                                        &p,
                                    )
                                },
                            )
                        }
                        None => el(),
                    }
                },
            )
    };
    let mut bar = col()
        .key("sidebar")
        .role("navigation")
        .label(l("Navigation", "Navigation"))
        .w(crate::settings::sidebar_width(s))
        .h_full()
        .min_h(0.0);
    bar = if p.graphite {
        bar.fill(p.sidebar)
    } else {
        bar.linear_gradient(
            PI,
            [
                (0.0, p.sidebar.alpha(0.20)),
                (0.5, p.sidebar.alpha(0.78)),
                (1.0, p.sidebar.alpha(0.78)),
            ],
        )
    };
    bar.child(top)
        .child(row().w_full().px(10.0).mt(10.0).child(new_task))
        .child(row().w_full().px(10.0).mt(6.0).child(search))
        .child(nav)
        .child(
            row()
                .w_full()
                .px(18.0)
                .py(11.0)
                .child(el().w_full().h(1.0).fill(p.edge())),
        )
        .child(if searching {
            el()
        } else {
            row().w_full().px(8.0).child(scope_menu(s, p))
        })
        .child(
            col()
                .key("conversation-scroll")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .px(8.0)
                .pb(14.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .scroll_edge_fade(14.0)
                .child(list),
        )
        .child(
            row()
                .w_full()
                .px(16.)
                .child(el().w_full().h(1.).fill(p.edge())),
        )
        .child(footer)
}

fn model_pill(s: &State, p: &Palette) -> El {
    let label = |raw: &str| s.model_label(raw);
    let (dot, name) = match &s.engine {
        EngineState::Ready { model, .. } => (
            if s.generating() {
                p.live
            } else if p.dark {
                srgb(0.42, 1.0, 0.69)
            } else {
                srgb(0.086, 0.64, 0.36)
            },
            label(model),
        ),
        EngineState::Loading(m) => (p.live.alpha(0.6), {
            let m = label(m);
            ls(format!("Chargement de {m}…"), format!("Loading {m}…"))
        }),
        EngineState::Failed(_) => (
            srgb(0.95, 0.36, 0.33),
            s.ws.model
                .as_deref()
                .map(label)
                .unwrap_or_else(|| l("Moteur", "Engine").into()),
        ),
        EngineState::Idle => (
            p.quiet(),
            s.ws.model
                .as_deref()
                .map(label)
                .unwrap_or_else(|| l("Choisir un modèle", "Choose a model").into()),
        ),
    };
    let locked = s.composer_busy() || s.server_holds_model();
    let print = s.on_home() && s.look() == Look::Estampe;
    row()
        .key("model")
        .role("button")
        .focusable(true)
        .label(l("Modèle", "Model"))
        .a11y_value(name.clone())
        .help(s.ws.model.clone().unwrap_or_else(|| name.clone()))
        .fill(if print { Color::TRANSPARENT } else { p.panel() })
        .h(30.0)
        .px(10.0)
        .gap(7.0)
        .center_y()
        .radius(8.0)
        .max_w(260.0)
        .min_w(140.0)
        .shrink()
        .hover_fill(p.c(0.075))
        .press_fill(p.c(0.11))
        .disabled(locked)
        .opacity(if locked { 0.45 } else { 1.0 })
        .child(el().size(7.0, 7.0).radius(3.5).fill(dot))
        .child(
            text(name)
                .font(if print {
                    book(14.)
                } else {
                    style(if p.graphite { 12.5 } else { 11.0 }, 500.0)
                })
                .color(p.ink)
                .truncate_middle()
                .shrink(),
        )
        .child(glyph(icon::CHEVRON, 9.0, p.quiet()))
        .on_press(|s: &mut State, tx: &mut Tx| {
            if s.chat_models().next().is_none()
                && s.unload_control() == crate::model_controls::Unload::Hidden
            {
                return s.open_models();
            }
            let mut menu = PopupMenu::new();
            for m in s.chat_models() {
                menu = menu.item(
                    PopupItem::new(
                        format!("m:{}", m.name),
                        format!("{}  ·  {}", m.label(), m.size),
                    )
                    .checked(s.ws.model.as_ref() == Some(&m.name)),
                );
            }
            if s.chat_models().next().is_none() {
                menu = menu.item(
                    PopupItem::new("none", l("Aucun modèle installé", "No models installed"))
                        .enabled(false),
                )
            }
            menu = menu
                .separator()
                .item(
                    PopupItem::new("eject", l("Décharger le modèle", "Unload model"))
                        .enabled(s.unload_control() == crate::model_controls::Unload::Ready),
                )
                .item(PopupItem::new("reload", l("Recharger", "Reload")))
                .item(PopupItem::new(
                    "manage",
                    l("Gérer les modèles", "Manage models"),
                ));
            tx.popup_menu(menu, "model", |s: &mut State, picked, _| match picked {
                Some("eject") if s.unload_control() == crate::model_controls::Unload::Ready => {
                    s.eject()
                }
                Some("reload") => s.refresh_models(),
                Some("manage") => s.open_models(),
                Some(id) if id.starts_with("m:") => s.choose_model(&id[2..]),
                _ => {}
            });
        })
}

/// Estampe places the folder inside the home composer.
fn folder_menu(s: &State, p: &Palette) -> El {
    let print = s.on_home() && s.look() == Look::Estampe;
    let current = s.agent_folder().map(str::to_string);
    let title = current.as_deref().map_or_else(
        || l("Choisir un dossier", "Choose a folder").to_string(),
        folder_name,
    );
    let help = match &current {
        None => l("Choisir le dossier où l’agent travaille. Sans dossier, il travaille sur une copie privée.",
            "Choose the folder the Agent works in. Without one, it works on a private copy.").to_string(),
        Some(c) => format!("{c}\n{}", l("L’agent modifie directement ce dossier.", "The Agent changes this folder directly.")),
    };
    row()
        .key("agent-folder")
        .role("button")
        .focusable(true)
        .label(l("Dossier de travail de l’agent", "Agent working folder"))
        .help(help)
        .h(28.0)
        .px(10.0)
        .gap(6.0)
        .center_y()
        .max_w(240.0)
        .min_w(50.0)
        .shrink()
        .radius(14.0)
        .fill(if print { Color::TRANSPARENT } else { p.panel() })
        .border(if print { 0. } else { 0.5 }, p.edge())
        .hover_fill(p.c(0.075))
        .disabled(s.generating())
        .child(glyph(
            if current.is_none() && !print {
                icon::FOLDER_ADD
            } else {
                icon::FOLDER
            },
            11.0,
            if current.is_none() {
                p.secondary()
            } else {
                p.ink
            },
        ))
        .child(
            text(title)
                .font(if print { book(14.) } else { style(12.0, 500.0) })
                .color(if current.is_none() {
                    p.secondary()
                } else {
                    p.ink
                })
                .truncate_middle()
                .shrink(),
        )
        .child(glyph(icon::CHEVRON, 8.0, p.quiet()))
        .on_press(|s: &mut State, tx: &mut Tx| {
            let current = s.agent_folder().map(str::to_string);
            let mut menu = PopupMenu::new();
            for f in &s.recent_folders {
                menu = menu.item(
                    PopupItem::new(format!("f:{f}"), folder_name(f))
                        .checked(current.as_deref() == Some(f.as_str())),
                );
            }
            if !s.recent_folders.is_empty() {
                menu = menu.separator()
            }
            menu = menu
                .item(PopupItem::new(
                    "choose",
                    l("Choisir un dossier…", "Choose a folder…"),
                ))
                .separator()
                .item(
                    PopupItem::new(
                        "none",
                        l("Sans dossier (copie privée)", "No folder (private copy)"),
                    )
                    .checked(current.is_none()),
                );
            if current.is_some() {
                menu = menu.separator().item(PopupItem::new(
                    "finder",
                    l("Afficher dans le Finder", "Show in Finder"),
                ))
            }
            tx.popup_menu(
                menu,
                "agent-folder",
                move |s: &mut State, picked, _| match picked {
                    Some("choose") => {
                        if let Some(f) = crate::macos::choose_folder(l("Choisir", "Choose")) {
                            s.work_in_folder(Some(f))
                        }
                    }
                    Some("none") => s.work_in_folder(None),
                    Some("finder") => {
                        if let Some(f) = &current {
                            crate::macos::reveal(f)
                        }
                    }
                    Some(id) if id.starts_with("f:") => s.work_in_folder(Some(id[2..].to_string())),
                    _ => {}
                },
            );
        })
}

fn toolbar(s: &State, p: &Palette, compact: bool) -> El {
    let print = s.on_home() && s.look() == Look::Estampe;
    let title = match s.page {
        Page::Agent => s
            .conversation()
            .filter(|c| !c.messages.is_empty())
            .map_or_else(|| "Trellis".to_string(), |c| c.title.clone()),
        page => page_title(page).to_string(),
    };
    let mut bar = row()
        .key("toolbar")
        .role("toolbar")
        .label("Conversation")
        .w_full()
        .pl(if s.sidebar {
            16.0
        } else if rail_visible(s) {
            34.
        } else {
            86.0
        })
        .pr(16.0)
        .py(crate::guidance::toolbar_padding(print) as f32)
        .gap(7.0)
        .center_y()
        .window_drag()
        .children((!rail_visible(s)).then(|| {
            control(
                "toggle-sidebar",
                if s.sidebar {
                    l("Masquer l’historique", "Hide history")
                } else {
                    l("Afficher l’historique", "Show history")
                },
                icon::SIDEBAR,
                13.0,
                p,
            )
            .label(l("Afficher ou masquer l’historique", "Toggle history"))
            .on_press(|s: &mut State| s.sidebar = !s.sidebar)
        }));
    let caption = text(title.clone())
        .key("workspace-title")
        .help(title)
        .font(if print { book(14.) } else { style(13.0, 500.0) })
        .color(p.ink);
    let caption = if s.page == Page::Agent && s.conversation().is_some() {
        caption.truncate().shrink()
    } else {
        caption
    };
    bar = bar.child(caption);
    if print {
        bar = bar
            .child(text(" / ").font(book(13.)).color(p.quiet()))
            .child(text("Agent").font(book(14.)).color(p.ink));
    }
    bar = bar.child(el().grow(1.));
    if s.page != Page::Decision {
        bar = bar.child(model_pill(s, p));
        let unload = s.unload_control();
        if !print && unload != crate::model_controls::Unload::Hidden {
            let busy = unload == crate::model_controls::Unload::Busy;
            bar = bar.child(
                control(
                    "unload-model",
                    l("Décharger le modèle", "Unload model"),
                    icon::EJECT,
                    12.0,
                    p,
                )
                .disabled(busy)
                .opacity(if busy { 0.45 } else { 1.0 })
                .on_press(|s: &mut State| {
                    if s.unload_control() == crate::model_controls::Unload::Ready {
                        s.eject()
                    }
                }),
            );
        }
    }
    let mut controls = row().gap(3.0).center_y();
    if s.page != Page::Decision {
        if s.has_chat_model() && !compact && !print {
            for c in crate::accel_view::toolbar_controls(s, p) {
                controls = controls.child(c)
            }
            controls = controls.child(el().w(1.0).h(16.0).mx(5.0).fill(p.c(0.13)));
        }
        if !print {
            controls = controls.child(crate::settings::display_control(s, p));
        }
    }
    if s.page == Page::Agent {
        controls = controls.child(
            control(
                "generation",
                l("Réglages de génération", "Generation settings"),
                icon::SLIDERS,
                13.0,
                p,
            )
            .on_press(|s: &mut State| s.inspector = !s.inspector),
        );
    }
    bar.child(controls)
}

/// `ComposerAgentControls`: the task's folder by name, opening its permissions in Agent Studio,
/// else the task's own copy in the Finder.
fn composer_folder(s: &State, p: &Palette) -> El {
    match s.agent_folder().map(str::to_string) {
        Some(f) => row()
            .key("composer-folder")
            .role("button")
            .focusable(true)
            .label(ls(
                format!("Autorisations du dossier {}", folder_name(&f)),
                format!("Permissions for folder {}", folder_name(&f)),
            ))
            .help(format!(
                "{f}\n{}",
                l(
                    "Voir les autorisations de cette tâche",
                    "View permissions for this task"
                )
            ))
            .size(28.0, 28.0)
            .center()
            .radius(8.0)
            .hover_fill(p.c(0.075))
            .disabled(s.studio_mutating())
            .child(glyph('\u{EB53}', 13.0, p.secondary()))
            .on_press(|s: &mut State| s.open_studio(None, true, None)),
        None => control(
            "composer-folder",
            l(
                "Ouvrir le dossier de la tâche dans le Finder",
                "Open the task’s folder in Finder",
            ),
            icon::FOLDER,
            12.0,
            p,
        )
        .size(28.0, 28.0)
        .label(l("Dossier de la tâche", "Task folder"))
        .disabled(s.selected.is_none())
        .on_press(|s: &mut State| s.open_task_workspace()),
    }
}

fn plan_item(s: &State) -> PopupItem {
    PopupItem::new(
        "plan",
        l(
            "Plan · prochain message sans outils",
            "Plan · next message without tools",
        ),
    )
    .checked(s.plan_selected())
    .enabled(!s.generating())
}

fn composer(s: &State, p: &Palette) -> El {
    use crate::model_controls::ComposerAction;
    let home = s.page == Page::Agent && s.conversation().is_none();
    let print = home && s.look() == Look::Estampe;
    let action = s.composer_action();
    let generating = action == ComposerAction::Stop;
    let disabled = action == ComposerAction::Disabled;
    // UI-RUNE-FIX F2 diagnostic only: MLXL3_RUNE_CARET_BLINK=0 keeps a steady caret.
    let blink = std::env::var_os("MLXL3_RUNE_CARET_BLINK").is_none_or(|v| v != "0");
    let field = text_input(
        &s.draft,
        if print {
            book(16.)
        } else {
            style(if home { 16.0 } else { 15.0 }, 400.0)
        },
    )
    .key("composer")
    .label("Message")
    .caret_blink(blink)
    .reveal_caret_on_focus(true)
    .placeholder(
        if print {
            l("Décris ta tâche…", "Describe your task…")
        } else if home {
            l(
                "Décrivez votre tâche ou déposez un fichier…",
                "Describe your task or drop a file…",
            )
        } else {
            l("Écrivez un message…", "Write a message…")
        },
        p.quiet(),
    )
    .color(p.ink)
    .w_full()
    .min_h(if print {
        67.
    } else if home {
        88.0
    } else {
        48.0
    })
    .px(20.0)
    .pt(18.0)
    .pb(8.0)
    .on_edit(|s: &mut State| &mut s.draft)
    .on_input_change(|s: &mut State, _: &mut Tx| s.touch())
    .on_submit(|s: &mut State, tx: &mut Tx| s.send(tx))
    .on_input_paste_handler(rune::InputPasteHandler::new(crate::attach_view::paste));
    let label = match action {
        ComposerAction::Stop => l("Arrêter la génération", "Stop generation"),
        ComposerAction::ChooseModel => l("Choisir un modèle", "Choose a model"),
        _ => l("Envoyer le message", "Send message"),
    };
    let help = if action == ComposerAction::Send {
        l(
            "Envoyer (Retour). Nouvelle ligne : Ctrl+Retour.",
            "Send (Return). New line: Control+Return.",
        )
    } else {
        label
    };
    let mut send = el()
        .key("send")
        .role("button")
        .focusable(true)
        .label(label)
        .help(help)
        .disabled(disabled)
        .opacity(if disabled {
            if print { 0.72 } else { 0.42 }
        } else {
            1.0
        })
        .size(34.0, 34.0)
        .radius(if print { 8. } else { 17.0 })
        .center()
        .fill(if disabled || generating {
            p.ink
        } else {
            p.signal()
        })
        .focus_ring(2., 2., p.signal())
        .press_scale(0.93)
        .hover_fill(p.contrast)
        .shadow(2.0, 4.0, Color::BLACK.alpha(0.18))
        .on_press(|s: &mut State, tx: &mut Tx| {
            if s.composer_busy() {
                s.stop()
            } else {
                s.send(tx)
            }
        });
    send = if generating {
        send.child(el().size(9.0, 9.0).radius(2.0).fill(p.on_accent))
    } else {
        send.child(glyph(
            if action == ComposerAction::ChooseModel {
                icon::MODELS
            } else {
                icon::UP
            },
            14.0,
            p.on_accent,
        ))
    };
    let tools = row()
        .key("tools")
        .role("button")
        .focusable(true)
        .label(l("Fichiers et outils", "Files and tools"))
        .h(30.0)
        .px(9.0)
        .gap(6.0)
        .center_y()
        .radius(8.0)
        .focus_ring(2., -1., p.signal())
        .hover_fill(p.c(0.075))
        .child(glyph(icon::TOOLS, 11.0, p.secondary()))
        .child(
            text(if s.plan_selected() {
                "Plan"
            } else {
                l("Outils", "Tools")
            })
            .font(style(12.0, 500.0))
            .color(p.secondary()),
        )
        .help(l(
            "Fichiers et outils (⌘⇧O pour joindre un fichier)",
            "Files and tools (⌘⇧O to attach a file)",
        ))
        .on_press(|s: &mut State, tx: &mut Tx| {
            let attach = if s.page == Page::Agent {
                l("Joindre des fichiers à lire…", "Attach files to read…")
            } else {
                l("Joindre des fichiers…", "Attach files…")
            };
            let menu = PopupMenu::new()
                .item(plan_item(s))
                .separator()
                .item(
                    PopupItem::new("files", attach)
                        .key_equivalent(
                            rune::Shortcut::parse_on("mod+shift+o", rune::KeyPlatform::Mac)
                                .unwrap(),
                        )
                        .enabled(s.can_import_files()),
                )
                .separator()
                .item(
                    PopupItem::new("mcp", l("Activer les outils MCP", "Enable MCP tools"))
                        .checked(s.prefs.mcp)
                        .enabled(!s.generating() && !s.mcp.updating),
                )
                .item(
                    PopupItem::new(
                        "mcp-configure",
                        l("Configurer les outils…", "Configure tools…"),
                    )
                    .enabled(!s.generating() && !s.mcp.updating),
                );
            tx.popup_menu(
                menu,
                "tools",
                |s: &mut State, id: Option<&str>, _| match id {
                    Some("plan") if !s.generating() => s.set_plan(!s.plan_selected()),
                    Some("files") => s.choose_chat_files(),
                    Some("mcp") => {
                        let on = !s.prefs.mcp;
                        s.mcp_set_enabled(on)
                    }
                    Some("mcp-configure") => s.mcp_open(),
                    _ => {}
                },
            );
        });
    let attach = control(
        "attach-files",
        l("Joindre des fichiers · ⌘⇧O", "Attach files · ⌘⇧O"),
        icon::PLUS,
        14.0,
        p,
    )
    .radius(8.0)
    .fill(if print { Color::TRANSPARENT } else { p.panel() })
    .disabled(!s.can_import_files())
    .on_press(|s: &mut State| s.choose_chat_files());
    let mut footer = row()
        .w_full()
        .px(14.0)
        .pt(6.0)
        .pb(13.0)
        .gap(8.0)
        .center_y()
        .child(attach);
    if print {
        footer = footer
            .child(el().w(1.).h(18.).fill(p.edge()))
            .child(folder_menu(s, p));
    } else {
        footer = footer.child(tools);
    }
    if let Some(menu) = reasoning_menu(s, p) {
        footer = footer.child(menu)
    }
    footer = footer.child(el().grow(1.0));
    if print {
        footer = footer
            .child(
                row_button("home-mode".into(), p, false, 6.)
                    .h(30.)
                    .px(8.)
                    .gap(8.)
                    .label(l("Mode et outils", "Mode and tools"))
                    .help(l("Mode et outils", "Mode and tools"))
                    .child(
                        text(if s.plan_selected() { "Plan" } else { "Agent" })
                            .font(book(13.))
                            .color(p.ink),
                    )
                    .child(glyph(icon::CHEVRON, 9., p.secondary()))
                    .on_press(|s: &mut State, tx: &mut Tx| {
                        let mut menu = PopupMenu::new()
                            .item(PopupItem::new("agent", "Agent").checked(!s.plan_selected()))
                            .item(plan_item(s))
                            .item(
                                PopupItem::new("decision", l("Décision", "Decision"))
                                    .enabled(!s.generating()),
                            )
                            .item(
                                PopupItem::new("server", l("Serveur", "Server"))
                                    .enabled(!s.generating()),
                            );
                        if s.image.supported {
                            menu = menu
                                .item(PopupItem::new("image", "Image").enabled(!s.generating()));
                        }
                        menu = menu
                            .separator()
                            .item(
                                PopupItem::new(
                                    "mcp",
                                    l("Activer les outils MCP", "Enable MCP tools"),
                                )
                                .checked(s.prefs.mcp)
                                .enabled(!s.generating() && !s.mcp.updating),
                            )
                            .item(
                                PopupItem::new(
                                    "configure",
                                    l("Configurer les outils…", "Configure tools…"),
                                )
                                .enabled(!s.generating() && !s.mcp.updating),
                            );
                        tx.popup_menu(menu, "home-mode", |s: &mut State, id, _| match id {
                            Some("plan") if !s.generating() => s.set_plan(true),
                            Some("agent") => s.set_plan(false),
                            Some("decision") => s.select_mode(Page::Decision),
                            Some("server") => s.select_mode(Page::Server),
                            Some("image") if s.image.supported && !s.generating() => {
                                s.open_images()
                            }
                            Some("mcp") if !s.generating() && !s.mcp.updating => {
                                s.mcp_set_enabled(!s.prefs.mcp)
                            }
                            Some("configure") if !s.generating() && !s.mcp.updating => s.mcp_open(),
                            _ => {}
                        });
                    }),
            )
            .child(el().w(1.).h(18.).fill(p.edge()));
    }
    let footer = footer
        .child(crate::attach_view::voice_control(s, p))
        .child(send);
    let (contact, ambient) = if p.graphite {
        ((1.0, 1.0, 0.06), (6.0, 14.0, 0.08))
    } else {
        ((1.0, 2.0, 0.08), (7.0, 16.0, 0.11))
    };
    let targeted = s.attach.drop_targeted;
    let mut card = col()
        .key("composer-card")
        .w_full()
        .max_w(s.prefs.reading_width.composer_maximum())
        .radius(if home { 16.0 } else { 14.0 })
        .focus_ring_for("composer", 1.5, 0., p.signal().alpha(0.75))
        .focus_ring_always()
        .fill(p.composer)
        .border(
            if targeted { 2.0 } else { 1.0 },
            if targeted {
                p.signal()
            } else {
                p.c(if p.dark { 0.14 } else { 0.11 })
            },
        )
        .shadow(contact.0, contact.1, Color::BLACK.alpha(contact.2))
        .shadow(ambient.0, ambient.1, Color::BLACK.alpha(ambient.2))
        .on_drop_files(|s: &mut State, paths: &[std::path::PathBuf], _: &mut Tx| {
            s.attach.drop_targeted = false;
            if s.can_import_files() && !paths.is_empty() {
                s.import_chat_files(paths.to_vec())
            }
        })
        .on_drop_hover(|s: &mut State, over, _| {
            s.attach.drop_targeted = over && s.can_import_files()
        });
    for r in crate::attach_view::composer_rows(s, p) {
        card = card.child(r)
    }
    // A height limit on the editor alone still paints long drafts over the controls.
    let editor = col()
        .key("composer-viewport")
        .w_full()
        .max_h(if home { 198.0 } else { 206.0 })
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .scroll_edge_fade(8.0)
        .child(field);
    card.child(editor).child(footer)
}

/// `StatsRow`: (value, label) pairs in the app's order, or none when the stats lack the
/// fields every engine reports (the SwiftUI app then decodes no stats and shows no row).
pub(crate) fn stat_chips(stats: &serde_json::Value) -> Option<Vec<(String, String)>> {
    let f = |k: &str| stats.get(k).and_then(serde_json::Value::as_f64);
    let n = |k: &str| stats.get(k).and_then(serde_json::Value::as_i64);
    let (ttft, prefill, decode) = (f("ttft_seconds")?, f("prefill_tps")?, f("decode_tps")?);
    let (prompt, _generated) = (n("prompt_tokens")?, n("generated_tokens")?);
    let gb = |bytes: f64| format!("{:.2} GB", bytes / 1e9);
    let client = stats["agent_timing"] == "client";
    let mut v = vec![
        (
            if decode > 0. {
                format!("{decode:.1} tok/s")
            } else {
                "—".into()
            },
            "decode".to_string(),
        ),
        (
            if client {
                format!("≈ {prefill:.1} tok/s")
            } else {
                format!("{prefill:.1} tok/s")
            },
            "prefill".into(),
        ),
        (
            if ttft >= 1. {
                format!("{ttft:.2} s")
            } else {
                format!("{:.0} ms", ttft * 1000.0)
            },
            if client {
                l("premier événement", "first event")
            } else {
                l("TTFT moteur", "engine TTFT")
            }
            .to_string(),
        ),
    ];
    if let Some(e) = f("elapsed_seconds") {
        v.push((
            format!("{e:.1} s"),
            l("total · outils inclus", "total · incl. tools").into(),
        ))
    }
    if let Some(m) = stats.get("memory").filter(|m| m.is_object()) {
        let metal = m
            .get("native_metal_allocated_bytes")
            .and_then(serde_json::Value::as_f64);
        let peak = m.get("mlx_peak_bytes").and_then(serde_json::Value::as_f64);
        v.push((
            metal.or(peak).map_or("—".into(), gb),
            if metal.is_none() {
                l("pic MLX", "MLX peak")
            } else {
                l("Metal alloué", "Metal allocated")
            }
            .into(),
        ));
        if let Some(fp) = m
            .get("process_footprint_bytes")
            .and_then(serde_json::Value::as_f64)
        {
            v.push((gb(fp), l("RAM moteur", "engine RAM").into()))
        }
    } else if let Some(size) = f("model_size_gb") {
        v.push((
            format!("{size:.2} GB"),
            l("poids disque", "disk weights").into(),
        ));
    } else if let Some(legacy) = f("peak_memory_gb") {
        v.push((
            format!("{legacy:.2} GB"),
            l("ancienne mesure", "legacy metric").into(),
        ));
    }
    let ratio = |a: i64, p: i64| 100.0 * a as f64 / p as f64;
    if let (Some(a), Some(p)) = (n("dflash_accepted_tokens"), n("dflash_proposed_tokens"))
        && p > 0
    {
        v.push((format!("{a}/{p}"), format!("DFlash {:.0}%", ratio(a, p))))
    }
    if let (Some(a), Some(p)) = (n("mtp_accepted_tokens"), n("mtp_proposed_tokens"))
        && p > 0
    {
        v.push((format!("{a}/{p}"), format!("MTP {:.0}%", ratio(a, p))))
    }
    if let (Some(a), Some(p), Some(b)) = (
        n("dspark_accepted_tokens"),
        n("dspark_proposed_tokens"),
        n("dspark_blocks"),
    ) && p > 0
        && b > 0
        && a <= p
    {
        let per = (a + b) as f64 / b as f64;
        v.push((
            format!("{a}/{p}"),
            ls(
                format!("DFlash2 {:.0}% · {per:.2} tok/bloc", ratio(a, p)),
                format!("DFlash2 {:.0}% · {per:.2} tok/block", ratio(a, p)),
            ),
        ));
    }
    if let (Some(b), Some(sec)) = (n("dflash_blocks"), f("dflash_block_seconds"))
        && b > 0
    {
        v.push((
            format!("{:.1} ms", sec * 1000.0 / b as f64),
            l("par bloc", "per block").into(),
        ))
    }
    if let Some(cached) = n("cached_prompt_tokens").filter(|c| *c >= 0) {
        let evaluated =
            n("evaluated_prompt_tokens").unwrap_or_else(|| prompt.saturating_sub(cached));
        if let Some(total) = cached
            .checked_add(evaluated)
            .filter(|t| *t > 0 && *t >= cached)
        {
            let ratio =
                |hits: i64, count: i64| format!("{:.1}%", 100. * hits as f64 / count as f64);
            v.push((
                format!("{cached}/{total}"),
                format!("cache {}", ratio(cached, total)),
            ));
            if let (Some(first), Some(hit)) = (n("first_prompt_tokens"), n("first_cached_tokens"))
                && first > 0
                && first < total
                && (0..=first.min(cached)).contains(&hit)
                && cached - hit <= total - first
            {
                v.push((ratio(hit, first), l("premier appel", "first call").into()));
                v.push((
                    ratio(cached - hit, total - first),
                    l("appels suivants", "later calls").into(),
                ));
            }
        }
    }
    Some(v)
}

fn stats_row(chips: Vec<(String, String)>, p: &Palette) -> El {
    // Graphite: numbers, not an icon per chip; columns of at least 132 pt, as the adaptive grid.
    let line = || row().w_full().flex_wrap().gap(12.0);
    let mut lines = col().w_full().pt(3.0).gap(4.0);
    let mut r = line();
    for (value, label) in chips {
        if label.starts_with("cache ") {
            lines = lines.child(r);
            r = line();
        }
        r = r.child(
            row()
                .min_w(132.0)
                .h(22.0)
                .gap(5.0)
                .center_y()
                .label(format!("{value} {label}"))
                .child(
                    text(value)
                        .font(style(11.0, 400.0))
                        .font_features([(*b"tnum", 1)])
                        .color(p.secondary()),
                )
                .child(text(label).font(style(11.0, 400.0)).color(p.quiet())),
        );
    }
    lines.child(r)
}

/// One quiet icon button under a message; its name is its tooltip and accessibility label.
fn message_action(key: String, title: &str, c: char, p: &Palette) -> El {
    el().key(key)
        .role("button")
        .label(title.to_string())
        .help(title.to_string())
        .focusable(true)
        .size(26.0, 26.0)
        .radius(7.0)
        .center()
        .hover_fill(p.c(0.075))
        .press_fill(p.c(0.11))
        .child(glyph(c, 11.5, p.quiet()))
}

/// `MessageCopyButton`: the whole message; a checkmark for 1.4 s.
fn copy_action(s: &State, m: &Message, p: &Palette) -> El {
    let key = format!("copy-{}", m.id);
    let copied = s
        .copied
        .as_ref()
        .is_some_and(|(k, until)| *k == key && s.clock < *until);
    let content = m.content.clone();
    let k2 = key.clone();
    el().key(key)
        .role("button")
        .label(if copied {
            l("Copié", "Copied")
        } else {
            l("Copier le message entier", "Copy entire message")
        })
        .help(l("Copier le message entier", "Copy entire message"))
        .focusable(true)
        .size(26.0, 26.0)
        .radius(7.0)
        .center()
        .hover_fill(p.c(0.075))
        .press_fill(p.c(0.11))
        .disabled(m.content.is_empty())
        .child(glyph(
            if copied { icon::CHECK } else { icon::COPY },
            11.5,
            if copied { p.ink } else { p.quiet() },
        ))
        .on_press(move |s: &mut State, tx: &mut Tx| {
            tx.copy(content.clone());
            s.copied = Some((k2.clone(), s.clock + 1.4));
            tx.wake_after(std::time::Duration::from_millis(1450));
        })
}

/// `MessageActionBar`: copy, then edit (a question) or regenerate and read aloud (a reply),
/// then branch.
fn message_actions(s: &State, m: &Message, live: bool, p: &Palette) -> El {
    let busy = s.generating() || live;
    let mut bar = row()
        .key(format!("actions-{}", m.id))
        .gap(2.0)
        .center_y()
        .child(copy_action(s, m, p));
    if m.user() {
        let id = m.id.clone();
        bar = bar.child(
            message_action(
                format!("edit-{}", m.id),
                l("Modifier dans une nouvelle branche", "Edit in a new branch"),
                icon::EDIT,
                p,
            )
            .disabled(busy)
            .on_press(move |s: &mut State, tx: &mut Tx| {
                if s.edit_message(&id) {
                    tx.focus("composer", false)
                }
            }),
        );
        // `RememberMessageButton`, when memories are on.
        if s.prefs.memories && !m.content.trim().is_empty() {
            let content = m.content.clone();
            bar = bar.child(
                message_action(
                    format!("remember-{}", m.id),
                    l("Mémoriser", "Remember"),
                    icon::REMEMBER,
                    p,
                )
                .on_press(move |s: &mut State, tx: &mut Tx| {
                    s.remember_open(&content);
                    tx.focus("remember-draft", false)
                }),
            );
        }
    } else {
        let (id, text_) = (m.id.clone(), m.content.clone());
        let ready = matches!(s.engine, EngineState::Ready { .. });
        bar = bar
            .child(
                message_action(
                    format!("regenerate-{}", m.id),
                    l(
                        "Régénérer dans une nouvelle branche",
                        "Regenerate in a new branch",
                    ),
                    icon::REFRESH,
                    p,
                )
                .disabled(!ready || live)
                .on_press(move |s: &mut State, tx: &mut Tx| s.regenerate(&id, tx)),
            )
            .child(
                message_action(
                    format!("speak-{}", m.id),
                    l("Lire la réponse", "Read answer aloud"),
                    icon::SPEAKER,
                    p,
                )
                .disabled(live || m.content.is_empty())
                .on_press(move |_: &mut State| {
                    crate::macos::speak(
                        &text_,
                        if crate::i18n::french() {
                            "fr-FR"
                        } else {
                            "en-US"
                        },
                    )
                }),
            )
            .child(
                message_action(
                    format!("hush-{}", m.id),
                    l("Arrêter la lecture", "Stop reading"),
                    icon::MUTE,
                    p,
                )
                .on_press(|_: &mut State| crate::macos::stop_speaking()),
            );
    }
    let id = m.id.clone();
    bar.child(
        message_action(
            format!("branch-{}", m.id),
            l("Créer une branche ici", "Branch from here"),
            icon::BRANCH,
            p,
        )
        .disabled(busy)
        .on_press(move |s: &mut State| {
            s.branch_at(&id, true);
        }),
    )
}

/// The space under a message: 30 pt at « Confort » (calibrated against the app in lot 1),
/// moved by the difference between the chosen `ConversationDensity` and Confort's 38 pt.
fn message_gap(s: &State) -> f32 {
    (30.0 + s.prefs.density.spacing() - crate::prefs::Density::Comfortable.spacing()).max(4.0)
}

fn message(s: &State, m: &Message, live: bool, last: bool, p: &Palette) -> El {
    if m.user() {
        // Graphite: 15 regular, radius 16, no "You" label; Aurora: 15 medium, radius 14, hairline.
        // The bubble follows « Bulles de vos messages »: subtle fill, outline, or the accent.
        use crate::prefs::Bubbles;
        let sc = text_scale();
        let bubble = text(m.content.clone())
            .font(message_style(15.0 * sc, if p.graphite { 400.0 } else { 500.0 }).lh(23.0 * sc))
            .color(p.ink)
            .wrap()
            .shrink()
            .selectable(true);
        let bubbles = s.prefs.bubbles;
        let bubble = if p.graphite {
            let b = bubble.px(16.0).py(11.0).radius(16.0);
            match bubbles {
                Bubbles::Subtle => b.fill(p.c(0.065)),
                Bubbles::Outlined => b.border(1.0, p.edge()),
                Bubbles::Tinted => b.fill(p.tint.alpha(0.16)),
            }
        } else {
            let b = bubble.px(17.0).py(13.0).radius(14.0);
            match bubbles {
                Bubbles::Subtle => b.fill(p.c(0.055)).border(0.5, p.edge()),
                Bubbles::Outlined => b.border(1.0, p.edge()),
                Bubbles::Tinted => b.fill(p.tint.alpha(0.18)),
            }
        };
        // The actions show beside the bubble on hover, without reserving a row under it.
        // Its attachments above it, right-aligned (`ForEach(message.attachments)`).
        let mut chips = crate::attach_view::message_chips(s, m, p);
        if m.is_plan() {
            chips.push(
                text(l("Plan · sans outils", "Plan · no tools"))
                    .font(style(12., 500.))
                    .color(p.secondary()),
            );
        }
        let bubble = if chips.is_empty() {
            bubble
        } else {
            let mut stack = col()
                .items_end()
                .gap(if p.graphite { 8.0 } else { 9.0 })
                .shrink()
                .min_w(0.0);
            for c in chips {
                stack = stack.child(c)
            }
            stack.child(bubble)
        };
        return row()
            .w_full()
            .justify_end()
            .items_end()
            .gap(8.0)
            .pl(64.0)
            .pb(message_gap(s))
            .hover_group_pointer()
            .child(message_actions(s, m, live, p).group_opacity(0.0, 1.0))
            .child(bubble);
    }
    let (k, md) = kit(p);
    let mut c = col()
        .w_full()
        .pb(message_gap(s))
        .hover_group_pointer()
        .streaming(live);
    // `AssistantSegment.split(message.parts)`: reasoning and tool lines as one log, each answer alone.
    use crate::timeline::{self as tl, PartKind};
    let all = tl::parts(m, s.thought_for.get(&m.id).copied());
    let tools = tl::activities(m);
    let mut body = col().w_full().gap(13.0);
    if all.is_empty() && live {
        body = body.child(tl::pending(
            l("Préparation de la réponse", "Preparing response"),
            p,
        ))
    }
    for seg in tl::segments(all.clone()) {
        if seg[0].kind == PartKind::Answer {
            let streaming = live && all.last().map(|x| &x.id) == Some(&seg[0].id);
            body = body.child(markdown(
                &seg[0].text,
                streaming,
                !live && m.error.is_none(),
                &seg[0].id,
                &m.id,
                s,
                p,
                &md,
                &k,
            ));
        } else {
            body = body.child(tl::segment(s, m, &seg, &all, &tools, live, p));
        }
    }
    c = c.child(body);
    if let Some(e) = &m.error {
        c = c.child(
            row()
                .mt(10.0)
                .px(12.0)
                .py(9.0)
                .radius(10.0)
                .fill(srgb(0.95, 0.36, 0.33).alpha(0.10))
                .w_full()
                .child(
                    text(e.clone())
                        .font(style(13.0, 400.0))
                        .color(if p.dark {
                            srgb(1.0, 0.62, 0.58)
                        } else {
                            srgb(0.62, 0.15, 0.12)
                        })
                        .wrap(),
                ),
        );
    }
    if m.extra.get("interrupted").and_then(|v| v.as_bool()) == Some(true)
        && s.conversation()
            .and_then(|c| c.messages.last())
            .is_some_and(|last| last.id == m.id)
    {
        let id = m.id.clone();
        let label = l(
            "Réponse interrompue · Préparer la reprise",
            "Interrupted reply · Prepare to resume",
        );
        c = c.child(
            row_button(format!("resume-{id}"), p, false, 7.0)
                .label(label)
                .mt(8.0)
                .px(8.0)
                .h(32.0)
                .disabled(
                    s.generating()
                        || !s.draft.text.trim().is_empty()
                        || !s.pending_attachments().is_empty(),
                )
                .child(text(label).font(style(12.5, 500.0)).color(p.ink))
                .on_press(move |s: &mut State, tx: &mut Tx| {
                    s.resume_interrupted(&id);
                    tx.focus("composer", false);
                }),
        );
    }
    let user = s.conversation().and_then(|cv| {
        let i = cv.messages.iter().position(|x| x.id == m.id)?;
        (i > 0 && cv.messages[i - 1].user()).then(|| cv.messages[i - 1].id.clone())
    });
    if let Some(user) = user
        && let Some(r) = crate::turn_result::row_view(s, &user, &m.id, live, p)
    {
        c = c.child(r.mt(10.0))
    }
    let sources = crate::projects_view::message_sources(m);
    if !sources.is_empty() {
        c = c.child(crate::projects_view::chips(&sources, &m.id, p).mt(10.0))
    }
    let stats = m.stats.as_ref().and_then(stat_chips);
    if !m.content.is_empty() || stats.is_some() {
        let mut footer = row().w_full().mt(8.0).center_y();
        if !m.content.is_empty() {
            let actions = message_actions(s, m, live, p).ml(-6.0);
            footer = footer.child(if last {
                actions
            } else {
                actions.group_opacity(0.0, 1.0)
            });
        }
        if let Some(chips) = stats {
            let key = format!("stats-{}", m.id);
            let open = s.expanded.contains(&key);
            let label = if open {
                l("Masquer les statistiques", "Hide statistics")
            } else {
                l("Afficher les statistiques", "Show statistics")
            };
            // The first value is the decode rate. Keep the full breakdown one click away.
            let summary = &chips[0].0;
            let toggle = row_button(key.clone(), p, false, 7.0)
                .h(28.0)
                .px(8.0)
                .gap(6.0)
                .label(label)
                .help(label)
                .checked(open)
                .a11y_value(summary.clone())
                .child(
                    text(summary.clone())
                        .font(style(11.5, 500.0))
                        .color(p.secondary()),
                )
                .child(glyph(
                    if open { icon::CHEVRON } else { icon::RIGHT },
                    8.0,
                    p.quiet(),
                ))
                .on_press(move |s: &mut State| {
                    if !s.expanded.remove(&key) {
                        s.expanded.insert(key.clone());
                    }
                });
            c = c.child(footer.child(el().grow(1.0)).child(toggle));
            if open {
                c = c.child(stats_row(chips, p).mt(4.0))
            }
        } else {
            c = c.child(footer);
        }
    }
    c
}

/// What a code block shows of its page (`CodeBlockView.canPreview` and `showingPreview`).
#[derive(Clone, Debug, PartialEq)]
pub enum CodePage {
    /// Not a page, still arriving, or previews are off here.
    None,
    /// A page, showing its code.
    Code,
    /// Its page, with the error it reported.
    Shown(Option<String>),
    /// Its page is in the full-screen view.
    Elsewhere,
}

/// `modeButton`: Code or Aperçu, the current one filled.
pub(crate) fn mode_button(
    key: String,
    label: &str,
    glyph_char: char,
    selected: bool,
    help: &str,
    p: &Palette,
    on: impl Fn(&mut State) + 'static,
) -> El {
    row()
        .key(key)
        .role("button")
        .label(label.to_string())
        .help(help.to_string())
        .focusable(true)
        .h(26.0)
        .px(9.0)
        .gap(5.0)
        .center_y()
        .radius(6.0)
        .fill(if selected {
            p.c(0.085)
        } else {
            Color::TRANSPARENT
        })
        .hover_fill(p.c(0.06))
        .child(glyph(
            glyph_char,
            10.0,
            if selected { p.ink } else { p.quiet() },
        ))
        .child(
            text(label.to_string())
                .font(style(10.0, 500.0))
                .color(if selected { p.ink } else { p.quiet() }),
        )
        .on_press(move |s: &mut State| on(s))
}

/// The page itself, or what it reported.
pub(crate) fn page_view(
    key: String,
    slot: &rune::NativeView,
    error: Option<&str>,
    p: &Palette,
) -> El {
    if let Some(e) = error {
        return col()
            .key(key)
            .w_full()
            .h_full()
            .center()
            .items_center()
            .gap(12.0)
            .padding(24.0)
            .child(glyph(icon::WARNING, 24.0, p.secondary()))
            .child(
                text(e.to_string())
                    .font(style(12.0, 400.0))
                    .color(p.secondary())
                    .selectable(true)
                    .wrap(),
            );
    }
    el().key(key)
        .role("document")
        .label(l("Aperçu", "Preview"))
        .w_full()
        .h_full()
        .fill(Color::WHITE)
        .native_view(slot)
}

/// A code fence as `CodeBlockView`: the language's icon and name, "Écriture…" while it
/// arrives, Code / Aperçu for a page, full screen and copy; the lines numbered once it is
/// complete, up to 440 pt tall.
#[allow(clippy::too_many_arguments)]
fn code_card(
    card: El,
    key: &str,
    language: Option<&str>,
    source: &str,
    open: bool,
    numbered: bool,
    copied: bool,
    page: &CodePage,
    slot: &rune::NativeView,
    p: &Palette,
) -> El {
    let mut head = row()
        .w_full()
        .h(if p.graphite { 38.0 } else { 48.0 })
        .pl(14.0)
        .pr(if p.graphite { 6.0 } else { 14.0 })
        .gap(10.0)
        .center_y();
    if let Some((c, rgb)) = crate::nerd::language(language) {
        let [r, g, b] = crate::nerd::color(rgb, p.dark);
        head = head.child(glyph(c, 16.0, srgb(r, g, b)));
    }
    let name = language
        .filter(|l| !l.is_empty())
        .map_or_else(|| "code".to_string(), str::to_lowercase);
    head = head
        .child(
            text(name)
                .font(style(11.5, 500.0))
                .color(p.quiet())
                .truncate_middle()
                .shrink(),
        )
        .child(el().grow(1.0));
    if open {
        head = head.child(
            text(l("Écriture…", "Writing…"))
                .font(style(10.0, 400.0))
                .color(p.quiet()),
        )
    }
    let showing = matches!(page, CodePage::Shown(_) | CodePage::Elsewhere);
    if *page != CodePage::None {
        let (k1, k2, src) = (key.to_string(), key.to_string(), source.to_string());
        let lang = language.map(str::to_owned);
        head = head.child(
            row()
                .gap(2.0)
                .padding(3.0)
                .radius(8.0)
                .fill(p.c(0.04))
                .child(mode_button(
                    format!("{key}-source"),
                    "Code",
                    icon::CODE,
                    !showing,
                    l("Afficher le code source", "Show source code"),
                    p,
                    move |s| s.code_preview(&k1, None),
                ))
                .child(mode_button(
                    format!("{key}-preview"),
                    l("Aperçu", "Preview"),
                    icon::PLAY,
                    showing,
                    l(
                        "Aperçu isolé avec JavaScript et imports CDN",
                        "Isolated preview with JavaScript and CDN imports",
                    ),
                    p,
                    move |s| {
                        s.code_preview(
                            &k2,
                            Some(crate::html_page::preview_source(lang.as_deref(), &src)),
                        )
                    },
                )),
        );
    }
    if !open {
        let (lang, src, full_key) = (
            language.map(str::to_string),
            source.to_string(),
            key.to_string(),
        );
        head = head.child(
            el().key(format!("{key}-full"))
                .role("button")
                .label(l("Plein écran", "Full screen"))
                .help(if showing {
                    l(
                        "Afficher l’aperçu en plein écran",
                        "Show the preview full screen",
                    )
                } else {
                    l(
                        "Afficher le code en plein écran",
                        "Show the code full screen",
                    )
                })
                .focusable(true)
                .size(28.0, 28.0)
                .radius(7.0)
                .center()
                .hover_fill(p.c(0.075))
                .press_fill(p.c(0.11))
                .child(glyph(icon::EXPAND, 12.0, p.secondary()))
                .on_press(move |s: &mut State| {
                    s.open_fullscreen_code(&full_key, lang.clone(), src.clone())
                }),
        );
    }
    let (copy_key, src) = (key.to_string(), source.to_string());
    head = head.child(
        el().key(format!("{key}-copy"))
            .role("button")
            .label(if copied {
                l("Copié", "Copied")
            } else {
                l("Copier le code", "Copy code")
            })
            .help(l("Copier tout le bloc", "Copy entire block"))
            .focusable(true)
            .size(28.0, 28.0)
            .radius(7.0)
            .center()
            .hover_fill(p.c(0.075))
            .press_fill(p.c(0.11))
            .child(glyph(
                if copied { icon::CHECK } else { icon::COPY },
                12.0,
                if copied { p.accent() } else { p.secondary() },
            ))
            .on_press(move |s: &mut State, tx: &mut Tx| {
                tx.copy(src.clone());
                s.copied = Some((copy_key.clone(), s.clock + 1.4));
                tx.wake_after(std::time::Duration::from_millis(1450));
            }),
    );
    let mut body = row().w_full().items_start();
    if numbered {
        let lines = source.trim_end_matches('\n').split('\n').count().max(1);
        // Right-aligned in the mono font by padding, as an editor's gutter.
        let width = lines.to_string().len();
        let numbers = (1..=lines)
            .map(|n| format!("{n:>width$}"))
            .collect::<Vec<_>>()
            .join("\n");
        body = body.child(
            text(numbers)
                .font(
                    TextStyle::new(12.5, 400.0)
                        .family(Family::Named("OpenMono"))
                        .lh(19.0),
                )
                .color(p.quiet().alpha(0.55))
                .pl(16.0)
                .pt(17.0),
        );
    }
    body = body.child(card.grow(1.0).min_w(0.0));
    let body = match page {
        // One running page at a time: the full-screen view owns it.
        CodePage::Elsewhere => row()
            .key(format!("{key}-placeholder"))
            .w_full()
            .h(76.0)
            .gap(6.0)
            .center()
            .child(glyph(icon::EXPAND, 11.0, p.quiet()))
            .child(
                text(l(
                    "Aperçu affiché en plein écran",
                    "Preview shown full screen",
                ))
                .font(style(11.0, 400.0))
                .color(p.quiet()),
            ),
        CodePage::Shown(error) => el().w_full().h(440.0).child(page_view(
            format!("{key}-page"),
            slot,
            error.as_deref(),
            p,
        )),
        _ => el()
            .w_full()
            .max_h(440.0)
            .scroll(ScrollSpec { stick_bottom: open })
            .child(body),
    };
    col()
        .key(key.to_string())
        .w_full()
        .radius(12.0)
        .clip_rounded(12.0)
        .fill(p.canvas)
        .border(0.5, p.edge())
        .child(head.fill(if p.graphite {
            Color::TRANSPARENT
        } else {
            p.c(0.025)
        }))
        .child(
            el().w_full()
                .h(if p.graphite { 0.5 } else { 1.0 })
                .fill(p.edge()),
        )
        .child(body.fill(p.c(if p.graphite { 0.03 } else { 0.0 })))
}

/// A reply's Markdown with the window's kit (the Lab's answers).
pub(crate) fn markdown_block(source: &str, live: bool, id: &str, s: &State, p: &Palette) -> El {
    let (k, md) = kit(p);
    markdown(source, live, false, id, "", s, p, &md, &k)
}

/// A reply's Markdown, its code fences in `code_card`s; `html` lets complete pages run
/// (`htmlPreviewEnabled`).
#[allow(clippy::too_many_arguments)]
fn markdown(
    source: &str,
    live: bool,
    html: bool,
    id: &str,
    message: &str,
    s: &State,
    p: &Palette,
    md: &MarkdownStyle,
    k: &Kit,
) -> El {
    let link_message = message.to_string();
    let copied = s
        .copied
        .as_ref()
        .filter(|(key, until)| key.starts_with(&format!("code-{id}-")) && s.clock < *until)
        .map(|(key, _)| key.clone());
    let (pc, pd, mid, cp) = (*p, *p, id.to_string(), copied.clone());
    let mid2 = mid.clone();
    let cp2 = copied.clone();
    // The block showing its page, unless the studio runs its own (`studioDocument == nil`).
    let shown = s
        .html
        .inline
        .as_ref()
        .filter(|_| s.studio.is_none())
        .map(|i| {
            (
                i.key.clone(),
                i.fullscreen,
                s.html.inline_error().map(str::to_string),
            )
        });
    let (slot, slot2) = (s.html.hosts[0].slot.clone(), s.html.hosts[0].slot.clone());
    let document = Markdown::new(source)
        .streaming(live)
        .style(md.clone())
        .selectable(true);
    let document = if live {
        document.reveal(crate::streaming::WORD_FADE)
    } else {
        document
    };
    document
        .on_link(move |s: &mut State, url: &str| s.open_chat_link(&link_message, url))
        .on_link_key(message.to_string())
        .code_frame(move |card, c| {
            let key = format!("code-{mid}-{}", c.index);
            let page = code_page(
                &key,
                html && crate::html_page::can_preview(c.language, c.source, !c.open),
                shown.as_ref(),
            );
            code_card(
                card,
                &key,
                c.language,
                c.source,
                c.open,
                !c.open,
                cp.as_deref() == Some(key.as_str()),
                &page,
                &slot,
                &pc,
            )
        })
        .diff_frame(move |card, d| {
            let key = format!("code-{mid2}-diff{}", d.index);
            code_card(
                card,
                &key,
                Some("diff"),
                d.source,
                d.open,
                false,
                cp2.as_deref() == Some(key.as_str()),
                &CodePage::None,
                &slot2,
                &pd,
            )
        })
        .code_frame_key((
            p.dark,
            p.graphite,
            copied,
            crate::i18n::french(),
            html,
            s.html
                .inline
                .as_ref()
                .map(|i| (i.key.clone(), i.fullscreen)),
            s.studio.is_some(),
            s.html.inline_error().map(str::to_string),
        ))
        .build(k)
        .key(format!("md-{id}"))
}

/// A block's page state from the one shown: (key, in full screen, error).
pub fn code_page(key: &str, can: bool, shown: Option<&(String, bool, Option<String>)>) -> CodePage {
    if !can {
        return CodePage::None;
    }
    match shown {
        Some((k, true, _)) if k == key => CodePage::Elsewhere,
        Some((k, false, error)) if k == key => CodePage::Shown(error.clone()),
        _ => CodePage::Code,
    }
}

/// `CodeFullscreenView`, over the whole window (Esc or the button closes it), with Code /
/// Aperçu for a page.
fn fullscreen_code(s: &State, language: Option<&str>, source: &str, p: &Palette) -> El {
    let (k, md) = kit(p);
    let md = md.code_block_font(
        TextStyle::new(14.0, 400.0)
            .family(Family::Named("OpenMono"))
            .lh(21.0),
    );
    let fence = format!(
        "```{}\n{}\n```",
        language.unwrap_or(""),
        source.trim_end_matches('\n')
    );
    let doc = Markdown::new(&fence)
        .style(md)
        .selectable(true)
        .code_frame(|card, _| card.grow(1.0))
        .build(&k)
        .key("fullscreen-md");
    let name = language
        .filter(|l| !l.is_empty())
        .map_or_else(|| "CODE".to_string(), str::to_uppercase);
    let can = crate::html_page::can_preview(language, source, true);
    let showing = can && s.studio.is_none() && s.html.inline.as_ref().is_some_and(|i| i.fullscreen);
    let mut modes = row();
    if can {
        modes = modes
            .gap(2.0)
            .padding(3.0)
            .radius(8.0)
            .fill(p.c(0.04))
            .child(mode_button(
                "code-fullscreen-source".into(),
                "Code",
                icon::CODE,
                !showing,
                l("Afficher le code source", "Show source code"),
                p,
                |s| s.fullscreen_preview(false),
            ))
            .child(mode_button(
                "code-fullscreen-preview".into(),
                l("Aperçu", "Preview"),
                icon::PLAY,
                showing,
                l(
                    "Aperçu isolé avec JavaScript et imports CDN",
                    "Isolated preview with JavaScript and CDN imports",
                ),
                p,
                |s| s.fullscreen_preview(true),
            ));
    }
    let body = if showing {
        el().w_full().grow(1.0).min_h(0.0).child(page_view(
            "code-fullscreen-page".into(),
            &s.html.hosts[0].slot,
            s.html.inline_error(),
            p,
        ))
    } else {
        col()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .scroll(ScrollSpec {
                stick_bottom: false,
            })
            .child(doc)
    };
    col()
        .key("code-fullscreen")
        .role("dialog")
        .modal(false, |s: &mut State| s.close_fullscreen_code())
        .label(name.clone())
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .fill(p.canvas)
        .child(
            row()
                .w_full()
                .h(52.0)
                .px(18.0)
                .gap(10.0)
                .center_y()
                .fill(p.c(0.025))
                .window_drag()
                .child(glyph(icon::CODE, 12.0, p.quiet()))
                .child(
                    text(name)
                        .font(TextStyle::new(12.0, 500.0).family(Family::Named("OpenMono")))
                        .color(p.ink)
                        .truncate_middle()
                        .shrink(),
                )
                .child(el().grow(1.0))
                .child(modes)
                .child(
                    row()
                        .key("code-fullscreen-exit")
                        .role("button")
                        .label(l("Quitter le plein écran", "Exit full screen"))
                        .help(l(
                            "Quitter le plein écran (Échap)",
                            "Exit full screen (Esc)",
                        ))
                        .h(28.0)
                        .px(11.0)
                        .gap(6.0)
                        .center_y()
                        .radius(8.0)
                        .hover_fill(p.c(0.075))
                        .child(glyph(icon::COLLAPSE, 11.0, p.secondary()))
                        .child(
                            text(l("Quitter le plein écran", "Exit full screen"))
                                .font(style(11.0, 400.0))
                                .color(p.secondary()),
                        )
                        .on_press(|s: &mut State| s.close_fullscreen_code()),
                ),
        )
        .child(el().w_full().h(1.0).fill(p.edge()))
        .child(body)
}

/// `AgentTaskBar`: the task's studio (files, changes, versions, permissions).
fn task_bar(s: &State, p: &Palette) -> El {
    let off = s.studio_mutating() || s.task_workspace().is_none();
    row()
        .key("task-bar")
        .w_full()
        .gap(6.0)
        .center_y()
        .child(folder_menu(s, p))
        .child(el().grow(1.0))
        .child(composer_folder(s, p))
        .child(
            row()
                .key("agent-studio")
                .role("button")
                .focusable(true)
                .label("Agent Studio")
                .help(l(
                    "Fichiers, changements à valider, versions et permissions de la tâche",
                    "The task’s files, changes to review, versions and permissions",
                ))
                .h(28.0)
                .px(8.0)
                .gap(6.0)
                .center_y()
                .radius(8.0)
                .hover_fill(p.c(0.075))
                .disabled(off)
                .opacity(if off { 0.5 } else { 1.0 })
                .on_press(|s: &mut State| s.open_studio(None, false, None))
                .child(glyph(icon::STUDIO, 12.0, p.secondary()))
                .child(
                    text("Agent Studio")
                        .font(style(12.0, 400.0))
                        .color(p.secondary()),
                ),
        )
}

/// The two transparent, theme-specific marks shipped with Trellis.
fn trellis_mark(dark: bool) -> El {
    static LIGHT_INK: std::sync::OnceLock<Option<rune::Pixels>> = std::sync::OnceLock::new();
    static DARK_INK: std::sync::OnceLock<Option<rune::Pixels>> = std::sync::OnceLock::new();
    let cache = if dark { &LIGHT_INK } else { &DARK_INK };
    let mark = cache.get_or_init(|| {
        let png: &[u8] = if dark {
            include_bytes!("../../../apps/MLXL3Studio/Resources/AppIcon.png")
        } else {
            include_bytes!("../../../apps/MLXL3Studio/Resources/LogoDark.png")
        };
        crate::macos::imageio::thumbnail_rgba(None, Some(png), 256)
            .map(|(w, h, rgba)| rune::Pixels::from_rgba(w, h, rgba))
    });
    match mark {
        Some(px) => el()
            .key("trellis-mark")
            .role("img")
            .label("Trellis")
            .size(46.0, 46.0)
            .pixels_fit(px, rune::SurfaceFit::Fit),
        None => el(),
    }
}

fn resume_row(s: &State, p: &Palette) -> Option<El> {
    if !s.pending_attachments().is_empty()
        || s.attachment_error().is_some()
        || s.agent_folder().is_some()
        || s.server_holds_model()
        || s.generating()
        || !s.search.text.trim().is_empty()
    {
        return None;
    }
    let task = s.latest_task(true)?;
    let id = task.id.clone();
    let title = task.title.trim();
    if title.is_empty() {
        return None;
    }
    let label = l("Reprendre", "Resume");
    if s.look() == Look::Estampe {
        let resume = l("Reprendre la dernière tâche", "Resume last task");
        return Some(
            row().pt(22.).center_y().child(
                row_button("resume-task".into(), p, false, 8.)
                    .label(format!("{resume} · {title}"))
                    .help(title.to_owned())
                    .h(34.)
                    .px(10.)
                    .gap(9.)
                    .child(glyph('\u{EA82}', 13., p.secondary()))
                    .child(text(resume).font(book(14.)).color(p.secondary()))
                    .on_press(move |s: &mut State, tx: &mut Tx| {
                        s.select(id.clone());
                        tx.focus("composer", false);
                    }),
            ),
        );
    }
    Some(
        row()
            .w_full()
            .max_w(s.prefs.reading_width.composer_maximum())
            .pt(22.)
            .center_y()
            .gap(6.)
            .child(
                row_button("resume-task".into(), p, false, 8.)
                    .label(format!("{label} · {title}"))
                    .help(title.to_owned())
                    .h(36.)
                    .px(8.)
                    .gap(9.)
                    .grow(1.)
                    .shrink()
                    .child(glyph('\u{EA82}', 13., p.secondary()))
                    .child(text(label).font(style(12.5, 500.)).color(p.secondary()))
                    .child(
                        text(title.to_owned())
                            .font(style(13., 500.))
                            .color(p.ink)
                            .truncate()
                            .shrink(),
                    )
                    .on_press(move |s: &mut State, tx: &mut Tx| {
                        s.select(id.clone());
                        tx.focus("composer", false);
                    }),
            )
            .child(
                row_button("home-find".into(), p, false, 8.)
                    .h(36.)
                    .px(8.)
                    .gap(7.)
                    .label(l("Rechercher partout", "Search everywhere"))
                    .help(l("Rechercher partout · ⌘K", "Search everywhere · ⌘K"))
                    .child(glyph(icon::SEARCH, 12., p.secondary()))
                    .child(text("⌘K").font(style(12., 500.)).color(p.secondary()))
                    .on_press(crate::search::open),
            ),
    )
}

fn welcome(s: &State, p: &Palette, texture: bool) -> El {
    let print = s.look() == Look::Estampe;
    let starter = s.ws.conversations.is_empty()
        && s.chat_models().next().is_none()
        && s.pending_attachments().is_empty()
        && s.attachment_error().is_none()
        && !s.lib.install.working()
        && matches!(s.engine, EngineState::Idle);
    let folder = s.agent_folder().is_some();
    let context = if folder {
        l(
            "Modifications dans ce dossier",
            "Edits apply directly to this folder",
        )
    } else {
        l("Copie de travail privée", "Private working copy")
    };
    let mut options = row()
        .w_full()
        .max_w(s.prefs.reading_width.composer_maximum())
        .px(6.0)
        .pt(12.0)
        .gap(10.0)
        .center_y()
        .children((!print).then(|| folder_menu(s, p)))
        .child(el().grow(1.0));
    options = if !s.has_chat_model() {
        let label = if starter {
            l("Autres modèles", "More models")
        } else if s.chat_models().next().is_none() {
            l("Ajouter un modèle", "Add a model")
        } else {
            l("Choisir un modèle", "Choose a model")
        };
        options.child(
            row_button("setup-model".into(), p, false, 8.0)
                .label(label)
                .h(30.0)
                .px(9.0)
                .gap(7.0)
                .fill(p.edge())
                .child(glyph(icon::MODELS, 12.0, p.ink))
                .child(text(label).font(style(12.5, 500.0)).color(p.ink))
                .on_press(|s: &mut State| s.open_models()),
        )
    } else {
        options.child(
            row()
                .center_y()
                .gap(6.0)
                .shrink()
                .child(glyph(
                    if folder { icon::EDIT } else { '\u{EA75}' },
                    11.0,
                    p.secondary(),
                ))
                .child(
                    text(context)
                        .font(style(12.0, 400.0))
                        .color(p.secondary())
                        .truncate()
                        .shrink(),
                ),
        )
    };
    let mut content = col()
        .w_full()
        .max_w(784.0)
        .px(32.0)
        .pt(12.0)
        .pb(48.0)
        .items_center();
    if print && !starter {
        content = content.w_frac(0.69).min_w(470.);
    }
    let heading = if starter {
        l("Bienvenue dans Trellis", "Welcome to Trellis")
    } else {
        l("Sur quoi travaille-t-on ?", "What are we working on?")
    };
    let mut intro = row()
        .w_full()
        .max_w(s.prefs.reading_width.composer_maximum())
        .gap(14.)
        .center_y()
        .pb(20.);
    if print {
        let italic = l("travaille-t-on", "working on");
        let spans: Vec<_> = heading
            .find(italic)
            .map(|pos| rune::Span::new(pos, pos + italic.len()).italic())
            .into_iter()
            .collect();
        content = content.child(
            text(heading)
                .role("heading")
                .key("estampe-heading")
                .font(book(33.).tracking(0.6))
                .spans(spans)
                .color(p.ink)
                .pb(24.)
                .wrap(),
        );
    } else {
        if s.pending_attachments().is_empty() && s.attachment_error().is_none() {
            intro = intro.child(trellis_mark(p.dark));
        }
        content = content.child(
            intro.child(
                text(heading)
                    .font(style(30., 500.0).tracking(-0.85))
                    .color(p.ink)
                    .role("heading")
                    .shrink()
                    .wrap(),
            ),
        );
    }
    if starter {
        content = content.child(crate::first_model::welcome(p));
    }
    content = content.child(composer(s, p));
    if !print || !s.has_chat_model() || folder {
        content = content.child(options);
    }
    if let Some(resume) = resume_row(s, p) {
        content = content.child(resume);
    }
    let mut home = el().key("welcome").w_full().grow(1.0).min_h(0.0);
    if print && s.pending_attachments().is_empty() && s.attachment_error().is_none() {
        home = home.child(
            rune::effect(crate::aurora_gpu::LANDSCAPE)
                .key(if texture {
                    "estampe-lake"
                } else {
                    "estampe-still"
                })
                .effect_data([
                    if texture { 0. } else { 1. },
                    if starter {
                        0.5
                    } else if s.draft.text.lines().count() > 2 || folder {
                        0.78
                    } else {
                        1.
                    },
                    0.,
                    0.,
                ])
                .absolute(0., 0.)
                .w_full()
                .h_full(),
        );
    } else if texture && !print {
        home = home.child(
            rune::effect(SLOT)
                .key("home-texture")
                .absolute(0.0, 0.0)
                .w_full()
                .h_full(),
        );
    }
    home.child(
        col()
            .absolute(0.0, 0.0)
            .w_full()
            .h_full()
            .items_center()
            .scroll(ScrollSpec {
                stick_bottom: false,
            })
            .child(el().grow(if print { 0.28 } else { 1.0 }))
            .child(layer(content))
            .child(el().grow(1.0)),
    )
}

fn chat(s: &State, p: &Palette, texture: bool) -> El {
    let Some(c) = s.conversation() else {
        return welcome(s, p, texture);
    };
    let live_id = s
        .active
        .as_ref()
        .filter(|a| a.conversation == c.id)
        .map(|a| a.message.clone());
    let n = c.messages.len();
    let rows = col()
        .key(format!("rows-{}", c.id))
        .w_full()
        .max_w(s.prefs.reading_width.message_maximum())
        .px(32.0)
        .pt(24.0)
        .growth(GrowthSpec::default())
        .virtual_rows(
            n,
            120.0,
            |s: &State, i| {
                s.conversation()
                    .and_then(|c| c.messages.get(i))
                    .map_or(format!("m-{i}"), |m| m.id.clone())
                    .into()
            },
            move |s: &State, i| {
                let Some(c) = s.conversation() else {
                    return el();
                };
                let Some(m) = c.messages.get(i) else {
                    return el();
                };
                let p = palette(DARK.load(Ordering::Relaxed), s.look());
                let live = live_id.as_deref() == Some(m.id.as_str());
                let open = s.expanded.contains(&m.id);
                let last = i + 1 == c.messages.len();
                let copied = s
                    .copied
                    .as_ref()
                    .filter(|(k, until)| k.contains(m.id.as_str()) && s.clock < *until)
                    .map(|(k, _)| k.clone());
                let ready = matches!(s.engine, EngineState::Ready { .. });
                let version = (
                    m.content.len(),
                    m.thinking.len(),
                    m.error.is_some(),
                    m.stats
                        .as_ref()
                        .map(|_| s.expanded.contains(&format!("stats-{}", m.id))),
                    live,
                    open,
                    p.dark,
                    p.graphite,
                    s.thought_for.get(&m.id).map(|t| t.round() as u64),
                    (last, copied, s.generating(), ready, crate::i18n::french()),
                    (
                        s.prefs.bubbles,
                        s.prefs.font,
                        s.prefs.density,
                        s.prefs.text_size.to_bits(),
                        p.tint,
                    ),
                    // A sent picture's thumbnail arrives after its decode.
                    m.extra
                        .contains_key("attachments")
                        .then(|| crate::image_view::DECODED.load(Ordering::Relaxed)),
                );
                // Math renders on Rune's worker: the row builds again when a formula it drew is ready.
                let key = format!("msg-{}", m.id);
                let math = rune_kit::math::version(&key);
                // A status or a tool result can change while both text lengths stay the same.
                let activity = live.then(|| (s.revision, s.clock.floor() as u64));
                let found = s.match_message.as_deref() == Some(m.id.as_str());
                memo(key.clone(), (version, math, activity, found), || {
                    let body = rune_kit::math::collect(&key, || message(s, m, live, last, &p));
                    if found {
                        col()
                            .w_full()
                            .radius(10.)
                            .fill(p.tint.alpha(0.10))
                            .child(col().key("found-message").w_full().child(body))
                    } else {
                        body
                    }
                })
            },
        );
    col()
        .key("conversation")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .child(
            col()
                .key("messages")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .items_center()
                .scroll(ScrollSpec { stick_bottom: true })
                .scroll_edge_fade(16.0)
                .child(rows),
        )
        .child(
            row()
                .key("dock")
                .w_full()
                .justify_center()
                .px(32.0)
                .pt(10.0)
                .pb(8.0)
                .child(composer(s, p)),
        )
        .child(
            row()
                .key("task-dock")
                .w_full()
                .justify_center()
                .px(36.0)
                .pb(16.0)
                .child(
                    el().w_full()
                        .max_w(s.prefs.reading_width.composer_maximum())
                        .child(task_bar(s, p)),
                ),
        )
}

fn page_title(page: Page) -> &'static str {
    match page {
        Page::Agent => "Agent",
        Page::Decision => l("Décision", "Decision"),
        Page::Server => l("Serveur", "Server"),
        Page::Image => "Image",
        Page::Models => l("Modèles", "Models"),
        Page::Settings => l("Réglages", "Settings"),
        Page::Lab => "Lab",
        Page::Projects => l("Projets et profils", "Projects and profiles"),
        Page::Mcp => l("Serveurs MCP", "MCP servers"),
    }
}

/// A full page (`StudioPageKit`): serif-free Graphite title, a 760 pt column.
fn page(title: &str, subtitle: &str, p: &Palette, body: El) -> El {
    col()
        .key(format!("page-{title}"))
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .items_center()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(
            col()
                .w_full()
                .max_w(760.0)
                .px(32.0)
                .pt(18.0)
                .pb(40.0)
                .gap(18.0)
                .child(
                    col()
                        .gap(6.0)
                        .child(
                            text(title.to_string())
                                .font(style(26.0, 600.0).tracking(-0.5))
                                .color(p.ink),
                        )
                        .child(
                            text(subtitle.to_string())
                                .font(style(13.5, 400.0))
                                .color(p.secondary())
                                .wrap(),
                        ),
                )
                .child(body),
        )
}

fn card(p: &Palette, title: &str, body: El) -> El {
    col()
        .w_full()
        .gap(12.0)
        .padding(18.0)
        .radius(14.0)
        .fill(p.c(0.03))
        .border(0.5, p.edge())
        .child(
            text(title.to_string())
                .font(style(13.0, 600.0))
                .color(p.ink),
        )
        .child(body)
}

/// A workspace that is not ported yet (docs/rune-desktop-port.md): said plainly, never faked.
fn not_ported(page_: Page, p: &Palette) -> El {
    let what = match page_ {
        Page::Decision => l(
            "Le mode Décision compare des options avec le modèle local.",
            "Decision compares options with the local model.",
        ),
        Page::Server => l(
            "Le mode Serveur expose le modèle chargé avec une API compatible OpenAI.",
            "Server exposes the loaded model over an OpenAI-compatible API.",
        ),
        Page::Image => l(
            "Image génère des images avec des modèles de diffusion locaux.",
            "Image generates pictures with local diffusion models.",
        ),
        Page::Lab => l(
            "Le Lab compare des générations et garde leurs statistiques.",
            "Lab compares runs and records generation statistics.",
        ),
        Page::Projects => l(
            "Les projets regroupent des conversations avec des instructions et des profils communs.",
            "Projects group conversations with shared instructions and profiles.",
        ),
        _ => l(
            "Les serveurs MCP donnent des outils au modèle.",
            "MCP servers give the model tools.",
        ),
    };
    page(page_title(page_), what, p, card(p, l("Pas encore porté", "Not ported yet"),
        text(l("Cette partie de l’app n’est pas encore portée sur Rune ; elle reste dans l’app SwiftUI.", "This part of the app is not ported to Rune yet; it stays in the SwiftUI app."))
            .font(style(13.5, 400.0).lh(21.0)).color(p.secondary()).wrap()))
}

/// `GenerationInspector`: 340 wide, 8 from the window's edges, beside the conversation from
/// 1280 pt wide and over it below (a 0.28 scrim closes it).
fn inspector_panel(s: &State, p: &Palette, overlay: bool) -> El {
    let (k, _) = kit(p);
    let model = s
        .selected_model()
        .map(crate::engine::LocalModel::label)
        .or_else(|| s.ws.model.as_deref().map(|name| s.model_label(name)))
        .unwrap_or_else(|| l("Aucun modèle sélectionné", "No model selected").into());
    let title = if p.graphite {
        style(21.0, 600.0).tracking(-0.28)
    } else {
        style(31.0, 400.0).tracking(-0.7)
    };
    let header = row()
        .w_full()
        .px(20.0)
        .pt(18.0)
        .pb(16.0)
        .gap(8.0)
        .child(
            col()
                .grow(1.0)
                .shrink()
                .gap(2.0)
                .child(text(l("Génération", "Generation")).font(title).color(p.ink))
                .child(
                    text(model)
                        .font(style(13.0, 400.0))
                        .color(p.quiet())
                        .wrap()
                        .max_lines(2),
                ),
        )
        .child(
            control(
                "close-inspector",
                l("Fermer les paramètres du modèle", "Close model settings"),
                icon::CLOSE,
                12.0,
                p,
            )
            .size(28.0, 28.0)
            .on_press(|s: &mut State| s.inspector = false),
        );
    let mut body = col()
        .w_full()
        .px(16.0)
        .pb(20.0)
        .gap(24.0)
        .child(context_settings(s, p, &k))
        .child(setting_card(
            p,
            l("Échantillonnage", "Sampling"),
            icon::DIAL,
            sampling_controls(s, p, &k),
        ));
    for card in crate::accel_view::inspector_cards(s, p, &k) {
        body = body.child(card)
    }
    let info = s.ready_info();
    if let Some(runtime) = info.map(|i| i.runtime.clone()).filter(|r| !r.is_empty()) {
        let open = s.engine_details;
        let mut details = col().w_full().gap(8.0).child(
            row()
                .key("engine-details")
                .role("button")
                .focusable(true)
                .checked(open)
                .label(l("Détails du moteur", "Engine details"))
                .gap(6.0)
                .center_y()
                .child(glyph(
                    if open { icon::CHEVRON } else { icon::RIGHT },
                    10.0,
                    p.quiet(),
                ))
                .child(
                    text(l("Détails du moteur", "Engine details"))
                        .font(style(12.0, 400.0))
                        .color(p.quiet()),
                )
                .on_press(|s: &mut State| s.engine_details = !s.engine_details),
        );
        if open {
            details = details.child(
                text(runtime)
                    .font(style(12.0, 400.0))
                    .color(p.quiet())
                    .wrap()
                    .selectable(true),
            )
        }
        body = body.child(details);
    }
    // A plain push button, centred in the column as in the SwiftUI stack.
    body = body.child(
        row()
            .w_full()
            .child(el().grow(1.0))
            .child(
                row()
                    .key("projects-profiles")
                    .role("button")
                    .focusable(true)
                    .label(l(
                        "Projets et profils enregistrés",
                        "Projects and saved profiles",
                    ))
                    .h(24.0)
                    .px(9.0)
                    .center()
                    .radius(6.0)
                    .fill(p.c(0.075))
                    .hover_fill(p.c(0.11))
                    .border(0.5, p.edge())
                    .child(
                        text(l(
                            "Projets et profils enregistrés",
                            "Projects and saved profiles",
                        ))
                        .font(style(13.0, 400.0))
                        .color(p.ink),
                    )
                    .on_press(|s: &mut State| s.page = Page::Projects),
            )
            .child(el().grow(1.0)),
    );
    // The system instruction (`TextEditor`, 150 tall, a 10 pt panel).
    let editor = col()
        .w_full()
        .h(150.0)
        .radius(10.0)
        .fill(p.panel())
        .border(0.7, p.c(0.07))
        .padding(9.0)
        .child(
            rune_kit::TextArea::new(&s.system_prompt)
                .plain()
                .label(l("Instruction système", "System instruction"))
                .placeholder(l(
                    "Comportement optionnel du modèle…",
                    "Optional model behavior…",
                ))
                .on_edit(|s: &mut State| &mut s.system_prompt)
                .build(&k)
                .w_full()
                .h_full(),
        );
    body = body.child(setting_card(
        p,
        l("Instruction système", "System instruction"),
        icon::COMMAND,
        editor,
    ));
    let small = |t: String| text(t).font(style(12.0, 400.0)).color(p.ink).wrap();
    body = body.child(setting_card(
        p,
        l("Sandbox native", "Native sandbox"),
        icon::SHIELD,
        col()
            .w_full()
            .gap(13.0)
            .child(small(
                l(
                    "Dossier privé par tâche · réseau bloqué · aucun serveur MCP externe.",
                    "Private task folder · network blocked · no external MCP servers.",
                )
                .into(),
            ))
            .child(small(
                l(
                    "5 s par commande · 32 Kio de sortie · outils système macOS.",
                    "5 s per command · 32 KiB captured output · macOS system tools.",
                )
                .into(),
            ))
            // MCP is not ported (docs/rune-desktop-port.md): no tool is connected.
            .child(small(l("0 outil connecté", "0 connected tool").into())),
    ));
    if let Some(m) = s.selected_model() {
        let value = |label: &str, v: String| {
            row()
                .w_full()
                .gap(8.0)
                .child(
                    text(label.to_string())
                        .font(style(13.0, 500.0))
                        .color(p.quiet()),
                )
                .child(el().grow(1.0))
                .child(
                    text(v)
                        .font(style(13.0, 500.0))
                        .color(p.c(0.78))
                        .shrink()
                        .truncate_middle(),
                )
        };
        body = body.child(setting_card(
            p,
            l("Modèle actif", "Active model"),
            icon::CHIP,
            col()
                .w_full()
                .gap(13.0)
                .child(value(
                    "Architecture",
                    m.model_type.replace('_', " ").to_uppercase(),
                ))
                .child(value(
                    l("Quantification", "Quantization"),
                    m.bits.map_or("EXL3".into(), |b| format!("EXL3 {b:.2} BPW")),
                ))
                .child(value(l("Poids", "Weights"), m.size.clone()))
                .child(value("Modules", m.modules.to_string())),
        ));
    }
    let mut panel = col()
        .key("inspector")
        .role("complementary")
        .label(l("Réglages de génération", "Generation settings"))
        .w(340.0)
        .h_full()
        .min_h(0.0)
        .radius(15.0)
        .clip_rounded(15.0)
        .fill(p.composer)
        .border(1.0, p.edge())
        .child(header)
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(body),
        );
    if overlay {
        panel = panel
            .shadow(12., 24., Color::BLACK.alpha(0.16))
            .transition(rune::Transition::offset(8., 0.).combined(rune::Transition::opacity()))
            .transition_motion(
                rune::Curve::tween(0.16, rune::Easing::EASE_OUT),
                rune::Curve::tween(0.10, rune::Easing::EASE_OUT),
            )
    }
    panel
}

/// `SettingCard(grouped: false)`: a 14 pt semibold label over its content.
pub(crate) fn setting_card(p: &Palette, title: &str, c: char, content: El) -> El {
    col()
        .w_full()
        .gap(10.0)
        .child(
            row()
                .px(3.0)
                .gap(7.0)
                .center_y()
                .role("heading")
                .label(title.to_string())
                .child(glyph(c, 13.0, p.ink))
                .child(
                    text(title.to_string())
                        .font(style(14.0, 600.0))
                        .color(p.ink),
                ),
        )
        .child(col().w_full().padding(3.0).gap(13.0).child(content))
}

fn memory_text(bytes: f64) -> String {
    format!("{:.2} {}", bytes / 1e9, l("Go", "GB"))
}

/// `ContextSettings`: what the task fills, the token limit and its memory estimate.
fn context_settings(s: &State, p: &Palette, k: &Kit) -> El {
    let secondary = |t: &str, size: f32| {
        text(t.to_string())
            .font(style(size, 400.0))
            .color(p.secondary())
    };
    let mut c = col()
        .w_full()
        .px(4.0)
        .pb(4.0)
        .gap(12.0)
        .child(
            text(l("Contexte utilisé", "Context used"))
                .font(style(13.0, 500.0))
                .color(p.secondary()),
        )
        .child(
            row()
                .gap(6.0)
                .items_end()
                .label(s.context_label())
                .child(
                    text(s.context_label())
                        .font(style(26.0, 500.0).tracking(-1.0))
                        .font_features([(*b"tnum", 1)])
                        .color(p.ink),
                )
                .child(secondary("tokens", 10.0).pb(4.0)),
        );
    let limit = match &s.engine {
        EngineState::Ready { context_limit, .. } => context_limit.map(|l| l as i64),
        _ => None,
    };
    if let (Some(limit), Some(used)) = (limit.filter(|l| *l > 0), s.context_used()) {
        let f = (used as f32 / limit as f32).clamp(0.0, 1.0);
        c = c.child(
            row()
                .key("context-progress")
                .role("progressbar")
                .label(l("Contexte utilisé", "Context used"))
                .w_full()
                .h(4.0)
                .radius(2.0)
                .fill(p.c(0.1))
                .clip_rounded(2.0)
                .child(el().h_full().grow(f.max(1e-4)).fill(p.ink))
                .child(el().h_full().grow((1.0 - f).max(1e-4))),
        );
    }
    c = c.child(el().w_full().h(0.5).fill(p.c(0.1)).my(3.0));
    // `ContextLimitField`: invalid input stays visible and blocks « Appliquer ».
    let maximum = s
        .ready_info()
        .and_then(|i| i.model_context_limit)
        .map(|m| m as i64);
    let locked = s.generating() || maximum.is_none();
    let presets = row()
        .key("context-presets")
        .role("button")
        .label(l("Préréglages", "Presets"))
        .h(22.0)
        .px(7.0)
        .gap(4.0)
        .center_y()
        .radius(5.0)
        .fill(p.c(0.075))
        .hover_fill(p.c(0.11))
        .disabled(locked)
        .child(
            text(l("Préréglages", "Presets"))
                .font(style(11.5, 400.0))
                .color(p.ink),
        )
        .child(glyph(icon::CHEVRON, 9.0, p.secondary()))
        .on_press(|s: &mut State, tx: &mut Tx| {
            let max = s
                .ready_info()
                .and_then(|i| i.model_context_limit)
                .unwrap_or(0);
            let mut menu =
                PopupMenu::new().item(PopupItem::new("0", l("Automatique", "Automatic")));
            for (key, goal) in crate::profiles::GOALS {
                if let Some((limit, mtp)) = s.profile_plan(goal) {
                    let idle = match goal {
                        crate::guidance::Goal::Battery => 1,
                        crate::guidance::Goal::Balanced => 5,
                        crate::guidance::Goal::Performance => 15,
                    };
                    let mode = if mtp { "MTP" } else { l("sans MTP", "MTP off") };
                    let title = format!(
                        "{} · {} · {mode} · {} {idle} min",
                        crate::profiles::title(goal),
                        crate::store::grouped(limit as i64),
                        l("décharger après", "unload after")
                    );
                    menu = menu.item(PopupItem::new(key, title));
                }
            }
            for n in [2048u64, 4096, 8192, 16384, 32768, 65536, 131072, 262144]
                .into_iter()
                .filter(|n| *n <= max)
            {
                menu = menu.item(PopupItem::new(
                    n.to_string(),
                    crate::store::grouped(n as i64),
                ));
            }
            tx.popup_menu(menu, "context-presets", |s: &mut State, picked, _| {
                if let Some(v) = picked {
                    if let Some((_, goal)) = crate::profiles::GOALS
                        .into_iter()
                        .find(|(key, _)| *key == v)
                    {
                        s.apply_profile_goal(goal)
                    } else {
                        s.context_draft = TextEdit::new(v)
                    }
                }
            });
        });
    let mut field = col()
        .w_full()
        .gap(8.0)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text(l("Limite en tokens", "Token limit"))
                        .font(style(13.0, 500.0))
                        .color(p.ink),
                )
                .child(el().grow(1.0))
                .child(presets),
        )
        .child(
            rune_kit::TextField::new(l("Limite en tokens", "Token limit"), &s.context_draft)
                .hide_label()
                .placeholder(l("0 = automatique", "0 = automatic"))
                .disabled(locked)
                .on_edit(|s: &mut State| &mut s.context_draft)
                .build(k)
                .key("context-limit"),
        );
    if let Some(max) = maximum {
        field = field.child(secondary(
            &format!(
                "{} · {}",
                l("Maximum du modèle", "Model maximum"),
                crate::store::grouped(max)
            ),
            10.0,
        ));
        let v = s.context_draft_value();
        if v < 0 || v > max {
            field = field.child(
                text(ls(
                    format!("Saisissez un entier de 0 à {}.", crate::store::grouped(max)),
                    format!(
                        "Enter a whole number from 0 to {}.",
                        crate::store::grouped(max)
                    ),
                ))
                .font(style(12.0, 400.0))
                .color(srgb(1.0, 0.62, 0.04))
                .wrap(),
            );
        }
    }
    c = c.child(field);
    if let Some(advised) = s.recommended_context_length() {
        c = c.child(row().key("context-advised").role("button").focusable(true).label(l("Utiliser la limite conseillée", "Use recommended limit"))
            .help(l("Estimation avec marge mémoire ; les autres applications peuvent réduire la marge disponible.", "Estimate includes memory headroom; other apps may reduce available memory."))
            .w_full().px(9.0).py(8.0).gap(6.0).center_y().radius(8.0).fill(p.c(0.075)).hover_fill(p.c(0.11)).disabled(s.generating())
            .child(text(l("Utiliser la limite conseillée", "Use recommended limit")).font(style(12.0, 500.0)).color(p.ink))
            .child(el().grow(1.0))
            .child(text(crate::store::grouped(advised)).font(style(12.0, 500.0)).font_features([(*b"tnum", 1)]).color(p.ink))
            .child(glyph(icon::TO_TOP, 11.0, p.ink))
            .on_press(move |s: &mut State| s.context_draft = TextEdit::new(advised.to_string())));
    }
    let resident = s.ready_info().and_then(|i| i.resident_gb).map(|g| g * 1e9);
    match (s.draft_context_bytes(), resident) {
        (Some(cache), Some(model)) => {
            c = c.child(row().w_full().items_end()
                .help(ls(format!("Modèle {} + cache {}. Hors buffers de calcul, autres caches et macOS.", memory_text(model), memory_text(cache)),
                    format!("Model {} + cache {}. Excludes compute buffers, other caches and macOS.", memory_text(model), memory_text(cache))))
                .child(col().gap(2.0).child(text(l("Modèle + contexte", "Model + context")).font(style(11.0, 400.0)).color(p.ink))
                    .child(secondary(l("Estimation à contexte plein", "Full-context estimate"), 10.0)))
                .child(el().grow(1.0))
                .child(text(memory_text(model + cache)).font(style(13.0, 600.0)).font_features([(*b"tnum", 1)]).color(p.ink)));
            if model + cache > crate::context::physical_memory() * 0.85 {
                c = c.child(
                    text(l(
                        "Peu de marge mémoire pour le calcul et macOS.",
                        "Little memory headroom for compute and macOS.",
                    ))
                    .font(style(10.0, 400.0))
                    .color(srgb(1.0, 0.62, 0.04)),
                );
            }
        }
        _ => {
            c = c.child(secondary(
                l(
                    "Estimation mémoire indisponible",
                    "Memory estimate unavailable",
                ),
                10.0,
            ))
        }
    }
    c.child(
        row()
            .key("context-apply")
            .role("button")
            .focusable(true)
            .label(l("Appliquer et recharger", "Apply and reload"))
            .help(l(
                "0 utilise le maximum du modèle. Recharger vide le cache et conserve l’historique.",
                "0 uses the model maximum. Reloading clears the cache and keeps history.",
            ))
            .w_full()
            .h(30.0)
            .gap(6.0)
            .center()
            .radius(8.0)
            .fill(p.c(0.075))
            .hover_fill(p.c(0.11))
            .border(0.5, p.edge())
            .disabled(!s.can_save_context())
            .opacity(if s.can_save_context() { 1.0 } else { 0.32 })
            .child(glyph(icon::REFRESH, 11.0, p.ink))
            .child(
                text(l("Appliquer et recharger", "Apply and reload"))
                    .font(style(13.0, 500.0))
                    .color(p.ink),
            )
            .on_press(|s: &mut State| s.save_context_and_reload()),
    )
}

/// The five sliders (`SliderSetting`) and the catalog's recommended settings.
fn sampling_controls(s: &State, p: &Palette, k: &Kit) -> El {
    let sp = &s.sampling;
    let line = |label: &str, value: String, slider: El| {
        col()
            .w_full()
            .gap(9.0)
            .child(
                row()
                    .w_full()
                    .child(
                        text(label.to_string())
                            .font(style(13.0, 500.0))
                            .color(p.secondary())
                            .grow(1.0),
                    )
                    .child(
                        text(value)
                            .font(style(13.0, 500.0))
                            .font_features([(*b"tnum", 1)])
                            .color(p.secondary()),
                    ),
            )
            .child(slider)
    };
    let divider = || el().w_full().h(0.5).fill(p.c(0.08));
    let round = |v: f32| (v as f64 * 100.0).round() / 100.0;
    let mut c = col().w_full().gap(0.0);
    let presets = s.sampling_presets();
    if !presets.is_empty() {
        let active = presets
            .iter()
            .find(|pr| s.preset_active(pr))
            .map_or(l("Personnalisé", "Custom"), |pr| pr.title());
        c = c.child(
            row()
                .key("sampling-presets")
                .role("button")
                .focusable(true)
                .label(l("Réglages recommandés", "Recommended settings"))
                .w_full()
                .gap(7.0)
                .pb(8.0)
                .mb(13.0)
                .center_y()
                .disabled(s.generating() || s.sampling_locked())
                .child(glyph(icon::SLIDERS, 12.0, p.ink))
                .child(
                    text(l("Réglages recommandés", "Recommended settings"))
                        .font(style(13.0, 500.0))
                        .color(p.ink),
                )
                .child(el().grow(1.0))
                .child(text(active).font(style(13.0, 500.0)).color(p.quiet()))
                .on_press(|s: &mut State, tx: &mut Tx| {
                    let mut menu = PopupMenu::new();
                    for pr in s.sampling_presets() {
                        menu = menu
                            .item(PopupItem::new(pr.id, pr.title()).checked(s.preset_active(pr)))
                    }
                    tx.popup_menu(menu, "sampling-presets", |s: &mut State, picked, _| {
                        if let Some(id) = picked {
                            s.apply_preset(id)
                        }
                    });
                }),
        );
    }
    let locked = s.sampling_locked();
    let mut sliders = col()
        .w_full()
        .gap(16.0)
        .child(line(
            l("Température", "Temperature"),
            format!("{:.2}", sp.temperature),
            Slider::new("temperature", sp.temperature as f32)
                .range(0.0..=1.5)
                .label(l("Température", "Temperature"))
                .hide_label()
                .fill()
                .on_change(move |s: &mut State, v, _| s.sampling.temperature = round(v))
                .build(k),
        ))
        .child(divider())
        .child(line(
            "Top K",
            sp.top_k.to_string(),
            Slider::new("top-k", sp.top_k as f32)
                .range(0.0..=200.0)
                .step(1.0)
                .label("Top K")
                .hide_label()
                .fill()
                .on_change(|s: &mut State, v, _| s.sampling.top_k = v.round() as i64)
                .build(k),
        ))
        .child(divider())
        .child(line(
            l("Répétition", "Repetition"),
            format!("{:.2}", sp.repetition_penalty),
            Slider::new("repetition", sp.repetition_penalty as f32)
                .range(1.0..=1.3)
                .label(l("Répétition", "Repetition"))
                .hide_label()
                .fill()
                .on_change(move |s: &mut State, v, _| s.sampling.repetition_penalty = round(v))
                .build(k),
        ))
        .child(divider())
        .child(line(
            "Top P",
            format!("{:.2}", sp.top_p),
            Slider::new("top-p", sp.top_p as f32)
                .range(0.05..=1.0)
                .label("Top P")
                .hide_label()
                .fill()
                .on_change(move |s: &mut State, v, _| s.sampling.top_p = round(v).clamp(0.05, 1.0))
                .build(k),
        ))
        .child(divider())
        .child(line(
            l("Présence", "Presence"),
            format!("{:.2}", sp.presence_penalty),
            Slider::new("presence", sp.presence_penalty as f32)
                .range(0.0..=2.0)
                .label(l("Présence", "Presence"))
                .hide_label()
                .fill()
                .on_change(move |s: &mut State, v, _| s.sampling.presence_penalty = round(v))
                .build(k),
        ));
    if locked {
        sliders = sliders.disabled(true).opacity(0.32)
    }
    c = c.child(sliders);
    if let Some(lock) = crate::accel_view::sampling_lock(s, p) {
        c = c.child(lock)
    }
    c
}

/// `ReasoningMenu`: the composer's pill for the model's thinking level.
fn reasoning_menu(s: &State, p: &Palette) -> Option<El> {
    let levels = s.reasoning_levels();
    let (support, level) = (s.reasoning_support.as_ref()?, s.reasoning_level()?);
    if levels.is_empty() {
        return None;
    }
    let current = if s.effective_reasoning_choice().is_none() {
        l("Réflexion auto", "Auto thinking")
    } else {
        support.title(level, true)
    };
    let gauge = match level {
        crate::reasoning::Effort::None => '\u{F0873}',
        crate::reasoning::Effort::Minimal | crate::reasoning::Effort::Low => '\u{F0875}',
        crate::reasoning::Effort::Medium | crate::reasoning::Effort::High => '\u{F029A}',
        _ => '\u{F0874}',
    };
    Some(
        row()
            .key("reasoning")
            .role("button")
            .focusable(true)
            .label(l("Effort du modèle", "Model effort"))
            .h(28.0)
            .px(9.0)
            .gap(6.0)
            .center_y()
            .radius(14.0)
            .fill(p.panel())
            .hover_fill(p.c(0.075))
            .disabled(s.generating())
            .child(glyph(
                gauge,
                12.0,
                if level == crate::reasoning::Effort::None {
                    p.quiet()
                } else {
                    p.tint
                },
            ))
            .child(text(current).font(style(12.0, 500.0)).color(p.ink))
            .on_press(|s: &mut State, tx: &mut Tx| {
                let Some(support) = s.reasoning_support.clone() else {
                    return;
                };
                let choice = s.effective_reasoning_choice();
                let mut menu = PopupMenu::new()
                    .item(
                        PopupItem::new("header", l("Effort du modèle", "Model effort"))
                            .enabled(false),
                    )
                    .item(
                        PopupItem::new("default", l("Par défaut du modèle", "Model default"))
                            .checked(choice.is_none()),
                    );
                for level in s.reasoning_levels() {
                    menu = menu.item(
                        PopupItem::new(level.raw(), support.title(level, false))
                            .symbol(level.symbol())
                            .checked(choice == Some(level)),
                    );
                }
                tx.popup_menu(menu, "reasoning", |s: &mut State, picked, _| match picked {
                    Some("default") => s.reset_reasoning_level(),
                    Some(raw) => {
                        if let Some(level) = crate::reasoning::Effort::parse(raw) {
                            s.set_reasoning_level(level)
                        }
                    }
                    None => {}
                });
            }),
    )
}

fn workspace(s: &State, p: &Palette, compact: bool, texture: bool) -> El {
    let body = match s.page {
        Page::Agent => chat(s, p, texture),
        Page::Models => el(),
        Page::Settings => el(),
        Page::Decision => crate::decision_view::page(s, p),
        Page::Server => crate::server_view::page(s, p),
        other => not_ported(other, p),
    };
    let mut w = col()
        .key("workspace")
        .grow(1.0)
        .shrink()
        .h_full()
        .min_h(0.0)
        .child(layer(toolbar(s, p, compact)))
        .child(el().w_full().h(1.0).fill(p.edge()));
    if s.page == Page::Agent
        && let Some(handoff) = s.context_action()
    {
        let (detail, action) = if handoff {
            (
                l(
                    "Le résumé sera copié dans un nouveau brouillon. L’original reste ici.",
                    "The summary will open in a new draft. The original stays here.",
                ),
                l("Repartir du résumé", "Use summary"),
            )
        } else {
            (
                l(
                    "Contexte bientôt plein. Préparez un résumé des décisions et des prochaines étapes en mode Plan.",
                    "Context almost full. Prepare a summary of decisions and next steps in Plan mode.",
                ),
                l("Préparer le résumé", "Prepare summary"),
            )
        };
        w = w.child(
            row()
                .w_full()
                .px(16.)
                .py(6.)
                .gap(10.)
                .center_y()
                .child(
                    text(detail)
                        .font(style(12., 400.))
                        .color(p.secondary())
                        .wrap()
                        .grow(1.)
                        .shrink(),
                )
                .child(
                    crate::settings::button("context-summary", action, None, p)
                        .on_press(State::prepare_summary),
                ),
        );
    }
    if s.page == Page::Agent
        && let EngineState::Failed(e) = &s.engine
    {
        let (_, hint) = crate::activity::diagnosis(e);
        w = w.child(
            row()
                .w_full()
                .px(16.)
                .py(6.)
                .gap(10.)
                .center_y()
                .child(
                    text(hint)
                        .font(style(12., 400.))
                        .color(p.ink)
                        .wrap()
                        .grow(1.)
                        .shrink(),
                )
                .child(
                    crate::settings::button(
                        "engine-diagnosis",
                        l("Diagnostic", "Diagnostics"),
                        None,
                        p,
                    )
                    .on_press(crate::activity::open),
                ),
        );
    }
    if s.activity.pressure && s.page == Page::Agent && s.ready_info().is_some() {
        w = w.child(
            row()
                .w_full()
                .px(16.)
                .py(5.)
                .center_y()
                .gap(12.)
                .child(
                    text(l("Pression mémoire élevée", "High memory pressure"))
                        .font(style(12., 500.))
                        .color(p.ink),
                )
                .child(
                    crate::settings::button(
                        "memory-activity",
                        l("Voir l’activité", "View activity"),
                        None,
                        p,
                    )
                    .on_press(crate::activity::open),
                ),
        );
    }
    if let Some(warning) = &s.warning {
        w = w.child(
            row().w_full().px(22.0).pb(8.0).child(
                row()
                    .w_full()
                    .px(12.0)
                    .py(8.0)
                    .radius(9.0)
                    .fill(p.live.alpha(0.12))
                    .gap(8.0)
                    .center_y()
                    .child(
                        text(warning.clone())
                            .font(style(12.5, 400.0))
                            .color(p.ink)
                            .wrap()
                            .grow(1.0),
                    )
                    .child(
                        control(
                            "dismiss-warning",
                            l("Masquer", "Dismiss"),
                            '\u{EA76}',
                            11.0,
                            p,
                        )
                        .on_press(|s: &mut State| s.warning = None),
                    ),
            ),
        );
    }
    w.child(body)
}
