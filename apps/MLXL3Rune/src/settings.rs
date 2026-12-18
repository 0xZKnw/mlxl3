//! Settings, after `AppSettingsView.swift`, `AppearanceSettings.swift`, `MemorySettingsView.swift`,
//! `ConversationDisplayControl.swift` and `StudioPageKit.swift` at main 62754f63a: a full-window
//! page with its own sidebar (seven destinations, Back), a page header, and titled cards of
//! setting rows, in the app's French and English. The choices are the shared preferences
//! (`prefs`); what the window cannot do yet is listed in `docs/rune-desktop-port.md`.

use rune::tok::TextStyle;
use rune::{
    Color, El, Family, PopupItem, PopupMenu, ScrollSpec, TextEdit, Tx, col, el, row, text,
    text_input,
};
use rune_kit::{SegmentedControl, Switch};

use crate::aurora::Look;
use crate::i18n::l;
use crate::prefs::{
    Accent, Bubbles, Channel, Choice, Density, IdleUnload, MessageFont, ReadingWidth, SidebarWidth,
    Style, ThemeChoice,
};
use crate::view::{Palette, glyph, kit, row_button, style};
use crate::{EngineState, Page, State, Theme};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tab {
    General,
    Appearance,
    Models,
    Conversations,
    Connections,
    Privacy,
    Updates,
}

impl Tab {
    pub const ALL: [Tab; 7] = [
        Tab::General,
        Tab::Appearance,
        Tab::Models,
        Tab::Conversations,
        Tab::Connections,
        Tab::Privacy,
        Tab::Updates,
    ];
    pub fn title(self) -> &'static str {
        match self {
            Tab::General => l("Général", "General"),
            Tab::Appearance => l("Apparence", "Appearance"),
            Tab::Models => l("Modèles & mémoire", "Models & memory"),
            Tab::Conversations => l("Conversations", "Conversations"),
            Tab::Connections => l("Connexions", "Connections"),
            Tab::Privacy => l("Confidentialité", "Privacy"),
            Tab::Updates => l("Mises à jour", "Updates"),
        }
    }
    fn detail(self) -> &'static str {
        match self {
            Tab::General => l("Langue et notifications.", "Language and notifications."),
            Tab::Appearance => l(
                "Thème, couleur et taille du texte.",
                "Theme, color and text size.",
            ),
            Tab::Models => l(
                "Démarrage automatique et gestion de la mémoire.",
                "Automatic startup and memory management.",
            ),
            Tab::Conversations => l(
                "Historique, souvenirs, import et export.",
                "History, memories, import and export.",
            ),
            Tab::Connections => l(
                "Comptes et outils connectés.",
                "Connected accounts and tools.",
            ),
            Tab::Privacy => l(
                "Où vos données sont traitées et envoyées.",
                "Where your data is processed and sent.",
            ),
            Tab::Updates => l(
                "Versions et canaux de mise à jour.",
                "Versions and update channels.",
            ),
        }
    }
    fn icon(self) -> char {
        match self {
            Tab::General => icon::SLIDERS,
            Tab::Appearance => icon::PALETTE,
            Tab::Models => icon::CPU,
            Tab::Conversations => icon::DISCUSSION,
            Tab::Connections => icon::LINK,
            Tab::Privacy => icon::SHIELD,
            Tab::Updates => icon::SYNC,
        }
    }
}

/// Codicons for the SF Symbols the settings use.
mod icon {
    pub const SLIDERS: char = '\u{EB52}';
    pub const PALETTE: char = '\u{EB5C}';
    pub const CPU: char = '\u{EC19}';
    pub const DISCUSSION: char = '\u{EAC7}';
    pub const LINK: char = '\u{EB15}';
    pub const SHIELD: char = '\u{EB53}';
    pub const SYNC: char = '\u{EA77}';
    pub const GLOBE: char = '\u{EB01}';
    pub const BELL: char = '\u{EAA2}';
    pub const POWER: char = '\u{EB2D}';
    pub const MEMORY: char = '\u{EACE}';
    pub const KEY: char = '\u{EB11}';
    pub const PACKAGE: char = '\u{EB29}';
    pub const DESKTOP: char = '\u{EA7A}';
    pub const NETWORK: char = '\u{EBAA}';
    pub const DRIVE: char = '\u{EACE}';
    pub const DOWNLOAD: char = '\u{EBFC}';
    pub const STACK: char = '\u{EB23}';
    pub const HALF: char = '\u{EAC6}';
    pub const TEXT_SIZE: char = '\u{EB69}';
    pub const BUBBLE: char = '\u{EA6B}';
    pub const SIDEBAR: char = '\u{EBF3}';
    pub const BACK: char = '\u{EAB5}';
    pub const CHECK: char = '\u{EAB2}';
    pub const UP_DOWN: char = '\u{EB73}';
    pub const EXPORT: char = '\u{EB18}';
    pub const IMPORT: char = '\u{EB40}';
    pub const TRASH: char = '\u{EA81}';
    pub const BRAIN: char = '\u{EA61}';
    pub const DOC: char = '\u{EA7B}';
    pub const STAR: char = '\u{EA6A}';
    pub const SEND: char = '\u{EC0F}';
    /// `arrow.left.and.right`, `text.alignleft`.
    pub const ARROW_BOTH: char = '\u{EA99}';
    pub const ALIGN_LEFT: char = '\u{F0262}';
}

/// The page's own state: the open tab and its fields.
pub struct Ui {
    pub tab: Tab,
    pub memory: TextEdit,
    pub hf_token: TextEdit,
    /// « Couleur personnalisée » as six hexadecimal digits (the app has a colour well).
    pub custom_hex: TextEdit,
}

impl Default for Ui {
    fn default() -> Self {
        Ui {
            tab: Tab::General,
            memory: TextEdit::new(""),
            hf_token: TextEdit::new(""),
            custom_hex: TextEdit::new(""),
        }
    }
}

/// Applies what the fields typed: a complete colour becomes the custom accent (`setCustomAccent`).
pub fn sync(s: &mut State) {
    let typed = s
        .settings
        .custom_hex
        .text
        .trim()
        .trim_start_matches('#')
        .to_string();
    if typed.len() == 6 && typed.bytes().all(|b| b.is_ascii_hexdigit()) {
        let hex = typed.to_ascii_uppercase();
        if hex != s.prefs.custom_accent || s.prefs.accent != Accent::Custom {
            s.prefs.custom_accent = hex;
            s.prefs.accent = Accent::Custom;
        }
        s.settings.custom_hex = TextEdit::new("");
    }
}

fn hex(v: u32) -> Color {
    rune::color::hex(&format!("#{v:06x}")).unwrap()
}

pub fn sidebar_width(s: &State) -> f32 {
    s.prefs.sidebar_width.points()
}

/// The whole window while Settings is open.
pub fn window(s: &State, p: &Palette) -> El {
    row()
        .key("settings-window")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .child(page_sidebar(s, p))
        .child(el().w(0.5).h_full().fill(p.c(0.085 * 0.7)))
        .child(column(s, p))
}

fn page_sidebar(s: &State, p: &Palette) -> El {
    let header = row()
        .key("settings-header")
        .w_full()
        .px(17.0)
        .pt(42.0)
        .pb(16.0)
        .gap(8.0)
        .center_y()
        .window_drag()
        .child(el().size(24.0, 24.0).center().child(glyph(
            crate::view::icon::SETTINGS,
            17.0,
            p.ink,
        )))
        .child(
            text(l("Réglages", "Settings"))
                .font(style(15.0, 600.0).tracking(-0.2))
                .color(p.ink),
        );
    let mut nav = col()
        .key("settings-nav")
        .role("tablist")
        .label(l("Réglages", "Settings"))
        .w_full()
        .px(8.0)
        .gap(1.0);
    for (i, tab) in Tab::ALL.into_iter().enumerate() {
        let on = s.settings.tab == tab;
        nav = nav.child(
            crate::view::nav_row(format!("settings-tab-{i}"), tab.icon(), tab.title(), on, p)
                .on_press(move |s: &mut State| s.settings.tab = tab),
        );
    }
    let back = row_button("settings-back".into(), p, false, 7.0)
        .w_full()
        .label(l("Retour", "Back"))
        .help(l(
            "Revenir à l’écran précédent · Échap",
            "Return to the previous screen · Escape",
        ))
        .h(30.0)
        .pl(9.0)
        .pr(10.0)
        .gap(9.0)
        .on_press(|s: &mut State| s.page = Page::Agent)
        .child(
            el().w(18.0)
                .center()
                .child(glyph(icon::BACK, 12.0, p.quiet())),
        )
        .child(
            text(l("Retour", "Back"))
                .font(style(13.0, 400.0))
                .color(p.secondary())
                .grow(1.0),
        )
        .child(text("esc").font(style(11.0, 400.0)).color(p.quiet()));
    col()
        .key("settings-sidebar")
        .role("navigation")
        .w(sidebar_width(s))
        .h_full()
        .fill(p.sidebar)
        .child(header)
        .child(nav)
        .child(el().grow(1.0))
        .child(row().w_full().px(8.0).pt(4.0).pb(10.0).child(back))
}

fn column(s: &State, p: &Palette) -> El {
    let tab = s.settings.tab;
    let header = col()
        .gap(6.0)
        .child(
            text(tab.title())
                .role("heading")
                .font(style(26.0, 550.0).tracking(-0.6))
                .color(p.ink),
        )
        .child(
            text(tab.detail())
                .font(style(13.5, 400.0))
                .color(p.secondary())
                .wrap(),
        );
    let content = match tab {
        Tab::General => general(s, p),
        Tab::Appearance => appearance(s, p),
        Tab::Models => models(s, p),
        Tab::Conversations => conversations(s, p),
        Tab::Connections => connections(s, p),
        Tab::Privacy => privacy(s, p),
        Tab::Updates => updates(s, p),
    };
    col()
        .key(format!("settings-column-{tab:?}"))
        .grow(1.0)
        .h_full()
        .min_h(0.0)
        .items_center()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .window_drag()
        .child(
            col()
                .w_full()
                .max_w(760.0)
                .px(32.0)
                .pt(40.0)
                .pb(36.0)
                .gap(24.0)
                .child(header)
                .child(content.gap(22.0)),
        )
}

// MARK: building blocks (StudioPageKit)

fn section_title(title: &str, c: Option<char>, p: &Palette) -> El {
    let mut r = row().gap(7.0).px(2.0).center_y();
    if let Some(c) = c {
        r = r.child(el().w(16.0).center().child(glyph(c, 12.0, p.quiet())))
    }
    r.child(
        text(title.to_string())
            .font(style(13.0, 600.0))
            .color(p.ink),
    )
}

fn card_surface(p: &Palette) -> El {
    col()
        .w_full()
        .radius(12.0)
        .fill(p.surface())
        .border(1., p.edge())
}

/// `SettingSection`: a title, then rows split by hairlines in one card, and an optional note.
pub(crate) fn section(
    title: &str,
    c: char,
    footer: Option<&str>,
    rows: Vec<El>,
    p: &Palette,
) -> El {
    let mut list = card_surface(p).px(16.0);
    for (i, r) in rows.into_iter().enumerate() {
        if i > 0 {
            list = list.child(el().w_full().h(0.5).fill(p.c(0.085 * 0.7)))
        }
        list = list.child(r.py(12.0).w_full());
    }
    let mut c = col()
        .w_full()
        .gap(9.0)
        .child(section_title(title, Some(c), p))
        .child(list);
    if let Some(f) = footer {
        c = c.child(
            text(f.to_string())
                .font(style(12.0, 400.0))
                .color(p.quiet())
                .wrap()
                .px(2.0),
        )
    }
    c
}

/// `SettingCard`: a title over one padded card.
fn card(title: &str, c: char, body: El, p: &Palette) -> El {
    col()
        .w_full()
        .gap(9.0)
        .child(section_title(title, Some(c), p))
        .child(card_surface(p).padding(16.0).gap(13.0).child(body))
}

/// `SettingRow`: what it is on the left, its control on the right.
pub(crate) fn setting(
    title: &str,
    detail: Option<&str>,
    lead: Option<char>,
    control: El,
    p: &Palette,
) -> El {
    let mut r = row().w_full().gap(16.0).center_y();
    if let Some(c) = lead {
        r = r.child(el().w(18.0).center().child(glyph(c, 13.0, p.quiet())))
    }
    let mut words = col().grow(1.0).gap(3.0).child(
        text(title.to_string())
            .font(style(13.0, 500.0))
            .color(p.ink)
            .wrap(),
    );
    if let Some(d) = detail.filter(|d| !d.is_empty()) {
        words = words.child(
            text(d.to_string())
                .font(style(12.0, 400.0))
                .color(p.secondary())
                .wrap(),
        )
    }
    r.child(words).child(control)
}

pub(crate) fn switch(on: bool, key: &str, label: &str, flip: fn(&mut State), p: &Palette) -> El {
    Switch::new(on)
        .label(label.to_string())
        .hide_label()
        .on_toggle(move |s: &mut State| flip(s))
        .build(&kit(p).0)
        .key(key.to_string())
}

/// [`switch`] with a closure.
pub(crate) fn switch_with(
    on: bool,
    key: &str,
    label: &str,
    flip: impl Fn(&mut State) + 'static,
    p: &Palette,
) -> El {
    Switch::new(on)
        .label(label.to_string())
        .hide_label()
        .on_toggle(move |s: &mut State| flip(s))
        .build(&kit(p).0)
        .key(key.to_string())
}

/// A menu picker (`.pickerStyle(.menu)`): the current value and ⌃⌄, a native menu on press.
fn picker<T: Choice>(
    key: &str,
    label: &str,
    current: T,
    pick: fn(&mut State, T),
    p: &Palette,
) -> El {
    let anchor = key.to_string();
    row()
        .key(key.to_string())
        .role("button")
        .label(label.to_string())
        .h(24.0)
        .pl(9.0)
        .pr(6.0)
        .gap(6.0)
        .center_y()
        .radius(6.0)
        .fill(p.c(0.06))
        .border(0.5, p.c(0.10))
        .hover_fill(p.c(0.09))
        .press_fill(p.c(0.13))
        .child(text(current.title()).font(style(13.0, 400.0)).color(p.ink))
        .child(glyph(icon::UP_DOWN, 9.0, p.secondary()))
        .on_press(move |_: &mut State, tx: &mut Tx| {
            let mut menu = PopupMenu::new();
            for (i, o) in T::ALL.iter().enumerate() {
                menu = menu.item(PopupItem::new(i.to_string(), o.title()).checked(*o == current))
            }
            tx.popup_menu(menu, anchor.as_str(), move |s: &mut State, picked, _| {
                if let Some(c) = picked
                    .and_then(|id| id.parse::<usize>().ok())
                    .and_then(|i| T::ALL.get(i))
                {
                    pick(s, *c)
                }
            });
        })
}

/// `.pickerStyle(.segmented)` over a choice's titles.
fn segmented<T: Choice>(
    key: &str,
    current: T,
    width: f32,
    pick: fn(&mut State, T),
    p: &Palette,
) -> El {
    let titles: Vec<&str> = T::ALL.iter().map(|c| c.title()).collect();
    SegmentedControl::new(&titles, Some(current.index()))
        .width(Some(width))
        .on_pick(move |s: &mut State, i, _| {
            if let Some(c) = T::ALL.get(i) {
                pick(s, *c)
            }
        })
        .build(&kit(p).0)
        .key(key.to_string())
}

/// `.buttonStyle(.studio)`, secondary: 6 % fill, 30 pt tall.
pub(crate) fn button(key: &str, label: &str, lead: Option<char>, p: &Palette) -> El {
    let mut b = row()
        .key(key.to_string())
        .role("button")
        .label(label.to_string())
        .h(30.0)
        .px(12.0)
        .gap(6.0)
        .center_y()
        .radius(8.0)
        .fill(p.c(0.06))
        .hover_fill(p.c(0.095))
        .press_fill(p.c(0.13));
    if let Some(c) = lead {
        b = b.child(glyph(c, 11.0, p.ink))
    }
    b.child(
        text(label.to_string())
            .font(style(13.0, 500.0))
            .color(p.ink),
    )
}

/// `.studio(.quiet, height: 24)`.
pub(crate) fn quiet_button(key: &str, label: &str, lead: Option<char>, p: &Palette) -> El {
    let mut b = row()
        .key(key.to_string())
        .role("button")
        .label(label.to_string())
        .h(24.0)
        .px(9.0)
        .gap(5.0)
        .center_y()
        .radius(7.0)
        .hover_fill(p.c(0.075))
        .press_fill(p.c(0.11));
    if let Some(c) = lead {
        b = b.child(glyph(c, 10.0, p.secondary()))
    }
    b.child(
        text(label.to_string())
            .font(style(12.0, 500.0))
            .color(p.secondary()),
    )
}

fn unavailable(e: El) -> El {
    e.disabled(true).opacity(0.45)
}

pub(crate) fn pill(label: &str, dot: Option<Color>, p: &Palette) -> El {
    let mut r = row()
        .h(24.0)
        .px(10.0)
        .gap(7.0)
        .center_y()
        .radius(12.0)
        .fill(p.c(0.05));
    if let Some(c) = dot {
        r = r.child(el().size(7.0, 7.0).radius(3.5).fill(c))
    }
    r.child(
        text(label.to_string())
            .font(style(12.0, 500.0))
            .color(p.secondary()),
    )
}

fn success(p: &Palette) -> Color {
    if p.dark { hex(0x7CC498) } else { hex(0x2C6A48) }
}
fn warning(p: &Palette) -> Color {
    if p.dark { hex(0xE5A562) } else { hex(0x8F5411) }
}

// MARK: pages

fn general(s: &State, p: &Palette) -> El {
    col().w_full()
        .child(section(l("Langue", "Language"), icon::GLOBE, None, vec![
            setting(l("Langue de l’app", "App language"), Some(l("S’applique immédiatement à toute l’interface.", "Applies immediately to the whole interface.")), None,
                SegmentedControl::new(&["Français", "English"], Some(if s.prefs.french { 0 } else { 1 })).width(Some(190.0))
                    .on_pick(|s: &mut State, i, _| s.set_french(i == 0)).build(&kit(p).0).key("language"), p),
        ], p))
        .child(section(l("Accès rapide","Quick access"),icon::GLOBE,None,vec![
            setting(l("Reprendre la dernière tâche", "Reopen the last task"),Some(l("Au lancement, retrouver la conversation, son brouillon et le panneau de réglages.", "Restore the conversation, its draft and the settings panel at launch.")),None,
                switch(s.prefs.resume_task, "resume-task",l("Reprendre la dernière tâche","Reopen the last task"),
                    |s| s.prefs.resume_task = !s.prefs.resume_task,p),p),
            setting(l("Palette flottante", "Floating palette"),Some(l("⌥⇧Espace depuis toute application. Changement au prochain lancement.","⌥⇧Space from any app. Changes apply on relaunch.")),None,
                switch(crate::launcher::enabled(s.defaults.as_ref()), "quick-global",l("Palette flottante","Floating palette"),
                    |s| if let Some(d)=&s.defaults {d.set_bool(crate::launcher::PREF,!crate::launcher::enabled(Some(d)))},p),p),
            setting(l("Calibrage MTP automatique","Automatic MTP calibration"),Some(l("À l’inactivité sur les modèles compatibles. Résultat conservé par modèle.","Runs when idle on supported models. Results are saved per model.")),None,
                switch(s.auto_tune_enabled(),"automatic-tune","MTP",|s|s.set_auto_calibration(!s.auto_tune_enabled()),p),p),
            setting(l("Activité et diagnostic","Activity and diagnostics"),Some(l("⌘⇧J · Tâches, mémoire et rapport local.","⌘⇧J · Tasks, memory and local report.")),None,
                button("settings-activity",l("Ouvrir","Open"),None,p).on_press(crate::activity::open),p)
        ],p))
        .child(section(l("Notifications", "Notifications"), icon::BELL, None, vec![
            setting(l("Notification de fin de tâche", "Task completion notification"),
                Some(l("Réponses, images, téléchargements, conversions et comparaisons terminés en arrière-plan. Aucun contenu privé dans la notification.",
                    "Replies, images, downloads, conversions and comparisons completed in the background. Notifications contain no private content.")),
                None, switch(s.prefs.notify, "notify", l("Notification de fin de génération", "Generation completion notification"),
                    |s| s.set_completion_notifications(!s.prefs.notify), p), p),
        ], p))
        .children(s.notifications.status.clone().map(|status| text(status).font(style(12.0, 400.0)).color(p.secondary()).wrap().pl(4.0).pt(6.0)))
}

fn appearance(s: &State, p: &Palette) -> El {
    let mut tiles = row().w_full().gap(10.0);
    for (i, st) in Style::ALL.iter().copied().enumerate() {
        tiles = tiles.child(
            style_tile(i, st, s.prefs.style == st, p)
                .on_press(move |s: &mut State| s.set_style(st)),
        );
    }
    let mut theme_tiles = row().w_full().gap(10.0);
    for (i, t) in ThemeChoice::ALL.iter().copied().enumerate() {
        let theme = t.theme();
        theme_tiles = theme_tiles.child(
            theme_tile(i, t.title(), s.theme == theme, theme, p)
                .on_press(move |s: &mut State| s.theme = theme),
        );
    }
    let mut swatches = row().gap(8.0).center_y();
    for (i, a) in Accent::ALL
        .iter()
        .copied()
        .filter(|a| *a != Accent::Custom)
        .enumerate()
    {
        let color = crate::prefs::accent_color(a, &s.prefs.custom_accent, p.dark, p.accent());
        swatches = swatches.child(
            swatch(
                format!("accent-{i}"),
                a.title(),
                color,
                s.prefs.accent == a,
                p,
            )
            .on_press(move |s: &mut State| s.prefs.accent = a),
        );
    }
    let custom_color =
        crate::prefs::accent_color(Accent::Custom, &s.prefs.custom_accent, p.dark, p.accent());
    let custom_on = s.prefs.accent == Accent::Custom;
    let mut custom = row()
        .gap(8.0)
        .center_y()
        .child(
            text_input(
                &s.settings.custom_hex,
                TextStyle::new(12.5, 400.0).family(Family::Named("OpenMono")),
            )
            .key("custom-accent-hex")
            .label(l("Couleur personnalisée", "Custom color"))
            .single_line()
            .placeholder(s.prefs.custom_accent.clone(), p.quiet())
            .color(p.ink)
            .w(84.0)
            .h(26.0)
            .px(8.0)
            .radius(7.0)
            .fill(p.c(0.04))
            .border(0.5, p.edge())
            .on_edit(|s: &mut State| &mut s.settings.custom_hex),
        )
        .child(
            el().size(22.0, 22.0)
                .radius(11.0)
                .fill(custom_color)
                .border(0.5, p.edge()),
        );
    custom = if custom_on {
        custom.child(glyph(icon::CHECK, 12.0, p.secondary()).label(l("Sélectionnée", "Selected")))
    } else {
        custom.child(
            button("custom-accent", l("Utiliser", "Use"), None, p)
                .on_press(|s: &mut State| s.prefs.accent = Accent::Custom),
        )
    };
    col().w_full()
        .child(card(l("Style", "Style"), icon::STACK, col().w_full().gap(13.0)
            .child(text(l("Épuré garde un fond uni. Les autres styles suivent le réglage « Réduire les animations » de macOS.",
                "Minimal keeps the background plain. The other styles follow Reduce Motion in macOS."))
                .font(style(12.5, 400.0)).color(p.secondary()).wrap())
            .child(tiles), p))
        .child(card(l("Thème de l’interface", "Interface theme"), icon::HALF, theme_tiles, p))
        .child(section(l("Couleur d’accent", "Accent color"), icon::PALETTE,
            Some(l("Appliquée aux sélecteurs, aux interrupteurs et aux contrôles de l’app.", "Applied to the app’s selectors, switches and controls.")), vec![
            setting(l("Accent", "Accent"), Some(s.prefs.accent.title()), None, swatches, p),
            setting(l("Couleur personnalisée", "Custom color"), custom_on.then(|| l("Utilisée comme accent.", "Used as the accent.")), None, custom, p),
        ], p))
        .child(card(l("Lecture & conversations", "Reading & conversations"), icon::TEXT_SIZE, display_settings(s, false, p), p))
        .child(section(l("Messages", "Messages"), icon::BUBBLE, None, vec![
            setting(l("Espacement des messages", "Message spacing"), None, None,
                picker("density", l("Espacement des messages", "Message spacing"), s.prefs.density, |s, v: Density| s.prefs.density = v, p), p),
            setting(l("Police des messages", "Message font"), None, None,
                picker("message-font", l("Police des messages", "Message font"), s.prefs.font, |s, v: MessageFont| s.prefs.font = v, p), p),
            setting(l("Bulles de vos messages", "Your message bubbles"), None, None,
                picker("bubbles", l("Bulles de vos messages", "Your message bubbles"), s.prefs.bubbles, |s, v: Bubbles| s.prefs.bubbles = v, p), p),
        ], p))
        .child(section(l("Barre latérale", "Sidebar"), icon::SIDEBAR, None, vec![
            setting(l("Largeur", "Width"), None, None, segmented("sidebar-width", s.prefs.sidebar_width, 250.0, |s, v: SidebarWidth| s.prefs.sidebar_width = v, p), p),
        ], p))
        .child(row().child(button("reset-appearance", l("Rétablir l’apparence par défaut", "Restore default appearance"), None, p)
            .on_press(|s: &mut State| s.reset_appearance())))
}

/// `AccentSwatch`: a disc; the selected one carries a ring of its own colour and a check.
fn swatch(key: String, title: &str, color: Color, on: bool, p: &Palette) -> El {
    let mut sw = el()
        .key(key)
        .role("button")
        .label(title.to_string())
        .help(title.to_string())
        .checked(on)
        .size(28.0, 28.0)
        .radius(14.0)
        .center()
        .child(
            el().size(22.0, 22.0)
                .radius(11.0)
                .fill(color)
                .center()
                .child(if on {
                    glyph(
                        icon::CHECK,
                        10.0,
                        if p.dark {
                            Color::BLACK.alpha(0.7)
                        } else {
                            Color::WHITE
                        },
                    )
                } else {
                    el()
                }),
        );
    if on {
        sw = sw.border(1.5, color)
    }
    sw
}

/// `ConversationDisplaySettings`: response width and text size, in Appearance and in the
/// header's popover (which shows the title).
pub fn display_settings(s: &State, shows_title: bool, p: &Palette) -> El {
    let mut widths = row().w_full().gap(5.0);
    for w in ReadingWidth::ALL.iter().copied() {
        let on = s.prefs.reading_width == w;
        widths = widths.child(
            row()
                .key(format!("width-{}", w.raw()))
                .role("button")
                .label(w.title())
                .checked(on)
                .grow(1.0)
                .h(32.0)
                .center()
                .radius(8.0)
                .fill(p.c(if on { 0.085 } else { 0.035 }))
                .hover_fill(p.c(0.075))
                .press_fill(p.c(0.11))
                .on_press(move |s: &mut State| s.prefs.reading_width = w)
                .child(
                    text(w.title())
                        .font(style(12.0, if on { 600.0 } else { 400.0 }))
                        .color(if on { p.ink } else { p.secondary() }),
                ),
        );
    }
    let size = s.prefs.text_size;
    let slider = rune_kit::Slider::new("text-size", size)
        .range(12.0..=24.0)
        .step(1.0)
        .label(l("Taille du texte", "Text size"))
        .hide_label()
        .fill()
        .on_change(|s: &mut State, v, _| {
            s.prefs.text_size = crate::prefs::normalized_text_size(v as f64)
        })
        .build(&kit(p).0)
        .grow(1.0);
    let default = size == crate::prefs::TEXT_SIZE_DEFAULT;
    let mut reset = row()
        .key("reset-size")
        .role("button")
        .label(l("Réinitialiser la taille", "Reset text size"))
        .h(26.0)
        .px(10.0)
        .center_y()
        .radius(8.0)
        .fill(p.c(0.035))
        .hover_fill(p.c(0.075))
        .child(
            text(l("Réinitialiser la taille", "Reset text size"))
                .font(style(11.0, 400.0))
                .color(p.secondary()),
        )
        .on_press(|s: &mut State| s.prefs.text_size = crate::prefs::TEXT_SIZE_DEFAULT);
    if default {
        reset = unavailable(reset)
    }
    let mut c = col().w_full().gap(18.0);
    if shows_title {
        c = c.child(
            text(l("Affichage", "Appearance"))
                .font(style(25.0 * 0.68, 600.0).tracking(-0.3))
                .color(p.ink)
                .role("heading"),
        );
    }
    c.child(
        col()
            .w_full()
            .gap(9.0)
            .child(
                text(l("Largeur des réponses", "Response width"))
                    .font(style(13.0, 500.0))
                    .color(p.ink),
            )
            .child(widths),
    )
    .child(el().w_full().h(0.5).fill(p.edge()))
    .child(
        col()
            .w_full()
            .gap(12.0)
            .child(
                row()
                    .w_full()
                    .child(
                        text(l("Taille du texte", "Text size"))
                            .font(style(13.0, 500.0))
                            .color(p.ink)
                            .grow(1.0),
                    )
                    .child(
                        text(format!("{} pt", size as u32))
                            .font(style(13.0, 500.0))
                            .font_features([(*b"tnum", 1)])
                            .color(p.secondary()),
                    ),
            )
            .child(
                row()
                    .w_full()
                    .gap(12.0)
                    .center_y()
                    .child(text("A").font(style(11.0, 400.0)).color(p.ink))
                    .child(slider)
                    .child(text("A").font(style(21.0, 400.0)).color(p.ink)),
            )
            .child(
                text(l("Exemple de texte", "Sample text"))
                    .font(style(size, 400.0))
                    .color(p.ink)
                    .min_h(52.0)
                    .py(4.0),
            )
            .child(row().child(reset)),
    )
}

/// `StylePreview`: a 68 pt miniature window (sidebar, title, composer, the style's background).
fn style_tile(i: usize, st: Style, on: bool, p: &Palette) -> El {
    let q = crate::view::palette(p.dark, st.look());
    let mut shot = el()
        .w_full()
        .h(68.0)
        .radius(7.0)
        .border(0.5, p.edge())
        .fill(q.canvas)
        .clip_rounded(7.0)
        .child(el().absolute(0.0, 0.0).w(34.0).h_full().fill(q.sidebar))
        .child(
            el().absolute(44.0, 10.0)
                .size(48.0, 5.0)
                .radius(2.5)
                .fill(q.c(0.25)),
        )
        .child(
            el().absolute(50.0, 46.0)
                .size(80.0, 12.0)
                .radius(5.0)
                .fill(q.composer)
                .border(0.5, q.c(0.1)),
        );
    let mono = TextStyle::new(7.0, 400.0).family(Family::Named("OpenMono"));
    shot = match st {
        Style::Estampe => shot
            .child(text("●").font(mono).color(q.live).absolute(54., 18.))
            .child(
                text("   .:+:.\n.:+=:..:+-")
                    .font(mono)
                    .color(q.secondary())
                    .absolute(36., 24.),
            ),
        Style::Graphite => shot.child(
            text(":-=+x:-=+x:-=+x:-=+x:-=+x")
                .font(mono)
                .color(q.c(0.22))
                .absolute(36.0, 58.0),
        ),
        Style::AuroraAscii => shot.child(
            text("x+=-:.x+=-:.x+=")
                .font(mono)
                .color(q.c(0.55))
                .absolute(80.0, 8.0),
        ),
        Style::Aurora => shot.child(
            el().absolute(60.0, 0.0)
                .size(90.0, 40.0)
                .radius(20.0)
                .fill(q.c(0.12)),
        ),
        Style::Minimal => shot,
    };
    col()
        .key(format!("style-{i}"))
        .role("button")
        .label(st.title())
        .help(st.detail())
        .checked(on)
        .grow(1.0)
        .shrink()
        .min_w(0.)
        .gap(8.0)
        .padding(9.0)
        .radius(11.0)
        .fill(p.c(if on { 0.04 } else { 0.0 }))
        .border(
            if on { 1.5 } else { 0.5 },
            if on { p.tint.alpha(0.75) } else { p.edge() },
        )
        .hover_fill(p.c(0.03))
        .child(shot)
        .child(
            row()
                .w_full()
                .gap(6.0)
                .center_y()
                .child(
                    text(st.title())
                        .font(style(12.0, if on { 600.0 } else { 400.0 }))
                        .color(p.ink)
                        .wrap()
                        .shrink()
                        .grow(1.0),
                )
                .children(on.then(|| glyph(icon::CHECK, 10.0, p.ink))),
        )
}

fn theme_tile(i: usize, name: &str, on: bool, theme: Theme, p: &Palette) -> El {
    let (lp, dp) = (
        crate::view::palette(false, Look::GraphiteHome),
        crate::view::palette(true, Look::GraphiteHome),
    );
    let half = |q: &Palette| {
        el().grow(1.0)
            .h_full()
            .fill(q.canvas)
            .child(
                el().absolute(8.0, 8.0)
                    .size(40.0, 5.0)
                    .radius(2.5)
                    .fill(q.c(0.25)),
            )
            .child(
                el().absolute(8.0, 44.0)
                    .size(60.0, 12.0)
                    .radius(5.0)
                    .fill(q.composer)
                    .border(0.5, q.c(0.1)),
            )
    };
    let shot = match theme {
        Theme::Light => row().w_full().h(68.0).child(half(&lp)),
        Theme::Dark => row().w_full().h(68.0).child(half(&dp)),
        Theme::System => row().w_full().h(68.0).child(half(&lp)).child(half(&dp)),
    };
    col()
        .key(format!("theme-{i}"))
        .role("button")
        .label(name.to_string())
        .checked(on)
        .grow(1.0)
        .gap(10.0)
        .padding(9.0)
        .radius(11.0)
        .fill(p.c(if on { 0.04 } else { 0.0 }))
        .border(
            if on { 1.5 } else { 0.5 },
            if on { p.tint.alpha(0.75) } else { p.edge() },
        )
        .hover_fill(p.c(0.03))
        .child(shot.radius(7.0).border(0.5, p.edge()).clip_rounded(7.0))
        .child(
            row()
                .w_full()
                .gap(6.0)
                .center_y()
                .child(
                    text(name.to_string())
                        .font(style(13.0, if on { 600.0 } else { 400.0 }))
                        .color(p.ink)
                        .grow(1.0),
                )
                .child(if on {
                    glyph(icon::CHECK, 11.0, p.ink)
                } else {
                    el()
                }),
        )
}

fn models(s: &State, p: &Palette) -> El {
    let path = s.prefs.startup_model.clone();
    let missing = !path.is_empty() && !s.models.iter().any(|m| m.path == path);
    let current = if path.is_empty() {
        l("Dernier modèle sélectionné", "Last selected model").to_string()
    } else if missing {
        l("Modèle indisponible", "Model unavailable").to_string()
    } else {
        s.models
            .iter()
            .find(|m| m.path == path)
            .map(|m| m.name.clone())
            .unwrap_or_default()
    };
    let mut startup = row()
        .key("startup-model")
        .role("button")
        .label(l("Modèle de démarrage", "Startup model"))
        .h(24.0)
        .pl(9.0)
        .pr(6.0)
        .gap(6.0)
        .center_y()
        .radius(6.0)
        .fill(p.c(0.06))
        .border(0.5, p.c(0.10))
        .hover_fill(p.c(0.09))
        .max_w(260.0)
        .child(
            text(current)
                .font(style(13.0, 400.0))
                .color(p.ink)
                .truncate_middle()
                .shrink(),
        )
        .child(glyph(icon::UP_DOWN, 9.0, p.secondary()))
        .on_press(move |s: &mut State, tx: &mut Tx| {
            let chosen = s.prefs.startup_model.clone();
            let mut menu = PopupMenu::new().item(
                PopupItem::new(
                    "last",
                    l("Dernier modèle sélectionné", "Last selected model"),
                )
                .checked(chosen.is_empty()),
            );
            for m in &s.models {
                menu = menu.item(
                    PopupItem::new(format!("m:{}", m.path), m.name.clone())
                        .checked(m.path == chosen),
                )
            }
            if !chosen.is_empty() && !s.models.iter().any(|m| m.path == chosen) {
                menu = menu.item(
                    PopupItem::new("missing", l("Modèle indisponible", "Model unavailable"))
                        .checked(true),
                );
            }
            tx.popup_menu(
                menu,
                "startup-model",
                |s: &mut State, picked, _| match picked {
                    Some("last") => s.prefs.startup_model.clear(),
                    Some(id) if id.starts_with("m:") => s.prefs.startup_model = id[2..].to_string(),
                    _ => {}
                },
            );
        });
    if !s.prefs.load_on_startup {
        startup = unavailable(startup)
    }
    let ready = matches!(s.engine, EngineState::Ready { .. });
    let unsupported = ready && !s.ready_info().is_some_and(|i| i.memory_saver_supported);
    let saver_detail = format!(
        "{}{}",
        if unsupported {
            l(
                "Mets à jour le moteur pour utiliser cette option.",
                "Update the engine to use this option.",
            )
            .to_string()
                + " "
        } else {
            String::new()
        },
        l(
            "Libère le cache de contexte après chaque réponse et l’encodeur d’images d’Inkling après usage. Le prochain message peut démarrer plus lentement.",
            "Frees the context cache after each response and Inkling’s image encoder after use. The next message may start more slowly."
        )
    );
    let mut saver = switch(
        s.prefs.memory_saver,
        "memory-saver",
        l("Économie de mémoire", "Memory saving"),
        |s| {
            if !s.generating() {
                s.prefs.memory_saver = !s.prefs.memory_saver
            }
        },
        p,
    );
    if s.generating() || unsupported {
        saver = unavailable(saver)
    }
    col().w_full()
        .child(section(l("Au démarrage", "At startup"), icon::POWER, None, vec![
            setting(l("Charger le modèle au démarrage", "Load model on startup"), Some(l("Le modèle est prêt dès l’ouverture de l’app.", "The model is ready as soon as the app opens.")), None,
                switch(s.prefs.load_on_startup, "load-on-startup", l("Charger le modèle au démarrage", "Load model on startup"),
                    |s| s.prefs.load_on_startup = !s.prefs.load_on_startup, p), p),
            setting(l("Modèle de démarrage", "Startup model"), missing.then(|| l(
                "Le modèle choisi n’est plus disponible. Choisis un autre modèle pour le prochain démarrage.",
                "The selected model is no longer available. Choose another model for the next launch.")), None, startup, p),
        ], p))
        .child(section(l("Mémoire", "Memory"), icon::MEMORY, None, vec![
            setting(l("Déchargement automatique du modèle", "Automatic model unloading"),
                Some(l("Le modèle est déchargé après ce délai d’inactivité. La génération et le tuning ne sont pas interrompus.",
                    "The model unloads after this idle delay. Generation and tuning are not interrupted.")), None,
                picker("idle-unload", l("Délai de déchargement automatique", "Automatic unload delay"), s.prefs.idle_unload,
                    |s, v: IdleUnload| s.prefs.idle_unload = v, p), p),
            setting(l("Économie de mémoire", "Memory saving"), Some(&saver_detail), None, saver, p),
        ], p))
}

fn conversations(s: &State, p: &Palette) -> El {
    let empty = s.settings.memory.text.trim().is_empty();
    let add_button = button("memory-add", l("Ajouter", "Add"), None, p).focusable(true);
    let add = row()
        .w_full()
        .gap(8.0)
        .child(
            text_input(&s.settings.memory, style(13.0, 400.0))
                .key("memory-field")
                .label(l("Nouveau souvenir", "New memory"))
                .placeholder(
                    l(
                        "Ex. : je code en Swift et Rust, réponds en français.",
                        "E.g. I code in Swift and Rust; answer in French.",
                    ),
                    p.quiet(),
                )
                .color(p.ink)
                .grow(1.0)
                .min_h(30.0)
                .px(10.0)
                .py(6.0)
                .radius(8.0)
                .fill(p.c(0.04))
                .border(0.5, p.edge())
                .on_edit(|s: &mut State| &mut s.settings.memory)
                .on_submit(|s: &mut State, _: &mut Tx| add_memory(s)),
        )
        .child(if empty {
            unavailable(add_button)
        } else {
            add_button.on_press(|s: &mut State| add_memory(s))
        });
    let memories = s.memories();
    let mut memory_rows = vec![setting(
        l("Utiliser les souvenirs", "Use memories"),
        Some(l(
            "Le modèle reçoit ce que vous lui avez demandé de retenir.",
            "The model receives what you asked it to remember.",
        )),
        None,
        switch(
            s.prefs.memories,
            "use-memories",
            l("Utiliser les souvenirs", "Use memories"),
            |s| s.prefs.memories = !s.prefs.memories,
            p,
        ),
        p,
    )];
    for (i, e) in memories.iter().enumerate() {
        memory_rows.push(memory_row(s, i, e, p))
    }
    memory_rows.push(add);
    let mut count = row().w_full().gap(8.0).center_y().child(
        text(crate::memories::summary(&memories))
            .font(style(12.0, 400.0))
            .color(p.quiet()),
    );
    if let Some(e) = &s.memory_edit.error {
        count = count.child(
            text(e.clone())
                .font(style(12.0, 400.0))
                .color(crate::timeline::failure(p))
                .wrap()
                .shrink(),
        )
    }
    let clear =
        quiet_button("memory-clear", l("Tout effacer…", "Clear all…"), None, p).focusable(true);
    count = count.child(el().grow(1.0)).child(if memories.is_empty() {
        unavailable(clear)
    } else {
        clear.on_press(|s: &mut State| s.memory_edit.confirm_clear = true)
    });
    memory_rows.push(count);
    if s.memory_edit.confirm_clear {
        memory_rows.push(
            col()
                .key("memory-clear-confirm")
                .w_full()
                .gap(8.0)
                .padding(12.0)
                .radius(9.0)
                .fill(crate::timeline::failure(p).alpha(0.08))
                .child(
                    text(l("Effacer tous les souvenirs ?", "Clear all memories?"))
                        .font(style(13.0, 600.0))
                        .color(p.ink),
                )
                .child(
                    text(l(
                        "Ils seront retirés de toutes les conversations.",
                        "They will be removed from every conversation.",
                    ))
                    .font(style(12.0, 400.0))
                    .color(p.secondary())
                    .wrap(),
                )
                .child(
                    row()
                        .gap(8.0)
                        .justify_end()
                        .w_full()
                        .child(
                            quiet_button("memory-clear-cancel", l("Annuler", "Cancel"), None, p)
                                .focusable(true)
                                .on_press(|s: &mut State| s.memory_edit.confirm_clear = false),
                        )
                        .child(
                            button(
                                "memory-clear-confirm-button",
                                l("Effacer", "Clear"),
                                None,
                                p,
                            )
                            .focusable(true)
                            .on_press(|s: &mut State| {
                                s.clear_memories();
                                s.memory_edit = crate::memories::Editing::default();
                            }),
                        ),
                ),
        );
    }
    col().w_full()
        .child(section(l("Historique", "History"), icon::DISCUSSION,
            Some(l("Les conversations restent sur ce Mac. Une sauvegarde est un fichier que vous gardez où vous voulez.",
                "Conversations stay on this Mac. A backup is a file you keep wherever you like.")), vec![
            setting(l("Exporter les conversations", "Export conversations"), Some(l("Enregistre tout l’historique dans un fichier.", "Saves the whole history to a file.")),
                None, button("export", l("Exporter…", "Export…"), Some(icon::EXPORT), p).focusable(true)
                    .label(l("Exporter les conversations…", "Export conversations…").to_string())
                    .on_press(|s: &mut State| if let Some(path) = crate::macos::save_file("Trellis-conversations.json") { s.export_conversations(std::path::Path::new(&path)) }), p),
            setting(l("Importer une sauvegarde", "Import a backup"), Some(l("Ajoute les conversations d’un fichier exporté.", "Adds the conversations of an exported file.")),
                None, button("import", l("Importer…", "Import…"), Some(icon::IMPORT), p).focusable(true)
                    .label(l("Importer une sauvegarde…", "Import a backup…").to_string())
                    .on_press(|s: &mut State| if !s.generating() && let Some(path) = crate::macos::pick_files(&[], false).into_iter().next() { s.import_workspace(std::path::Path::new(&path)) }), p),
            setting(l("Récupérer l’historique", "Recover history"),Some(l("Voir les copies locales avant de restaurer.", "Review local copies before restoring.")),None,
                button("recover-history",l("Voir les copies…","View copies…"),None,p).focusable(true).disabled(s.path.is_none() || crate::recovery::busy(s)).on_press(crate::recovery::open),p),
        ], p))
        .child(section(l("Souvenirs", "Memories"), icon::BRAIN, Some(l(
            "Les souvenirs restent sur ce Mac et sont ajoutés aux instructions du modèle. Une conversation garde ceux qui existaient à son premier message ; modifier ou supprimer un souvenir s’applique partout.",
            "Memories stay on this Mac and are added to the model’s instructions. A conversation keeps the ones that existed at its first message; editing or deleting a memory applies everywhere.")),
            memory_rows, p))
}

fn add_memory(s: &mut State) {
    if s.settings.memory.text.trim().is_empty() {
        return;
    }
    let draft = s.settings.memory.text.clone();
    s.memory_edit.error = s.add_memory(&draft);
    if s.memory_edit.error.is_none() {
        s.settings.memory = TextEdit::new("")
    }
}

/// One memory: its text with « Modifier » and « Supprimer », or its editor.
fn memory_row(s: &State, i: usize, e: &crate::memories::MemoryEntry, p: &Palette) -> El {
    let id = e.id.clone();
    if let Some((editing, edit)) = &s.memory_edit.row
        && *editing == e.id
    {
        let (save_id, submit_id) = (id.clone(), id.clone());
        return row()
            .key(format!("memory-edit-{i}"))
            .w_full()
            .gap(8.0)
            .child(
                text_input(edit, style(13.0, 400.0))
                    .key(format!("memory-editor-{i}"))
                    .label(l("Souvenir", "Memory"))
                    .color(p.ink)
                    .grow(1.0)
                    .min_h(30.0)
                    .px(10.0)
                    .py(6.0)
                    .radius(8.0)
                    .fill(p.c(0.04))
                    .border(0.5, p.edge())
                    .on_edit_opt(|s: &mut State| s.memory_edit.row.as_mut().map(|(_, t)| t))
                    .on_submit(move |s: &mut State, _: &mut Tx| save_memory(s, &submit_id)),
            )
            .child(
                row()
                    .key(format!("memory-save-{i}"))
                    .role("button")
                    .focusable(true)
                    .label(l("Enregistrer", "Save"))
                    .h(30.0)
                    .px(12.0)
                    .center_y()
                    .radius(8.0)
                    .fill(p.ink)
                    .child(
                        text(l("Enregistrer", "Save"))
                            .font(style(13.0, 500.0))
                            .color(p.canvas),
                    )
                    .on_press(move |s: &mut State| save_memory(s, &save_id)),
            )
            .child(
                quiet_button(
                    &format!("memory-cancel-{i}"),
                    l("Annuler", "Cancel"),
                    None,
                    p,
                )
                .focusable(true)
                .on_press(|s: &mut State| {
                    s.memory_edit.row = None;
                    s.memory_edit.error = None
                }),
            );
    }
    let (edit_id, edit_text, delete_id) = (id.clone(), e.text.clone(), id);
    row()
        .key(format!("memory-{i}"))
        .w_full()
        .gap(8.0)
        .center_y()
        .child(
            text(e.text.clone())
                .font(style(13.0, 400.0))
                .color(p.ink)
                .wrap()
                .selectable(true)
                .grow(1.0),
        )
        .child(
            crate::models_view::icon_button(
                &format!("memory-edit-button-{i}"),
                crate::view::icon::EDIT,
                l("Modifier le souvenir", "Edit memory"),
                false,
                p,
            )
            .on_press(move |s: &mut State| {
                s.memory_edit.row = Some((edit_id.clone(), TextEdit::new(edit_text.clone())));
                s.memory_edit.error = None
            }),
        )
        .child(
            crate::models_view::icon_button(
                &format!("memory-delete-{i}"),
                icon::TRASH,
                l("Supprimer le souvenir", "Delete memory"),
                false,
                p,
            )
            .on_press(move |s: &mut State| {
                s.delete_memory(&delete_id);
                if s.memory_edit
                    .row
                    .as_ref()
                    .is_some_and(|(r, _)| *r == delete_id)
                {
                    s.memory_edit.row = None
                }
                s.memory_edit.error = None;
            }),
        )
}

fn save_memory(s: &mut State, id: &str) {
    let Some((_, edit)) = &s.memory_edit.row else {
        return;
    };
    let text_ = edit.text.clone();
    s.memory_edit.error = s.update_memory(id, &text_);
    if s.memory_edit.error.is_none() {
        s.memory_edit.row = None
    }
}

fn connections(s: &State, p: &Palette) -> El {
    // « Se connecter » in the primary style, for a plausible token only (`validToken`).
    let ink = p.on_accent.alpha(0.92);
    let mut sign_in = row()
        .key("hf-sign-in")
        .role("button")
        .focusable(true)
        .label(l("Se connecter", "Sign in"))
        .h(30.0)
        .px(12.0)
        .center_y()
        .radius(8.0)
        .fill(p.ink)
        .hover_fill(p.ink.alpha(0.88))
        .press_fill(p.ink.alpha(0.72))
        .child(
            text(l("Se connecter", "Sign in"))
                .font(style(13.0, 500.0))
                .color(ink),
        )
        .on_press(|s: &mut State| s.hub_sign_in());
    if !crate::models::plausible_sign_in_token(&s.settings.hf_token.text) {
        sign_in = sign_in.disabled(true).opacity(0.38)
    }
    let mut hf = col()
        .w_full()
        .gap(12.0)
        .child(
            text(l(
                "Accédez aux modèles privés ou à accès restreint avec votre token Hugging Face.",
                "Access private or gated models with your Hugging Face token.",
            ))
            .font(style(13.0, 400.0))
            .color(p.secondary())
            .wrap(),
        )
        .child(
            row()
                .w_full()
                .gap(8.0)
                .child(
                    text_input(
                        &s.settings.hf_token,
                        TextStyle::new(12.5, 400.0).family(Family::Named("OpenMono")),
                    )
                    .key("hf-token")
                    .label(l("Token Hugging Face", "Hugging Face token"))
                    .single_line()
                    .secure()
                    .placeholder(
                        l("Token Hugging Face · hf_…", "Hugging Face token · hf_…"),
                        p.quiet(),
                    )
                    .color(p.ink)
                    .grow(1.0)
                    .h(30.0)
                    .px(10.0)
                    .radius(8.0)
                    .fill(p.c(0.04))
                    .border(0.5, p.edge())
                    .on_edit(|s: &mut State| &mut s.settings.hf_token)
                    .on_submit(|s: &mut State, _: &mut Tx| s.hub_sign_in()),
                )
                .child(sign_in)
                .child(
                    button("hf-sign-out", l("Se déconnecter", "Sign out"), None, p)
                        .focusable(true)
                        .on_press(|s: &mut State| s.hub_sign_out()),
                ),
        );
    if let Some(message) = &s.lib.auth_message {
        hf = hf.child(
            row()
                .key("hf-auth-message")
                .w_full()
                .gap(9.0)
                .px(12.0)
                .py(10.0)
                .radius(9.0)
                .fill(p.secondary().alpha(0.06))
                .child(glyph('\u{EA74}', 12.0, p.secondary()))
                .child(
                    text(message.clone())
                        .font(style(12.5, 400.0))
                        .color(p.secondary())
                        .wrap()
                        .selectable(true)
                        .grow(1.0),
                ),
        );
    }
    let hf = hf
        .child(text(l("Le token est enregistré localement par Hugging Face. Pour un modèle à accès restreint, acceptez aussi sa licence sur son site.",
            "Hugging Face stores your token locally. For a gated model, also accept its license on the website.")).font(style(12.0, 400.0)).color(p.quiet()).wrap());
    let locked = s.generating() || s.mcp.updating;
    let mut toggle = row().gap(8.0).center_y();
    if s.mcp.updating {
        toggle = toggle.child(text(l("…", "…")).font(style(12.0, 400.0)).color(p.quiet()))
    }
    let sw = switch(
        s.prefs.mcp,
        "mcp",
        l("Activer les outils MCP", "Enable MCP tools"),
        |s| {
            let on = !s.prefs.mcp;
            s.mcp_set_enabled(on)
        },
        p,
    );
    toggle = toggle.child(if locked { unavailable(sw) } else { sw });
    let mut mcp = col().w_full().gap(12.0).child(setting(
        l("Activer les outils MCP", "Enable MCP tools"),
        Some(&crate::mcp_view::status_line(s)),
        None,
        toggle,
        p,
    ));
    for (k, v) in &s.mcp.errors {
        mcp = mcp.child(crate::models_view::notice(
            crate::models_view::Notice::Warning,
            &format!("{k} · {v}"),
            p,
        ));
    }
    let reload = button("mcp-reload", l("Recharger", "Reload"), Some(icon::SYNC), p)
        .focusable(true)
        .help(l("Recharger les serveurs MCP", "Reload MCP servers"));
    let mcp = mcp
        .child(row().gap(8.0).child(button("mcp-manage", l("Configurer…", "Configure…"), Some(icon::SLIDERS), p).focusable(true).on_press(|s: &mut State| s.mcp_open()))
            .child(if locked || !s.prefs.mcp || !s.mcp_available() { unavailable(reload) } else { reload.on_press(|s: &mut State| s.mcp_reload()) }))
        .child(text(l("Les serveurs MCP peuvent recevoir vos requêtes et utiliser Internet, même s’ils sont lancés localement.",
            "MCP servers may receive your requests and access the Internet, even when launched locally.")).font(style(12.0, 400.0)).color(p.quiet()).wrap());
    col()
        .w_full()
        .child(card("Hugging Face", icon::KEY, hf, p))
        .child(card(l("Outils MCP", "MCP tools"), icon::PACKAGE, mcp, p))
}

fn privacy(s: &State, p: &Palette) -> El {
    col().w_full()
        .child(section(l("Sur ce Mac", "On this Mac"), icon::DESKTOP, None, vec![
            setting(l("Inférence et kernels Metal", "Inference and Metal kernels"), Some(l("Exécutés localement sur votre Mac.", "Run locally on your Mac.")),
                Some(icon::CPU), pill(l("Local", "Local"), Some(success(p)), p), p),
            setting(l("Conversations et documents", "Conversations and documents"), Some(l("Enregistrés dans le dossier de l’app, jamais envoyés.", "Stored in the app’s folder, never sent.")),
                Some(icon::DRIVE), pill(l("Local", "Local"), Some(success(p)), p), p),
            setting(l("Enregistrer automatiquement les images", "Automatically save generated images"),
                Some(l("Ajoute chaque nouvelle image à l’historique sur ce Mac. Vous pouvez aussi enregistrer une image depuis son aperçu.",
                    "Add each new image to history on this Mac. You can also save an image from its preview.")), None,
                switch(s.prefs.autosave_images, "autosave-images", l("Enregistrer automatiquement les images", "Automatically save generated images"),
                    |s| s.prefs.autosave_images = !s.prefs.autosave_images, p), p),
        ], p))
        .child(section(l("Accès au réseau", "Network access"), icon::NETWORK,
            Some(l("Un serveur MCP local peut lui-même utiliser Internet. Activez uniquement des outils de confiance.",
                "A local MCP server can itself use the Internet. Enable only tools you trust.")), vec![
            setting(l("Modèles et mises à jour", "Models and updates"), Some("Hugging Face · GitHub"), Some(icon::DOWNLOAD), pill(l("À la demande", "On demand"), None, p), p),
            setting("MCP", Some(if s.prefs.mcp { l("Activé · des données peuvent quitter ce Mac.", "Enabled · data may leave this Mac.") } else { l("Désactivé", "Disabled") }),
                Some(icon::LINK), pill(if s.prefs.mcp { l("Activé", "On") } else { l("Désactivé", "Off") }, Some(if s.prefs.mcp { warning(p) } else { p.quiet() }), p), p),
        ], p))
}

const REPOSITORY: &str = "https://github.com/0xZKnw/trellis";

fn transfer(progress: &crate::updater::Progress, p: &Palette) -> El {
    let digits = |t: El| t.font_features([(*b"tnum", 1)]);
    let bytes = |v: i64| crate::models::byte_count(v.max(0));
    let mut line = row().w_full().gap(8.0);
    if progress.verifying {
        line = line.child(
            text(l("Vérification SHA-256…", "Verifying SHA-256…"))
                .font(style(13.0, 500.0))
                .color(p.secondary()),
        );
    } else {
        line = line
            .child(digits(
                text(format!("{} %", (progress.fraction() * 100.0) as i64))
                    .font(style(13.0, 500.0))
                    .color(p.secondary()),
            ))
            .child(
                digits(
                    text(format!(
                        "{} / {}",
                        bytes(progress.completed),
                        bytes(progress.total)
                    ))
                    .font(style(13.0, 500.0))
                    .color(p.secondary()),
                )
                .grow(1.0),
            )
            .child(digits(
                text(
                    progress
                        .rate
                        .map(|r| format!("{}/s", bytes(r as i64)))
                        .unwrap_or_else(|| l("Calcul du débit…", "Measuring speed…").into()),
                )
                .font(style(13.0, 500.0))
                .color(p.secondary()),
            ));
    }
    col()
        .w_full()
        .gap(6.0)
        .pt(5.0)
        .child(
            el().w_full()
                .h(4.0)
                .radius(2.0)
                .fill(p.c(0.08))
                .role("progressbar")
                .label(l("Téléchargement", "Download"))
                .child(
                    el().w_frac(progress.fraction() as f32)
                        .h_full()
                        .radius(2.0)
                        .fill(p.accent()),
                ),
        )
        .child(line)
}

fn updates(s: &State, p: &Palette) -> El {
    use crate::updater::Phase;
    let u = &s.updates;
    let (k, _) = kit(p);
    let icon: El = match &u.state {
        Phase::Checking | Phase::Downloading(_) | Phase::Installing(_) => rune_kit::Spinner::new()
            .size(14.0)
            .color(p.secondary())
            .build(&k),
        Phase::Ready(..) => glyph(icon::DOWNLOAD, 17.0, p.ink),
        Phase::Failed(_) => glyph('\u{EA6C}', 17.0, warning(p)),
        Phase::UpToDate { .. } => glyph(icon::CHECK, 17.0, success(p)),
        Phase::Idle => glyph(icon::SYNC, 17.0, p.secondary()),
    };
    let title = match &u.state {
        Phase::Idle => l("Prêt à vérifier", "Ready to check").to_string(),
        Phase::Checking => l("Recherche sur GitHub…", "Checking GitHub…").to_string(),
        Phase::UpToDate { checked_at } => crate::i18n::ls(
            format!("Trellis est à jour · {checked_at}"),
            format!("Trellis is up to date · {checked_at}"),
        ),
        Phase::Downloading(r) => crate::i18n::ls(
            format!("Téléchargement de {}…", r.tag),
            format!("Downloading {}…", r.tag),
        ),
        Phase::Ready(r, _) => crate::i18n::ls(
            format!("{} est prête", r.tag),
            format!("{} is ready", r.tag),
        ),
        Phase::Installing(r) => crate::i18n::ls(
            format!("Préparation de {}…", r.tag),
            format!("Preparing {}…", r.tag),
        ),
        Phase::Failed(_) => l("Mise à jour impossible", "Update failed").to_string(),
    };
    let detail = match &u.state {
        Phase::Idle => l(
            "Recherche les nouvelles versions du moteur et de l’interface.",
            "Check for new engine and interface versions.",
        )
        .to_string(),
        Phase::Checking => l(
            "Lecture de la dernière release publique de 0xZKnw/trellis.",
            "Reading the latest public release of 0xZKnw/trellis.",
        )
        .to_string(),
        Phase::UpToDate { .. } => l(
            "Le moteur et l’interface utilisent la dernière version publiée.",
            "The engine and interface are up to date.",
        )
        .to_string(),
        Phase::Downloading(r) => {
            let size = crate::models::byte_count(r.asset.size);
            crate::i18n::ls(
                format!("Le DMG de {size} est téléchargé en arrière-plan."),
                format!("The {size} DMG is downloading in the background."),
            )
        }
        Phase::Ready(..) => l(
            "Le téléchargement et l’empreinte SHA-256 sont validés.",
            "Download and SHA-256 checksum verified.",
        )
        .to_string(),
        Phase::Installing(_) => l(
            "Trellis va se fermer, remplacer l’app puis se relancer automatiquement.",
            "Trellis will close, replace the app, then restart automatically.",
        )
        .to_string(),
        Phase::Failed(m) => m.clone(),
    };
    let action: El = if u.has_ready_update() && !u.busy() {
        let label = if u.state.ready().is_some() {
            l("Redémarrer et installer", "Restart and install")
        } else {
            l("Installer le moteur", "Install engine")
        };
        let b = row()
            .key("install-update")
            .role("button")
            .label(label)
            .h(30.0)
            .px(12.0)
            .gap(6.0)
            .center_y()
            .radius(8.0)
            .fill(p.ink)
            .child(glyph(icon::SYNC, 11.0, p.canvas))
            .child(text(label).font(style(13.0, 500.0)).color(p.canvas));
        if s.can_install_update() {
            b.on_press(|s: &mut State| s.install_update())
        } else {
            unavailable(b)
        }
    } else if u.busy() {
        el().size(30.0, 30.0).center().child(
            rune_kit::Spinner::new()
                .size(12.0)
                .color(p.secondary())
                .build(&k),
        )
    } else {
        button("check-updates", l("Rechercher", "Search"), None, p)
            .on_press(|s: &mut State| s.check_for_updates())
    };
    let mut card = col().w_full().gap(14.0).child(
        row()
            .w_full()
            .gap(13.0)
            .center_y()
            .child(
                el().size(40.0, 40.0)
                    .radius(11.0)
                    .fill(p.c(0.06))
                    .center()
                    .child(icon),
            )
            .child(
                col()
                    .grow(1.0)
                    .gap(3.0)
                    .child(text(title).font(style(14.0, 600.0)).color(p.ink))
                    .child(
                        text(detail)
                            .font(style(12.5, 400.0))
                            .color(p.secondary())
                            .wrap()
                            .selectable(true),
                    ),
            )
            .child(action),
    );
    if let (Phase::Downloading(_), Some(progress)) = (&u.state, &u.progress) {
        card = card.child(transfer(progress, p))
    }
    if let Some(failure) = &u.failure {
        let mut actions = row().gap(8.0).child(
            quiet_button(
                "update-failure-log",
                l("Voir le journal", "Show log"),
                None,
                p,
            )
            .on_press(|_: &mut State| {
                crate::macos::reveal_selecting(&crate::updater::installer_log().to_string_lossy())
            }),
        );
        if let Some(r) = &u.latest {
            let url = r.page_url.clone();
            actions = actions.child(
                quiet_button(
                    "update-failure-release",
                    l("Page de la release", "Release page"),
                    None,
                    p,
                )
                .on_press(move |_: &mut State| crate::macos::open_url(&url)),
            );
        }
        card = card
            .child(crate::models_view::notice(
                crate::models_view::Notice::Warning,
                &failure.message(),
                p,
            ))
            .child(
                actions.child(
                    quiet_button("update-failure-dismiss", l("Masquer", "Dismiss"), None, p)
                        .on_press(|s: &mut State| s.dismiss_install_failure()),
                ),
            );
    }
    if u.has_ready_update() && !s.can_install_update() {
        card = card.child(crate::models_view::notice(
            crate::models_view::Notice::Warning,
            l(
                "Termine ou arrête la génération avant de redémarrer pour installer.",
                "Finish or stop generation before restarting to install.",
            ),
            p,
        ));
    }
    let status = card_surface(p).padding(16.0).radius(13.0).child(card);
    let mono = TextStyle::new(12.5, 400.0).family(Family::Named("OpenMono"));
    let engine_detail = match &u.engine_state {
        Phase::Idle => l(
            "Le moteur se met à jour séparément de l’app.",
            "The engine updates separately from the app.",
        )
        .to_string(),
        Phase::Checking => l(
            "Recherche d’un nouveau moteur…",
            "Checking for a new engine…",
        )
        .to_string(),
        Phase::UpToDate { .. } => l(
            "Moteur à jour. L’app et tes modèles sont conservés.",
            "Engine up to date. Your app and models are preserved.",
        )
        .to_string(),
        Phase::Downloading(r) => crate::i18n::ls(
            format!("Téléchargement du moteur {}…", r.version),
            format!("Downloading engine {}…", r.version),
        ),
        Phase::Ready(r, _) => crate::i18n::ls(
            format!("Moteur {} vérifié et prêt à installer.", r.version),
            format!("Engine {} verified and ready to install.", r.version),
        ),
        Phase::Installing(_) => l(
            "Validation et activation du moteur…",
            "Validating and activating engine…",
        )
        .to_string(),
        Phase::Failed(m) => m.clone(),
    };
    let mut engine_row = col().w_full().gap(8.0).child(setting(
        l("Moteur", "Engine"),
        Some(&engine_detail),
        None,
        text(u.engine_version.clone())
            .font(mono)
            .color(p.secondary())
            .selectable(true),
        p,
    ));
    if let (Phase::Downloading(_), Some(progress)) = (&u.engine_state, &u.engine_progress) {
        engine_row = engine_row.child(transfer(progress, p))
    }
    let mut page = col().w_full().gap(22.0).child(status);
    if let Some(release) = u
        .latest
        .as_ref()
        .filter(|r| u.has_app_update() && !r.notes.trim().is_empty())
    {
        let url = release.page_url.clone();
        page = page.child(
            col()
                .w_full()
                .gap(9.0)
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .child(
                            row()
                                .gap(7.0)
                                .center_y()
                                .grow(1.0)
                                .child(glyph('\u{EC10}', 12.0, p.secondary()))
                                .child(
                                    text(crate::i18n::ls(
                                        format!("Nouveautés de {}", release.tag),
                                        format!("What’s new in {}", release.tag),
                                    ))
                                    .font(style(13.0, 600.0))
                                    .color(p.ink),
                                ),
                        )
                        .child(
                            quiet_button(
                                "release-page",
                                l("Voir la release", "View release"),
                                None,
                                p,
                            )
                            .on_press(move |_: &mut State| crate::macos::open_url(&url)),
                        ),
                )
                .child(
                    card_surface(p)
                        .padding(16.0)
                        .key("updates-release-notes")
                        .child(crate::view::markdown_block(
                            &release.notes,
                            false,
                            "release-notes",
                            s,
                            p,
                        )),
                ),
        );
    }
    page
        .child(section(l("Versions", "Versions"), icon::PACKAGE,
            Some(l("L’app et le moteur peuvent être mis à jour séparément. Les téléchargements sont vérifiés avant installation.",
                "The app and engine can update separately. Downloads are verified before installation.")), vec![
            setting("Trellis Desktop", Some(l("L’interface.", "The interface.")), None, text(crate::macos::bundle_info("MLXL3ReleaseVersion").unwrap_or_else(|| u.current_version.clone())).font(mono).color(p.secondary()).selectable(true), p),
            engine_row,
            setting(l("Canal des mises à jour", "Update channel"), Some(l("Utilise Rechercher pour vérifier les versions du canal choisi.", "Use Search to check versions from the selected channel.")),
                None, segmented("channel", s.prefs.channel, 150.0, |s, v: Channel| s.set_update_channel(v), p), p),
        ], p))
        .child(section(l("Licence", "License"), icon::DOC, Some(&format!("{} Powered by MTPLX · github.com/youssofal/mtplx",
            l("Les composants tiers et les modèles gardent leurs propres licences.", "Third-party components and models keep their own licenses."))), vec![
            setting("Copyright © 2026 MLXL3 contributors", Some(l(
                "Trellis est un logiciel libre : vous pouvez le redistribuer et le modifier selon les termes de la GNU General Public License, version 3 ou ultérieure. Il est fourni sans aucune garantie.",
                "Trellis is free software: you can redistribute and modify it under the terms of the GNU General Public License, version 3 or later. It comes with absolutely no warranty.")), None,
                row().gap(8.0)
                    .child(quiet_button("license", l("Licence", "License"), None, p).on_press(|_: &mut State| crate::macos::open_url(&format!("{REPOSITORY}/blob/main/LICENSE"))))
                    .child(quiet_button("source", l("Code source", "Source code"), None, p).on_press(|_: &mut State| crate::macos::open_url(REPOSITORY))), p),
            setting(l("Soutenir Trellis", "Support Trellis"), Some(l(
                "Trellis est gratuit et open source. Une étoile sur GitHub aide d’autres personnes à le découvrir, et chaque nouvelle version est annoncée sur Telegram.",
                "Trellis is free and open source. A star on GitHub helps other people find it, and every new release is announced on Telegram.")), None,
                row().gap(8.0)
                    .child(quiet_button("star", l("Étoile sur GitHub", "Star on GitHub"), Some(icon::STAR), p).on_press(|_: &mut State| crate::macos::open_url(REPOSITORY)))
                    .child(quiet_button("telegram", "Telegram", Some(icon::SEND), p).on_press(|_: &mut State| crate::macos::open_url("https://t.me/mlxl3"))), p),
        ], p))
}

/// `ConversationDisplayControl`: the header button and its popover.
pub fn display_control(s: &State, p: &Palette) -> El {
    let wide = s.prefs.reading_width == ReadingWidth::Wide;
    crate::accel_view::workspace_control("display-control", s.display_open, p)
        .label(l("Affichage des réponses", "Response appearance"))
        .help(l("Largeur et taille du texte", "Width and text size"))
        .w(30.0)
        .center()
        .child(glyph(
            if wide {
                icon::ARROW_BOTH
            } else {
                icon::ALIGN_LEFT
            },
            14.0,
            p.ink,
        ))
        .on_press(|s: &mut State| s.display_open = !s.display_open)
}

/// The popover, attached at the window's root under the button; a press outside closes it.
pub fn display_popover(s: &State, p: &Palette) -> Vec<El> {
    if !s.display_open {
        return Vec::new();
    }
    vec![
        el().key("display-scrim")
            .anchored_backdrop("display-control")
            .w_full()
            .h_full()
            .on_press(|s: &mut State| s.display_open = false),
        col()
            .key("display-popover")
            .role("dialog")
            .label(l("Affichage des réponses", "Response appearance"))
            .anchored("display-control", rune::Side::Bottom, rune::Align::End, 8.0)
            .w(320.0)
            .padding(20.0)
            .radius(18.0)
            .fill(p.canvas)
            .border(0.5, p.edge())
            .shadow(2.0, 6.0, Color::BLACK.alpha(0.08))
            .shadow(12.0, 30.0, Color::BLACK.alpha(0.16))
            .child(display_settings(s, true, p)),
    ]
}
