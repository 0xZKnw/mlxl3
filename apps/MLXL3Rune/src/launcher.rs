//! A separate, non-activating Rune panel. It never submits a message.
use crate::{
    State,
    i18n::l,
    view::{glyph, icon, palette, row_button, style},
};
use rune::{
    App, AppHandle, AppSpec, Cx, El, Key, KeyEvent, TextEdit, Tx, WindowOptions, WindowSpec, col,
    el, row, text, text_input,
};

pub const PREF: &str = "trellis.globalPalette";
pub fn enabled(d: Option<&crate::defaults::Defaults>) -> bool {
    d.and_then(|v| v.bool(PREF)).unwrap_or(true)
}

struct Launcher {
    query: TextEdit,
    panel: AppHandle<Self>,
    main: AppHandle<State>,
}

#[derive(Clone, Copy)]
enum Action {
    Search,
    Activity,
    Draft,
}

fn route(s: &mut State, tx: &mut Tx, action: Action, q: String) {
    if s.recovery.is_some() {
        return;
    }
    match action {
        Action::Activity => crate::activity::open(s),
        Action::Draft
            if s.page == crate::Page::Agent
                && !s.generating()
                && s.studio.is_none()
                && s.fullscreen_code.is_none()
                && s.draft.text.trim().is_empty()
                && s.pending_attachments().is_empty()
                && !s.server_holds_model() =>
        {
            crate::activity::close(s);
            crate::search::close(s);
            s.draft = TextEdit::new(q);
            s.touch();
            tx.focus("composer", false);
        }
        // Never replace a draft, interrupt a task or dismiss an editor.
        _ => {
            crate::activity::close(s);
            crate::search::open(s, tx);
            s.quick_find = Some(TextEdit::new(q));
        }
    }
}

fn send(s: &mut Launcher, tx: &mut Tx, action: Action) {
    let q = s.query.text.clone();
    s.main.update(move |main, tx| route(main, tx, action, q));
    s.main.focus();
    s.query.clear();
    tx.close_window();
}

fn view(s: &Launcher, cx: &mut Cx<Launcher>) -> El {
    let p = palette(cx.system_dark(), crate::aurora::Look::Estampe);
    let mut actions = row().gap(8.).center_y().w_full().px(14.).h(46.);
    for (key, label, action) in [
        ("find", l("Rechercher ↵", "Search ↵"), Action::Search),
        ("draft", l("Brouillon", "Draft"), Action::Draft),
        ("activity", l("Activité", "Activity"), Action::Activity),
    ] {
        actions = actions.child(
            row_button(format!("launch-{key}"), &p, false, 6.)
                .label(label)
                .px(10.)
                .h(30.)
                .center_y()
                .child(text(label).font(style(13., 500.)).color(p.ink))
                .on_press(move |s: &mut Launcher, tx: &mut Tx| send(s, tx, action)),
        );
    }
    col()
        .key("palette")
        .w_full()
        .h_full()
        .radius(15.)
        .clip_rounded(15.)
        .fill(p.composer)
        .border(1., p.edge())
        .child(
            row()
                .w_full()
                .h(56.)
                .gap(12.)
                .px(20.)
                .center_y()
                .child(glyph(icon::SEARCH, 16., p.secondary()))
                .child(
                    text_input(&s.query, style(16., 400.))
                        .key("launch-query")
                        .label("Trellis")
                        .placeholder(l("Rechercher dans Trellis…", "Search Trellis…"), p.quiet())
                        .single_line()
                        .grow(1.)
                        .color(p.ink)
                        .on_edit(|s: &mut Launcher| &mut s.query)
                        .on_input_key(|s: &mut Launcher, e: &KeyEvent, tx: &mut Tx| {
                            if e.key == Key::Escape {
                                s.query.clear();
                                tx.close_window();
                                true
                            } else {
                                false
                            }
                        })
                        .on_submit(|s: &mut Launcher, tx: &mut Tx| send(s, tx, Action::Search)),
                ),
        )
        .child(el().w_full().h(1.).fill(p.edge()))
        .child(
            actions.child(el().grow(1.)).child(
                text("Trellis")
                    .font(style(12., 500.))
                    .color(p.quiet())
                    .mr(8.),
            ),
        )
}

pub fn run(main: App<State>) {
    if !enabled(crate::defaults::Defaults::app().as_ref()) {
        main.run();
        return;
    }
    rune::run_windows(move |_| {
        let panel = App::new(AppSpec::new(
            "Trellis Quick",
            (496., 104.),
            || unreachable!(),
            view,
        ))
        .windowless();
        let (handle, owner) = (panel.handle(), main.handle());
        let panel = panel
            .init(move || {
                let mut query = TextEdit::new("");
                query.focused = true;
                Launcher {
                    query,
                    panel: handle,
                    main: owner,
                }
            })
            .global_shortcut("alt+shift+space", |s, tx| {
                s.panel.place(
                    rune::DisplayTarget::Primary,
                    rune::OverlayPlacement::Edge {
                        edge: rune::ScreenEdge::Top,
                        margin: 150.,
                        align: rune::Align::Center,
                        inset: 0.,
                    },
                );
                s.panel.show();
                tx.focus("launch-query", false);
            })
            .on_focus(|_, focused, tx| {
                if !focused {
                    tx.close_window()
                }
            });
        let windows: Vec<rune::AnyWindowSpec> = vec![
            WindowSpec::from_app("trellis", main).into(),
            WindowSpec::from_app("quick", panel)
                .options(WindowOptions::launcher_panel())
                .into(),
        ];
        windows
    });
}

#[test]
fn beta12_quick_actions_keep_drafts_and_never_send() {
    let mut s = State::default();
    crate::scene_estampe(&mut s);
    let mut tx = Tx::default();
    route(&mut s, &mut tx, Action::Draft, "original".into());
    assert_eq!(s.draft.text, "original");
    route(&mut s, &mut tx, Action::Draft, "incoming".into());
    assert_eq!(s.draft.text, "original");
    assert_eq!(s.quick_find.as_ref().unwrap().text, "incoming");
    route(&mut s, &mut tx, Action::Activity, String::new());
    assert!(s.activity.open && s.quick_find.is_none() && s.active.is_none());
}
