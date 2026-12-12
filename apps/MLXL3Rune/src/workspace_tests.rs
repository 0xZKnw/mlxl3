//! Exercise the production view and callbacks with disposable Rune scenes.
use crate::{Page, State, scene_chat, scene_first_launch, scene_home};
use rune::{Env, Key, KeyEvent, Mods, Runtime};

fn window(scene: fn(&mut State), width: f32) -> Runtime<State> {
    let mut s = State::default();
    scene(&mut s);
    s.prefs.sidebar_width = crate::prefs::SidebarWidth::Wide;
    let mut ui = Runtime::new(s, crate::view::view, (width, 600.0), Env::default());
    ui.frame(0.0);
    ui
}

#[test]
fn home_and_chat_controls_fit_the_smallest_window() {
    for scene in [scene_home, scene_first_launch, scene_chat] {
        for width in [820.0, 1280.0] {
            let mut ui = window(scene, width);
            ui.update(|s, _| {
                if s.conversation().is_none() {
                    s.work_in_folder(Some(format!("/tmp/{}", "long-name".repeat(20))));
                }
            });
            ui.frame(0.1);
            let mut bottom = 0.0;
            for key in ["model", "composer", "send", "agent-folder"] {
                let ([x, y, w, h], _) = ui.presented(key).unwrap();
                assert!(
                    x >= 280.0 && x + w <= width && y >= bottom && y + h <= 600.0,
                    "{key} at {x}, {y}, {w} × {h}"
                );
                assert!(w >= 28.0 && h >= 28.0);
                bottom = y + h;
            }
            assert!(ui.presented("model").unwrap().0[2] >= 140.0);
            assert_eq!(
                ui.find("trellis-mark").is_some(),
                ui.state.conversation().is_none()
            );
            assert_eq!(
                ui.find("agent-studio").is_some(),
                ui.state.conversation().is_some()
            );
            let mut right = 0.0;
            for key in ["attach-files", "tools", "dictate", "send"] {
                let ([x, _, w, _], _) = ui.presented(key).unwrap();
                assert!(x >= right && x + w <= width, "{key}");
                right = x + w;
            }
        }
    }
}

#[test]
fn first_launch_keeps_typed_text_on_return_and_click() {
    let mut ui = window(scene_first_launch, 820.0);
    ui.click("composer");
    ui.key(KeyEvent {
        key: Key::Text("Review this".into()),
        mods: Mods::default(),
    });
    ui.frame(0.1);
    assert_eq!(ui.state.draft.text, "Review this");
    for action in ["return", "send", "setup-model", "model"] {
        if action == "return" {
            ui.key(KeyEvent {
                key: Key::Enter,
                mods: Mods::default(),
            });
        } else {
            ui.click(action);
        }
        ui.frame(0.2);
        assert!(ui.find("models-window").is_some(), "{action}");
        ui.click("models-back");
        ui.frame(0.3);
        assert_eq!(ui.state.page, Page::Agent);
        assert!(ui.state.ws.conversations.is_empty());
        assert_eq!(ui.state.draft.text, "Review this");
    }
}

#[test]
fn stats_expand_and_collapse_without_hiding_actions() {
    let mut ui = window(scene_chat, 1000.0);
    let reply = ui.state.conversation().unwrap().messages.last().unwrap();
    let key = format!("stats-{}", reply.id);
    let actions = format!("actions-{}", reply.id);
    let prefill = |ui: &Runtime<State>| {
        ui.elements()
            .iter()
            .any(|e| e.text.as_deref() == Some("prefill"))
    };
    assert!(!prefill(&ui));
    for (time, visible) in [(0.1, true), (0.2, false)] {
        ui.click(&key);
        assert_eq!(
            ui.state.expanded.contains(&key),
            visible,
            "click on {:?}",
            ui.presented(&key)
        );
        ui.frame(time);
        ui.settle_all();
        ui.frame(0.05);
        assert_eq!(prefill(&ui), visible);
        assert!(ui.find(&actions).is_some());
    }
    ui.click("new-chat");
    ui.frame(0.3);
    assert!(ui.find("welcome").is_some());
    assert!(
        ui.elements()
            .iter()
            .any(|e| e.focused && e.key.as_deref() == Some("composer"))
    );
}

#[test]
fn search_preserves_the_hidden_sidebar_and_downloads_open_the_popover() {
    let mut ui = window(scene_home, 1000.0);
    ui.click("toggle-sidebar");
    ui.frame(0.1);
    assert!(ui.find("search").is_none());
    let event = KeyEvent {
        key: Key::Command('k'),
        mods: Mods {
            cmd: true,
            ..Mods::default()
        },
    };
    ui.update(|s, tx| assert!(crate::on_key(s, &event, tx)));
    ui.frame(0.2);
    assert!(
        ui.elements()
            .iter()
            .any(|e| e.focused && e.key.as_deref() == Some("quick-query"))
    );
    assert!(!ui.state.sidebar);
    ui.update(|s, tx| assert!(crate::on_key(s, &event, tx)));
    ui.frame(0.25);
    assert!(ui.find("quick-query").is_none() && !ui.state.sidebar);
    ui.click("toggle-sidebar");
    ui.frame(0.27);
    ui.click("downloads");
    ui.frame(0.3);
    assert!(ui.find("downloads-popover").is_some());
}

#[test]
fn a_long_home_draft_with_files_keeps_send_and_folder_reachable() {
    let mut ui = window(crate::scene_home_draft, 820.0);
    assert!(ui.find("composer-attachments").is_some());
    for key in ["composer-viewport", "send", "agent-folder"] {
        let ([x, y, w, h], _) = ui.presented(key).unwrap();
        assert!(
            x >= 280.0 && x + w <= 820.0 && y >= 58.0 && y + h <= 600.0,
            "{key} at {x}, {y}, {w} × {h}"
        );
    }
    let [_, top, _, height] = ui.presented("composer-viewport").unwrap().0;
    assert!(top + height <= ui.presented("send").unwrap().0[1]);
    ui.update(|_, tx| tx.focus("composer", false));
    ui.frame(0.1);
    ui.key(KeyEvent {
        key: Key::Text("!".into()),
        mods: Mods::default(),
    });
    ui.frame(0.2);
    ui.settle_all();
    assert!(ui.state.draft.text.ends_with('!'));
    let field = ui
        .elements()
        .into_iter()
        .find(|e| e.key.as_deref() == Some("composer"))
        .unwrap();
    let [_, y, _, h] = field.caret.unwrap();
    assert!(
        y >= top && y + h <= top + height + 1.0,
        "caret at {y} + {h} outside {top} + {height}"
    );
}

#[test]
fn first_model_links_are_visible_and_open_details_without_downloading() {
    for width in [820.0, 1180.0] {
        let mut ui = window(crate::scene_recommendations, width);
        for i in 0..3 {
            let ([x, y, w, h], _) = ui.presented(&format!("first-model-{i}")).unwrap();
            assert!(x > 0. && x + w <= width && y >= 0. && y + h <= 600.);
        }
        ui.click("first-model-0");
        ui.frame(0.1);
        assert!(ui.state.lib.tab == crate::models::Tab::Hub);
        assert!(ui.state.lib_detail_op().is_some());
        assert!(!ui.state.lib.install.working());
    }
}

#[test]
fn local_search_opens_a_command_by_keyboard() {
    let mut ui = window(scene_home, 820.);
    ui.click("search");
    ui.key(KeyEvent {
        key: Key::Text(crate::i18n::l("Réglages", "Settings").into()),
        mods: Mods::default(),
    });
    ui.frame(0.1);
    assert!(ui.find("search-hit-0").is_some());
    ui.key(KeyEvent {
        key: Key::Enter,
        mods: Mods::default(),
    });
    ui.frame(0.2);
    assert_eq!(ui.state.page, Page::Settings);
    assert!(ui.state.search.text.is_empty());
}

#[test]
fn first_run_recommends_without_downloading_or_losing_the_draft() {
    for width in [820., 1180.] {
        let mut ui = window(scene_first_launch, width);
        ui.click("composer");
        ui.key(KeyEvent {
            key: Key::Text("Bonjour".into()),
            mods: Mods::default(),
        });
        ui.frame(0.1);
        let ([x, y, w, h], _) = ui.presented("starter-details").unwrap();
        assert!(x >= 280. && x + w <= width && y > 0. && y + h < 600.);
        ui.click("starter-details");
        ui.frame(0.2);
        assert!(ui.state.page == Page::Models && ui.state.lib.tab == crate::models::Tab::Hub);
        assert!(ui.state.lib_detail_op().is_some() && !ui.state.lib.install.working());
        assert_eq!(ui.state.draft.text, "Bonjour");
    }
    assert!(window(scene_home, 820.).find("starter-details").is_none());
}

#[test]
fn global_search_from_settings_supports_keyboard_and_cancel() {
    let mut ui = window(scene_home, 820.);
    ui.update(|s, tx| {
        s.page = Page::Settings;
        s.draft = rune::TextEdit::new("kept");
        crate::search::open(s, tx)
    });
    ui.frame(0.1);
    ui.click("quick-query");
    ui.key(KeyEvent {
        key: Key::Down,
        mods: Mods::default(),
    });
    ui.frame(0.2);
    assert_eq!(ui.state.search_index, 1);
    ui.click("quick-close");
    ui.frame(0.3);
    assert!(ui.state.page == Page::Settings && ui.state.quick_find.is_none());
    assert_eq!(ui.state.draft.text, "kept");
    ui.update(crate::search::open);
    ui.frame(0.4);
    ui.click("quick-query");
    ui.key(KeyEvent {
        key: Key::Down,
        mods: Mods::default(),
    });
    ui.key(KeyEvent {
        key: Key::Enter,
        mods: Mods::default(),
    });
    ui.frame(0.5);
    assert!(ui.state.page == Page::Models && ui.state.quick_find.is_none());
}
