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

#[test]
fn search_reveals_a_distant_message_and_preserves_the_composer() {
    for width in [820., 1180.] {
        let mut ui = window(crate::scene_long, width);
        ui.update(|s, tx| {
            let c = &mut s.ws.conversations[0];
            c.messages[12].content = "Décision pour le café de la gare".into();
            c.messages[31].content = "Deuxième décision".into();
            s.draft = rune::TextEdit::new("Ne pas perdre");
            crate::search::open(s, tx);
        });
        ui.frame(0.1);
        ui.click("quick-query");
        ui.key(KeyEvent {
            key: Key::Text("decision".into()),
            mods: Mods::default(),
        });
        ui.frame(0.2);
        assert!(ui.find("search-hit-1").is_some());
        ui.key(KeyEvent {
            key: Key::Down,
            mods: Mods::default(),
        });
        ui.key(KeyEvent {
            key: Key::Enter,
            mods: Mods::default(),
        });
        ui.frame(0.3);
        ui.frame(0.5);
        let target = &ui.state.ws.conversations[0].messages[31].id;
        assert_eq!(ui.state.match_message.as_ref(), Some(target));
        let ([_, y, _, height], _) = ui.presented("found-message").unwrap_or_else(|| {
            panic!(
                "missing {target}, visible {:?}",
                ui.elements()
                    .iter()
                    .filter_map(|e| e.key.as_ref())
                    .filter(|k| k.contains("msg-") || k.contains("actions-") || k.contains("rows-"))
                    .take(16)
                    .collect::<Vec<_>>()
            )
        });
        let ([_, top, _, h], _) = ui.presented("messages").unwrap();
        assert!(y + height > top && y < top + h, "{y} outside {top} + {h}");
        assert_eq!(ui.state.draft.text, "Ne pas perdre");
    }
}

#[test]
fn document_result_selects_the_second_occurrence() {
    let mut ui = window(scene_home, 820.);
    let body = format!("Café\n{}\nCAFE\u{301} final", "information\n".repeat(150));
    ui.update(|s,tx|{
        s.add_project("Dossier");
        let project=s.project.clone().unwrap();
        s.ws.extra.insert("documents".into(),serde_json::json!([{"id":"d","projectID":project,"fileName":"Notes.txt","originalPath":"","text":body}]));
        crate::search::open(s,tx);
        s.quick_find=Some(rune::TextEdit::new("cafe"));
    });
    ui.frame(0.1);
    ui.click("search-hit-1");
    ui.frame(0.2);
    assert!(ui.find("source-sheet").is_some());
    let r = ui.state.projects_page.search_mark.clone().unwrap();
    assert_eq!(&body[r], "CAFE\u{301}");
    assert!(ui.state.quick_find.is_none());
}

fn command(ui: &mut Runtime<State>, ch: char) {
    let event = KeyEvent {
        key: Key::Command(ch),
        mods: Mods {
            cmd: true,
            ..Mods::default()
        },
    };
    ui.update(|s, tx| assert!(crate::on_key(s, &event, tx)));
}

#[test]
fn beta9_new_task_leaves_search_and_preserves_the_previous_draft() {
    let mut ui = window(crate::scene_search, 820.);
    let id = ui.state.selected.clone().unwrap();
    ui.update(|s, _| s.draft = rune::TextEdit::new("not sent"));
    ui.click("new-chat");
    ui.frame(0.1);
    assert!(ui.state.search.text.is_empty());
    assert!(ui.find("search-results").is_none());
    assert!(ui.find("welcome").is_some());
    // Rune uses the virtual row key in the accessibility tree.
    let key = format!("task-{id}");
    let marker = crate::i18n::l("Brouillon", "Draft");
    let marked = |ui: &Runtime<State>| {
        ui.elements().iter().any(|e| {
            e.key.as_deref() == Some(key.as_str())
                && e.label.as_deref().is_some_and(|v| v.ends_with(marker))
        })
    };
    assert!(marked(&ui));
    ui.click(&key);
    ui.frame(0.3);
    assert!(!marked(&ui));
    assert_eq!(ui.state.draft.text, "not sent");
}

#[test]
fn beta9_mode_shortcuts_respect_generation() {
    let mut ui = window(crate::scene_streaming, 820.);
    assert!(ui.state.generating());
    command(&mut ui, '2');
    assert_eq!(ui.state.page, Page::Agent);
    assert!(ui.state.generating());
    let mut idle = window(scene_chat, 820.);
    command(&mut idle, '2');
    assert_eq!(idle.state.page, Page::Decision);
}

#[test]
fn beta9_new_task_leaves_images_so_settings_back_returns_to_agent() {
    let mut ui = window(scene_home, 820.);
    ui.update(|s, _| s.open_images());
    assert_eq!(ui.state.page, Page::Image);
    command(&mut ui, 'n');
    ui.frame(0.1);
    assert!(!ui.state.image.shown);
    assert_eq!(ui.state.base_page(), Page::Agent);
    assert!(ui.find("composer").is_some());
}

#[test]
fn beta9_home_resume_and_find_keep_position_project_and_text() {
    for width in [820., 1180.] {
        let mut ui = window(scene_home, width);
        let id = ui.state.ws.conversations[0].id.clone();
        ui.update(|s, _| {
            let mut unrelated = crate::store::Conversation::new("Other project");
            unrelated.project_id = Some("other".into());
            unrelated.updated_at = Some("2099-12-10T00:00:00Z".into());
            unrelated
                .messages
                .push(crate::store::Message::new("user", "elsewhere"));
            s.ws.conversations.push(unrelated);
        });
        ui.frame(0.1);
        let before = ui.presented("composer").unwrap().0;
        ui.click("composer");
        ui.key(KeyEvent {
            key: Key::Text("Draft".into()),
            mods: Mods::default(),
        });
        ui.frame(0.2);
        assert_eq!(before, ui.presented("composer").unwrap().0);
        ui.click("home-find");
        ui.frame(0.3);
        assert!(ui.find("quick-query").is_some());
        ui.click("quick-close");
        ui.frame(0.5);
        ui.settle_all();
        ui.frame(0.6);
        ui.click("resume-task");
        ui.frame(0.8);
        assert_eq!(ui.state.selected.as_ref(), Some(&id));
        ui.update(|s, _| s.new_chat());
        assert_eq!(ui.state.draft.text, "Draft");
    }
    assert!(
        window(scene_first_launch, 820.)
            .find("resume-task")
            .is_none()
    );
}

#[test]
fn beta9_compact_toolbar_keeps_controls_accessible() {
    for width in [820., 919., 920., 1000., 1280.] {
        let mut ui = window(scene_chat, width);
        assert_eq!(ui.find("toolbar.mtp").is_some(), width >= 920.);
        let [x, _, w, _] = ui.presented("workspace-title").unwrap().0;
        let [model, _, mw, _] = ui.presented("model").unwrap().0;
        assert!(x >= 280. && w > 0. && x + w <= model && mw >= 140. && model + mw <= width);
        ui.click("generation");
        ui.frame(0.2);
        assert!(ui.state.inspector);
        assert!(ui.find("mtp-tuning").is_some());
    }
}

#[test]
fn beta9_reduced_motion_removes_only_the_background_effect() {
    for (scene, key) in [
        (scene_home as fn(&mut State), "home-texture"),
        (crate::scene_aurora_ascii, "aurora"),
    ] {
        let mut ui = window(scene, 920.);
        if key == "home-texture" {
            ui.update(|s, _| s.set_style(crate::prefs::Style::Graphite));
        }
        ui.frame(0.1);
        assert!(ui.find(key).is_some());
        ui.set_system_reduced_motion(true);
        ui.frame(0.2);
        assert!(ui.find(key).is_none());
        assert!(ui.find("composer").is_some());
        ui.set_system_reduced_motion(false);
        ui.frame(0.3);
        assert!(ui.find(key).is_some());
    }
}

#[test]
fn beta9_default_is_neutral_in_both_themes() {
    let prefs = crate::prefs::Prefs::default();
    assert_eq!(prefs.accent, crate::prefs::Accent::Neutral);
    crate::view::set_appearance(&prefs);
    for dark in [true, false] {
        let p = crate::view::palette(dark, prefs.style.look());
        assert_eq!(p.signal(), p.accent());
        for c in [p.signal(), p.canvas, p.sidebar, p.composer, p.ink] {
            assert!(c.b <= c.r + 0.001 && c.g <= c.r + 0.001);
        }
    }
}

#[test]
fn beta9_command_palette_routes_to_tools_and_respects_availability() {
    for (query, page) in [
        (
            crate::i18n::l("Projets et profils", "Projects and profiles"),
            Page::Projects,
        ),
        ("decision", Page::Decision),
        (
            crate::i18n::l("Serveur local", "Local server"),
            Page::Server,
        ),
        (
            crate::i18n::l("Générer une image", "Generate an image"),
            Page::Image,
        ),
    ] {
        let mut ui = window(scene_home, 820.);
        ui.click("home-find");
        ui.frame(0.1);
        ui.key(KeyEvent {
            key: Key::Text(query.into()),
            mods: Mods::default(),
        });
        ui.frame(0.2);
        ui.key(KeyEvent {
            key: Key::Enter,
            mods: Mods::default(),
        });
        ui.frame(0.3);
        assert_eq!(ui.state.page, page, "{query}");
        assert!(ui.state.quick_find.is_none());
    }
    let mut ui = window(scene_home, 820.);
    ui.update(|s, tx| {
        s.image.supported = false;
        crate::search::open(s, tx);
        s.quick_find = Some(rune::TextEdit::new(crate::i18n::l(
            "Générer une image",
            "Generate an image",
        )));
    });
    ui.frame(0.1);
    assert!(ui.find("search-hit-0").is_none());
}

#[test]
fn beta9_both_aurora_styles_can_be_disabled_live() {
    let mut ui = window(crate::scene_aurora, 1180.);
    assert!(ui.find("aurora").is_some());
    ui.set_system_reduced_motion(true);
    ui.frame(0.1);
    assert!(ui.find("aurora").is_none());
    ui.update(|s, _| s.set_style(crate::prefs::Style::AuroraAscii));
    ui.frame(0.2);
    assert!(ui.find("aurora").is_none());
    ui.set_system_reduced_motion(false);
    ui.frame(0.3);
    assert!(ui.find("aurora").is_some());
}

#[test]
fn estampe_rail_search_resume_and_reduce_motion() {
    for width in [820., 960., 1180., 1440.] {
        let mut ui = window(crate::scene_estampe, width);
        assert!(ui.find("rail").is_some() && ui.find("sidebar").is_none());
        assert!(ui.find("estampe-lake").is_some());
        ui.set_system_reduced_motion(true);
        ui.frame(0.1);
        assert!(ui.find("estampe-still").is_some() && ui.find("estampe-lake").is_none());
        ui.set_system_reduced_motion(false);
        ui.frame(0.2);
        ui.click("home-find");
        ui.frame(0.3);
        assert!(ui.find("quick-query").is_some());
        ui.click("quick-close");
        ui.frame(0.4);
        ui.settle_all();
        ui.frame(0.5);
        ui.click("composer");
        ui.key(KeyEvent {
            key: Key::Text("Draft".into()),
            mods: Mods::default(),
        });
        ui.frame(0.6);
        let id = ui.state.latest_task(true).unwrap().id.clone();
        ui.click("resume-task");
        ui.frame(0.7);
        assert_eq!(ui.state.selected.as_ref(), Some(&id));
        assert!(ui.find("estampe-lake").is_none());
        ui.click("new-chat");
        ui.frame(0.8);
        assert_eq!(ui.state.draft.text, "Draft");
        ui.click("toggle-sidebar");
        ui.frame(0.9);
        ui.settle_all();
        ui.frame(1.);
        assert!(ui.find("sidebar").is_some() && ui.find("rail").is_none());
        ui.click("toggle-sidebar");
        ui.frame(1.1);
        assert!(ui.find("rail").is_some());
    }
}

#[test]
fn nano_chat_menus_show_mcp_unavailable_without_changing_preferences() {
    for (scene, key, width) in [
        (scene_chat as fn(&mut State), "tools", 1280.),
        (crate::scene_estampe, "home-mode", 820.),
    ] {
        let mut ui = window(scene, width);
        ui.update(|s, _| s.prefs.mcp = true);
        for (family, available, t) in [("mistral_large5", false, 0.), ("qwen4_moe", true, 1.)] {
            ui.update(|s, _| {
                s.models[0].model_type = family.into();
            });
            ui.frame(t + 0.1);
            ui.click(key);
            ui.frame(t + 0.2);
            let item = ui
                .popup_menu()
                .unwrap()
                .entries()
                .iter()
                .find_map(|e| match e {
                    rune::PopupEntry::Item(i) if i.id() == "mcp" => Some(i),
                    _ => None,
                })
                .unwrap();
            assert_eq!(item.is_enabled(), available);
            assert_eq!(item.is_checked(), available);
            ui.resolve_popup(None).unwrap();
            ui.frame(t + 0.3);
            assert!(ui.state.prefs.mcp);
        }
    }
}

#[test]
fn estampe_native_menus_and_project_routing() {
    let mut ui = window(crate::scene_estampe, 960.);
    let id = ui.state.latest_task(true).unwrap().id.clone();
    ui.click("rail-history");
    ui.frame(0.1);
    ui.resolve_popup(Some(&format!("task:{id}"))).unwrap();
    ui.frame(0.2);
    assert_eq!(ui.state.selected.as_ref(), Some(&id));
    ui.click("new-chat");
    ui.frame(0.3);
    ui.click("home-mode");
    ui.frame(0.4);
    ui.resolve_popup(None).unwrap();
    ui.frame(0.5);
    assert!(ui.state.on_home());
    ui.click("home-mode");
    ui.frame(0.6);
    ui.resolve_popup(Some("decision")).unwrap();
    ui.frame(0.7);
    assert_eq!(ui.state.page, Page::Decision);
    assert!(ui.find("estampe-lake").is_none());
    let mut ui = window(crate::scene_estampe, 820.);
    ui.click("rail-projects");
    ui.frame(0.1);
    assert_eq!(ui.state.page, Page::Projects);
}

#[test]
fn estampe_controls_fit_with_sidebar_and_long_folder() {
    for scene in [
        crate::scene_estampe,
        crate::scene_estampe_first,
        crate::scene_estampe_light,
        crate::scene_home_draft,
    ] {
        let mut ui = window(scene, 820.);
        for open in [true, false] {
            ui.update(|s, _| {
                s.set_style(crate::prefs::Style::Estampe);
                s.sidebar = open;
                s.work_in_folder(Some(format!("/tmp/{}", "VeryLongFolder".repeat(25))));
            });
            ui.frame(if open { 0.1 } else { 0.3 });
            ui.settle_all();
            ui.frame(if open { 0.2 } else { 0.4 });
            let [card, top, w, h] = ui.presented("composer-card").unwrap().0;
            assert!(card >= if open { 280. } else { 56. });
            assert!(card + w <= 820. && top >= 42. && top + h <= 600.);
            let mut end = card;
            for key in [
                "attach-files",
                "agent-folder",
                "home-mode",
                "dictate",
                "send",
            ] {
                let [x, y, width, height] = ui.presented(key).unwrap().0;
                assert!(
                    x >= end
                        && x + width <= card + w + 0.1
                        && y >= top
                        && y + height <= top + h + 0.1
                        && width >= 28.,
                    "{key} at {x},{y} {width}×{height} in {card}..{} after {end}",
                    card + w
                );
                end = x + width;
            }
        }
    }
}

#[test]
fn estampe_switches_in_appearance_without_losing_graphite() {
    let mut ui = window(crate::scene_settings_appearance, 820.);
    for (n, chosen) in [
        (4, crate::prefs::Style::Estampe),
        (0, crate::prefs::Style::Graphite),
    ] {
        ui.click(&format!("style-{n}"));
        ui.frame(if n == 4 { 0.1 } else { 0.2 });
        assert_eq!(ui.state.prefs.style, chosen);
        assert_eq!(ui.state.sidebar, n == 0);
    }
}

#[test]
fn estampe_window_buttons_clear_the_rail_divider() {
    for width in [820., 1505.] {
        let mut ui = window(crate::scene_estampe, width);
        for in_chat in [false, true] {
            if in_chat {
                ui.click("resume-task");
                ui.frame(0.1);
                ui.settle_all();
                ui.frame(0.2);
                assert!(ui.state.conversation().is_some());
            }
            let [x, y, w, h] = ui.presented("rail-divider").unwrap().0;
            let [left, top, _, height] = ui.presented("toolbar").unwrap().0;
            let [title_x, ..] = ui.presented("workspace-title").unwrap().0;
            // Keep the 80 × 32 pt native title-bar area clear, including the zoom button.
            assert!(y >= 32., "divider starts at {y} in the window controls");
            assert!(title_x >= 80.);
            assert_eq!((x, w), (56., 1.));
            assert_eq!((x + w, y), (left, top + height));
            assert_eq!(y + h, 600.);
        }
        ui.click("toggle-sidebar");
        ui.frame(0.3);
        assert!(ui.find("rail-divider").is_none());
    }
}

#[test]
fn beta12_agent_activity_and_plan_fit_and_return_to_the_draft() {
    for width in [820., 1180., 1505.] {
        let mut ui = window(crate::scene_estampe, width);
        ui.click("home-mode");
        ui.frame(0.1);
        ui.resolve_popup(Some("plan")).unwrap();
        ui.frame(0.2);
        assert!(ui.state.plan_selected());
        ui.click("activity-open");
        ui.frame(0.3);
        ui.settle_all();
        ui.frame(0.5);
        for key in ["activity-close", "activity-copy", "activity-notify"] {
            let [x, y, w, h] = ui.presented(key).unwrap().0;
            assert!(
                x >= 0. && y >= 0. && x + w <= width && y + h <= 600.,
                "{key} {x} {y} {w} {h}"
            );
        }
        ui.click("activity-close");
        ui.frame(0.7);
        assert!(!ui.state.activity.open && ui.state.plan_selected());
    }
}

#[test]
fn memory_pressure_stays_in_activity_without_moving_the_chat() {
    let shortcut = KeyEvent {
        key: Key::Command('j'),
        mods: Mods {
            cmd: true,
            shift: true,
            ..Mods::default()
        },
    };
    for (scene, content) in [
        (crate::scene_estampe as fn(&mut State), "trellis-mark"),
        (scene_chat, "messages"),
    ] {
        for width in [820., 1180.] {
            let mut ui = window(scene, width);
            assert!(ui.state.ready_info().is_some());
            let before = ui.presented(content).unwrap().0;
            ui.update(|s, _| s.activity.pressure = true);
            ui.frame(0.1);
            ui.settle_all();
            ui.frame(0.3);
            assert!(ui.find("memory-activity").is_none());
            assert_eq!(ui.presented(content).unwrap().0, before);
            ui.update(|s, tx| assert!(crate::on_key(s, &shortcut, tx)));
            ui.frame(0.4);
            ui.settle_all();
            ui.frame(0.6);
            assert!(ui.state.activity.open);
            let tree = ui.accessibility_json().to_string();
            assert!(tree.contains("High pressure") || tree.contains("Pression élevée"));
        }
    }
}

#[test]
fn beta12_activity_resumes_a_partial_download() {
    let mut ui = window(crate::scene_estampe, 820.);
    ui.update(|s, _| {
        s.activity.pressure = true;
        s.lib.pending = vec![crate::models::PendingDownload {
            id: "p".into(),
            repo: "owner/example".into(),
            size_bytes: 100,
            retained_bytes: 33,
        }];
    });
    ui.frame(0.1);
    ui.click("activity-open");
    ui.frame(0.2);
    ui.settle_all();
    ui.frame(0.4);
    ui.click("activity-resume-p");
    ui.frame(0.6);
    assert_eq!(ui.state.lib.downloading.as_deref(), Some("owner/example"));
    assert!(ui.find("activity-pause").is_some());
}

#[test]
fn beta12_project_notes_follow_project_switches() {
    let mut ui = window(crate::scene_projects, 1180.);
    let first = ui.state.project.clone().unwrap();
    ui.update(|s, _| {
        s.projects_page.notes = crate::TextEdit::new("One project only");
        s.sync_project_fields();
        assert_eq!(
            s.current_project().unwrap()["trellisNotes"],
            "One project only"
        );
        s.project = Some(s.project_objects()[1]["id"].as_str().unwrap().into());
        s.sync_project_fields();
        assert!(s.projects_page.notes.text.is_empty());
        s.project = Some(first);
        s.sync_project_fields();
        assert_eq!(s.projects_page.notes.text, "One project only");
    });
}

#[test]
fn beta12_interrupted_and_regenerated_plans_stay_tool_free() {
    let mut s = State::default();
    scene_chat(&mut s);
    let id = s.selected.clone().unwrap();
    let c = s.conversation_mut(&id).unwrap();
    c.messages.truncate(2);
    c.messages[0]
        .extra
        .insert("trellisPlan".into(), true.into());
    c.messages[1]
        .extra
        .insert("interrupted".into(), true.into());
    let reply = c.messages[1].id.clone();
    s.resume_interrupted(&reply);
    assert!(s.plan_selected() && !s.draft.text.is_empty());
    s.new_task_in(None);
    assert!(!s.plan_selected());
    assert!(!s.store_drafts());
    s.attach.plans.clear();
    s.restore_drafts();
    s.select(id);
    assert!(s.plan_selected() && !s.draft.text.is_empty());
    s.set_plan(false);
    s.engine = crate::EngineState::Loading("m".into());
    s.regenerate(&reply, &mut rune::Tx::default());
    let a = &s.active.clone().unwrap();
    assert!(s.planning(a));
    assert_eq!(
        s.generate_request(a)["allowed_tools"],
        serde_json::json!([])
    );
}

#[test]
fn beta12_large_project_keyboard_search_finds_the_last_task() {
    let mut ui = window(crate::scene_projects, 820.);
    ui.update(|s, tx| {
        let doc = s.ws.extra["documents"][0].clone();
        s.ws.extra.insert(
            "documents".into(),
            serde_json::Value::Array(
                (0..100)
                    .map(|i| {
                        let mut d = doc.clone();
                        d["id"] = crate::store::uuid().into();
                        d["fileName"] = format!("chapitre-{i}.md").into();
                        d
                    })
                    .collect(),
            ),
        );
        s.ws.conversations = (0..500)
            .map(|i| {
                let mut c = crate::store::Conversation::new(format!("Étude {i}"));
                c.project_id = s.project.clone();
                c.messages = (0..10)
                    .map(|j| {
                        crate::store::Message::new(
                            if j % 2 == 0 { "user" } else { "assistant" },
                            format!("Analyse des données de terrain, série {i}, station {j}."),
                        )
                    })
                    .collect();
                c
            })
            .collect();
        s.ws.conversations[499].messages[9]
            .content
            .push_str(" Échantillon-zèbre");
        s.select(s.ws.conversations[0].id.clone());
        s.draft = rune::TextEdit::new("Retour au projet");
        crate::search::open(s, tx);
    });
    let first = ui.state.ws.conversations[0].id.clone();
    let target = ui.state.ws.conversations[499].messages[9].id.clone();
    ui.frame(0.1);
    ui.click("quick-query");
    ui.key(KeyEvent {
        key: Key::Text("echantillon-zebre".into()),
        mods: Mods::default(),
    });
    ui.frame(0.2);
    assert!(ui.find("search-hit-0").is_some() && ui.find("search-hit-1").is_none());
    ui.key(KeyEvent {
        key: Key::Enter,
        mods: Mods::default(),
    });
    ui.frame(0.3);
    ui.frame(0.5);
    assert_eq!(ui.state.match_message.as_ref(), Some(&target));
    assert!(ui.presented("found-message").is_some());
    ui.update(|s, _| s.select(first));
    assert_eq!(ui.state.draft.text, "Retour au projet");
}

#[test]
fn summary_handoff_is_reviewed_and_preserves_history() {
    let mut ui = window(scene_chat, 820.);
    ui.update(|s, _| {
        let model = s.ws.model.clone().unwrap();
        let c = s.conversation_mut(&s.selected.clone().unwrap()).unwrap();
        c.messages.last_mut().unwrap().stats = None;
        c.context_usage = Some(crate::store::ContextUsage {
            model,
            used: 29000,
            limit: 32768,
        });
    });
    ui.frame(0.1);
    let before = ui.state.ws.conversations.len();
    assert_eq!(ui.state.context_action(), Some(false));
    ui.click("context-summary");
    ui.frame(0.2);
    assert_eq!(ui.state.draft.text, State::summary_request());
    assert!(ui.state.plan_selected());
    assert!(!ui.state.generating());
    ui.update(|s, _| {
        s.draft = Default::default();
        let c = s.conversation_mut(&s.selected.clone().unwrap()).unwrap();
        let q = c.messages.iter_mut().rev().nth(1).unwrap();
        q.extra.insert("trellisPlan".into(), true.into());
        q.extra.insert("summaryRequest".into(), true.into());
        c.messages.last_mut().unwrap().content = "Confirmed decisions".into();
    });
    ui.frame(0.3);
    assert_eq!(ui.state.context_action(), Some(true));
    ui.click("context-summary");
    ui.frame(0.4);
    assert!(ui.state.selected.is_none());
    assert!(ui.state.plan_selected());
    assert_eq!(ui.state.ws.conversations.len(), before);
    assert_eq!(ui.state.draft.text, "Confirmed decisions");
}
