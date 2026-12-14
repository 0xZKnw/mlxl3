//! The app's menus (`MLXL3StudioApp.commands`), its menu bar icon (`AppDelegate` +
//! `MenuBarPanel`, as a native menu: Rune has no popover window) and the clean-up at quit
//! (`applicationWillTerminate`).

use rune::{MenuItem, Shortcut, Tx};

use crate::i18n::l;
use crate::store::Conversation;
use crate::{EngineState, Page, State};

/// `deletedConversation`: the last deleted conversation, its attachments draft, and the empty
/// conversation that replaced it when it was the last one.
#[derive(Clone, Debug, PartialEq)]
pub struct Deleted {
    pub plan: bool,
    pub conversation: Conversation,
    pub text: String,
    pub attachments: Vec<crate::attachment::ChatAttachment>,
    pub replacement: Option<String>,
}

/// `StudioMode.navigation(unified: true)`, in ⌘-number order.
pub const MODES: [Page; 4] = [Page::Agent, Page::Decision, Page::Server, Page::Lab];

pub fn mode_title(page: Page) -> &'static str {
    match page {
        Page::Agent => "Agent",
        Page::Decision => "Decision",
        Page::Server => "Server",
        _ => "Lab",
    }
}

impl State {
    /// `canOpenLab`.
    pub fn can_open_lab(&self) -> bool {
        !self.generating()
            && !self.serve.transition()
            && !self.image.shown
            && !matches!(
                self.page,
                Page::Settings | Page::Models | Page::Projects | Page::Mcp
            )
            && self.studio.is_none()
    }

    /// `selectMode` from the View menu: Lab needs `canOpenLab`, the others no generation.
    pub fn select_mode(&mut self, page: Page) {
        if page == Page::Lab {
            if self.can_open_lab() {
                self.lab_open()
            }
            return;
        }
        if self.generating() || self.page == Page::Image {
            return;
        }
        self.page = page;
    }

    /// `undoDeleteConversation`: back at the top and selected; an untouched replacement goes.
    pub fn undo_delete_conversation(&mut self) {
        if self.generating() || self.server_holds_model() || self.serve.transition() {
            return;
        }
        let Some(deleted) = self.deleted.clone() else {
            return;
        };
        let mut restored = deleted.conversation;
        if self.ws.conversations.iter().any(|c| c.id == restored.id) {
            return;
        }
        if let Some(project) = &restored.project_id
            && !self.projects().iter().any(|(id, _)| id == project)
        {
            restored.project_id = None
        }
        let discard = deleted
            .replacement
            .as_ref()
            .and_then(|id| self.ws.conversations.iter().find(|c| &c.id == id))
            .is_some_and(|c| {
                c.agent != Some(true)
                    && c.messages.is_empty()
                    && c.pinned != Some(true)
                    && c.project_id == restored.project_id
                    && self.draft_text(&c.id).is_empty()
                    && self.attach.drafts.get(&c.id).is_none_or(|d| d.is_empty())
            });
        if !deleted.attachments.is_empty() {
            self.attach
                .drafts
                .insert(restored.id.clone(), deleted.attachments);
        }
        if deleted.plan {
            self.attach.plans.insert(restored.id.clone());
        }
        if !deleted.text.is_empty() {
            self.attach.texts.insert(restored.id.clone(), deleted.text);
        }
        let id = restored.id.clone();
        self.ws.conversations.insert(0, restored);
        self.select(id);
        if discard && let Some(r) = &deleted.replacement {
            self.ws.conversations.retain(|c| &c.id != r);
            self.attach.plans.remove(r);
            self.attach.texts.remove(r);
            self.clear_attachment_draft(r);
        }
        self.deleted = None;
        self.touch();
    }

    /// `applicationWillTerminate`: downloads and generations stop, the history is saved.
    pub fn will_terminate(&mut self) {
        if self.image.running {
            self.image_cancel()
        }
        self.image_cancel_download();
        self.hub_pause();
        self.sync_preferences();
        self.save_now();
        // `stopServices`.
        self.cancel_chat_file_import();
        if self.lab.compare.running {
            self.compare_cancel()
        }
        if self.quant.converting {
            self.quantize_cancel()
        }
        self.serve.server.stop();
        self.stop_pi_agent();
        if let Some(b) = self.bridge.take() {
            b.stop();
        }
    }

    // MARK: menu bar

    /// The menu bar panel's rows: engine state, active model, the last speeds, memory.
    pub fn menu_bar_rows(&self) -> Vec<String> {
        let state = match &self.engine {
            EngineState::Idle => l("Modèle éjecté", "Model unloaded").to_string(),
            EngineState::Loading(m) => {
                let m = self.model_label(m);
                crate::i18n::ls(format!("Chargement de {m}…"), format!("Loading {m}…"))
            }
            EngineState::Ready { .. } if self.generating() => {
                l("Génération…", "Generating…").to_string()
            }
            EngineState::Ready { .. } => l("Prêt", "Ready").to_string(),
            EngineState::Failed(_) => l("Indisponible", "Unavailable").to_string(),
        };
        let model = match &self.engine {
            EngineState::Ready { model, .. } | EngineState::Loading(model) => {
                Some(self.model_label(model))
            }
            _ => None,
        }
        .unwrap_or_else(|| l("Aucun modèle chargé", "No model loaded").into());
        let stats = self.latest_generation_stats();
        let f = |k: &str| {
            stats
                .as_ref()
                .and_then(|s| s.get(k))
                .and_then(serde_json::Value::as_f64)
        };
        let metric = |v: Option<String>| v.unwrap_or_else(|| "—".into());
        let speeds = format!(
            "Decode {} tok/s · Prefill {} tok/s · TTFT {} ms",
            metric(f("decode_tps").map(|v| format!("{v:.1}"))),
            metric(f("prefill_tps").map(|v| format!("{v:.1}"))),
            metric(f("ttft_seconds").map(|v| format!("{:.0}", v * 1000.0)))
        );
        let memory = |b: Option<u64>| {
            b.map(|b| format!("{:.2} {}", b as f64 / 1e9, l("Go", "GB")))
                .unwrap_or_else(|| "—".into())
        };
        let engine = self
            .bridge
            .as_ref()
            .map(|b| crate::context::footprint(b.pid()))
            .unwrap_or(Some(0));
        let interface = crate::context::footprint(std::process::id());
        let total = engine.zip(interface).map(|(a, b)| a + b);
        vec![
            state,
            crate::i18n::ls(
                format!("Modèle actif : {model}"),
                format!("Active model: {model}"),
            ),
            speeds,
            crate::i18n::ls(
                format!(
                    "Mémoire de l’app : {} (moteur {} · UI {})",
                    memory(total),
                    memory(engine),
                    memory(interface)
                ),
                format!(
                    "App memory: {} (engine {} · UI {})",
                    memory(total),
                    memory(engine),
                    memory(interface)
                ),
            ),
        ]
    }

    /// `latestGenerationStats`: the open conversation's last stats, for the loaded model only.
    pub fn latest_generation_stats(&self) -> Option<serde_json::Value> {
        let c = self.conversation()?;
        let EngineState::Ready { model, .. } = &self.engine else {
            return None;
        };
        if c.context_usage.as_ref().map(|u| &u.model) != Some(model) {
            return None;
        }
        c.messages.iter().rev().find_map(|m| m.stats.clone())
    }

    /// `canEject`.
    pub fn can_eject(&self) -> bool {
        matches!(
            self.engine,
            EngineState::Loading(_) | EngineState::Ready { .. }
        )
    }

    /// The tray's menu, rebuilt when a row changes.
    pub fn tray_menu(&self) -> Vec<rune::TrayItem> {
        let mut items: Vec<rune::TrayItem> = self
            .menu_bar_rows()
            .into_iter()
            .enumerate()
            .map(|(i, row)| rune::TrayItem::action(format!("info-{i}"), row).enabled(false))
            .collect();
        items.push(rune::TrayItem::Separator);
        items.push(rune::TrayItem::action("open", l("Ouvrir", "Open")));
        items.push(
            rune::TrayItem::action("unload", l("Décharger", "Unload")).enabled(self.can_eject()),
        );
        items.push(rune::TrayItem::Separator);
        items.push(rune::TrayItem::action(
            "quit",
            l("Quitter Trellis", "Quit Trellis"),
        ));
        items
    }

    /// A tray item was picked (`Event::Tray`).
    pub fn tray_receive(&mut self, id: &str) {
        match id {
            "open" => crate::macos::activate_app(),
            "unload" => {
                if self.can_eject() {
                    self.eject()
                }
            }
            "quit" => self.quit_requested = true,
            _ => {}
        }
    }

    /// Creates the status item once (main thread) and keeps its menu current.
    pub fn tray_sync(&mut self) {
        if self.accel.dry_run || cfg!(test) {
            return;
        }
        if self.tray.is_none() {
            let Some(inbox) = self.inbox.clone() else {
                return;
            };
            let icon = rune::TrayIcon::from_png_resized(
                include_bytes!("../../../apps/MLXL3Studio/Resources/LogoDark.png"),
                44,
            )
            .map(|i| i.point_size(22.0, 22.0).template(true));
            let Ok(icon) = icon else { return };
            let spec = rune::TraySpec::new("io.mlxl3.desktop.status", "Trellis Desktop", icon)
                .tooltip("Trellis Desktop")
                .menu(self.tray_menu())
                .menu_on_primary_click(true);
            match rune::Tray::new(spec, move |event| {
                if let rune::TrayEvent::Menu(id) = event {
                    inbox.push(crate::engine::Event::Tray(id))
                }
            }) {
                Ok(tray) => {
                    self.tray = Some(tray);
                    self.tray_rows = self.menu_bar_rows();
                }
                Err(_) => self.tray_failed = true,
            }
            return;
        }
        let rows = self.menu_bar_rows();
        if rows != self.tray_rows || self.tray_can_eject != self.can_eject() {
            self.tray_can_eject = self.can_eject();
            if let Some(t) = &self.tray {
                t.set_menu(self.tray_menu())
            }
            self.tray_rows = rows;
        }
    }
}

/// `MLXL3StudioApp.commands`: File (new, restore), Settings…, the View menu's modes, Window's
/// « Générer une image ».
pub fn items() -> Vec<MenuItem<State>> {
    let key = |s: &str| s.parse::<Shortcut>().ok();
    let mut items = vec![
        MenuItem::new(
            l("Nouvelle conversation", "New conversation"),
            |s: &mut State, tx: &mut Tx| {
                s.new_chat();
                tx.focus("composer", false)
            },
        )
        .id("new-conversation")
        .menu("File"),
        MenuItem::new(
            l(
                "Rétablir la conversation supprimée",
                "Restore deleted conversation",
            ),
            |s: &mut State, _: &mut Tx| s.undo_delete_conversation(),
        )
        .id("restore-conversation")
        .menu("File")
        .after("new-conversation"),
        MenuItem::new(
            l("Réglages…", "Settings…"),
            |s: &mut State, _: &mut Tx| s.page = Page::Settings,
        )
        .id("settings"),
    ];
    if let Some(k) = key("mod+n") {
        items[0] = items[0].clone().key_equivalent(k)
    }
    if let Some(k) = key("mod+,") {
        items[2] = items[2].clone().key_equivalent(k)
    }
    for (i, page) in MODES.into_iter().enumerate() {
        let mut item = MenuItem::with_action(mode_title(page), move |s: &mut State, _: &mut Tx| {
            s.select_mode(page)
        })
        .id(format!("mode-{i}"))
        .menu("View");
        if let Some(k) = key(&format!("mod+{}", i + 1)) {
            item = item.key_equivalent(k)
        }
        items.push(item);
    }
    if crate::image::hardware().0 {
        items.push(
            MenuItem::new(
                l("Générer une image", "Generate an image"),
                |s: &mut State, _: &mut Tx| {
                    if !(s.lab.compare.running
                        || matches!(
                            s.page,
                            Page::Settings | Page::Models | Page::Mcp | Page::Projects
                        )
                        || s.studio.is_some())
                    {
                        s.open_images()
                    }
                },
            )
            .id("generate-image")
            .menu("Window"),
        );
    }
    items
}

#[cfg(test)]
#[path = "menus_tests.rs"]
mod tests;
