//! The MCP page (`MCPManagerView.swift`) and the connection state the settings card, the
//! composer menu and the inspector show (`StudioModel`'s `mcp*`): the user's servers edited one
//! at a time, the engine's `set_mcp` / `mcp_status`, and « Tester les connexions »
//! (`mlxl3 mcp check --json`, 30 s at most).

use std::collections::BTreeMap;
use std::path::PathBuf;

use rune::tok::TextStyle;
use rune::{El, Family, ScrollSpec, TextEdit, col, el, row, text, text_input};
use serde_json::{Map, Value};

use crate::engine::CommandHandle;
use crate::i18n::{l, ls};
use crate::mcp::{self, Tool};
use crate::models_view::{Notice, notice};
use crate::view::{Palette, glyph, row_button, style};
use crate::{EngineState, Page, State};

pub const CHECK_SECONDS: f64 = 30.0;

mod icon {
    pub const SERVER: char = '\u{EB50}';
    pub const PLUS: char = '\u{EA60}';
    pub const BACK: char = '\u{EAB5}';
    pub const DOWN: char = '\u{EAB4}';
    pub const RIGHT: char = '\u{EAB6}';
    pub const LOCK: char = '\u{EA75}';
}
const NEW_SERVER: &str = "{\n  \"url\": \"\",\n  \"enabled\": true\n}";

/// What the form's fields last agreed on with the JSON (see [`sync`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fields {
    pub url: String,
    pub command: String,
    pub args: String,
    pub config: String,
}

pub struct Mcp {
    pub servers: i64,
    pub tools: i64,
    pub errors: BTreeMap<String, String>,
    pub catalog: Vec<Tool>,
    pub updating: bool,
    pub update_id: Option<String>,
    // The page.
    pub names: Vec<String>,
    pub selected: String,
    pub name: TextEdit,
    pub config: TextEdit,
    pub url: TextEdit,
    pub command: TextEdit,
    pub args: TextEdit,
    pub synced: Fields,
    pub advanced: bool,
    pub error: Option<String>,
    pub checking: Option<(CommandHandle, f64)>,
    /// Scenes and tests: their own `mcp.json`, never the user's.
    pub path: Option<PathBuf>,
}

impl Default for Mcp {
    fn default() -> Self {
        Mcp {
            servers: 0,
            tools: 0,
            errors: BTreeMap::new(),
            catalog: vec![],
            updating: false,
            update_id: None,
            names: vec![],
            selected: String::new(),
            name: TextEdit::new(""),
            config: TextEdit::new(NEW_SERVER),
            url: TextEdit::new(""),
            command: TextEdit::new(""),
            args: TextEdit::new(""),
            synced: Fields {
                config: NEW_SERVER.into(),
                ..Default::default()
            },
            advanced: false,
            error: None,
            checking: None,
            path: None,
        }
    }
}

fn object(config: &str) -> Option<Map<String, Value>> {
    match serde_json::from_str(config) {
        Ok(Value::Object(o)) => Some(o),
        _ => None,
    }
}
fn written(o: Map<String, Value>) -> String {
    crate::tool_call::foundation_pretty(&Value::Object(o))
}

/// The form's fields as the JSON gives them (`stringField`, the arguments joined by lines).
pub fn fields_of(config: &str) -> Fields {
    let o = object(config).unwrap_or_default();
    let s = |k: &str| o.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let args = o
        .get("args")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    Fields {
        url: s("url"),
        command: s("command"),
        args,
        config: config.into(),
    }
}

/// One edit, wherever it was made: a field the user changed writes the JSON (`setObject`), a
/// JSON the user changed refreshes the fields. Returns the fields and JSON to show.
pub fn sync(last: &Fields, now: &Fields) -> Fields {
    if now.config != last.config {
        return fields_of(&now.config);
    }
    let mut o = object(&now.config).unwrap_or_default();
    let mut changed = false;
    if now.url != last.url {
        o.insert("url".into(), Value::String(now.url.clone()));
        changed = true
    }
    if now.command != last.command {
        o.insert("command".into(), Value::String(now.command.clone()));
        changed = true
    }
    if now.args != last.args {
        let args: Vec<Value> = if now.args.is_empty() {
            vec![]
        } else {
            now.args
                .split('\n')
                .map(|a| Value::String(a.into()))
                .collect()
        };
        o.insert("args".into(), Value::Array(args));
        changed = true;
    }
    if !changed {
        return now.clone();
    }
    let config = written(o);
    Fields {
        config,
        ..now.clone()
    }
}

/// The transport switch: HTTPS keeps a URL, a local process a command and its arguments.
pub fn with_transport(config: &str, remote: bool) -> String {
    let mut o = object(config).unwrap_or_default();
    if remote {
        o.remove("command");
        o.remove("args");
        o.insert("url".into(), Value::String(String::new()));
    } else {
        o.remove("url");
        o.insert("command".into(), Value::String(String::new()));
        o.insert("args".into(), Value::Array(vec![]));
    }
    written(o)
}

pub fn with_enabled(config: &str, enabled: bool) -> String {
    let mut o = object(config).unwrap_or_default();
    o.insert("enabled".into(), Value::Bool(enabled));
    written(o)
}

/// `mcp check --json`'s answer: the catalogue and the errors as the page lists them.
pub fn check_answer(bytes: &[u8]) -> Result<(Vec<Tool>, String), String> {
    let v: Value = serde_json::from_slice(bytes)
        .map_err(|_| l("Réponse invalide du moteur.", "Invalid engine response.").to_string())?;
    let (Some(tools), Some(errors)) = (
        v.get("tools").filter(|t| t.is_array()),
        v.get("errors").and_then(Value::as_object),
    ) else {
        return Err(l("Réponse invalide du moteur.", "Invalid engine response.").into());
    };
    if !errors.values().all(Value::is_string) {
        return Err(l("Réponse invalide du moteur.", "Invalid engine response.").into());
    }
    let mut keys: Vec<&String> = errors.keys().collect();
    keys.sort();
    Ok((
        mcp::tools_of(tools),
        keys.iter()
            .map(|k| format!("{k}: {}", errors[*k].as_str().unwrap()))
            .collect::<Vec<_>>()
            .join("\n"),
    ))
}

impl State {
    pub fn mcp_path(&self) -> PathBuf {
        self.mcp
            .path
            .clone()
            .unwrap_or_else(mcp::configuration_path)
    }

    /// `prepareMCPConfiguration` at launch.
    pub fn mcp_prepare(&mut self) {
        if let Err(e) = mcp::ensure_exa(&self.mcp_path()) {
            self.mcp.errors.insert("configuration".into(), e);
        }
    }

    /// `setMCPEnabled`.
    pub fn mcp_set_enabled(&mut self, enabled: bool) {
        if self.generating() || self.mcp.updating || enabled == self.prefs.mcp {
            return;
        }
        self.prefs.mcp = enabled;
        self.mcp.errors.clear();
        if !enabled {
            self.mcp.servers = 0;
            self.mcp.tools = 0
        }
        if matches!(self.engine, EngineState::Ready { .. }) {
            self.mcp_update()
        }
    }

    /// `reloadMCPServers`.
    pub fn mcp_reload(&mut self) {
        if self.generating() || self.mcp.updating {
            return;
        }
        self.mcp_update();
    }

    /// `updateMCPConnection`: `set_mcp` with a request id; the status that answers it ends the wait.
    pub fn mcp_update(&mut self) {
        let Some(bridge) = self.bridge.as_mut() else {
            return;
        };
        let id = crate::store::uuid();
        self.mcp.update_id = Some(id.clone());
        self.mcp.updating = true;
        if let Err(e) = bridge.send(
            &serde_json::json!({"type": "set_mcp", "enabled": self.prefs.mcp, "request_id": id}),
        ) {
            self.mcp.updating = false;
            self.mcp.errors = [("connexion".to_string(), e)].into();
        }
    }

    /// `mcp_status`: a reply to an older request is ignored.
    pub fn mcp_status(
        &mut self,
        request_id: Option<String>,
        servers: i64,
        tools: i64,
        errors: BTreeMap<String, String>,
        catalog: Option<Vec<Tool>>,
    ) {
        if let Some(r) = &request_id
            && Some(r) != self.mcp.update_id.as_ref()
        {
            return;
        }
        if let Some(c) = catalog {
            self.mcp.catalog = c
        }
        self.mcp.updating = false;
        (self.mcp.servers, self.mcp.tools, self.mcp.errors) = (servers, tools, errors);
    }

    /// The page opens on its first server.
    pub fn mcp_open(&mut self) {
        self.page = Page::Mcp;
        self.mcp.error = None;
        self.mcp_reload_names();
        match self.mcp.names.first().cloned() {
            Some(first) => self.mcp_select(&first),
            None => self.mcp_new(),
        }
    }

    fn mcp_reload_names(&mut self) {
        match mcp::servers(&self.mcp_path()) {
            Ok(s) => {
                let mut n: Vec<String> = s.keys().cloned().collect();
                n.sort();
                self.mcp.names = n
            }
            Err(e) => self.mcp.error = Some(e),
        }
    }

    fn mcp_show(&mut self, config: String) {
        let f = fields_of(&config);
        self.mcp.config = TextEdit::new(config);
        self.mcp.url = TextEdit::new(f.url.clone());
        self.mcp.command = TextEdit::new(f.command.clone());
        self.mcp.args = TextEdit::new(f.args.clone());
        self.mcp.synced = f;
    }

    pub fn mcp_select(&mut self, name: &str) {
        self.mcp.selected = name.into();
        match mcp::servers(&self.mcp_path()) {
            Ok(s) => {
                if let Some(server) = s.get(name) {
                    self.mcp.name = TextEdit::new(name);
                    self.mcp_show(crate::tool_call::foundation_pretty(server));
                }
            }
            Err(e) => self.mcp.error = Some(e),
        }
    }

    pub fn mcp_new(&mut self) {
        self.mcp.selected.clear();
        self.mcp.name = TextEdit::new("");
        self.mcp_show(NEW_SERVER.into());
    }

    /// Each frame: the fields and the JSON agree after an edit in either.
    pub fn mcp_sync(&mut self) {
        if self.page != Page::Mcp {
            return;
        }
        let now = Fields {
            url: self.mcp.url.text.clone(),
            command: self.mcp.command.text.clone(),
            args: self.mcp.args.text.clone(),
            config: self.mcp.config.text.clone(),
        };
        if now == self.mcp.synced {
            return;
        }
        let next = sync(&self.mcp.synced, &now);
        if next.config != now.config {
            self.mcp.config = TextEdit::new(next.config.clone())
        }
        if next.url != now.url {
            self.mcp.url = TextEdit::new(next.url.clone())
        }
        if next.command != now.command {
            self.mcp.command = TextEdit::new(next.command.clone())
        }
        if next.args != now.args {
            self.mcp.args = TextEdit::new(next.args.clone())
        }
        self.mcp.synced = next;
    }

    pub fn mcp_set_transport(&mut self, remote: bool) {
        let c = with_transport(&self.mcp.config.text, remote);
        self.mcp_show(c)
    }
    pub fn mcp_set_server_enabled(&mut self, on: bool) {
        let c = with_enabled(&self.mcp.config.text, on);
        self.mcp_show(c)
    }

    pub fn mcp_save(&mut self) {
        let name = self.mcp.name.text.clone();
        let result = if !self.mcp.selected.is_empty() && name != self.mcp.selected {
            Err(mcp::invalid())
        } else {
            mcp::save_server(&name, Some(&self.mcp.config.text), &self.mcp_path())
        };
        match result {
            Ok(()) => {
                self.mcp_reload_names();
                self.mcp.selected = name;
                self.mcp.error = None
            }
            Err(e) => self.mcp.error = Some(e),
        }
    }

    pub fn mcp_remove(&mut self) {
        let name = self.mcp.selected.clone();
        match mcp::save_server(&name, None, &self.mcp_path()) {
            Ok(()) => {
                self.mcp_new();
                self.mcp_reload_names()
            }
            Err(e) => self.mcp.error = Some(e),
        }
    }

    /// « Tester les connexions »: never in a demo scene.
    pub fn mcp_check(&mut self) {
        if self.accel.dry_run {
            self.mcp.error = Some(l("Aperçu UI : les connexions réelles sont désactivées. La configuration de test reste isolée.",
                "UI preview: real connections are disabled. Test configuration stays isolated.").into());
            return;
        }
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        self.mcp.error = None;
        let handle = crate::engine::run_command(
            "mcp:check".into(),
            vec!["mcp".into(), "check".into(), "--json".into()],
            false,
            &inbox,
        );
        self.mcp.checking = Some((handle, self.clock));
    }

    pub fn mcp_check_done(&mut self, result: Result<Vec<u8>, String>) {
        if self.mcp.checking.take().is_none() {
            return;
        }
        match result.and_then(|b| check_answer(&b)) {
            Ok((tools, errors)) => {
                self.mcp.catalog = tools;
                self.mcp.error = Some(errors).filter(|e| !e.is_empty());
                if self.prefs.mcp {
                    self.mcp_reload()
                }
            }
            Err(e) => self.mcp.error = Some(e),
        }
    }

    /// The check's 30 s limit (`URLError(.timedOut)`).
    pub fn mcp_check_deadline(&mut self) {
        if let Some((handle, started)) = &self.mcp.checking
            && self.clock - started > CHECK_SECONDS
        {
            handle.cancel();
            self.mcp.checking = None;
            self.mcp.error = Some(l("La requête a expiré.", "The request timed out.").into());
        }
    }

    pub fn project_name(&self, id: &str) -> Option<String> {
        self.projects()
            .into_iter()
            .find(|(i, _)| i == id)
            .map(|(_, n)| n)
    }

    /// `WorkspaceProject.allowedTools`.
    pub fn project_allows(&self, id: &str, tool: &str) -> bool {
        self.ws
            .extra
            .get("projects")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().find(|p| p["id"] == id))
            .and_then(|p| p.get("allowedTools"))
            .and_then(Value::as_array)
            .is_some_and(|t| t.iter().any(|x| x == tool))
    }

    /// `updateProject` with the tool added or removed.
    pub fn project_toggle_tool(&mut self, tool: &str) {
        let Some(id) = self.project.clone() else {
            return;
        };
        let allowed = self.project_allows(&id, tool);
        let Some(Value::Array(list)) = self.ws.extra.get_mut("projects") else {
            return;
        };
        let Some(Value::Object(project)) = list.iter_mut().find(|p| p["id"] == id.as_str()) else {
            return;
        };
        let mut tools: Vec<Value> = project
            .get("allowedTools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        tools.retain(|x| x != tool);
        if !allowed {
            tools.push(Value::String(tool.into()))
        }
        project.insert("allowedTools".into(), Value::Array(tools));
        self.touch();
    }

    pub fn mcp_close(&mut self) {
        if let Some((h, _)) = self.mcp.checking.take() {
            h.cancel()
        }
        self.page = Page::Agent;
    }
}

// MARK: - The page

fn field(
    edit: &TextEdit,
    key: &str,
    label: &str,
    placeholder: &str,
    (mono, single, width): (bool, bool, f32),
    at: fn(&mut State) -> &mut TextEdit,
    p: &Palette,
) -> El {
    let ts = if mono {
        TextStyle::new(12.5, 400.0).family(Family::Named("OpenMono"))
    } else {
        style(13.0, 400.0)
    };
    let mut t = text_input(edit, ts)
        .key(key.to_string())
        .label(label.to_string())
        .placeholder(placeholder.to_string(), p.quiet())
        .color(p.ink)
        .w(width)
        .px(10.0)
        .py(6.0)
        .radius(8.0)
        .fill(p.c(0.04))
        .border(0.5, p.edge())
        .on_edit(at);
    if single {
        t = t.single_line().h(30.0)
    } else {
        t = t.min_h(52.0)
    }
    t
}

fn primary(key: &str, label: &str, disabled: bool, p: &Palette) -> El {
    let b = row()
        .key(key.to_string())
        .role("button")
        .focusable(true)
        .label(label.to_string())
        .h(30.0)
        .px(14.0)
        .center_y()
        .radius(8.0)
        .fill(p.ink)
        .child(
            text(label.to_string())
                .font(style(13.0, 500.0))
                .color(p.canvas),
        );
    if disabled {
        b.disabled(true).opacity(0.4)
    } else {
        b
    }
}

pub fn window(s: &State, p: &Palette) -> El {
    let busy = s.generating();
    let mut nav = col().key("mcp-nav").w_full().px(8.0).gap(1.0);
    for (i, name) in s.mcp.names.iter().enumerate() {
        let on = s.mcp.selected == *name;
        let n = name.clone();
        nav = nav.child(
            row_button(format!("mcp-server-{i}"), p, on, 7.0)
                .w_full()
                .label(name.clone())
                .checked(on)
                .h(28.0)
                .pl(9.0)
                .pr(10.0)
                .gap(9.0)
                .disabled(busy)
                .on_press(move |s: &mut State| s.mcp_select(&n))
                .child(el().w(18.0).center().child(glyph(
                    icon::SERVER,
                    12.5,
                    if on { p.ink } else { p.quiet() },
                )))
                .child(
                    text(name.clone())
                        .font(style(13.0, if on { 500.0 } else { 400.0 }))
                        .color(if on { p.ink } else { p.secondary() }),
                ),
        );
    }
    let new_on = s.mcp.selected.is_empty();
    nav = nav.child(
        row_button("mcp-new".into(), p, new_on, 7.0)
            .w_full()
            .label(l("Nouveau serveur", "New server"))
            .checked(new_on)
            .h(28.0)
            .pl(9.0)
            .pr(10.0)
            .gap(9.0)
            .disabled(busy)
            .on_press(|s: &mut State| s.mcp_new())
            .child(el().w(18.0).center().child(glyph(
                icon::PLUS,
                12.0,
                if new_on { p.ink } else { p.quiet() },
            )))
            .child(
                text(l("Nouveau serveur", "New server"))
                    .font(style(13.0, if new_on { 500.0 } else { 400.0 }))
                    .color(if new_on { p.ink } else { p.secondary() }),
            ),
    );
    let mut list = col().w_full().child(nav);
    if s.mcp.names.is_empty() {
        list = list.child(
            text(l(
                "Ajoutez un serveur pour connecter ses outils.",
                "Add a server to connect its tools.",
            ))
            .font(style(12.0, 400.0))
            .color(p.quiet())
            .wrap()
            .px(18.0)
            .pt(10.0),
        );
    }
    let back = row_button("mcp-back".into(), p, false, 7.0)
        .w_full()
        .label(l("Retour", "Back"))
        .h(30.0)
        .pl(9.0)
        .pr(10.0)
        .gap(9.0)
        .on_press(|s: &mut State| s.mcp_close())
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
    let sidebar = col()
        .key("mcp-sidebar")
        .role("navigation")
        .w(crate::settings::sidebar_width(s))
        .h_full()
        .fill(p.sidebar)
        .child(
            row()
                .w_full()
                .px(17.0)
                .pt(42.0)
                .pb(16.0)
                .gap(8.0)
                .center_y()
                .window_drag()
                .child(
                    text("MCP")
                        .font(style(15.0, 600.0).tracking(-0.2))
                        .color(p.ink),
                ),
        )
        .child(
            col()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(list),
        )
        .child(row().w_full().px(8.0).pt(4.0).pb(10.0).child(back));
    row()
        .key("mcp-window")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .child(sidebar)
        .child(el().w(0.5).h_full().fill(p.c(0.085 * 0.7)))
        .child(column(s, p))
}

fn column(s: &State, p: &Palette) -> El {
    use crate::settings::{button, section, setting, switch};
    let busy = s.generating();
    let o = object(&s.mcp.config.text);
    let remote = o.as_ref().is_some_and(|o| o.contains_key("url"));
    let checking = s.mcp.checking.is_some();
    let mut test = button("mcp-check", l("Tester les connexions", "Test connections"), None, p).focusable(true)
        .help(l("Tester lance les serveurs locaux avec vos permissions et contacte les serveurs distants activés.",
            "Testing launches local servers with your permissions and contacts enabled remote servers."));
    test = if checking {
        test.disabled(true).opacity(0.45)
    } else {
        test.on_press(|s: &mut State| s.mcp_check())
    };
    let mut header_right = row().gap(10.0).center_y();
    if checking {
        header_right = header_right.child(
            text(l("Test…", "Testing…"))
                .font(style(12.0, 400.0))
                .color(p.quiet()),
        )
    }
    let header = row()
        .w_full()
        .gap(16.0)
        .child(
            col()
                .grow(1.0)
                .gap(6.0)
                .child(
                    text(l("Serveurs MCP", "MCP servers"))
                        .font(style(27.0, 600.0).tracking(-0.48))
                        .color(p.ink),
                )
                .child(
                    text(l(
                        "Outils connectés et autorisations par projet.",
                        "Connected tools and project permissions.",
                    ))
                    .font(style(13.5, 400.0))
                    .color(p.secondary())
                    .wrap(),
                ),
        )
        .child(header_right.child(test));
    let mut body = col().w_full().gap(22.0).child(header);
    if busy {
        body = body.child(notice(
            Notice::Info,
            l(
                "Les modifications seront disponibles à la fin de la génération.",
                "Editing becomes available when generation finishes.",
            ),
            p,
        ));
    }
    let saved = !s.mcp.selected.is_empty();
    let name_field = field(
        &s.mcp.name,
        "mcp-name",
        l("Nom du serveur", "Server name"),
        l(
            "Un nom unique pour ce serveur",
            "A unique name for this server",
        ),
        (false, true, 280.0),
        |s| &mut s.mcp.name,
        p,
    );
    let transport = row()
        .key("mcp-transport")
        .gap(2.0)
        .padding(2.0)
        .radius(8.0)
        .fill(p.c(0.06))
        .child(seg(
            "mcp-https",
            "HTTPS",
            remote,
            |s| s.mcp_set_transport(true),
            p,
        ))
        .child(seg(
            "mcp-local",
            l("Processus local", "Local process"),
            !remote,
            |s| s.mcp_set_transport(false),
            p,
        ));
    let mut rows = vec![
        setting(
            l("Nom du serveur", "Server name"),
            saved.then_some(l(
                "Le nom d’un serveur enregistré ne change pas.",
                "A saved server keeps its name.",
            )),
            None,
            if saved {
                name_field.disabled(true).opacity(0.6)
            } else {
                name_field
            },
            p,
        ),
        setting(l("Transport", "Transport"), None, None, transport, p),
    ];
    if remote {
        rows.push(setting(
            "URL",
            None,
            None,
            field(
                &s.mcp.url,
                "mcp-url",
                "URL",
                "https://…",
                (true, true, 360.0),
                |s| &mut s.mcp.url,
                p,
            ),
            p,
        ));
    } else {
        rows.push(setting(
            l("Exécutable", "Executable"),
            None,
            None,
            field(
                &s.mcp.command,
                "mcp-command",
                l("Exécutable", "Executable"),
                l("Chemin ou nom de l’exécutable", "Executable path or name"),
                (true, true, 360.0),
                |s| &mut s.mcp.command,
                p,
            ),
            p,
        ));
        rows.push(setting(
            l("Arguments", "Arguments"),
            Some(l("Un par ligne.", "One per line.")),
            None,
            field(
                &s.mcp.args,
                "mcp-args",
                l("Arguments", "Arguments"),
                l("Arguments : un par ligne", "Arguments: one per line"),
                (true, false, 360.0),
                |s| &mut s.mcp.args,
                p,
            ),
            p,
        ));
    }
    let enabled = o
        .as_ref()
        .and_then(|o| o.get("enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    rows.push(setting(
        l("Serveur activé", "Server enabled"),
        None,
        None,
        if enabled {
            switch(
                true,
                "mcp-enabled",
                l("Serveur activé", "Server enabled"),
                |s| s.mcp_set_server_enabled(false),
                p,
            )
        } else {
            switch(
                false,
                "mcp-enabled",
                l("Serveur activé", "Server enabled"),
                |s| s.mcp_set_server_enabled(true),
                p,
            )
        },
        p,
    ));
    let mut advanced = col().w_full().gap(8.0).child(
        row()
            .key("mcp-advanced")
            .role("button")
            .focusable(true)
            .gap(6.0)
            .center_y()
            .label(l(
                "Avancé : environnement, en-têtes et JSON",
                "Advanced: environment, headers and JSON",
            ))
            .on_press(|s: &mut State| s.mcp.advanced = !s.mcp.advanced)
            .child(glyph(
                if s.mcp.advanced {
                    icon::DOWN
                } else {
                    icon::RIGHT
                },
                10.0,
                p.secondary(),
            ))
            .child(
                text(l(
                    "Avancé : environnement, en-têtes et JSON",
                    "Advanced: environment, headers and JSON",
                ))
                .font(style(13.0, 500.0))
                .color(p.ink),
            ),
    );
    if s.mcp.advanced {
        advanced = advanced.child(
            text_input(
                &s.mcp.config,
                TextStyle::new(12.5, 400.0).family(Family::Named("OpenMono")),
            )
            .key("mcp-json")
            .label(l("Configuration JSON", "JSON configuration"))
            .color(p.ink)
            .w_full()
            .h(150.0)
            .padding(8.0)
            .radius(8.0)
            .fill(p.c(0.045))
            .border(0.5, p.edge())
            .on_edit(|s: &mut State| &mut s.mcp.config),
        );
    }
    rows.push(advanced);
    let name_empty = s.mcp.name.text.is_empty();
    let mut save = primary("mcp-save", l("Enregistrer", "Save"), name_empty, p);
    if !name_empty {
        save = save.on_press(|s: &mut State| s.mcp_save())
    }
    let mut remove = button("mcp-remove", l("Retirer", "Remove"), None, p).focusable(true);
    remove = if saved {
        remove.on_press(|s: &mut State| s.mcp_remove())
    } else {
        remove.disabled(true).opacity(0.45)
    };
    rows.push(
        row()
            .w_full()
            .gap(8.0)
            .child(save)
            .child(el().grow(1.0))
            .child(remove),
    );
    let title = if saved {
        s.mcp.selected.clone()
    } else {
        l("Nouveau serveur", "New server").into()
    };
    let mut form = section(&title, icon::SERVER, None, rows, p);
    if busy {
        form = form.disabled(true)
    }
    body = body.child(form);
    if let Some(e) = s.mcp.error.as_deref().filter(|e| !e.is_empty()) {
        body = body.child(notice(Notice::Warning, e, p))
    }
    let project = s.project.as_ref().and_then(|id| s.project_name(id));
    let mut perms = vec![
        text(match &project {
            Some(name) => ls(
                format!("Outils autorisés pour {name}"),
                format!("Allowed tools for {name}"),
            ),
            None => l(
                "Choisissez un projet pour limiter ses outils.",
                "Choose a project to restrict its tools.",
            )
            .into(),
        })
        .font(style(12.5, 400.0))
        .color(p.secondary())
        .wrap(),
    ];
    for t in &s.mcp.catalog {
        let allowed = s
            .project
            .as_ref()
            .is_some_and(|id| s.project_allows(id, &t.name));
        let name = t.name.clone();
        let mut sw = crate::settings::switch_with(
            allowed,
            &format!("mcp-tool-{}", t.name),
            &t.name,
            move |s: &mut State| s.project_toggle_tool(&name),
            p,
        );
        if project.is_none() {
            sw = sw.disabled(true).opacity(0.45)
        }
        perms.push(setting(&t.name, t.description.as_deref(), None, sw, p));
    }
    if s.mcp.catalog.is_empty() {
        perms.push(
            text(l(
                "Testez une connexion pour afficher ses outils.",
                "Test a connection to list its tools.",
            ))
            .font(style(12.5, 400.0))
            .color(p.quiet()),
        );
    }
    body = body.child(section(l("Permissions du projet", "Project permissions"), icon::LOCK,
        Some(l("Un nouveau projet n’autorise aucun outil. Le bouton MCP du chat reste nécessaire pour les activer.",
            "A new project allows no tools. The chat MCP switch must also be enabled.")), perms, p));
    col()
        .key("mcp-column")
        .grow(1.0)
        .h_full()
        .min_w(0.0)
        .items_center()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(body.max_w(760.0).px(32.0).pt(42.0).pb(40.0))
}

fn seg(key: &str, label: &str, on: bool, pick: fn(&mut State), p: &Palette) -> El {
    let b = row()
        .key(key.to_string())
        .role("button")
        .focusable(true)
        .label(label.to_string())
        .checked(on)
        .h(24.0)
        .px(10.0)
        .center_y()
        .radius(6.0)
        .child(
            text(label.to_string())
                .font(style(12.0, if on { 500.0 } else { 400.0 }))
                .color(if on { p.ink } else { p.secondary() }),
        );
    if on {
        b.fill(p.c(0.10))
    } else {
        b.hover_fill(p.c(0.05))
            .on_press(move |s: &mut State| pick(s))
    }
}

/// The settings card's detail line (`MCPSettingsControls`).
pub fn status_line(s: &State) -> String {
    if s.mcp.updating {
        return l("Connexion aux serveurs…", "Connecting to servers…").into();
    }
    if s.prefs.mcp {
        ls(
            format!(
                "{} serveur(s) connecté(s) · {} outil(s)",
                s.mcp.servers, s.mcp.tools
            ),
            format!(
                "{} connected server(s) · {} tool(s)",
                s.mcp.servers, s.mcp.tools
            ),
        )
    } else {
        l(
            "Les outils externes sont désactivés.",
            "External tools are disabled.",
        )
        .into()
    }
}
