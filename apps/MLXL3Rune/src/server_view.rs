//! The Server page (`ServerWorkspaceView` in `StudioModes.swift`).

use rune::{El, ScrollSpec, col, el, row, text};
use rune_kit::{SegmentedControl, Spinner};

use crate::State;
use crate::decision_view::{copy_field, field, mono};
use crate::i18n::l;
use crate::models_view::{Look, Notice, button, card, notice, success};
use crate::view::{Palette, glyph, kit, style};

mod icon {
    pub const PLAY: char = '\u{EB2C}';
    pub const STOP: char = '\u{EBA5}';
    pub const SLIDERS: char = '\u{EB52}';
    pub const LINK: char = '\u{EB15}';
    pub const DOWN: char = '\u{EAB4}';
    pub const RIGHT: char = '\u{EAB6}';
}

/// `StudioStatusPill`.
fn status_pill(s: &State, p: &Palette) -> El {
    let sv = &s.serve.server;
    let mut pill = row()
        .key("server.status")
        .label(s.serve.status())
        .h(24.0)
        .px(10.0)
        .gap(7.0)
        .center_y()
        .radius(12.0)
        .fill(p.c(0.05));
    pill = if sv.busy && !sv.running {
        pill.child(
            Spinner::new()
                .size(9.0)
                .color(p.secondary())
                .build(&kit(p).0),
        )
    } else {
        pill.child(el().size(7.0, 7.0).radius(3.5).fill(if sv.running {
            success(p)
        } else {
            p.quiet()
        }))
    };
    pill.child(
        text(s.serve.status())
            .font(style(12.0, 500.0))
            .color(p.secondary()),
    )
}

/// `StudioPageColumn(spacing: 22, top: 20)`: the header, the configuration, Start / Stop,
/// then the connection once the server is online and its log.
pub fn page(s: &State, p: &Palette) -> El {
    let m = &s.serve;
    let sv = &m.server;
    let active = sv.active();
    let (k, _) = kit(p);
    let header = row()
        .w_full()
        .gap(16.0)
        .center_y()
        .child(
            col()
                .grow(1.0)
                .shrink()
                .gap(6.0)
                .child(
                    text("Server")
                        .font(style(26.0, 600.0).tracking(-0.5))
                        .color(p.ink)
                        .role("heading"),
                )
                .child(
                    text(l(
                        "API locale compatible OpenAI.",
                        "Local OpenAI-compatible API.",
                    ))
                    .font(style(13.5, 400.0))
                    .color(p.secondary())
                    .wrap(),
                ),
        )
        .child(status_pill(s, p));

    let model = text(s.ws.model.clone().unwrap_or_else(|| "—".into()))
        .font(style(13.0, 400.0))
        .color(p.secondary())
        .truncate_middle()
        .max_w(260.0);
    let mut context = field(
        &m.context,
        l("Réglage du modèle", "Model setting"),
        mono(12.5, 400.0),
        p,
    )
    .w(150.0)
    .label(l("Contexte", "Context"))
    .on_edit(|s: &mut State| &mut s.serve.context);
    let mut access = SegmentedControl::new(
        &[l("Ce Mac", "This Mac"), l("Réseau local", "Local network")],
        Some(usize::from(m.network)),
    )
    .label(l("Accès", "Access"))
    .on_pick(|s: &mut State, i, _| s.server_set_network(i == 1))
    .build(&k)
    .key("server.access");
    let mut port = field(&m.port, "8000", mono(12.5, 400.0), p)
        .w(90.0)
        .label(l("Port local", "Local port"))
        .on_edit(|s: &mut State| &mut s.serve.port);
    if active {
        context = context.disabled(true).opacity(0.45);
        access = access.disabled(true).opacity(0.45);
        port = port.disabled(true).opacity(0.45);
    }
    let config = crate::settings::section(
        l("Configuration", "Configuration"),
        icon::SLIDERS,
        Some(l(
            "Le serveur utilise le modèle à la place de Chat et Agent.",
            "The server uses the model in place of Chat and Agent.",
        )),
        vec![
            crate::settings::setting(
                l("Modèle", "Model"),
                s.selected_model().is_none().then_some(l(
                    "Choisissez un modèle dans la barre du haut.",
                    "Choose a model in the top bar.",
                )),
                None,
                model,
                p,
            ),
            crate::settings::setting(
                l("Contexte", "Context"),
                Some(l(
                    "En tokens. Vide : le réglage du modèle.",
                    "In tokens. Empty: the model’s setting.",
                )),
                None,
                context,
                p,
            ),
            crate::settings::setting(
                l("Accès", "Access"),
                Some(if m.network {
                    l(
                        "Accessible sur le réseau avec la clé API. HTTP n’est pas chiffré.",
                        "Accessible on your network with the API key. HTTP is not encrypted.",
                    )
                } else {
                    l("Uniquement depuis ce Mac.", "From this Mac only.")
                }),
                None,
                access,
                p,
            ),
            crate::settings::setting(
                l("Port local", "Local port"),
                Some("1024–65535"),
                None,
                port,
                p,
            ),
        ],
        p,
    );

    let mut c = col()
        .w_full()
        .max_w(760.0)
        .px(32.0)
        .pt(20.0)
        .pb(36.0)
        .gap(22.0)
        .child(header)
        .child(config);
    if !active && (m.valid_port().is_none() || s.server_valid_context().is_none()) {
        c = c.child(
            notice(
                Notice::Error,
                l(
                    "Vérifiez le port et le contexte du modèle.",
                    "Check the port and model context.",
                ),
                p,
            )
            .key("server.invalid"),
        );
    }
    if let Some(e) = &sv.error {
        c = c.child(notice(Notice::Error, e, p).key("server.error"))
    }

    let toggle = button(
        "server.toggle",
        if active {
            l("Arrêter", "Stop")
        } else {
            l("Démarrer", "Start")
        },
        Some(if active { icon::STOP } else { icon::PLAY }),
        if active {
            Look::Secondary
        } else {
            Look::Primary
        },
        34.0,
        !active && !s.server_can_start(),
        p,
    )
    .on_press(|s: &mut State| s.server_toggle());
    let mut actions = row().w_full().gap(12.0).center_y().child(toggle);
    if sv.busy {
        actions = actions.child(Spinner::new().size(12.0).color(p.secondary()).build(&k))
    }
    c = c.child(actions);

    if let (Some(port), true) = (sv.port, sv.running) {
        let url = format!("http://127.0.0.1:{port}/v1");
        let mut rows = vec![copy_field(
            s,
            "server",
            l("URL de base", "Base URL"),
            &url,
            None,
            None,
            p,
        )];
        if let Some(key) = &sv.api_key {
            rows.push(copy_field(
                s,
                "server",
                l("Clé API", "API key"),
                key,
                None,
                Some((m.key_revealed, |s: &mut State| {
                    s.serve.key_revealed = !s.serve.key_revealed
                })),
                p,
            ));
            rows.push(copy_field(
                s,
                "server",
                l("Commande de test", "Test command"),
                &format!("curl -H 'Authorization: Bearer {key}' {url}/models"),
                Some(&format!(
                    "curl -H 'Authorization: Bearer ••••' {url}/models"
                )),
                None,
                p,
            ));
        }
        rows.push(crate::settings::setting(l("Points d’accès", "Endpoints"),
            sv.api_key.is_some().then_some(l("Une nouvelle clé est générée à chaque démarrage. Ajoutez-la comme Bearer token dans votre application.",
                "A new key is generated at each start. Use it as the Bearer token in your application.")), None,
            text("GET /v1/models\nPOST /v1/chat/completions").font(mono(11.5, 400.0)).color(p.secondary()).align(rune::Align::End).selectable(true), p));
        c = c.child(crate::settings::section(
            l("Connexion", "Connection"),
            icon::LINK,
            m.network.then_some(l(
                "Depuis un autre appareil, remplacez 127.0.0.1 par l’adresse réseau de ce Mac.",
                "From another device, replace 127.0.0.1 with this Mac’s network address.",
            )),
            rows,
            p,
        ));
    }

    if !sv.log.is_empty() {
        let open = m.show_log;
        let mut log = col().w_full().gap(8.0).child(
            row()
                .key("server.log")
                .role("button")
                .focusable(true)
                .label(l("Journal du serveur", "Server log"))
                .checked(open)
                .gap(6.0)
                .center_y()
                .child(glyph(
                    if open { icon::DOWN } else { icon::RIGHT },
                    9.0,
                    p.secondary(),
                ))
                .child(
                    text(l("Journal du serveur", "Server log"))
                        .font(style(12.5, 500.0))
                        .color(p.secondary()),
                )
                .on_press(|s: &mut State| s.serve.show_log = !s.serve.show_log),
        );
        if open {
            log = log.child(
                card(p, 12.0)
                    .max_h(220.0)
                    .scroll(ScrollSpec {
                        stick_bottom: false,
                    })
                    .child(
                        text(sv.log.clone())
                            .font(mono(11.5, 400.0))
                            .color(p.ink)
                            .selectable(true)
                            .wrap()
                            .w_full(),
                    ),
            );
        }
        c = c.child(log);
    }
    col()
        .key("server-page")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .items_center()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(c)
}
