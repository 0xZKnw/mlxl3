//! A reply's activity column, after `AssistantMessageView` and its rows in `ChatComponents.swift`:
//! the saved parts in their order (`AssistantPart`: reasoning, tool calls, context reading,
//! answers), consecutive activity parts as one log (`AssistantSegment.split`), each line an icon,
//! what happened and its object, then quiet metadata; detail opens under the line on click.

use rune::{Color, El, ScrollSpec, Tx, col, el, row, text};
use serde_json::Value;

use crate::State;
use crate::i18n::{l, ls};
use crate::store::Message;
use crate::tool_call::{Kind, Presentation, ToolActivity, ToolState};
use crate::view::{Palette, glyph, icon, srgb, style, text_scale};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartKind {
    Thinking,
    Answer,
    Tool,
    Processing,
}

/// `AssistantPart`.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub id: String,
    pub kind: PartKind,
    pub text: String,
    pub phase: Option<String>,
    pub tool_id: Option<String>,
    pub elapsed: Option<f64>,
    pub interrupted: bool,
    /// A part streaming in this session: when it started on the window's clock.
    pub started: Option<f64>,
}

impl Part {
    fn from_json(v: &Value) -> Option<Part> {
        let o = v.as_object()?;
        let kind = match o.get("kind")?.as_str()? {
            "thinking" => PartKind::Thinking,
            "answer" => PartKind::Answer,
            "tool" => PartKind::Tool,
            "processing" => PartKind::Processing,
            _ => return None,
        };
        Some(Part {
            id: o.get("id")?.as_str()?.to_string(),
            kind,
            text: o.get("text")?.as_str()?.to_string(),
            phase: o.get("phase").and_then(Value::as_str).map(String::from),
            tool_id: o.get("toolID").and_then(Value::as_str).map(String::from),
            elapsed: o.get("elapsed").and_then(Value::as_f64),
            interrupted: o.get("interrupted").and_then(Value::as_bool) == Some(true),
            started: o.get("_clock").and_then(Value::as_f64),
        })
    }
}

/// The message's tool calls (`toolActivities`); an entry the app could not decode is left out.
pub fn activities(m: &Message) -> Vec<ToolActivity> {
    m.extra
        .get("toolActivities")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(ToolActivity::from_json).collect())
        .unwrap_or_default()
}

/// The saved parts, or, for a message saved without them (older saves, and the replies this
/// port streams), reasoning, then the tool calls, then the answer (`ChatMessage.init`). Ids made
/// up here are stable so a row keeps its state; the answer's is the message's own.
pub fn parts(m: &Message, thought_for: Option<f64>) -> Vec<Part> {
    if let Some(saved) = m.extra.get("parts").and_then(Value::as_array)
        && let Some(parts) = saved
            .iter()
            .map(Part::from_json)
            .collect::<Option<Vec<_>>>()
    {
        return parts;
    }
    let mut out = vec![];
    if !m.thinking.is_empty() {
        out.push(Part {
            id: format!("{}-thinking", m.id),
            kind: PartKind::Thinking,
            text: m.thinking.clone(),
            phase: None,
            tool_id: None,
            elapsed: thought_for,
            interrupted: false,
            started: None,
        });
    }
    for a in activities(m) {
        out.push(Part {
            id: format!("{}-tool-{}", m.id, a.id),
            kind: PartKind::Tool,
            text: String::new(),
            phase: None,
            tool_id: Some(a.id),
            elapsed: None,
            interrupted: false,
            started: None,
        });
    }
    if !m.content.is_empty() {
        out.push(Part {
            id: m.id.clone(),
            kind: PartKind::Answer,
            text: m.content.clone(),
            phase: None,
            tool_id: None,
            elapsed: None,
            interrupted: false,
            started: None,
        });
    }
    out
}

/// `AssistantSegment.split`: each answer alone, the activity between answers together.
pub fn segments(parts: Vec<Part>) -> Vec<Vec<Part>> {
    let mut out = vec![];
    let mut run = vec![];
    for part in parts {
        if part.kind == PartKind::Answer {
            if !run.is_empty() {
                out.push(std::mem::take(&mut run))
            }
            out.push(vec![part]);
        } else {
            run.push(part);
        }
    }
    if !run.is_empty() {
        out.push(run)
    }
    out
}

/// `ActivityMetrics.duration`: "4 s", "1 min 12 s".
pub fn duration(seconds: f64) -> String {
    let total = if seconds.is_nan() {
        0
    } else {
        seconds.round().clamp(0.0, i64::MAX as f64) as i64
    };
    if total < 60 {
        format!("{total} s")
    } else {
        format!("{} min {} s", total / 60, total % 60)
    }
}

/// `localizedProgress`: the engine's English progress labels in the app's language.
pub fn localized_progress(label: &str) -> String {
    if let Some(rest) = label.strip_prefix("Preparing tool call") {
        return format!(
            "{}{rest}",
            l("Préparation de la commande", "Preparing tool call")
        );
    }
    const PAIRS: [(&str, &str); 8] = [
        ("Préparation du contexte", "Preparing context"),
        ("Lecture des résultats MCP", "Reading MCP results"),
        (
            "Finalisation du contexte · lancement de la réponse",
            "Finalizing context · starting response",
        ),
        ("Lecture du contexte", "Reading context"),
        ("Traitement du contexte", "Processing context"),
        ("nouveaux tokens", "new tokens"),
        ("en cache", "cached"),
        ("tokens traités", "tokens processed"),
    ];
    PAIRS.iter().fold(label.to_string(), |text, (fr, en)| {
        text.replace(fr, l(fr, en))
    })
}

/// The thinking title (`ThinkingBlock.title`).
pub fn thinking_title(streaming: bool, elapsed: Option<f64>) -> String {
    if streaming {
        return l("Réflexion en cours", "Thinking").into();
    }
    match elapsed {
        Some(e) if e >= 1.0 => {
            let d = duration(e);
            ls(format!("Réflexion · {d}"), format!("Thought for {d}"))
        }
        _ => l("Réflexion", "Thought").into(),
    }
}

/// Expanded rows follow the stream until the reader chooses (`chosen ?? streaming`).
pub fn expanded(s: &State, key: &str, default: bool) -> bool {
    if s.expanded.contains(&format!("open:{key}")) {
        true
    } else if s.expanded.contains(&format!("shut:{key}")) {
        false
    } else {
        default
    }
}
pub fn toggle(s: &mut State, key: &str, now: bool) {
    s.expanded.remove(&format!("open:{key}"));
    s.expanded.remove(&format!("shut:{key}"));
    s.expanded
        .insert(format!("{}:{key}", if now { "shut" } else { "open" }));
}

/// `ToolCallSection`'s test for « Tout afficher ».
pub fn long_text(text: &str, lines: usize) -> bool {
    use unicode_segmentation::UnicodeSegmentation;
    // `split(separator: "\n")` compares characters: "\r\n" is one character, not a break.
    let (mut breaks, mut count) = (0, 0);
    for g in text.graphemes(true) {
        count += 1;
        if g == "\n" {
            breaks += 1
        }
    }
    breaks + 1 > lines || count > lines * 120
}

/// `awaitingNextStep`: a streaming reply whose last part is a finished tool call.
pub fn awaiting_next_step(live: bool, parts: &[Part], activities: &[ToolActivity]) -> bool {
    let Some(last) = parts.last().filter(|p| live && p.kind == PartKind::Tool) else {
        return false;
    };
    activities
        .iter()
        .find(|a| Some(&a.id) == last.tool_id.as_ref())
        .map(|a| a.state)
        != Some(ToolState::Running)
}

// MARK: - Views

const ICON_WIDTH: f32 = 16.0;
const SPACING: f32 = 8.0;
const INDENT: f32 = ICON_WIDTH + SPACING;

mod glyphs {
    pub const BRAIN: char = '\u{F09D1}';
    pub const PENDING: char = '\u{EABC}';
    pub const READING: char = '\u{F0C7C}';
    pub const STOP: char = '\u{EAD7}';
    pub const TERMINAL: char = '\u{E691}';
    pub const READ: char = '\u{EA7B}';
    pub const NEW_FILE: char = '\u{EA7F}';
    pub const EDIT: char = '\u{EA73}';
    pub const SEARCH: char = '\u{EA6D}';
    pub const FOLDER: char = '\u{EA83}';
    pub const HISTORY: char = '\u{EA82}';
    pub const WARNING: char = '\u{EA6C}';
    pub const GLOBE: char = '\u{EB01}';
    pub const TOOLS: char = '\u{EB6D}';
}

/// `NerdIcons.tool`: the file's own icon for a file action, else the action's; a brand colour
/// when the glyph has one.
pub fn tool_glyph(shown: &Presentation) -> (char, Option<u32>) {
    let file = || {
        shown
            .detail
            .as_deref()
            .and_then(crate::nerd::file)
            .map(|(c, rgb)| (c, Some(rgb)))
    };
    match shown.kind {
        Kind::Javascript => crate::nerd::named("javascript")
            .map_or((glyphs::TOOLS, None), |(c, rgb)| (c, Some(rgb))),
        Kind::Command => (glyphs::TERMINAL, None),
        Kind::ReadFile => file().unwrap_or((glyphs::READ, None)),
        Kind::WriteFile => file().unwrap_or((glyphs::NEW_FILE, None)),
        Kind::EditFile => file().unwrap_or((glyphs::EDIT, None)),
        Kind::Search => (glyphs::SEARCH, None),
        Kind::FindFiles | Kind::ListFiles => (glyphs::FOLDER, None),
        Kind::Job => (glyphs::HISTORY, None),
        Kind::Unreadable => (glyphs::WARNING, None),
        Kind::Mcp => match shown.symbol {
            "magnifyingglass" => (glyphs::SEARCH, None),
            "globe" => (glyphs::GLOBE, None),
            _ => (glyphs::TOOLS, None),
        },
    }
}

pub fn failure(p: &Palette) -> Color {
    if p.dark {
        srgb(
            0xEC as f32 / 255.0,
            0x7A as f32 / 255.0,
            0x72 as f32 / 255.0,
        )
    } else {
        srgb(
            0xB8 as f32 / 255.0,
            0x34 as f32 / 255.0,
            0x2C as f32 / 255.0,
        )
    }
}

/// `ActivityIcon`: a fixed 16 pt column.
fn activity_icon(c: char, color: Color) -> El {
    el().w(ICON_WIDTH)
        .center()
        .child(glyph(c, 12.5 * text_scale().min(1.0), color))
}

fn chevron(open: bool, p: &Palette) -> El {
    let g = glyph(
        if open { icon::CHEVRON } else { icon::RIGHT },
        8.5,
        p.quiet(),
    );
    if open { g } else { g.group_opacity(0.0, 1.0) }
}

/// `ActivityLineStyle`: a hover wash that hugs the text.
fn line(key: String, label: String, p: &Palette) -> El {
    row()
        .key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .items_center()
        .gap(SPACING)
        .px(6.0)
        .py(3.0)
        .ml(-6.0)
        .radius(7.0)
        .hover_group_pointer()
        .hover_fill(p.c(0.045))
        .press_fill(p.c(0.075))
}

fn title(t: String, p: &Palette) -> El {
    text(t)
        .font(style(13.0 * text_scale(), 500.0))
        .color(p.secondary())
}
fn meta(t: String, color: Color, weight: f32) -> El {
    text(t)
        .font(style(12.0 * text_scale(), weight))
        .color(color)
}

/// `PendingActivityRow`.
pub fn pending(label: &str, p: &Palette) -> El {
    row()
        .items_center()
        .gap(SPACING)
        .py(3.0)
        .child(activity_icon(glyphs::PENDING, p.quiet()))
        .child(title(label.into(), p))
}

/// `ThinkingBlock`.
pub fn thinking(s: &State, part: &Part, streaming: bool, p: &Palette) -> El {
    let label = thinking_title(streaming, part.elapsed);
    let open = expanded(s, &part.id, streaming);
    let id = part.id.clone();
    let head = line(format!("thinking-{}", part.id), label.clone(), p)
        .child(activity_icon(glyphs::BRAIN, p.quiet()))
        .child(title(label, p))
        .child(chevron(open, p))
        .on_press(move |s: &mut State, tx: &mut Tx| {
            toggle(s, &id, open);
            tx.invalidate_memos_by_prefix("msg-");
        });
    let mut c = col().w_full().gap(4.0).child(head);
    if open {
        let sc = text_scale();
        let body = if p.graphite {
            text(part.text.clone())
                .font(style(13.0 * sc, 400.0).lh(13.0 * sc * 1.2 + 4.0 * sc))
                .color(p.c(0.62))
        } else {
            text(part.text.clone())
                .font(crate::decision_view::mono(11.5 * sc, 400.0).lh(11.5 * sc * 1.2 + 3.0 * sc))
                .color(p.secondary())
        };
        let body = if streaming {
            body.reveal(crate::streaming::WORD_FADE)
        } else {
            body
        };
        // The thread under the icon ties the text to its line.
        c = c.child(
            row()
                .w_full()
                .max_h(180.0)
                .child(
                    el().w(INDENT).h_full().child(
                        el().ml(ICON_WIDTH / 2.0 - 0.5)
                            .w(1.0)
                            .h_full()
                            .my(2.0)
                            .fill(p.edge()),
                    ),
                )
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .max_h(180.0)
                        .scroll(ScrollSpec {
                            stick_bottom: streaming,
                        })
                        .child(body.wrap().selectable(true).w_full().py(4.0)),
                ),
        );
    }
    c
}

/// Whether a reading row stays in a finished reply.
pub fn processing_shown(live: bool, interrupted: bool, elapsed: f64) -> bool {
    live || interrupted || elapsed >= 1.0
}

/// Keep a reported phase even when it completed between two displayed frames.
pub fn processing(
    s: &State,
    part: &Part,
    live: bool,
    started: Option<f64>,
    p: &Palette,
) -> Option<El> {
    let elapsed = part
        .elapsed
        .or_else(|| started.map(|t| (s.clock - t).max(0.0)))
        .unwrap_or(0.0);
    if part.phase.is_none() && !processing_shown(live, part.interrupted, elapsed) {
        return None;
    }
    let progress = localized_progress(if live {
        &part.text
    } else {
        part.text
            .split_once(" · ≈ ")
            .map_or(&part.text, |(label, _)| label)
    });
    let reading = matches!(part.phase.as_deref(), None | Some("prefill"));
    let label = if live || !reading {
        progress
    } else if part.interrupted {
        l(
            "Lecture du contexte interrompue",
            "Context reading interrupted",
        )
        .into()
    } else {
        let done = l("Contexte lu", "Read the context");
        progress.split_once(" · ").map_or_else(
            || done.into(),
            |(_, detail)| {
                let total = detail.split_once(" / ").map_or(detail, |(_, total)| total);
                format!("{done} · {total}")
            },
        )
    };
    let time = if !live && elapsed < 1.0 {
        "< 1 s".into()
    } else {
        duration(elapsed)
    };
    Some(
        row()
            .items_center()
            .gap(SPACING)
            .py(3.0)
            .child(activity_icon(
                if part.interrupted {
                    glyphs::STOP
                } else {
                    glyphs::READING
                },
                p.quiet(),
            ))
            .child(title(label, p).max_lines(2).shrink())
            .child(meta(time, p.quiet(), 400.0)),
    )
}

/// `ToolCallRow`: one line, the arguments and the result under it on click.
pub fn tool(
    s: &State,
    activity: &ToolActivity,
    elapsed: Option<f64>,
    key: &str,
    p: &Palette,
) -> El {
    let shown = Presentation::new(activity);
    let input = shown.input(activity);
    let output = activity.result.clone().filter(|r| !r.is_empty());
    let expandable = input.is_some() || output.is_some();
    let open = expandable && expanded(s, key, false);
    let failed = activity.state == ToolState::Failed;
    let sc = text_scale();
    let (c, rgb) = tool_glyph(&shown);
    let tint = if failed {
        failure(p)
    } else {
        rgb.map_or(p.quiet(), |rgb| {
            let [r, g, b] = crate::nerd::color(rgb, p.dark);
            srgb(r, g, b)
        })
    };
    let label = [
        Some(shown.title.clone()),
        shown.detail.clone(),
        shown.source.clone(),
        shown.outcome.clone().or_else(|| {
            (activity.state == ToolState::Running).then(|| l("en cours", "running").to_string())
        }),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join(", ");
    let mut head = line(format!("tool-{key}"), label, p)
        .child(activity_icon(c, tint))
        .child(title(shown.title.clone(), p));
    if let Some(detail) = &shown.detail {
        let t = text(detail.clone())
            .font(if shown.monospaced {
                crate::decision_view::mono(12.0 * sc, 400.0)
            } else {
                style(13.0 * sc, 400.0)
            })
            .color(p.quiet())
            .shrink()
            .min_w(0.0);
        head = head.child(if shown.is_path {
            t.truncate_middle()
        } else {
            t.truncate()
        });
    }
    if let Some(source) = &shown.source {
        head = head.child(meta(format!("· {source}"), p.quiet(), 400.0).truncate())
    }
    if let Some(outcome) = &shown.outcome {
        head = head.child(meta(
            outcome.clone(),
            if failed { failure(p) } else { p.quiet() },
            500.0,
        ));
    } else if activity.state != ToolState::Running
        && let Some(e) = elapsed
        && e >= 1.0
    {
        head = head.child(meta(duration(e), p.quiet(), 400.0));
    }
    if expandable {
        let k = key.to_string();
        head = head
            .child(chevron(open, p))
            .on_press(move |s: &mut State, tx: &mut Tx| {
                toggle(s, &k, open);
                tx.invalidate_memos_by_prefix("msg-");
            });
    } else {
        head = head
            .hover_fill(Color::TRANSPARENT)
            .press_fill(Color::TRANSPARENT)
            .focusable(false);
    }
    let mut c = col().w_full().gap(6.0).child(head.max_w(f32::INFINITY));
    if open {
        let mut panel = col()
            .w_full()
            .radius(9.0)
            .fill(p.c(0.03))
            .border(0.5, p.edge());
        if let Some((t, x)) = &input {
            panel = panel.child(section(s, &format!("{key}-in"), t, x, 14, p))
        }
        if input.is_some() && output.is_some() {
            panel = panel.child(el().w_full().h(0.5).fill(p.edge()))
        }
        if let Some(out) = &output {
            let t = if failed {
                l("Erreur", "Error")
            } else {
                l("Résultat", "Output")
            };
            panel = panel.child(section(s, &format!("{key}-out"), t, out, 12, p));
        }
        c = c.child(el().w_full().pl(INDENT).child(panel));
    }
    c
}

/// `ToolCallSection`: a title, « Tout afficher » when long, copy, then the text in mono.
fn section(s: &State, key: &str, heading: &str, body: &str, lines: usize, p: &Palette) -> El {
    let sc = text_scale();
    let long = long_text(body, lines);
    let full = s.expanded.contains(&format!("full:{key}"));
    let copied = s
        .copied
        .as_ref()
        .is_some_and(|(k, until)| k == key && s.clock < *until);
    let mut head = row()
        .w_full()
        .gap(4.0)
        .items_center()
        .child(
            text(heading.to_string())
                .font(style(11.0 * sc, 500.0))
                .color(p.quiet()),
        )
        .child(el().grow(1.0));
    if long {
        let k = format!("full:{key}");
        head = head.child(
            el().key(format!("{key}-all"))
                .role("button")
                .focusable(true)
                .px(7.0)
                .h(22.0)
                .radius(6.0)
                .center()
                .hover_fill(p.c(0.075))
                .press_fill(p.c(0.11))
                .child(
                    text(if full {
                        l("Réduire", "Show less")
                    } else {
                        l("Tout afficher", "Show all")
                    })
                    .font(style(11.0 * sc, 500.0))
                    .color(p.secondary()),
                )
                .on_press(move |s: &mut State, tx: &mut Tx| {
                    if !s.expanded.remove(&k) {
                        s.expanded.insert(k.clone());
                    }
                    tx.invalidate_memos_by_prefix("msg-");
                }),
        );
    }
    let (k, copy) = (key.to_string(), body.to_string());
    head = head.child(
        el().key(format!("{key}-copy"))
            .role("button")
            .label(l("Copier", "Copy"))
            .help(l("Copier", "Copy"))
            .focusable(true)
            .size(22.0, 22.0)
            .radius(6.0)
            .center()
            .hover_fill(p.c(0.075))
            .press_fill(p.c(0.11))
            .child(glyph(
                if copied { icon::CHECK } else { icon::COPY },
                10.5,
                p.secondary(),
            ))
            .on_press(move |s: &mut State, tx: &mut Tx| {
                tx.copy(copy.clone());
                s.copied = Some((k.clone(), s.clock + 1.2));
                tx.wake_after(std::time::Duration::from_millis(1250));
            }),
    );
    let mono = crate::decision_view::mono(11.5 * sc, 400.0).lh(11.5 * sc * 1.2 + 2.0);
    let t = text(body.to_string())
        .font(mono)
        .color(p.secondary())
        .wrap()
        .selectable(true)
        .w_full();
    let content = if full {
        col()
            .w_full()
            .max_h(300.0)
            .scroll(ScrollSpec {
                stick_bottom: false,
            })
            .child(t)
    } else {
        col().w_full().child(t.max_lines(lines))
    };
    col()
        .w_full()
        .gap(7.0)
        .px(12.0)
        .pt(8.0)
        .pb(11.0)
        .child(head)
        .child(content)
}

/// One activity segment: its rows 3 pt apart, then « Préparation de l’étape suivante » while
/// a streaming reply waits for the next round.
pub fn segment(
    s: &State,
    m: &Message,
    segment: &[Part],
    all: &[Part],
    activities: &[ToolActivity],
    live: bool,
    p: &Palette,
) -> El {
    let mut c = col().w_full().gap(3.0);
    let last = all.last().map(|p| p.id.as_str());
    for part in segment {
        let is_live = live && last == Some(part.id.as_str());
        match part.kind {
            PartKind::Thinking => {
                c = c.child(thinking(s, part, is_live, p).key(format!("thought-{}", part.id)))
            }
            PartKind::Tool => {
                if let Some(a) = activities
                    .iter()
                    .find(|a| Some(&a.id) == part.tool_id.as_ref())
                {
                    let elapsed = part
                        .elapsed
                        .or_else(|| part.started.map(|t| (s.clock - t).max(0.0)));
                    c = c.child(tool(s, a, elapsed, &format!("{}-{}", m.id, part.id), p));
                }
            }
            PartKind::Processing => {
                if let Some(row) = processing(s, part, is_live, part.started, p) {
                    c = c.child(row)
                }
            }
            PartKind::Answer => {}
        }
    }
    if segment.last().map(|p| p.id.as_str()) == last && awaiting_next_step(live, all, activities) {
        c = c.child(pending(
            l("Préparation de l’étape suivante", "Preparing the next step"),
            p,
        ));
    }
    c
}

#[cfg(test)]
#[path = "timeline_tests.rs"]
mod tests;
