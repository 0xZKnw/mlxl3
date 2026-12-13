//! Lab › Comparer (`LabComparison.swift`, `LabComparisonView.swift`): two fresh bridge sessions,
//! one after the other. Only the active model is resident; neither request joins a conversation,
//! its tools or the usage ledger.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rune::{El, col, el, row, text, text_input};
use serde_json::{Value, json};

use crate::benchmark::{self, Card, Entry};
use crate::engine::{Bridge, Event, LocalModel, Phase as Channel, Sampling};
use crate::i18n::{l, ls};
use crate::models_view::{Look, Notice, button, card, empty_state, notice, section_title};
use crate::view::{Palette, glyph, style};
use crate::{EngineState, State};

/// The bridge reserves -1 for generation up to the remaining context.
pub const NO_OUTPUT_LIMIT: i64 = -1;
pub const THINKING_OUTPUT_LIMIT: i64 = 16_384;
pub const BUDGETS: [i64; 6] = [128, 256, 512, 1024, 2048, 4096];
const OVERALL: Duration = Duration::from_secs(3600);
/// `NativeChatModel.from_checkpoint`'s text families; decision models use a separate engine.
const FAMILIES: [&str; 15] = [
    "llama",
    "qwen3",
    "qwen4_exp",
    "qwen4_moe",
    "lfm3_omni",
    "gemma4",
    "bailing_hybrid",
    "inkling2_loop",
    "lfm3",
    "lfm3_vl",
    "lfm2",
    "lfm2_moe",
    "qwen3_5",
    "qwen3_5_moe",
    "minicpm5_moe",
];

/// `AgentThinkingTarget`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    Automatic,
    Brief,
    Balanced,
    Extended,
}

impl Target {
    pub const ALL: [Target; 4] = [
        Target::Automatic,
        Target::Brief,
        Target::Balanced,
        Target::Extended,
    ];
    pub fn tokens(self) -> Option<i64> {
        match self {
            Target::Automatic => None,
            Target::Brief => Some(256),
            Target::Balanced => Some(1024),
            Target::Extended => Some(4096),
        }
    }
    pub fn title(self) -> &'static str {
        match self {
            Target::Automatic => l("Auto", "Auto"),
            Target::Brief => l("Courte · 256 tokens", "Brief · 256 tokens"),
            Target::Balanced => l("Équilibrée · 1 024 tokens", "Balanced · 1,024 tokens"),
            Target::Extended => l("Longue · 4 096 tokens", "Extended · 4,096 tokens"),
        }
    }
    /// The engine reserves at least half the remaining token slots for the response.
    pub fn fits_context(self, limit: Option<u64>) -> bool {
        match (self.tokens(), limit) {
            (Some(t), Some(l)) => l as i64 > 2 * t,
            _ => true,
        }
    }
    /// `BenchmarkCard.targetLabel`.
    fn card_label(self) -> String {
        self.tokens().map_or_else(
            || "Thinking target auto".into(),
            |t| format!("Thinking target {} tokens", benchmark::integer(t)),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunPhase {
    Waiting,
    Loading,
    Generating,
    Complete,
    Failed,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Eos,
    OutputLimit,
    ContextFull,
    Stopped,
    Skipped,
    TimedOut,
    Interrupted,
    Error,
    Unknown,
}

#[derive(Clone, Debug)]
pub struct Run {
    pub model: LocalModel,
    pub target: Option<Target>,
    pub phase: RunPhase,
    pub answer: String,
    pub first_text_seconds: Option<f64>,
    pub decode_tps: Option<f64>,
    pub total_seconds: Option<f64>,
    pub generated_tokens: Option<i64>,
    pub error: Option<String>,
    pub stop_reason: Option<StopReason>,
    pub target_reduced_by_context: bool,
    pub is_thinking: bool,
    /// What the engine measured, kept for the benchmark card.
    pub stats: Option<Value>,
    pub engine_version: Option<String>,
    /// `htmlDocument`: the page in a complete answer, for « Comparer les sites ».
    pub html_document: Option<String>,
}

impl Run {
    pub(crate) fn new(model: LocalModel, target: Option<Target>) -> Run {
        Run {
            model,
            target,
            phase: RunPhase::Waiting,
            answer: String::new(),
            first_text_seconds: None,
            decode_tps: None,
            total_seconds: None,
            generated_tokens: None,
            error: None,
            stop_reason: None,
            target_reduced_by_context: false,
            is_thinking: false,
            stats: None,
            engine_version: None,
            html_document: None,
        }
    }
}

/// The setup form (`LabComparisonView`'s draft).
pub struct Draft {
    pub left: String,
    pub right: String,
    pub prompt: rune::TextEdit,
    pub budget: i64,
    pub compare_thinking: bool,
    pub left_target: Target,
    pub right_target: Target,
}

impl Default for Draft {
    fn default() -> Self {
        Draft {
            left: String::new(),
            right: String::new(),
            prompt: rune::TextEdit::new(""),
            budget: NO_OUTPUT_LIMIT,
            compare_thinking: false,
            left_target: Target::Automatic,
            right_target: Target::Extended,
        }
    }
}

/// The run in flight: its process, request and clocks.
pub struct Live {
    pub bridge: Bridge,
    pub request_id: String,
    /// When loading began (`totalSeconds`) and when the request went out (`firstTextSeconds`).
    pub run_started: Instant,
    pub sent: Option<Instant>,
    pub saw_prompt_context: bool,
    /// Its exit is already in (it died): nothing to wait for.
    pub exited: bool,
    activity: Arc<Mutex<Instant>>,
    watchdog: Arc<AtomicBool>,
}

pub struct Compare {
    pub runs: Vec<Run>,
    /// User judgement for this pair only.
    preference: Option<usize>,
    pub running: bool,
    pub prompt: String,
    pub budget: i64,
    pub draft: Draft,
    pub editing: bool,
    pub full_prompt: bool,
    pub current: usize,
    pub live: Option<Live>,
    pub cancelled: bool,
    /// Each start and each step: stale `next`/`timeout` signals are dropped.
    pub serial: u64,
    /// The conversation model to load again once the Lab is left (`labModelToRestore`).
    pub restore: Option<String>,
    /// Leave the Lab once the comparison has stopped (`comparisonDestination`).
    pub leave_after: bool,
    pub idle_timeout: Duration,
    /// The stopped run's process: the next run starts once its exit (its last line) is in.
    pub awaiting: Option<u32>,
    /// Every comparison process: their exits are never the conversation engine's.
    pub pids: Vec<u32>,
}

impl Default for Compare {
    fn default() -> Self {
        Compare {
            runs: vec![],
            preference: None,
            running: false,
            prompt: String::new(),
            budget: 0,
            draft: Draft::default(),
            editing: false,
            full_prompt: false,
            current: 0,
            live: None,
            cancelled: false,
            serial: 0,
            restore: None,
            leave_after: false,
            idle_timeout: Duration::from_secs(300),
            awaiting: None,
            pids: vec![],
        }
    }
}

pub fn valid_prompt(text: &str) -> bool {
    !text.trim().is_empty() && text.len() <= 65_536
}
pub fn valid_budget(budget: i64) -> bool {
    budget == NO_OUTPUT_LIMIT || (1..=4096).contains(&budget)
}

/// `comparisonLabel`: names that only differ by their download suffix keep it.
pub fn label(name: &str, among: &[String]) -> String {
    let short = benchmark::display_name(name);
    let clash = among
        .iter()
        .filter(|o| o.as_str() != name && benchmark::display_name(o) == short)
        .count()
        > 0;
    if clash || short.is_empty() {
        name.rsplit('/').next().unwrap_or(name).to_string()
    } else {
        short
    }
}

fn op(kind: &str, serial: u64) -> String {
    format!("lab:compare:{kind}:{serial}")
}

fn seconds(since: Instant) -> f64 {
    since.elapsed().as_secs_f64()
}

/// `BenchmarkCard.comparison`.
pub fn card_of(runs: &[Run], chip: Option<String>, memory: Option<u64>) -> Option<Card> {
    let complete: Vec<&Run> = runs
        .iter()
        .filter(|r| r.phase == RunPhase::Complete)
        .collect();
    if complete.is_empty() {
        return None;
    }
    let entries = complete
        .iter()
        .map(|run| {
            let stats = run
                .stats
                .as_ref()
                .and_then(crate::lab_usage::Stats::from_json);
            let (drafter, acceptance) = run
                .stats
                .as_ref()
                .map(|s| benchmark::drafter(s, false, false))
                .unzip();
            let positive = |v: Option<f64>| v.filter(|x| x.is_finite() && *x > 0.0);
            let raw = |k: &str| {
                run.stats
                    .as_ref()
                    .and_then(|s| s.get(k))
                    .and_then(Value::as_f64)
            };
            Entry {
                model: benchmark::display_name(&run.model.name),
                detail: run.target.map(Target::card_label),
                bits: run.model.bits,
                decode_tps: run.decode_tps,
                prefill_tps: positive(raw("prefill_tps")),
                first_token_seconds: positive(raw("end_to_end_ttft_seconds"))
                    .or_else(|| positive(raw("ttft_seconds"))),
                prompt_tokens: stats.as_ref().map(|s| s.prompt_tokens).filter(|t| *t >= 0),
                output_tokens: run.generated_tokens,
                drafter,
                acceptance: acceptance.flatten(),
            }
        })
        .collect();
    let versions: std::collections::BTreeSet<&String> = complete
        .iter()
        .filter_map(|r| r.engine_version.as_ref())
        .collect();
    Some(Card {
        entries,
        chip,
        memory,
        engine: if versions.len() == 1 {
            versions.into_iter().next().cloned()
        } else {
            None
        },
    })
}

impl State {
    /// `comparisonModels`: installed trellis-quantized text models in a folder that still exists, once each.
    pub fn comparison_models(&self) -> Vec<LocalModel> {
        let mut seen = std::collections::HashSet::new();
        self.models
            .iter()
            .filter(|m| {
                if !FAMILIES.contains(&m.model_type.as_str())
                    || crate::model_format::canonical(&m.format).is_none()
                    || m.path.is_empty()
                {
                    return false;
                }
                let folder =
                    std::fs::canonicalize(&m.path).unwrap_or_else(|_| m.path.clone().into());
                // Demo scenes (`dry_run`) show models that are not on this disk.
                (self.accel.dry_run || folder.is_dir())
                    && seen.insert(folder)
                    && !self.is_decision_model(m)
            })
            .cloned()
            .collect()
    }

    /// `comparisonUnavailability`.
    pub fn comparison_unavailability(&self) -> Option<&'static str> {
        if self.serve.server.active() || self.decision.server.active() {
            return Some(l(
                "Arrête le serveur pour comparer deux modèles.",
                "Stop the server to compare two models.",
            ));
        }
        if self.lib.discarding.is_some()
            || self.lib.downloading.is_some()
            || self.lib.install.working()
            || self.decision.active()
            || self.image.running
            || self.generating()
            || self.svg.running
            || self.quant.converting
        {
            return Some(l(
                "Attends la fin de l’opération en cours.",
                "Wait for the current operation to finish.",
            ));
        }
        if matches!(self.engine, EngineState::Loading(_)) && !self.lab.compare.running {
            return Some(l(
                "Le modèle est en cours de chargement.",
                "The model is loading.",
            ));
        }
        None
    }

    fn compare_thinking_supported(&self) -> bool {
        let models = self.comparison_models();
        models
            .iter()
            .find(|m| m.name == self.lab.compare.draft.left)
            .is_some_and(|m| crate::reasoning::Support::detect_model(&m.path).is_some())
    }

    fn compare_single(&self, models: &[LocalModel]) -> bool {
        self.lab.compare.draft.compare_thinking || models.len() == 1
    }

    /// `canStart`.
    pub fn compare_can_start(&self) -> bool {
        let c = &self.lab.compare;
        let models = self.comparison_models();
        if c.running
            || self.comparison_unavailability().is_some()
            || !models.iter().any(|m| m.name == c.draft.left)
            || !valid_prompt(&c.draft.prompt.text)
        {
            return false;
        }
        if self.compare_single(&models) {
            return c.draft.left_target != c.draft.right_target
                && self.compare_thinking_supported();
        }
        c.draft.left != c.draft.right && models.iter().any(|m| m.name == c.draft.right)
    }

    /// `onChange(of: models)`: a draft on models that are installed, and two different ones.
    pub fn compare_sync_draft(&mut self) {
        let names: Vec<String> = self
            .comparison_models()
            .into_iter()
            .map(|m| m.name)
            .collect();
        let c = &mut self.lab.compare;
        if c.draft.left.is_empty()
            && c.draft.right.is_empty()
            && let (Some(first), Some(last)) = (c.runs.first(), c.runs.last())
        {
            c.draft.left = first.model.name.clone();
            c.draft.right = last.model.name.clone();
            c.draft.prompt = rune::TextEdit::new(&c.prompt);
            if let (Some(a), Some(b)) = (first.target, last.target) {
                c.draft.compare_thinking = true;
                c.draft.left_target = a;
                c.draft.right_target = b
            } else {
                c.draft.budget = c.budget
            }
        }
        if !names.contains(&c.draft.left) {
            c.draft.left = names
                .iter()
                .find(|n| **n != c.draft.right)
                .or(names.first())
                .cloned()
                .unwrap_or_default();
        }
        if !names.contains(&c.draft.right) || c.draft.left == c.draft.right {
            c.draft.right = names
                .iter()
                .find(|n| **n != c.draft.left)
                .cloned()
                .unwrap_or_default();
        }
    }

    pub fn compare_pick(&mut self, first: bool, name: &str) {
        let single = self.compare_single(&self.comparison_models());
        let d = &mut self.lab.compare.draft;
        if first {
            if !single && d.right == name {
                d.right = d.left.clone()
            }
            d.left = name.to_string();
        } else {
            if d.left == name {
                d.left = d.right.clone()
            }
            d.right = name.to_string();
        }
    }

    /// The start button (`startLabComparison`).
    pub fn compare_start(&mut self) {
        if !self.compare_can_start() {
            return;
        }
        let models = self.comparison_models();
        let single = self.compare_single(&models);
        let d = &self.lab.compare.draft;
        let prompt = d.prompt.text.to_string();
        let (left, right, budget, targets) = if single {
            (
                d.left.clone(),
                d.left.clone(),
                THINKING_OUTPUT_LIMIT,
                Some((d.left_target, d.right_target)),
            )
        } else {
            (d.left.clone(), d.right.clone(), d.budget, None)
        };
        let (Some(first), Some(second)) = (
            models.iter().find(|m| m.name == left).cloned(),
            models.iter().find(|m| m.name == right).cloned(),
        ) else {
            return;
        };
        if targets.is_none() && !valid_budget(budget) {
            return;
        }
        // Keep the conversation model unloaded while viewing results or running another comparison.
        if matches!(self.engine, EngineState::Ready { .. }) {
            self.lab.compare.restore = self.ws.model.clone()
        }
        self.eject();
        let c = &mut self.lab.compare;
        c.preference = None;
        c.prompt = prompt;
        c.budget = budget;
        c.runs = vec![
            Run::new(first, targets.map(|t| t.0)),
            Run::new(second, targets.map(|t| t.1)),
        ];
        c.running = true;
        c.cancelled = false;
        c.current = 0;
        c.editing = false;
        c.full_prompt = false;
        c.serial += 1;
        // `prepare`: the conversation model's process is gone before the first model loads.
        let waits: Vec<_> = self.retiring.clone();
        self.compare_after(waits, "next");
    }

    /// Pushes `kind` once every flag is up (the processes asked to stop are gone).
    fn compare_after(&mut self, waits: Vec<Arc<AtomicBool>>, kind: &str) {
        let (op, inbox) = (op(kind, self.lab.compare.serial), self.inbox.clone());
        let Some(inbox) = inbox else { return };
        std::thread::spawn(move || {
            while !waits.iter().all(|w| w.load(Ordering::SeqCst)) {
                std::thread::sleep(Duration::from_millis(20))
            }
            inbox.push(Event::InstallDone {
                op,
                result: Ok(vec![]),
            });
        });
    }

    /// The Stop button, leaving the Lab or the app (`cancel`).
    pub fn compare_cancel(&mut self) {
        let c = &mut self.lab.compare;
        if !c.running || c.cancelled {
            return;
        }
        c.cancelled = true;
        let i = c.current;
        if let Some(run) = c
            .runs
            .get_mut(i)
            .filter(|r| matches!(r.phase, RunPhase::Loading | RunPhase::Generating))
        {
            run.phase = RunPhase::Cancelled;
            run.stop_reason = Some(StopReason::Stopped);
        }
        self.compare_end_run();
    }

    /// One of the Lab's own signals: `lab:compare:{next|timeout}:{serial}`.
    pub fn compare_signal(&mut self, op: &str) {
        let Some((kind, serial)) = op
            .strip_prefix("lab:compare:")
            .and_then(|r| r.split_once(':'))
        else {
            return;
        };
        if serial.parse::<u64>().ok() != Some(self.lab.compare.serial) || !self.lab.compare.running
        {
            return;
        }
        match kind {
            "next" => self.compare_next(),
            "timeout" if self.lab.compare.live.is_some() => {
                let i = self.lab.compare.current;
                self.lab.compare.runs[i].stop_reason = Some(StopReason::TimedOut);
                self.compare_fail(
                    l(
                        "Le moteur a dépassé le délai de réponse.",
                        "The engine timed out.",
                    )
                    .into(),
                );
            }
            _ => {}
        }
    }

    /// Starts the next waiting run, or ends the comparison.
    fn compare_next(&mut self) {
        let c = &mut self.lab.compare;
        if c.cancelled || c.current >= c.runs.len() {
            for run in c.runs.iter_mut().filter(|r| r.phase == RunPhase::Waiting) {
                run.phase = RunPhase::Cancelled;
                run.stop_reason = Some(StopReason::Skipped);
            }
            c.running = false;
            c.live = None;
            let completed = !c.cancelled
                && c.runs.len() == 2
                && c.runs.iter().all(|r| r.phase == RunPhase::Complete);
            if std::mem::take(&mut c.leave_after) {
                self.lab_close()
            }
            if completed {
                self.notify_task_finished("comparison");
            }
            if std::mem::take(&mut self.hub_link_waits_for_lab) {
                self.open_models_hub()
            }
            return;
        }
        let i = c.current;
        c.runs[i].phase = RunPhase::Loading;
        let name = c.runs[i].model.name.clone();
        let run_started = Instant::now();
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let args = [
            "bridge".to_string(),
            name.clone(),
            "--context-length".into(),
            "0".into(),
        ];
        let started = match &self.bridge_executable {
            Some(exe) => Bridge::launch(exe, &args, &inbox),
            None => crate::engine::executable().ok_or_else(|| l("Trellis runtime not found. Install Trellis Desktop or set MLXL3_EXECUTABLE.", "Trellis runtime not found. Install Trellis Desktop or set MLXL3_EXECUTABLE.").to_string())
                .and_then(|exe| Bridge::launch(&exe, &args, &inbox)),
        };
        let bridge = match started {
            Ok(b) => b,
            Err(e) => {
                let run = &mut self.lab.compare.runs[i];
                run.phase = RunPhase::Failed;
                run.stop_reason = Some(StopReason::Error);
                run.error = Some(e);
                run.total_seconds = Some(seconds(run_started));
                self.lab.compare.current += 1;
                self.lab.compare.serial += 1;
                self.compare_after(vec![], "next");
                return;
            }
        };
        let activity = Arc::new(Mutex::new(Instant::now()));
        let stop = Arc::new(AtomicBool::new(false));
        let (a, st, idle, op) = (
            activity.clone(),
            stop.clone(),
            self.lab.compare.idle_timeout,
            op("timeout", self.lab.compare.serial),
        );
        std::thread::spawn(move || {
            let deadline = Instant::now() + OVERALL;
            loop {
                if st.load(Ordering::SeqCst) {
                    return;
                }
                let now = Instant::now();
                let last = *a.lock().unwrap();
                if now >= deadline || now.duration_since(last) >= idle {
                    inbox.push(Event::InstallDone {
                        op,
                        result: Ok(vec![]),
                    });
                    return;
                }
                let left = deadline.min(last + idle).saturating_duration_since(now);
                std::thread::sleep(left.min(Duration::from_millis(200)));
            }
        });
        self.lab.compare.pids.push(bridge.pid());
        self.lab.compare.live = Some(Live {
            bridge,
            request_id: crate::store::uuid(),
            run_started,
            sent: None,
            saw_prompt_context: false,
            exited: false,
            activity,
            watchdog: stop,
        });
    }

    /// The run in flight failed: its reason stays when one was set (`.timedOut`, `.interrupted`).
    fn compare_fail(&mut self, message: String) {
        let c = &mut self.lab.compare;
        let run = &mut c.runs[c.current];
        run.phase = RunPhase::Failed;
        run.stop_reason = run.stop_reason.or(Some(StopReason::Error));
        run.error = Some(message);
        self.compare_end_run();
    }

    /// After a run, whatever its end: its total, its process stopped, then the next.
    fn compare_end_run(&mut self) {
        let c = &mut self.lab.compare;
        let Some(live) = c.live.take() else {
            // Between runs (a process stopping): the waiting signal ends the comparison.
            return;
        };
        live.watchdog.store(true, Ordering::SeqCst);
        if let Some(run) = c.runs.get_mut(c.current) {
            run.total_seconds = Some(seconds(live.run_started));
            run.is_thinking = false;
        }
        c.current += 1;
        c.serial += 1;
        // A pending SIGTERM is insufficient, particularly for large checkpoints: the next model
        // loads once this process has exited, after every line it wrote.
        let exited = live.exited;
        if !exited {
            c.awaiting = Some(live.bridge.pid())
        }
        live.bridge.stop();
        if exited {
            self.compare_after(vec![], "next")
        }
    }

    /// Bridge events while a comparison runs. True when the event was the comparison's.
    pub fn compare_event(&mut self, event: &Event) -> bool {
        let c = &self.lab.compare;
        if let Event::Exited { pid, .. } = event {
            if c.awaiting == Some(*pid) {
                self.lab.compare.awaiting = None;
                if self.lab.compare.running {
                    self.compare_next()
                }
                return true;
            }
            if c.pids.contains(pid) && c.live.as_ref().is_none_or(|l| l.bridge.pid() != *pid) {
                return true;
            }
        }
        if !c.running {
            return false;
        }
        let Some(live) = c.live.as_ref() else {
            // A stopping comparison process: its last lines are not the app's.
            return matches!(event, Event::Ready { .. });
        };
        let rid = live.request_id.clone();
        let ours = match event {
            Event::Ready { .. } => true,
            Event::Exited { pid, .. } => *pid == live.bridge.pid(),
            Event::Error { request_id, .. } => request_id
                .as_deref()
                .is_none_or(|r| r.is_empty() || r == rid),
            Event::ContextUsage { request_id, .. }
            | Event::Delta { request_id, .. }
            | Event::Complete { request_id, .. }
            | Event::Cancelled { request_id }
            | Event::Status { request_id, .. }
            | Event::GenerationMode { request_id, .. } => *request_id == rid,
            _ => false,
        };
        if !ours {
            return false;
        }
        *live.activity.lock().unwrap() = Instant::now();
        let i = c.current;
        match event {
            Event::Exited { message, .. } => {
                self.lab.compare.live.as_mut().unwrap().exited = true;
                self.compare_fail(
                    message.clone().unwrap_or_else(|| {
                        l("Le moteur s’est arrêté.", "The engine stopped.").into()
                    }),
                )
            }
            Event::Error { message, .. } => self.compare_fail(message.clone()),
            Event::Ready {
                context_limit,
                info,
                ..
            } => {
                if live.sent.is_some() {
                    return true;
                }
                let run = &self.lab.compare.runs[i];
                let target = run.target;
                let version = info.version.clone();
                self.lab.compare.runs[i].engine_version = version;
                if target.is_some() && !info.agent_loop {
                    self.compare_fail(
                        l(
                            "Ce moteur ne prend pas en charge les cibles de réflexion.",
                            "This engine does not support thinking targets.",
                        )
                        .into(),
                    );
                    return true;
                }
                if target.is_some()
                    && !self
                        .lab
                        .compare
                        .runs
                        .iter()
                        .filter_map(|r| r.target)
                        .all(|t| t.fits_context(*context_limit))
                {
                    self.compare_fail(l("Le contexte du modèle est trop court pour ces deux cibles de réflexion.", "The model context is too short for these two thinking targets.").into());
                    return true;
                }
                let request = self.compare_request(i, info);
                let c = &mut self.lab.compare;
                let live = c.live.as_mut().unwrap();
                live.sent = Some(Instant::now());
                if let Err(e) = live.bridge.send(&request) {
                    self.compare_fail(e);
                    return true;
                }
                self.lab.compare.runs[i].phase = RunPhase::Generating;
            }
            Event::ContextUsage { used, limit, .. } => {
                let (budget, c) = (self.lab.compare.budget, &mut self.lab.compare);
                let live = c.live.as_mut().unwrap();
                if live.sent.is_none() || live.saw_prompt_context {
                    return true;
                }
                if let Some(tokens) = c.runs[i].target.and_then(Target::tokens)
                    && *used >= 0
                    && *limit >= *used
                {
                    c.runs[i].target_reduced_by_context = budget.min(limit - used) / 2 < tokens;
                    live.saw_prompt_context = true;
                }
            }
            Event::Delta { phase, text, .. } => {
                let c = &mut self.lab.compare;
                let Some(sent) = c.live.as_ref().and_then(|l| l.sent) else {
                    return true;
                };
                let run = &mut c.runs[i];
                if text.is_empty() {
                    return true;
                }
                if *phase == Channel::Thinking {
                    if run.first_text_seconds.is_none() {
                        run.is_thinking = true
                    }
                } else {
                    if run.first_text_seconds.is_none() && !text.trim().is_empty() {
                        run.first_text_seconds = Some(seconds(sent));
                        run.is_thinking = false;
                    }
                    run.answer.push_str(text);
                }
            }
            Event::Complete {
                stats,
                answer,
                stop_reason,
                context_full,
                ..
            } => {
                let c = &mut self.lab.compare;
                let Some(sent) = c.live.as_ref().and_then(|l| l.sent) else {
                    return true;
                };
                let at = seconds(sent);
                let run = &mut c.runs[i];
                run.stop_reason = Some(match stop_reason.as_deref() {
                    Some("eos") => StopReason::Eos,
                    Some("max_tokens") => StopReason::OutputLimit,
                    Some("context_full") => StopReason::ContextFull,
                    None if *context_full => StopReason::ContextFull,
                    _ => StopReason::Unknown,
                });
                if let Some(v) = stats {
                    run.stats = Some(v.clone());
                    let parsed = crate::lab_usage::Stats::from_json(v);
                    run.decode_tps = parsed
                        .as_ref()
                        .and_then(crate::lab_usage::Decode::measurement)
                        .map(|d| d.average);
                    run.generated_tokens = parsed.map(|s| s.generated_tokens).filter(|t| *t >= 0);
                }
                if run.first_text_seconds.is_none()
                    && let Some(a) = answer.as_ref().filter(|a| !a.trim().is_empty())
                {
                    run.answer = a.clone();
                    run.first_text_seconds = Some(at);
                }
                if run.first_text_seconds.is_none() {
                    run.answer.clear();
                    if *context_full || run.stop_reason == Some(StopReason::ContextFull) {
                        self.compare_fail(
                            l(
                                "Le contexte du modèle est plein. Essaie un prompt plus court.",
                                "The model’s context is full. Try a shorter prompt.",
                            )
                            .into(),
                        );
                        return true;
                    }
                    if run.stop_reason != Some(StopReason::OutputLimit) {
                        self.compare_fail(
                            l(
                                "Le modèle n’a produit aucune réponse visible.",
                                "The model returned no visible answer.",
                            )
                            .into(),
                        );
                        return true;
                    }
                }
                let run = &mut self.lab.compare.runs[i];
                run.phase = RunPhase::Complete;
                run.html_document = crate::html_page::page_of(&run.answer);
                self.compare_end_run();
            }
            Event::Cancelled { .. } => {
                self.lab.compare.runs[i].stop_reason = Some(StopReason::Interrupted);
                self.compare_fail(
                    l(
                        "Le moteur a interrompu la réponse.",
                        "The engine interrupted the response.",
                    )
                    .into(),
                );
            }
            _ => {}
        }
        true
    }

    /// `GenerationRequest` for run `i`: greedy, no drafter, thinking off when the template allows it.
    fn compare_request(&self, i: usize, info: &crate::engine::ReadyInfo) -> Value {
        let c = &self.lab.compare;
        let run = &c.runs[i];
        let live = c.live.as_ref().unwrap();
        // A thinking-target comparison keeps the default effort and sends its own target.
        let disable = run.target.is_none()
            && info.reasoning_supported
            && info
                .reasoning_levels
                .as_ref()
                .is_none_or(|levels| levels.contains(&crate::reasoning::Effort::None))
            && crate::reasoning::Support::detect_model(&run.model.path)
                .is_some_and(|s| s.levels.contains(&crate::reasoning::Effort::None));
        // The bridge bounds this target to half the space available for output.
        let budget = run
            .target
            .and_then(Target::tokens)
            .or((!disable && info.agent_loop).then_some(256));
        let sampling = Sampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            max_tokens: c.budget,
            reasoning_effort: disable.then_some(crate::reasoning::Effort::None.raw()),
        };
        let mut v = crate::engine::generate_request(
            &live.request_id,
            &crate::store::uuid(),
            &[("user".into(), c.prompt.clone())],
            &sampling,
        );
        v["dspark"] = json!(false);
        if let Some(b) = budget {
            v["reasoning_budget"] = json!(b)
        }
        v
    }

    /// `leaveLab` while a comparison runs: stop it, then leave once its process is gone.
    pub fn compare_leave(&mut self) -> bool {
        if !self.lab.compare.running {
            return false;
        }
        self.lab.compare.leave_after = true;
        self.compare_cancel();
        true
    }

    /// `restoreModelAfterLab`.
    pub fn compare_restore_model(&mut self) {
        let Some(previous) = self.lab.compare.restore.take() else {
            return;
        };
        if self.ws.model.as_deref() == Some(previous.as_str())
            && matches!(self.engine, EngineState::Idle)
            && !self.decision.active()
            && !self.serve.server.active()
        {
            self.load_model();
        }
    }

    pub fn compare_show_card(&mut self) {
        let hw = crate::macos::hardware();
        if let Some(card) = card_of(&self.lab.compare.runs, Some(hw.chip), Some(hw.memory)) {
            self.lab_open_card(card)
        }
    }
}

// MARK: view

mod icon {
    pub const SPLIT: char = '\u{EB56}';
    pub const LEFT: char = '\u{EBF3}';
    pub const RIGHT: char = '\u{EBF4}';
    pub const UPDOWN: char = '\u{EAB4}';
    pub const PLAY: char = '\u{EB2C}';
    pub const QUOTE: char = '\u{EB7B}';
    pub const CARD: char = '\u{F0976}';
    pub const MODELS: char = '\u{EB2B}';
}

pub fn page(s: &State, p: &Palette) -> El {
    let c = &s.lab.compare;
    let models = s.comparison_models();
    let mut v = col().key("lab-compare").w_full().gap(18.0);
    if c.runs.is_empty() || c.editing {
        if models.is_empty() {
            v = v.child(card(p, 0.0).key("lab-compare-empty").child(empty_state(icon::SPLIT, l("Installe un modèle de texte pour comparer.", "Install a text model to compare."),
                Some(l("Compare deux modèles compatibles ou deux cibles de réflexion du même modèle.", "Compare two compatible models or two thinking targets on the same model.")),
                vec![button("lab-compare-models", l("Ouvrir les modèles", "Open Models"), Some(icon::MODELS), Look::Primary, 30.0, false, p)
                    .on_press(|s: &mut State| { s.lab_close(); s.page = crate::Page::Models })], p)));
        } else {
            v = v.child(setup(s, &models, p));
        }
    } else {
        v = v.child(submitted(s, p));
    }
    if !c.runs.is_empty() && !c.editing {
        let names: Vec<String> = c.runs.iter().map(|r| r.model.name.clone()).collect();
        let mut pair = row().w_full().gap(12.0).items_start().equal_columns(2);
        for (i, run) in c.runs.iter().enumerate() {
            let model = label(&run.model.name, &names);
            let title = run
                .target
                .map_or_else(|| model.clone(), |t| format!("{model} · {}", t.title()));
            pair = pair.child(answer(s, i, run, &title, p));
        }
        v = v.child(pair);
    }
    v
}

fn setup(s: &State, models: &[LocalModel], p: &Palette) -> El {
    let c = &s.lab.compare;
    let single = s.compare_single(models);
    let names: Vec<String> = models.iter().map(|m| m.name.clone()).collect();
    let mut v = col().key("lab-compare-setup").w_full().gap(14.0);
    if models.len() >= 2 {
        let mut seg = row()
            .key("lab-compare-kind")
            .role("radiogroup")
            .label(l("Comparer", "Compare"))
            .w_full()
            .gap(2.0)
            .padding(2.0)
            .radius(8.0)
            .fill(p.c(0.06))
            .equal_columns(2);
        for (thinking, title) in [
            (false, l("Deux modèles", "Two models")),
            (true, l("Deux cibles de réflexion", "Two thinking targets")),
        ] {
            let on = c.draft.compare_thinking == thinking;
            let b = row()
                .key(format!("lab-compare-kind-{thinking}"))
                .role("radio")
                .focusable(true)
                .label(title)
                .checked(on)
                .h(24.0)
                .center()
                .radius(6.0)
                .child(
                    text(title)
                        .font(style(12.0, if on { 500.0 } else { 400.0 }))
                        .color(if on { p.ink } else { p.secondary() }),
                );
            seg = seg.child(if on {
                b.fill(p.c(0.10))
            } else {
                b.hover_fill(p.c(0.05)).on_press(move |s: &mut State| {
                    s.lab.compare.draft.compare_thinking = thinking;
                    s.compare_sync_draft()
                })
            });
        }
        v = v.child(seg);
    }
    if single {
        v = v.child(model_menu(s, true, single, &names, p)).child(
            row()
                .w_full()
                .gap(12.0)
                .equal_columns(2)
                .child(target_picker(s, true, p))
                .child(target_picker(s, false, p)),
        );
    } else {
        v = v.child(
            row()
                .w_full()
                .gap(12.0)
                .equal_columns(2)
                .child(model_menu(s, true, single, &names, p))
                .child(model_menu(s, false, single, &names, p)),
        );
    }
    let mut head = row()
        .w_full()
        .center_y()
        .child(section_title(l("Prompt commun", "Shared prompt"), None, p))
        .child(el().grow(1.0));
    if c.draft.prompt.text.is_empty() {
        head = head.child(button("lab-compare-example", l("Essayer un exemple", "Try an example"), None, Look::Quiet, 24.0, false, p).on_press(|s: &mut State| {
            s.lab.compare.draft.prompt = rune::TextEdit::new(l("Explique pourquoi la Lune présente toujours la même face à la Terre, en trois phrases.",
                "In three sentences, explain why the Moon always shows the same face to Earth."));
        }));
    }
    v = v.child(
        col()
            .w_full()
            .gap(9.0)
            .padding(14.0)
            .radius(14.0)
            .fill(p.composer.alpha(0.9))
            .border(0.5, p.edge())
            .child(head)
            .child(
                text_input(&c.draft.prompt, style(14.0, 400.0))
                    .key("lab-compare-prompt")
                    .label(l("Prompt commun", "Shared prompt"))
                    .placeholder(
                        l("Saisis une question commune…", "Enter a shared question…"),
                        p.quiet(),
                    )
                    .color(p.ink)
                    .w_full()
                    .min_h(60.0)
                    .max_h(170.0)
                    .on_edit(|s: &mut State| &mut s.lab.compare.draft.prompt)
                    .on_submit(|s: &mut State, _: &mut rune::Tx| s.compare_start()),
            ),
    );
    let start = button(
        "lab-compare-start",
        l("Comparer", "Compare"),
        Some(icon::PLAY),
        Look::Primary,
        34.0,
        !s.compare_can_start(),
        p,
    )
    .help(l("Comparer · ⌘↩", "Compare · ⌘↩"))
    .on_press(|s: &mut State| s.compare_start());
    if single {
        v = v.child(row().child(start));
        if !s.compare_thinking_supported() {
            v = v.child(notice(
                Notice::Info,
                l(
                    "Choisis un modèle avec un réglage de réflexion.",
                    "Choose a model with a thinking control.",
                ),
                p,
            ));
        }
    } else {
        v = v.child(
            row()
                .w_full()
                .gap(14.0)
                .center_y()
                .child(budget_picker(s, p))
                .child(el().grow(1.0))
                .child(start),
        );
    }
    v = v.child(text(if single {
        l("Deux réponses sans outils, avec l’effort par défaut. Le prompt et la limite de sortie de 16 384 tokens laissent plus ou moins de place à chaque cible.",
          "Two tool-free responses at the default effort. The prompt and the 16,384-token output limit determine how much room each target gets.")
    } else { l("Les modèles répondent l’un après l’autre.", "The models run one at a time.") }).font(style(12.0, 400.0)).color(p.quiet()).wrap());
    if c.draft.prompt.text.len() > 65_536 {
        v = v.child(notice(
            Notice::Error,
            l(
                "Le prompt dépasse la limite de 64 Kio.",
                "The prompt exceeds the 64 KiB limit.",
            ),
            p,
        ));
    }
    if let Some(reason) = s.comparison_unavailability() {
        v = v.child(notice(Notice::Info, reason, p))
    }
    if c.editing && !c.runs.is_empty() {
        v = v.child(
            row().child(
                button(
                    "lab-compare-back",
                    l("Revenir aux réponses", "Back to answers"),
                    None,
                    Look::Secondary,
                    30.0,
                    false,
                    p,
                )
                .on_press(|s: &mut State| s.lab.compare.editing = false),
            ),
        );
    }
    v
}

fn model_menu(s: &State, first: bool, single: bool, names: &[String], p: &Palette) -> El {
    let d = &s.lab.compare.draft;
    let selected = if first {
        d.left.clone()
    } else {
        d.right.clone()
    };
    let title = if single {
        l("Modèle", "Model")
    } else if first {
        l("Premier modèle", "First model")
    } else {
        l("Second modèle", "Second model")
    };
    let list = names.to_vec();
    let current = selected.clone();
    row()
        .key(if first {
            "lab-compare-left"
        } else {
            "lab-compare-right"
        })
        .role("button")
        .focusable(true)
        .label(title)
        .help(selected.clone())
        .w_full()
        .h(54.0)
        .px(13.0)
        .gap(12.0)
        .center_y()
        .radius(12.0)
        .fill(p.panel())
        .border(0.5, p.edge().alpha(0.7))
        .hover_fill(p.c(0.075))
        .child(glyph(
            if first { icon::LEFT } else { icon::RIGHT },
            17.0,
            p.secondary(),
        ))
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(3.0)
                .child(text(title).font(style(12.0, 400.0)).color(p.secondary()))
                .child(
                    text(label(&selected, names))
                        .font(style(13.5, 500.0))
                        .color(p.ink)
                        .max_lines(1)
                        .truncate(),
                ),
        )
        .child(glyph(icon::UPDOWN, 9.0, p.quiet()))
        .on_press(move |_: &mut State, tx: &mut rune::Tx| {
            let mut menu = rune::PopupMenu::new();
            for m in &list {
                menu = menu.item(rune::PopupItem::new(m.clone(), m.clone()).checked(*m == current))
            }
            tx.popup_menu(
                menu,
                if first {
                    "lab-compare-left"
                } else {
                    "lab-compare-right"
                },
                move |s: &mut State, picked: Option<&str>, _: &mut rune::Tx| {
                    if let Some(m) = picked {
                        s.compare_pick(first, m)
                    }
                },
            );
        })
}

fn picker(
    key: &'static str,
    title: &str,
    value: String,
    items: Vec<(String, String, bool)>,
    pick: fn(&mut State, &str),
    p: &Palette,
) -> El {
    row()
        .key(key)
        .role("button")
        .focusable(true)
        .label(title.to_string())
        .h(28.0)
        .px(10.0)
        .gap(6.0)
        .center_y()
        .radius(7.0)
        .fill(p.c(0.06))
        .border(0.5, p.c(0.06))
        .child(
            text(value)
                .font(style(12.5, 500.0))
                .color(p.ink)
                .max_lines(1)
                .truncate(),
        )
        .child(el().grow(1.0))
        .child(glyph(icon::UPDOWN, 9.0, p.quiet()))
        .on_press(move |_: &mut State, tx: &mut rune::Tx| {
            let mut menu = rune::PopupMenu::new();
            for (id, t, on) in &items {
                menu = menu.item(rune::PopupItem::new(id.clone(), t.clone()).checked(*on))
            }
            tx.popup_menu(
                menu,
                key,
                move |s: &mut State, picked: Option<&str>, _: &mut rune::Tx| {
                    if let Some(id) = picked {
                        pick(s, id)
                    }
                },
            );
        })
}

fn target_picker(s: &State, first: bool, p: &Palette) -> El {
    let d = &s.lab.compare.draft;
    let current = if first { d.left_target } else { d.right_target };
    let items = Target::ALL
        .iter()
        .enumerate()
        .map(|(i, t)| (i.to_string(), t.title().to_string(), *t == current))
        .collect();
    let title = if first {
        l("Première cible", "First target")
    } else {
        l("Seconde cible", "Second target")
    };
    let pick: fn(&mut State, &str) = if first {
        |s, id| {
            if let Some(t) = id.parse::<usize>().ok().and_then(|i| Target::ALL.get(i)) {
                s.lab.compare.draft.left_target = *t
            }
        }
    } else {
        |s, id| {
            if let Some(t) = id.parse::<usize>().ok().and_then(|i| Target::ALL.get(i)) {
                s.lab.compare.draft.right_target = *t
            }
        }
    };
    col()
        .w_full()
        .gap(5.0)
        .child(text(title).font(style(12.0, 400.0)).color(p.secondary()))
        .child(picker(
            if first {
                "lab-compare-left-target"
            } else {
                "lab-compare-right-target"
            },
            title,
            current.title().into(),
            items,
            pick,
            p,
        ))
}

fn budget_title(b: i64) -> String {
    if b == NO_OUTPUT_LIMIT {
        l("Sans limite de sortie", "No output limit").into()
    } else {
        format!("{b} tokens")
    }
}

fn budget_picker(s: &State, p: &Palette) -> El {
    let current = s.lab.compare.draft.budget;
    let items = std::iter::once(NO_OUTPUT_LIMIT)
        .chain(BUDGETS)
        .map(|b| (b.to_string(), budget_title(b), b == current))
        .collect();
    row().gap(6.0).center_y().help(l("Sans plafond, chaque modèle peut utiliser le reste de son contexte. Un plafond inclut la réflexion.",
        "With no output limit, each model can use its remaining context. A fixed limit includes thinking."))
        .child(text(l("Limite de sortie", "Output limit")).font(style(13.0, 400.0)).color(p.secondary()))
        .child(picker("lab-compare-budget", l("Limite de sortie", "Output limit"), budget_title(current), items,
            |s, id| if let Ok(b) = id.parse::<i64>() { s.lab.compare.draft.budget = b }, p).w(190.0))
}

fn submitted(s: &State, p: &Palette) -> El {
    let c = &s.lab.compare;
    let mut head = row()
        .w_full()
        .gap(8.0)
        .center_y()
        .child(section_title(
            l("Prompt commun", "Shared prompt"),
            Some(icon::QUOTE),
            p,
        ))
        .child(el().grow(1.0));
    if c.running {
        head = head.child(
            button(
                "lab-compare-stop",
                l("Arrêter", "Stop"),
                None,
                Look::Secondary,
                26.0,
                c.cancelled,
                p,
            )
            .on_press(|s: &mut State| s.compare_cancel()),
        );
    } else {
        if card_of(&c.runs, None, None).is_some() {
            head = head.child(
                button(
                    "lab-compare-card",
                    l("Carte de benchmark", "Benchmark card"),
                    Some(icon::CARD),
                    Look::Secondary,
                    26.0,
                    false,
                    p,
                )
                .help(l(
                    "Créer une image à partager avec les mesures de cette comparaison.",
                    "Make a shareable image of this comparison’s measurements.",
                ))
                .on_press(|s: &mut State| s.compare_show_card()),
            );
        }
        if s.lab_sites().len() == 2 {
            head = head.child(
                button(
                    "lab-compare-sites",
                    l("Comparer les sites", "Compare sites"),
                    Some(icon::SPLIT),
                    Look::Secondary,
                    26.0,
                    false,
                    p,
                )
                .on_press(|s: &mut State| s.html.sites = Some(crate::html_page::Viewport::Desktop)),
            );
        }
        head = head.child(
            button(
                "lab-compare-edit",
                l("Modifier", "Edit"),
                None,
                Look::Secondary,
                26.0,
                false,
                p,
            )
            .on_press(|s: &mut State| {
                s.lab.compare.editing = true;
                s.compare_sync_draft();
            }),
        );
    }
    let long = c.prompt.chars().count() > 220
        || c.prompt.chars().take(220).filter(|ch| *ch == '\n').count() > 2;
    let mut prompt = text(c.prompt.clone())
        .font(style(13.5, 400.0))
        .color(p.ink)
        .wrap()
        .selectable(true);
    if long && !c.full_prompt {
        prompt = prompt.max_lines(3).truncate()
    }
    let mut v = card(p, 16.0)
        .key("lab-compare-submitted")
        .gap(10.0)
        .child(head)
        .child(prompt);
    if long {
        v = v.child(
            row().child(
                button(
                    "lab-compare-full",
                    if c.full_prompt {
                        l("Réduire le prompt", "Collapse prompt")
                    } else {
                        l("Voir le prompt entier", "Show full prompt")
                    },
                    None,
                    Look::Quiet,
                    24.0,
                    false,
                    p,
                )
                .on_press(|s: &mut State| s.lab.compare.full_prompt = !s.lab.compare.full_prompt),
            ),
        );
    }
    v.child(
        text(if c.budget == NO_OUTPUT_LIMIT {
            l(
                "Jusqu’à la fin de la réponse ou du contexte",
                "Until the answer ends or the context fills",
            )
            .to_string()
        } else {
            ls(
                format!("Jusqu’à {} tokens par réponse", c.budget),
                format!("Up to {} tokens per response", c.budget),
            )
        })
        .font(style(12.0, 400.0))
        .color(p.quiet()),
    )
}

fn status(run: &Run) -> &'static str {
    match run.phase {
        RunPhase::Waiting => l("En attente", "Waiting"),
        RunPhase::Loading => l("Chargement du modèle…", "Loading model…"),
        RunPhase::Generating => {
            if run.is_thinking {
                l("Réflexion…", "Thinking…")
            } else {
                l("Génération…", "Generating…")
            }
        }
        RunPhase::Complete => l("Terminée", "Complete"),
        RunPhase::Failed => l("Échec", "Failed"),
        RunPhase::Cancelled => l("Arrêtée", "Stopped"),
    }
}

pub fn stop_reason(r: Option<StopReason>) -> Option<&'static str> {
    Some(match r? {
        StopReason::Eos => l("Fin naturelle", "Natural end"),
        StopReason::OutputLimit => l("Plafond atteint", "Output limit"),
        StopReason::ContextFull => l("Contexte plein", "Context full"),
        StopReason::Stopped => l("Arrêt manuel", "Stopped manually"),
        StopReason::Skipped => l("Non démarré", "Not started"),
        StopReason::TimedOut => l("Délai dépassé", "Timed out"),
        StopReason::Interrupted => l("Moteur interrompu", "Engine interrupted"),
        StopReason::Error => l("Erreur", "Error"),
        StopReason::Unknown => l("Non renseignée", "Not reported"),
    })
}

/// `number(_, precision:)`: up to `precision` decimals, in the app's language.
fn number(v: f64, precision: usize) -> String {
    crate::lab_view::decimal(v, 0, precision)
}

pub fn duration(seconds: f64) -> String {
    if seconds < 1.0 {
        format!("{} ms", number(seconds * 1000.0, 0))
    } else {
        format!("{} s", number(seconds, 2))
    }
}

fn reading(
    title: &str,
    value: Option<String>,
    color: rune::Color,
    help: Option<&str>,
    p: &Palette,
) -> El {
    let mut c = col()
        .grow(1.0)
        .min_w(0.0)
        .gap(3.0)
        .label(title.to_string())
        .child(
            text(title)
                .font(style(12.0, 500.0))
                .color(p.secondary())
                .wrap(),
        )
        .child(
            text(value.clone().unwrap_or_else(|| "—".into()))
                .wrap()
                .font(style(17.0, 600.0))
                .color(if value.is_none() {
                    p.secondary()
                } else {
                    color
                }),
        );
    if let Some(h) = help {
        c = c.help(h)
    }
    c
}

fn measured_memory(stats: Option<&Value>) -> Option<(&'static str, String)> {
    let m = stats?.get("memory")?;
    for (field, label) in [
        ("process_footprint_bytes", l("RAM moteur", "Engine RAM")),
        ("mlx_peak_bytes", l("Pic MLX", "MLX peak")),
        (
            "native_metal_allocated_bytes",
            l("Metal alloué", "Metal allocated"),
        ),
    ] {
        if let Some(value) = m
            .get(field)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.)
        {
            return Some((label, format!("{:.2} GiB", value / 1_073_741_824.)));
        }
    }
    None
}

fn answer(s: &State, i: usize, run: &Run, title: &str, p: &Palette) -> El {
    let mut head = row().w_full().gap(8.0).center_y().child(
        text(title.to_string())
            .font(style(15.0, 600.0))
            .color(p.ink)
            .max_lines(2)
            .truncate()
            .grow(1.0)
            .min_w(0.0)
            .help(run.model.name.clone()),
    );
    if run.phase != RunPhase::Complete {
        let busy = matches!(run.phase, RunPhase::Loading | RunPhase::Generating);
        let color = if run.phase == RunPhase::Failed {
            crate::timeline::failure(p)
        } else {
            p.quiet()
        };
        let mut pill = row()
            .gap(6.0)
            .h(22.0)
            .px(9.0)
            .center_y()
            .radius(11.0)
            .fill(p.c(0.055));
        if busy {
            pill = pill.child(
                el().size(6.0, 6.0)
                    .radius(3.0)
                    .fill(color)
                    .opacity(0.5 + 0.5 * (s.clock as f32 * 4.0).sin().abs()),
            )
        }
        head = head.child(pill.child(text(status(run)).font(style(11.5, 500.0)).color(color)));
    }
    let tokens = run.generated_tokens.map(crate::store::grouped);
    let mut v = card(p, 16.0)
        .key(format!("lab-compare-answer-{i}"))
        .gap(14.0)
        .min_w(0.0)
        .child(head)
        .child(
            row()
                .w_full()
                .gap(12.0)
                .child(reading(
                    l("Premier texte", "First text"),
                    run.first_text_seconds.map(duration),
                    p.ink,
                    Some(l(
                        "Délai jusqu’au premier texte visible, après le chargement du modèle.",
                        "Time to the first visible answer text after the model has loaded.",
                    )),
                    p,
                ))
                .child(reading(
                    l("Décodage", "Decode"),
                    run.decode_tps.map(|t| format!("{} tok/s", number(t, 1))),
                    crate::lab_view::output_color(p),
                    None,
                    p,
                )),
        )
        .child(
            row()
                .w_full()
                .gap(12.0)
                .child(reading(
                    l("Temps total", "Total time"),
                    run.total_seconds.map(duration),
                    p.ink,
                    Some(l(
                        "Du début du chargement à la fin de ce passage.",
                        "From the start of model loading to the end of this run.",
                    )),
                    p,
                ))
                .child(reading(
                    l("Tokens", "Tokens"),
                    tokens,
                    p.ink,
                    Some(l(
                        "Tokens générés selon le moteur, réflexion incluse.",
                        "Generated tokens reported by the engine, including thinking.",
                    )),
                    p,
                )),
        )
        .child(reading(
            l("Raison de fin", "Stop reason"),
            stop_reason(run.stop_reason).map(str::to_string),
            p.ink,
            None,
            p,
        ))
        .child(el().w_full().h(0.5).fill(p.edge()));
    if let Some((name, amount)) = measured_memory(run.stats.as_ref()) {
        v = v.child(reading(name, Some(amount), p.ink, None, p));
    }
    if !s.lab.compare.running
        && s.lab.compare.runs.len() == 2
        && s.lab
            .compare
            .runs
            .iter()
            .all(|r| r.phase == RunPhase::Complete && !r.answer.trim().is_empty())
    {
        let on = s.lab.compare.preference == Some(i);
        v = v.child(
            button(
                &format!("lab-prefer-{i}"),
                if on {
                    l("Réponse préférée", "Preferred response")
                } else {
                    l("Je préfère cette réponse", "Prefer this response")
                },
                on.then_some(crate::view::icon::CHECK),
                if on { Look::Primary } else { Look::Secondary },
                28.,
                false,
                p,
            )
            .on_press(move |s: &mut State| {
                let choice = &mut s.lab.compare.preference;
                *choice = (*choice != Some(i)).then_some(i)
            }),
        );
    }
    if !run.answer.is_empty() {
        v = v.child(crate::view::markdown_block(
            &run.answer,
            run.phase == RunPhase::Generating,
            &format!("lab-compare-{i}"),
            s,
            p,
        ));
    }
    if let Some(e) = &run.error {
        v = v.child(notice(Notice::Error, e, p))
    }
    if run.target_reduced_by_context {
        v = v.child(notice(
            Notice::Info,
            l(
                "Le contexte restant a réduit cette cible de réflexion.",
                "The remaining context reduced this thinking target.",
            ),
            p,
        ));
    }
    if run.phase == RunPhase::Complete && run.answer.is_empty() {
        v = v.child(notice(
            Notice::Info,
            l(
                "Le modèle a atteint la limite avant de répondre. Essaie un budget plus élevé.",
                "The model reached the limit before answering. Try a larger output budget.",
            ),
            p,
        ));
    }
    v
}

#[cfg(test)]
#[path = "lab_compare_tests.rs"]
mod tests;
