//! Loopback OpenAI Chat Completions adapter for the resident MLXL3 bridge.

use anyhow::{Context, Result, bail};
use hyper::{
    Body, Request, Response, Server, StatusCode,
    body::{Bytes, HttpBody},
    service::{make_service_fn, service_fn},
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    convert::Infallible,
    net::{IpAddr, SocketAddr, TcpListener},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    task::Poll,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{Mutex, OwnedSemaphorePermit, Semaphore, oneshot},
    time::{Instant, timeout, timeout_at},
};

#[path = "openai_anthropic.rs"]
mod anthropic;
#[path = "openai_ollama.rs"]
mod ollama;
#[path = "openai_io.rs"]
mod transport;

const MAX_BODY: usize = 16 * 1024 * 1024;
const MAX_EVENT: usize = 64 * 1024 * 1024;
const MAX_OUTPUT: usize = 16 * 1024 * 1024;

static NEXT_REQUEST: AtomicU64 = AtomicU64::new(1);

struct Bridge {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

#[derive(Clone, Copy)]
struct Limits {
    body_bytes: usize,
    event_bytes: usize,
    output_bytes: usize,
    body: Duration,
    write: Duration,
    event: Duration,
    generation: Duration,
    send: Duration,
    drain: Duration,
    /// SERVER-2026-12-03-QUEUE: how long a request waits for the bridge, and how many may wait.
    queue: Duration,
    queue_depth: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            body_bytes: MAX_BODY,
            event_bytes: MAX_EVENT,
            output_bytes: MAX_OUTPUT,
            body: Duration::from_secs(10),
            write: Duration::from_secs(10),
            event: Duration::from_secs(300),
            generation: Duration::from_secs(1800),
            send: Duration::from_secs(10),
            drain: Duration::from_secs(10),
            queue: Duration::from_secs(600),
            queue_depth: 16,
        }
    }
}

/// SERVER-2026-12-03-SPECULATION: speculative decoding the server asks the bridge for on every
/// generation, as Desktop does (`mlxl3 serve --mtp-head`, `--dflash-draft`). Proposals are always
/// verified by the target model. Inkling 2 uses its DFlash2 drafter by default without either.
#[derive(Clone, Debug, Default)]
pub struct Speculation {
    pub mtp_head: Option<String>,
    pub mtp_depth: usize,
    pub dflash_draft: Option<String>,
    pub dflash_mode: usize,
}

impl Speculation {
    /// Adds the configured drafter to a bridge `generate` request. A DFlash2 drafter on a target
    /// whose DFlash2 path is greedy-only (Flash Next) is used only for greedy requests.
    fn apply(&self, request: &mut Value, bridge_info: &Value) {
        if let Some(head) = &self.mtp_head {
            request["mtp"] = json!(true);
            request["mtp_head_path"] = json!(head);
            request["mtp_depth"] = json!(self.mtp_depth.max(1));
        } else if let Some(draft) = &self.dflash_draft {
            let greedy = request["temperature"].as_f64() == Some(0.0)
                && request["repetition_penalty"].as_f64() == Some(1.0)
                && request["presence_penalty"].as_f64() == Some(0.0)
                && request["frequency_penalty"].as_f64().unwrap_or_default() == 0.;
            if greedy || bridge_info["dflash_sampling_supported"] == true {
                request["dflash2"] = json!(true);
                request["dflash_draft_path"] = json!(draft);
                request["dflash_mode"] = json!(self.dflash_mode.max(1));
            }
        }
    }
}

struct State {
    model: String,
    api_key: String,
    bridge_info: Value,
    bridge: Mutex<Bridge>,
    child: Arc<Mutex<Child>>,
    admission: Arc<Semaphore>,
    /// Requests waiting for the bridge.
    waiting: AtomicUsize,
    healthy: AtomicBool,
    limits: Limits,
    speculation: Speculation,
}

impl State {
    async fn bridge_alive(&self) -> bool {
        if !self.healthy.load(Ordering::Acquire) {
            return false;
        }
        if !matches!(self.child.lock().await.try_wait(), Ok(None)) {
            self.healthy.store(false, Ordering::Release);
            return false;
        }
        true
    }

    async fn request_cancel(&self) {
        // try_wait can reap a dead PID. Keep identity and signal under the same lock.
        let mut child = self.child.lock().await;
        if matches!(child.try_wait(), Ok(None)) {
            if let Some(pid) = child.id() {
                cancel(pid);
            }
        } else {
            self.healthy.store(false, Ordering::Release);
        }
    }

    async fn invalidate(&self) {
        self.healthy.store(false, Ordering::Release);
        if let Err(error) = cleanup_child(&self.child, self.limits.drain).await {
            eprintln!("MLXL3 bridge cleanup failed: {error:#}");
        }
    }
}

fn listen_addr(host: &str, port: u16, api_key: &str) -> Result<SocketAddr> {
    let ip = if let Some(inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        IpAddr::V6(inner.parse().context("invalid IPv6 listen address")?)
    } else {
        host.parse::<IpAddr>().context("invalid listen address")?
    };
    if !ip.is_loopback() && api_key.is_empty() {
        bail!("an API key is required when listening outside loopback");
    }
    Ok(SocketAddr::new(ip, port))
}

fn shutdown_signal() -> Result<impl std::future::Future<Output = ()>> {
    #[cfg(unix)]
    {
        // Register both handlers before spawning the model process.
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        let mut interrupt =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
        Ok(async move {
            tokio::select! {
                _ = terminate.recv() => {},
                _ = interrupt.recv() => {},
            }
        })
    }
    #[cfg(not(unix))]
    Ok(async {
        let _ = tokio::signal::ctrl_c().await;
    })
}

async fn cleanup_child(child: &Mutex<Child>, wait: Duration) -> Result<()> {
    let mut child = child.lock().await;
    if matches!(child.try_wait(), Ok(Some(_))) {
        return Ok(());
    }
    // A concurrent exit may make kill fail; wait still determines whether it was reaped.
    let _ = child.start_kill();
    timeout(wait, child.wait())
        .await
        .context("bridge cleanup timed out; child reap is unconfirmed")?
        .context("cannot reap bridge child")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)] // one call site per front end; each value is distinct
async fn serve_resident(
    child: Arc<Mutex<Child>>,
    listener: TcpListener,
    model: &str,
    api_key: &str,
    limits: Limits,
    speculation: Speculation,
    startup_timeout: Duration,
    shutdown: impl std::future::Future<Output = ()>,
) -> Result<()> {
    let stderr = child.lock().await.stderr.take().map(|stderr| {
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr);
            let mut bytes = Vec::new();
            loop {
                bytes.clear();
                match (&mut reader)
                    .take(64 * 1024)
                    .read_until(b'\n', &mut bytes)
                    .await
                {
                    Ok(0) | Err(_) => break,
                    Ok(_) => eprintln!("mlxl3 bridge: {}", String::from_utf8_lossy(&bytes)),
                }
            }
        })
    });
    let result: Result<()> = async {
        let (stdin, stdout) = {
            let mut process = child.lock().await;
            (process.stdin.take().context("bridge stdin unavailable")?,
                process.stdout.take().context("bridge stdout unavailable")?)
        };
        let mut stdout = BufReader::new(stdout);
        let mut shutdown = std::pin::pin!(shutdown);
        let ready = tokio::select! {
            _ = &mut shutdown => return Ok(()),
            result = timeout(startup_timeout, async {
                let mut line = Vec::new();
                loop {
                    let event = read_event(&mut stdout, &mut line, limits.event_bytes)
                        .await.map_err(anyhow::Error::msg)?;
                    match event["type"].as_str() {
                        Some("ready") => return Ok::<_, anyhow::Error>(event),
                        Some("error") => bail!("{}", event["message"].as_str().unwrap_or("model load failed")),
                        _ => {}
                    }
                }
            }) => result.context("model load timed out")??,
        };
        let actual_port = listener.local_addr()?.port();
        let state = Arc::new(State {
            model: model.to_owned(),
            api_key: api_key.to_owned(),
            bridge_info: bridge_capabilities(&ready),
            bridge: Mutex::new(Bridge { stdin, stdout }),
            child: child.clone(),
            admission: Arc::new(Semaphore::new(1)),
            waiting: AtomicUsize::new(0),
            healthy: AtomicBool::new(true),
            limits,
            speculation,
        });
        let service = make_service_fn(move |_| {
            let state = state.clone();
            async move { Ok::<_, Infallible>(service_fn(move |request| handle(request, state.clone()))) }
        });
        let server = Server::builder(transport::Incoming::new(listener, limits.send)?)
            .http1_header_read_timeout(limits.body)
            .serve(service);
        println!("{}", json!({"type":"ready","model":model,"port":actual_port}));
        use std::io::Write;
        std::io::stdout().flush()?;
        tokio::select! {
            result = server => result.context("OpenAI HTTP server failed"),
            _ = &mut shutdown => Ok(()),
        }
    }.await;
    // Every startup/server exit passes here, including malformed ready and shutdown during load.
    let cleanup = cleanup_child(&child, limits.drain).await;
    let stderr_cleanup: Result<()> = if let Some(mut stderr) = stderr {
        match timeout(limits.drain, &mut stderr).await {
            Ok(result) => result.context("bridge stderr task failed"),
            Err(_) => {
                stderr.abort();
                let _ = stderr.await;
                Err(anyhow::anyhow!(
                    "bridge stderr drainage timed out; task aborted and joined"
                ))
            }
        }
    } else {
        Ok(())
    };
    if let Err(error) = cleanup {
        eprintln!("MLXL3 bridge cleanup failed: {error:#}");
        return Err(result
            .err()
            .unwrap_or(error)
            .context("bridge cleanup was not confirmed"));
    }
    if let Err(error) = stderr_cleanup {
        eprintln!("MLXL3 stderr cleanup failed: {error:#}");
        return Err(result
            .err()
            .unwrap_or(error)
            .context("bridge stderr did not drain normally"));
    }
    result
}

#[cfg_attr(not(all(feature = "mlx", feature = "chat")), allow(dead_code))]
pub async fn serve(
    registry: Option<&Path>,
    model: &str,
    host: &str,
    port: u16,
    api_key: &str,
    context_length: i32,
    speculation: Speculation,
) -> Result<()> {
    let addr = listen_addr(host, port, api_key)?;
    let listener = TcpListener::bind(addr).context("cannot bind OpenAI API")?;
    listener.set_nonblocking(true)?;
    let shutdown = shutdown_signal()?;
    let executable = std::env::current_exe()?;
    let mut command = Command::new(executable);
    if let Some(registry) = registry {
        command.arg("--registry").arg(registry);
    }
    let child = command
        .arg("bridge")
        .arg(model)
        .arg("--context-length")
        .arg(context_length.to_string())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("cannot start resident bridge")?;
    serve_resident(
        Arc::new(Mutex::new(child)),
        listener,
        model,
        api_key,
        Limits::default(),
        speculation,
        Duration::from_secs(180),
        shutdown,
    )
    .await
}

fn cancel(pid: u32) {
    #[cfg(unix)]
    unsafe {
        libc::kill(pid as i32, libc::SIGUSR1);
    }
    #[cfg(not(unix))]
    let _ = pid;
}

fn json_response(status: StatusCode, value: Value) -> Response<Body> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from(value.to_string()))
        .expect("valid response")
}

fn bounded_error(message: &str) -> &str {
    let mut end = message.len().min(4096);
    while !message.is_char_boundary(end) {
        end -= 1;
    }
    &message[..end]
}

fn error(status: StatusCode, message: impl Into<String>) -> Response<Body> {
    let message = message.into();
    json_response(
        status,
        json!({"error":{"message":bounded_error(&message),"type":"invalid_request_error"}}),
    )
}

/// Ready-event key under which a bridge reports the `reasoning_effort` levels a probe of its chat
/// template does not reject. The server publishes it under the same name.
pub(crate) const REASONING_EFFORT_TEMPLATE_LEVELS: &str = "reasoning_effort_template_levels";

/// A level name the server republishes from the ready event: 1 to 16 lower-case ASCII letters.
fn public_level_name(level: &str) -> bool {
    !level.is_empty() && level.len() <= 16 && level.bytes().all(|b| b.is_ascii_lowercase())
}

fn prefill_counts(event: &Value) -> Option<(u64, u64)> {
    let done = event.get("completed")?.as_u64()?;
    let total = event.get("total")?.as_u64()?;
    (event["phase"] == "prefill" && total > 0 && done <= total && total <= i32::MAX as u64)
        .then_some((done, total))
}

fn bridge_capabilities(ready: &Value) -> Value {
    let mut public = serde_json::Map::new();
    for key in [
        "mtp_supported",
        // the bridge verifies MTP drafts by exact speculative sampling: Desktop's Agent mode
        // keeps its sampling settings with MTP only when the server says so
        "mtp_sampling_supported",
        "dflash_supported",
        "memory_saver_supported",
        "images_supported",
        "dflash_sampling_supported",
        "embeddings_supported",
        "chat_supported",
    ] {
        if let Some(value) = ready[key].as_bool() {
            public.insert(key.into(), json!(value));
        }
    }
    // Short lower-case level names only; anything else in the ready event is dropped.
    if let Some(levels) = ready[REASONING_EFFORT_TEMPLATE_LEVELS].as_array() {
        let levels: Vec<&str> = levels
            .iter()
            .filter_map(Value::as_str)
            .filter(|level| public_level_name(level))
            .take(16)
            .collect();
        public.insert(REASONING_EFFORT_TEMPLATE_LEVELS.into(), json!(levels));
    }
    for key in [
        "bridge_protocol",
        "model_context_limit",
        "context_limit",
        "embedding_dimensions",
    ] {
        if let Some(value) = ready[key].as_u64().filter(|n| *n <= i32::MAX as u64) {
            public.insert(key.into(), json!(value));
        }
    }
    for key in ["runtime_version", "mlx_version", "backend"] {
        if let Some(value) = ready[key].as_str().filter(|s| {
            !s.is_empty()
                && s.len() <= 64
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'+' | b'-'))
        }) {
            public.insert(key.into(), json!(value));
        }
    }
    Value::Object(public)
}

fn api_capabilities(state: &State) -> Value {
    let images = state.bridge_info["images_supported"]
        .as_bool()
        .unwrap_or(false);
    json!({"schema":1,"model":state.model,
        "api":{"chat_completions":true,"stream":true,"stream_usage":true,"text_only":!images,
            "sampling":{"temperature":true,"top_k":true,"repetition_penalty":true,
                "top_p":true,"min_p":true,"frequency_penalty":true,"presence_penalty":true},
            "stop_sequences":true,"tool_calls":true,"tool_choice":["auto","none"],"json_schema":true,"validated_json":true,"constrained_decoding":false,
            "response_formats":["text","json_object","json_schema"],"images":images,
            "seed":true,"logit_bias":false,"multiple_choices":false,
            "mtp":state.speculation.mtp_head.is_some(),
            "dflash":state.speculation.dflash_draft.is_some(),
            "chat_template_kwargs":["preserve_thinking"],
            "reasoning_effort":cfg!(feature = "chat"),
            "anthropic_messages":true,"ollama":true,"queue_depth":state.limits.queue_depth,
            "embeddings":state.bridge_info["embeddings_supported"] == true,
            "chat":state.bridge_info["chat_supported"] != false},
        "bridge":state.bridge_info})
}

fn loopback_authority(authority: &str) -> bool {
    if authority
        .bytes()
        .any(|b| matches!(b, b'@' | b'/' | b'?' | b'#'))
    {
        return false;
    }
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let Some((host, suffix)) = rest.split_once(']') else {
            return false;
        };
        if host.parse::<std::net::Ipv6Addr>().is_err() {
            return false;
        }
        if suffix.is_empty() {
            (host, None)
        } else if let Some(port) = suffix.strip_prefix(':') {
            (host, Some(port))
        } else {
            return false;
        }
    } else if let Some((host, port)) = authority.split_once(':') {
        (host, Some(port))
    } else {
        (authority, None)
    };
    if port.is_some_and(|port| {
        port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) || port.parse::<u16>().is_err()
    }) {
        return false;
    }
    host.eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn origin_allowed(origin: &str) -> bool {
    let Some((scheme, authority)) = origin.split_once("://") else {
        return false;
    };
    (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
        && loopback_authority(authority)
}

async fn handle(request: Request<Body>, state: Arc<State>) -> Result<Response<Body>, Infallible> {
    let hosts: Vec<_> = request.headers().get_all("host").iter().collect();
    if hosts.len() > 1
        || (state.api_key.is_empty()
            && hosts
                .first()
                .is_some_and(|value| !value.to_str().is_ok_and(loopback_authority)))
    {
        return Ok(error(
            StatusCode::FORBIDDEN,
            "Host is not allowed without an API key",
        ));
    }
    let origins: Vec<_> = request.headers().get_all("origin").iter().collect();
    let origin = match origins.as_slice() {
        [] => None,
        [value] if value.to_str().is_ok_and(origin_allowed) => Some((*value).clone()),
        _ => return Ok(error(StatusCode::FORBIDDEN, "Origin is not allowed")),
    };
    let mut response = handle_inner(request, state).await;
    response
        .headers_mut()
        .insert("vary", hyper::header::HeaderValue::from_static("Origin"));
    if let Some(origin) = origin {
        response
            .headers_mut()
            .insert("access-control-allow-origin", origin);
    }
    Ok(response)
}

/// The API a path belongs to: it decides the shape of error bodies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Flavor {
    OpenAi,
    Anthropic,
    Ollama,
}

impl Flavor {
    fn of(path: &str) -> Self {
        if path == "/v1/messages" || path.starts_with("/v1/messages/") {
            Self::Anthropic
        } else if path == "/" || path.starts_with("/api/") {
            Self::Ollama
        } else {
            Self::OpenAi
        }
    }

    fn error(self, status: StatusCode, message: impl Into<String>) -> Response<Body> {
        let message = message.into();
        match self {
            Self::OpenAi => error(status, message),
            Self::Anthropic => json_response(
                status,
                anthropic::error_body(status, bounded_error(&message)),
            ),
            Self::Ollama => json_response(status, json!({"error":bounded_error(&message)})),
        }
    }
}

/// Every path this server answers, for CORS preflights.
const ROUTES: &[&str] = &[
    "/",
    "/health",
    "/ready",
    "/v1/models",
    "/v1/capabilities",
    "/v1/chat/completions",
    "/v1/messages",
    "/api/version",
    "/api/tags",
    "/api/ps",
    "/api/show",
    "/api/chat",
    "/api/generate",
    "/v1/embeddings",
    "/api/embed",
    "/api/embeddings",
];

/// Request headers a browser client may send.
const ALLOWED_HEADERS: &[&str] = &[
    "authorization",
    "content-type",
    "x-api-key",
    "anthropic-version",
    "anthropic-beta",
    "anthropic-dangerous-direct-browser-access",
];

/// Equal byte strings, compared in a time that does not depend on the first different byte.
fn same_secret(given: &[u8], expected: &[u8]) -> bool {
    given.len() == expected.len()
        && given
            .iter()
            .zip(expected)
            .fold(0u8, |different, (a, b)| different | (a ^ b))
            == 0
}

/// SEC-2026-12-01-KEY: the session key, as `Authorization: Bearer <key>` (OpenAI, Ollama) or
/// `x-api-key: <key>` (Anthropic). Each header at most once; every one sent must match.
fn authorized(state: &State, headers: &hyper::HeaderMap) -> bool {
    if state.api_key.is_empty() {
        return true;
    }
    let bearer: Vec<_> = headers.get_all("authorization").iter().collect();
    let keys: Vec<_> = headers.get_all("x-api-key").iter().collect();
    if bearer.len() > 1 || keys.len() > 1 || (bearer.is_empty() && keys.is_empty()) {
        return false;
    }
    let expected = state.api_key.as_bytes();
    bearer.iter().all(|value| {
        value
            .as_bytes()
            .strip_prefix(b"Bearer ")
            .is_some_and(|given| same_secret(given, expected))
    }) && keys
        .iter()
        .all(|value| same_secret(value.as_bytes(), expected))
}

/// Leaves the waiting count when a queued request is admitted, refused or dropped.
struct Waiting<'a>(&'a AtomicUsize);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// SERVER-2026-12-03-QUEUE: the bridge serves one generation at a time. A request waits its
/// turn (first come, first served) for up to `limits.queue`, behind at most `limits.queue_depth`
/// others; beyond that it gets 429. A client that disconnects while waiting leaves the queue.
async fn admit(state: &Arc<State>) -> Option<OwnedSemaphorePermit> {
    if let Ok(permit) = state.admission.clone().try_acquire_owned() {
        return Some(permit);
    }
    let ahead = state.waiting.fetch_add(1, Ordering::AcqRel);
    let _waiting = Waiting(&state.waiting);
    if ahead >= state.limits.queue_depth {
        return None;
    }
    timeout(state.limits.queue, state.admission.clone().acquire_owned())
        .await
        .ok()?
        .ok()
}

async fn handle_inner(request: Request<Body>, state: Arc<State>) -> Response<Body> {
    let path = request.uri().path().to_owned();
    let path = path.as_str();
    let flavor = Flavor::of(path);
    let method = request.method().clone();
    if method == hyper::Method::OPTIONS {
        if !ROUTES.contains(&path) {
            return error(StatusCode::NOT_FOUND, "Unsupported endpoint");
        }
        if request
            .headers()
            .get("access-control-request-method")
            .is_some_and(|method| method != "GET" && method != "POST")
            || request
                .headers()
                .get("access-control-request-headers")
                .is_some_and(|value| {
                    value.to_str().map_or(true, |headers| {
                        headers.split(',').any(|name| {
                            !ALLOWED_HEADERS.contains(&name.trim().to_ascii_lowercase().as_str())
                        })
                    })
                })
        {
            return error(StatusCode::BAD_REQUEST, "Unsupported preflight request");
        }
        return Response::builder()
            .status(StatusCode::NO_CONTENT)
            .header("access-control-allow-methods", "GET, POST, OPTIONS")
            .header("access-control-allow-headers", ALLOWED_HEADERS.join(", "))
            .body(Body::empty())
            .expect("valid preflight response");
    }
    // Ollama clients probe the root before anything else.
    if (method == hyper::Method::GET || method == hyper::Method::HEAD) && path == "/" {
        return Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/plain; charset=utf-8")
            .body(if method == hyper::Method::HEAD {
                Body::empty()
            } else {
                Body::from("MLXL3 is running")
            })
            .expect("valid root response");
    }
    if method == hyper::Method::GET && matches!(path, "/health" | "/ready") {
        let healthy = state.bridge_alive().await;
        let busy = state.admission.available_permits() == 0;
        let ready = healthy && !busy;
        let status = if path == "/health" || ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };
        return json_response(
            status,
            json!({"status":if path == "/health" {"ok"} else if ready {"ready"} else {"unavailable"}, "ready":ready,"busy":busy,"bridge_healthy":healthy}),
        );
    }
    if !authorized(&state, request.headers()) {
        return flavor.error(StatusCode::UNAUTHORIZED, "Invalid API key");
    }
    if method == hyper::Method::GET {
        let running = state.admission.available_permits() == 0;
        let model = |id: &str| json!({"id":id,"object":"model","owned_by":"mlxl3","created":0});
        return match path {
            "/v1/capabilities" => json_response(StatusCode::OK, api_capabilities(&state)),
            "/v1/models" => json_response(
                StatusCode::OK,
                json!({"object":"list","data":[model(&state.model)]}),
            ),
            _ if path.strip_prefix("/v1/models/") == Some(state.model.as_str()) => {
                json_response(StatusCode::OK, model(&state.model))
            }
            "/api/version" => json_response(
                StatusCode::OK,
                json!({"version":ollama::API_VERSION,"mlxl3":state.bridge_info["runtime_version"]}),
            ),
            "/api/tags" => json_response(
                StatusCode::OK,
                ollama::model_list(&state.model, &state.bridge_info, false),
            ),
            "/api/ps" => json_response(
                StatusCode::OK,
                ollama::model_list(&state.model, &state.bridge_info, running),
            ),
            _ => flavor.error(StatusCode::NOT_FOUND, "Unsupported endpoint"),
        };
    }
    let endpoint = match (method == hyper::Method::POST, path) {
        (true, "/v1/chat/completions") => Endpoint::Chat,
        (true, "/v1/messages") => Endpoint::Messages,
        (true, "/api/chat") => Endpoint::Ollama(ollama::Endpoint::Chat),
        (true, "/api/generate") => Endpoint::Ollama(ollama::Endpoint::Generate),
        (true, "/api/show") => Endpoint::Show,
        (true, "/v1/embeddings") => Endpoint::Embeddings(EmbeddingApi::OpenAi),
        (true, "/api/embed") => Endpoint::Embeddings(EmbeddingApi::Ollama),
        (true, "/api/embeddings") => Endpoint::Embeddings(EmbeddingApi::OllamaLegacy),
        _ => return flavor.error(StatusCode::NOT_FOUND, "Unsupported endpoint"),
    };
    // SERVER-2026-12-03-EMBED: an encoder makes embeddings only, a chat model text only.
    let embeddings = state.bridge_info["embeddings_supported"] == true;
    match endpoint {
        Endpoint::Embeddings(_) if !embeddings => {
            return flavor.error(
                StatusCode::BAD_REQUEST,
                "This model does not make embeddings; serve an embedding model (for example LFM2.5-Embedding) for this endpoint",
            );
        }
        Endpoint::Chat | Endpoint::Messages | Endpoint::Ollama(_)
            if state.bridge_info["chat_supported"] == false =>
        {
            return flavor.error(
                StatusCode::BAD_REQUEST,
                "This model makes embeddings only; use /v1/embeddings or /api/embed",
            );
        }
        _ => {}
    }
    if endpoint == Endpoint::Show {
        // Read only to check it is JSON; there is one model whatever it names.
        return match read_body(request, &state, flavor).await {
            Ok(_) => json_response(
                StatusCode::OK,
                ollama::show(&state.model, &state.bridge_info),
            ),
            Err(response) => *response,
        };
    }
    if !state.bridge_alive().await {
        return flavor.error(
            StatusCode::SERVICE_UNAVAILABLE,
            "MLXL3 bridge is unavailable",
        );
    }
    let Some(permit) = admit(&state).await else {
        let mut response =
            flavor.error(StatusCode::TOO_MANY_REQUESTS, "MLXL3 is busy; retry later");
        response
            .headers_mut()
            .insert("retry-after", hyper::header::HeaderValue::from_static("1"));
        return response;
    };
    let input = match read_body(request, &state, flavor).await {
        Ok(input) => input,
        Err(response) => return *response,
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    if let Endpoint::Embeddings(api) = endpoint {
        return embeddings_response(state, permit, api, &input, flavor).await;
    }
    let serial = NEXT_REQUEST.fetch_add(1, Ordering::Relaxed);
    let (chat, wire) = match endpoint {
        Endpoint::Chat => (
            Ok(input.clone()),
            Wire::OpenAi {
                include_usage: input["stream_options"]["include_usage"]
                    .as_bool()
                    .unwrap_or(false),
            },
        ),
        Endpoint::Messages => (
            anthropic::translate(&input, &state.model),
            Wire::Anthropic(anthropic::Stream::new(anthropic::omits_thinking(&input))),
        ),
        Endpoint::Ollama(kind) => (
            match kind {
                ollama::Endpoint::Chat => ollama::translate_chat(&input, &state.model),
                ollama::Endpoint::Generate => {
                    match ollama::translate_generate(&input, &state.model) {
                        Ok(Some(chat)) => Ok(chat),
                        Ok(None) => {
                            let ctx = Ctx::new(&state, String::new(), created);
                            return json_response(StatusCode::OK, ollama::loaded(&ctx));
                        }
                        Err(error) => Err(error),
                    }
                }
            },
            Wire::Ollama(ollama::Stream { endpoint: kind }),
        ),
        Endpoint::Show | Endpoint::Embeddings(_) => unreachable!("answered above"),
    };
    let chat = match chat {
        Ok(chat) => chat,
        Err(err) => return flavor.error(StatusCode::BAD_REQUEST, err),
    };
    if !state.bridge_info["images_supported"]
        .as_bool()
        .unwrap_or(false)
        && chat["messages"].as_array().is_some_and(|messages| {
            messages.iter().any(|m| {
                m["content"]
                    .as_array()
                    .is_some_and(|parts| parts.iter().any(|p| p["type"] == "image_url"))
            })
        })
    {
        return flavor.error(
            StatusCode::BAD_REQUEST,
            "This model does not support images",
        );
    }
    let mut request = match bridge_request(&chat, &state.model) {
        Ok(request) => request,
        Err(err) => return flavor.error(StatusCode::BAD_REQUEST, err),
    };
    if let Err(err) = template_reasoning_effort(&request, &state.bridge_info) {
        return flavor.error(StatusCode::BAD_REQUEST, err);
    }
    state.speculation.apply(&mut request, &state.bridge_info);
    let id = match &wire {
        Wire::OpenAi { .. } | Wire::Ollama(_) => {
            format!("chatcmpl-{}-{serial}", std::process::id())
        }
        Wire::Anthropic(_) => format!("msg_{}_{serial}", std::process::id()),
    };
    let ctx = Ctx::new(&state, id, created);
    if chat["stream"].as_bool().unwrap_or(false) {
        let content_type = wire.content_type();
        let (sender, body) = Body::channel();
        tokio::spawn(async move {
            let _permit = permit;
            let mut sink = Some(Sink { sender, wire });
            let result = generate(&state, request, &ctx, &mut sink, &mut None).await;
            if let Some(Sink {
                mut sender,
                mut wire,
            }) = sink
            {
                let tail = match &result {
                    Ok(output) => wire.finish(&ctx, output),
                    Err(err) => wire.failure(bounded_error(err)),
                };
                let _ = send_bytes(&mut sender, tail.as_bytes(), state.limits.send).await;
            }
        });
        return Response::builder()
            .status(StatusCode::OK)
            .header("content-type", content_type)
            .header("cache-control", "no-cache")
            .body(body)
            .expect("valid stream response");
    }
    let (reply, receiver) = oneshot::channel();
    let worker_state = state.clone();
    let worker_ctx = ctx.clone();
    tokio::spawn(async move {
        let mut reply = Some(reply);
        let result = generate(&worker_state, request, &worker_ctx, &mut None, &mut reply).await;
        if let Some(reply) = reply {
            let _ = reply.send(result.map(|output| (output, permit)));
        }
    });
    match receiver.await {
        Ok(Ok((output, permit))) => {
            completion_response(wire.complete(&ctx, &output), permit, state.limits.send)
        }
        Ok(Err(err)) => flavor.error(StatusCode::BAD_GATEWAY, err),
        Err(_) => flavor.error(StatusCode::BAD_GATEWAY, "MLXL3 generation worker stopped"),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Endpoint {
    Chat,
    Messages,
    Ollama(ollama::Endpoint),
    Show,
    Embeddings(EmbeddingApi),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EmbeddingApi {
    /// `POST /v1/embeddings`
    OpenAi,
    /// `POST /api/embed`
    Ollama,
    /// `POST /api/embeddings`, Ollama's older single-prompt form
    OllamaLegacy,
}

/// Most texts one embedding request may carry.
const MAX_EMBEDDING_INPUTS: usize = 2048;

/// The texts and the `truncate` choice of an embedding request, checked.
fn embedding_inputs(
    api: EmbeddingApi,
    input: &Value,
    dimensions: Option<u64>,
) -> Result<(Vec<String>, bool), String> {
    let object = input.as_object().ok_or("request must be an object")?;
    let known: &[&str] = match api {
        EmbeddingApi::OpenAi => &["model", "input", "encoding_format", "dimensions", "user"],
        EmbeddingApi::Ollama => &[
            "model",
            "input",
            "truncate",
            "options",
            "keep_alive",
            "dimensions",
        ],
        EmbeddingApi::OllamaLegacy => &["model", "prompt", "options", "keep_alive"],
    };
    if let Some(key) = object.keys().find(|key| !known.contains(&key.as_str())) {
        return Err(format!("{key} is not supported by MLXL3"));
    }
    if object.get("dimensions").is_some_and(|asked| {
        !asked.is_null() && (asked.as_u64().is_none() || asked.as_u64() != dimensions)
    }) {
        return Err(format!(
            "dimensions must be {} for this model",
            dimensions.map_or("its own size".into(), |d| d.to_string())
        ));
    }
    let field = if api == EmbeddingApi::OllamaLegacy {
        "prompt"
    } else {
        "input"
    };
    let texts: Vec<String> = match object.get(field) {
        Some(Value::String(text)) => vec![text.clone()],
        Some(Value::Array(items)) if items.iter().all(Value::is_string) => items
            .iter()
            .filter_map(|item| item.as_str().map(str::to_owned))
            .collect(),
        Some(Value::Array(_)) => {
            return Err(format!(
                "{field} must be text; token arrays are not supported by MLXL3"
            ));
        }
        _ => return Err(format!("{field} must be a string or an array of strings")),
    };
    if texts.is_empty() || texts.len() > MAX_EMBEDDING_INPUTS {
        return Err(format!(
            "{field} must hold 1 to {MAX_EMBEDDING_INPUTS} texts"
        ));
    }
    if texts.iter().any(String::is_empty) && api == EmbeddingApi::OpenAi {
        return Err("input texts must not be empty".into());
    }
    let truncate = match object.get("truncate") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(truncate)) => *truncate,
        Some(_) => return Err("truncate must be a boolean".into()),
    };
    if api == EmbeddingApi::OpenAi
        && object
            .get("encoding_format")
            .is_some_and(|format| !format.is_null() && format != "float" && format != "base64")
    {
        return Err("encoding_format must be \"float\" or \"base64\"".into());
    }
    Ok((texts, truncate))
}

/// Little-endian f32 bytes in base64, as OpenAI's `encoding_format: "base64"`.
fn base64_floats(vector: &[f32]) -> String {
    use base64::Engine as _;
    let bytes: Vec<u8> = vector
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Why an embedding failed: the request itself (400) or the bridge (502).
#[derive(Debug)]
enum EmbedError {
    Request(String),
    Bridge(String),
}

impl From<&str> for EmbedError {
    fn from(message: &str) -> Self {
        Self::Bridge(message.into())
    }
}

impl From<String> for EmbedError {
    fn from(message: String) -> Self {
        Self::Bridge(message)
    }
}

type EmbedReply = oneshot::Sender<Result<(Vec<Vec<f32>>, u64), EmbedError>>;

/// One `embed` round trip with the bridge: unit vectors in input order and the tokens read.
async fn embed(
    state: &State,
    request: Value,
    reply: &mut Option<EmbedReply>,
) -> Result<(Vec<Vec<f32>>, u64), EmbedError> {
    let mut bridge = state.bridge.lock().await;
    if reply.as_ref().is_some_and(EmbedReply::is_closed) {
        return Err("HTTP client disconnected".into());
    }
    let deadline = Instant::now() + state.limits.generation;
    let written = timeout(state.limits.write, async {
        bridge
            .stdin
            .write_all(format!("{request}\n").as_bytes())
            .await?;
        bridge.stdin.flush().await
    })
    .await;
    if !matches!(written, Ok(Ok(()))) {
        state.invalidate().await;
        return Err("MLXL3 bridge write failed or timed out".into());
    }
    let expected = request["input"].as_array().map_or(0, Vec::len);
    let mut line = Vec::new();
    loop {
        let event_deadline = (Instant::now() + state.limits.event).min(deadline);
        let closed = async {
            match reply.as_mut() {
                Some(reply) => reply.closed().await,
                None => std::future::pending().await,
            }
        };
        let event = tokio::select! {
            _ = closed => {
                cancel_and_drain(state, &mut bridge, &request["request_id"], &mut line).await;
                return Err("HTTP client disconnected".into());
            }
            event = timeout_at(event_deadline, read_event(&mut bridge.stdout, &mut line, state.limits.event_bytes)) => event,
        };
        let event = match event {
            Ok(Ok(event)) => event,
            Ok(Err(err)) => {
                state.invalidate().await;
                return Err(err.into());
            }
            Err(_) => {
                cancel_and_drain(state, &mut bridge, &request["request_id"], &mut line).await;
                return Err("MLXL3 embedding timed out".into());
            }
        };
        if event["request_id"] != request["request_id"] {
            continue;
        }
        match event["type"].as_str() {
            Some("embeddings") => {
                let vectors: Option<Vec<Vec<f32>>> = event["data"].as_array().and_then(|rows| {
                    rows.iter()
                        .map(|row| {
                            row.as_array()?
                                .iter()
                                .map(|value| value.as_f64().map(|value| value as f32))
                                .collect::<Option<Vec<f32>>>()
                                .filter(|row| !row.is_empty() && row.iter().all(|v| v.is_finite()))
                        })
                        .collect()
                });
                let tokens = event["prompt_tokens"].as_u64();
                return match (vectors, tokens) {
                    (Some(vectors), Some(tokens))
                        if vectors.len() == expected
                            && vectors.iter().all(|row| row.len() == vectors[0].len()) =>
                    {
                        Ok((vectors, tokens))
                    }
                    _ => {
                        state.invalidate().await;
                        Err("Invalid bridge embeddings".into())
                    }
                };
            }
            Some("error") => {
                let message =
                    bounded_error(event["message"].as_str().unwrap_or("embedding failed"));
                return Err(if event["invalid_request"] == true {
                    EmbedError::Request(message.into())
                } else {
                    EmbedError::Bridge(message.into())
                });
            }
            Some("cancelled") => return Err("embedding cancelled".into()),
            _ => {}
        }
    }
}

/// `/v1/embeddings`, `/api/embed` and `/api/embeddings`.
async fn embeddings_response(
    state: Arc<State>,
    permit: OwnedSemaphorePermit,
    api: EmbeddingApi,
    input: &Value,
    flavor: Flavor,
) -> Response<Body> {
    let dimensions = state.bridge_info["embedding_dimensions"].as_u64();
    let (texts, truncate) = match embedding_inputs(api, input, dimensions) {
        Ok(inputs) => inputs,
        Err(err) => return flavor.error(StatusCode::BAD_REQUEST, err),
    };
    let base64 = input["encoding_format"] == "base64";
    let started = Instant::now();
    let request = json!({"type":"embed",
        "request_id":NEXT_REQUEST.fetch_add(1, Ordering::Relaxed).to_string(),
        "input":texts,"truncate":truncate});
    let (reply, receiver) = oneshot::channel();
    let worker = state.clone();
    tokio::spawn(async move {
        let _permit = permit;
        let mut reply = Some(reply);
        let result = embed(&worker, request, &mut reply).await;
        if let Some(reply) = reply {
            let _ = reply.send(result);
        }
    });
    let (vectors, tokens) = match receiver.await {
        Ok(Ok(result)) => result,
        Ok(Err(EmbedError::Request(err))) => return flavor.error(StatusCode::BAD_REQUEST, err),
        Ok(Err(EmbedError::Bridge(err))) => return flavor.error(StatusCode::BAD_GATEWAY, err),
        Err(_) => return flavor.error(StatusCode::BAD_GATEWAY, "MLXL3 embedding worker stopped"),
    };
    let value = match api {
        EmbeddingApi::OpenAi => json!({"object":"list","model":state.model,
            "data":vectors.iter().enumerate().map(|(index, vector)| json!({"object":"embedding",
                "index":index,"embedding":if base64 { json!(base64_floats(vector)) } else { json!(vector) }}))
                .collect::<Vec<_>>(),
            "usage":{"prompt_tokens":tokens,"total_tokens":tokens}}),
        EmbeddingApi::Ollama => json!({"model":state.model,"embeddings":vectors,
            "total_duration":started.elapsed().as_nanos() as u64,"load_duration":0,
            "prompt_eval_count":tokens}),
        EmbeddingApi::OllamaLegacy => json!({"embedding":vectors[0]}),
    };
    json_response(StatusCode::OK, value)
}

/// The request body as JSON, within the size and time limits.
async fn read_body(
    request: Request<Body>,
    state: &State,
    flavor: Flavor,
) -> Result<Value, Box<Response<Body>>> {
    let close = |mut response: Response<Body>| {
        response.headers_mut().insert(
            "connection",
            hyper::header::HeaderValue::from_static("close"),
        );
        Box::new(response)
    };
    if request.body().size_hint().lower() > state.limits.body_bytes as u64 {
        return Err(close(flavor.error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request body exceeds 16 MiB",
        )));
    }
    let mut incoming = request.into_body();
    let body = timeout(state.limits.body, async {
        let mut bytes = Vec::new();
        while let Some(chunk) = incoming.data().await {
            let chunk = chunk.map_err(|err| (StatusCode::BAD_REQUEST, err.to_string()))?;
            if chunk.len() > state.limits.body_bytes.saturating_sub(bytes.len()) {
                return Err((
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "Request body exceeds 16 MiB".into(),
                ));
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes)
    })
    .await;
    let bytes = match body {
        Ok(Ok(body)) => body,
        other => {
            let (status, message) = match other {
                Ok(Err(error)) => error,
                _ => (StatusCode::REQUEST_TIMEOUT, "Request body timed out".into()),
            };
            return Err(close(flavor.error(status, message)));
        }
    };
    serde_json::from_slice(&bytes)
        .map_err(|err| Box::new(flavor.error(StatusCode::BAD_REQUEST, err.to_string())))
}

/// What every encoding of a reply needs to name it.
#[derive(Clone)]
struct Ctx {
    id: String,
    created: u64,
    model: String,
    started: Instant,
}

impl Ctx {
    fn new(state: &State, id: String, created: u64) -> Self {
        Self {
            id,
            created,
            model: state.model.clone(),
            started: Instant::now(),
        }
    }
}

/// SERVER-2026-12-03-WIRE: how one API writes a reply, streamed or whole.
enum Wire {
    OpenAi { include_usage: bool },
    Anthropic(anthropic::Stream),
    Ollama(ollama::Stream),
}

impl Wire {
    fn content_type(&self) -> &'static str {
        match self {
            Self::OpenAi { .. } | Self::Anthropic(_) => "text/event-stream",
            Self::Ollama(_) => "application/x-ndjson",
        }
    }

    fn openai_chunk(ctx: &Ctx, delta: Value, finish: Value) -> String {
        format!(
            "data: {}\n\n",
            json!({"id":ctx.id,"object":"chat.completion.chunk","created":ctx.created,"model":ctx.model,
            "choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
        )
    }

    fn start(&mut self, ctx: &Ctx) -> String {
        match self {
            Self::OpenAi { .. } => {
                Self::openai_chunk(ctx, json!({"role":"assistant"}), Value::Null)
            }
            Self::Anthropic(stream) => stream.start(ctx),
            Self::Ollama(_) => String::new(),
        }
    }

    fn delta(&mut self, ctx: &Ctx, text: &str, thinking: bool) -> String {
        match self {
            Self::OpenAi { .. } => {
                let delta = if thinking {
                    json!({"reasoning_content":text})
                } else {
                    json!({"content":text})
                };
                Self::openai_chunk(ctx, delta, Value::Null)
            }
            Self::Anthropic(stream) => stream.delta(text, thinking),
            Self::Ollama(stream) => stream.delta(ctx, text, thinking),
        }
    }

    /// AGENT-2026-12-05-PI-TOOLCALL-TIMEOUT: the first call, by its name and final id, while the
    /// model still writes it, so a client shows it at once ("Writing…"). Its arguments follow
    /// in `tool_calls` (clients join `tool_calls` deltas by index). Only OpenAI streams announce.
    fn announce_call(&mut self, ctx: &Ctx, id: &str, name: &str) -> Option<String> {
        match self {
            Self::OpenAi { .. } => Some(Self::openai_chunk(
                ctx,
                json!({"tool_calls":[{"index":0,"id":id,"type":"function",
                    "function":{"name":name,"arguments":""}}]}),
                Value::Null,
            )),
            Self::Anthropic(_) | Self::Ollama(_) => None,
        }
    }

    /// A sign of life while the engine reads the prompt or writes a call, so a stream is never
    /// silent for minutes: an empty argument delta of the announced call or an SSE comment
    /// (OpenAI), a `ping` event (Anthropic), nothing (Ollama).
    fn keepalive(&mut self, ctx: &Ctx, announced: bool) -> String {
        match self {
            Self::OpenAi { .. } if announced => Self::openai_chunk(
                ctx,
                json!({"tool_calls":[{"index":0,"function":{"arguments":""}}]}),
                Value::Null,
            ),
            Self::OpenAi { .. } => ": working\n\n".to_owned(),
            Self::Anthropic(_) => anthropic::Stream::ping(),
            Self::Ollama(_) => String::new(),
        }
    }

    /// `announced`: the first call went out by `announce_call`; it now gets only its
    /// arguments (`{}` if the model's calls turned out unreadable).
    fn tool_calls(&mut self, ctx: &Ctx, calls: &[Value], announced: bool) -> String {
        match self {
            Self::OpenAi { .. } => {
                // Each call whole, in one chunk: clients join `tool_calls` deltas by index.
                let mut calls: Vec<_> = calls
                    .iter()
                    .enumerate()
                    .map(|(index, call)| {
                        if announced && index == 0 {
                            return json!({"index":0,
                                "function":{"arguments":call["function"]["arguments"]}});
                        }
                        let mut call = call.clone();
                        call["index"] = json!(index);
                        call
                    })
                    .collect();
                if announced && calls.is_empty() {
                    calls.push(json!({"index":0,"function":{"arguments":"{}"}}));
                }
                Self::openai_chunk(ctx, json!({"tool_calls":calls}), Value::Null)
            }
            Self::Anthropic(stream) => stream.tool_calls(calls),
            Self::Ollama(stream) => stream.tool_calls(ctx, calls),
        }
    }

    fn finish(&mut self, ctx: &Ctx, output: &Output) -> String {
        match self {
            Self::OpenAi { include_usage } => {
                let mut out = Self::openai_chunk(ctx, json!({}), json!(output.finish_reason()));
                if *include_usage {
                    out += &format!(
                        "data: {}\n\n",
                        json!({"id":ctx.id,"object":"chat.completion.chunk","created":ctx.created,
                        "model":ctx.model,"choices":[],"usage":usage(&output.stats)})
                    );
                }
                out + "data: [DONE]\n\n"
            }
            Self::Anthropic(stream) => stream.finish(output),
            Self::Ollama(stream) => stream.finish(ctx, output),
        }
    }

    fn failure(&mut self, message: &str) -> String {
        match self {
            Self::OpenAi { .. } => format!(
                "data: {}\n\n",
                json!({"error":{"message":message,"type":"server_error"}})
            ),
            Self::Anthropic(stream) => stream.failure(message),
            Self::Ollama(stream) => stream.failure(message),
        }
    }

    /// The whole, non-streamed reply.
    fn complete(&self, ctx: &Ctx, output: &Output) -> Value {
        match self {
            Self::OpenAi { .. } => {
                json!({"id":ctx.id,"object":"chat.completion","created":ctx.created,
                "model":ctx.model,"choices":[{"index":0,"message":output.message(),
                "finish_reason":output.finish_reason()}],"usage":usage(&output.stats)})
            }
            Self::Anthropic(stream) => anthropic::message(ctx, output, stream.omit_thinking),
            Self::Ollama(stream) => ollama::reply(ctx, stream.endpoint, output),
        }
    }
}

/// A streamed reply under way: its body and its encoding.
struct Sink {
    sender: hyper::body::Sender,
    wire: Wire,
}

impl Sink {
    async fn send(&mut self, bytes: String, wait: Duration) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        send_bytes(&mut self.sender, bytes.as_bytes(), wait).await
    }
}

fn bridge_request(input: &Value, model: &str) -> Result<Value, String> {
    let object = input.as_object().ok_or("request must be an object")?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "model"
                | "messages"
                | "stream"
                | "stream_options"
                | "max_completion_tokens"
                | "max_tokens"
                | "n_predict"
                | "temperature"
                | "top_k"
                | "repeat_penalty"
                | "repetition_penalty"
                | "top_p"
                | "min_p"
                | "frequency_penalty"
                | "presence_penalty"
                | "stop"
                | "n"
                | "response_format"
                | "seed"
                | "logit_bias"
                | "tools"
                | "tool_choice"
                | "parallel_tool_calls"
                | "chat_template_kwargs"
                | "reasoning_effort"
                | "user"
                | "metadata"
                | "store"
                | "service_tier"
                | "safety_identifier"
                | "prompt_cache_key"
                | "logprobs"
                | "top_logprobs"
                | "modalities"
        ) {
            return Err(format!("{key} is not supported by MLXL3"));
        }
    }
    // SERVER-2026-12-03-LENIENT: one model is served, whatever name the client knows it by
    // (clients often send a fixed name); replies carry the served model's id.
    if input
        .get("model")
        .is_some_and(|value| !value.is_null() && !value.is_string())
    {
        return Err("model must be a string".into());
    }
    let _ = model;
    // Fields that describe the caller or ask for something off by default: accepted only when
    // they change nothing in the answer.
    if input
        .get("logprobs")
        .is_some_and(|value| !value.is_null() && value != false)
        || input
            .get("top_logprobs")
            .is_some_and(|value| !value.is_null() && value != 0)
        || input
            .get("modalities")
            .is_some_and(|value| !value.is_null() && value != &json!(["text"]))
    {
        return Err("logprobs and non-text modalities are not supported by MLXL3".into());
    }
    if input.get("stream").is_some_and(|value| !value.is_boolean())
        || input
            .get("stream_options")
            .is_some_and(|value| !value.is_object())
        || input
            .get("stream_options")
            .and_then(Value::as_object)
            .is_some_and(|options| {
                options
                    .iter()
                    .any(|(key, value)| key != "include_usage" || !value.is_boolean())
            })
    {
        return Err("Invalid streaming options".into());
    }
    let client_tools = client_tools(input)?;
    // SERVER-2026-12-03-STOP: a string or an array of strings.
    let stops: Vec<String> = match input.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(stop)) => vec![stop.clone()],
        Some(Value::Array(stops)) => stops
            .iter()
            .map(|stop| stop.as_str().map(str::to_owned))
            .collect::<Option<_>>()
            .ok_or("stop must be a string or an array of strings")?,
        Some(_) => return Err("stop must be a string or an array of strings".into()),
    };
    mlxl3_native::stop_sequences::validate(&stops)?;
    if input
        .get("n")
        .is_some_and(|value| !value.is_null() && value.as_u64() != Some(1))
    {
        return Err("n is not supported by MLXL3".into());
    }
    let response_schema = match input
        .get("response_format")
        .filter(|value| !value.is_null())
    {
        None => None,
        Some(format) if format["type"] == "text" => None,
        Some(format) if format["type"] == "json_object" => Some(r#"{"type":"object"}"#.to_string()),
        Some(format) if format["type"] == "json_schema" => {
            let schema = format["json_schema"]
                .get("schema")
                .ok_or("response_format.json_schema.schema is required")?;
            let text = serde_json::to_string(schema).map_err(|error| error.to_string())?;
            mlxl3_native::structured::Schema::parse(&text).map_err(|error| error.to_string())?;
            Some(text)
        }
        _ => return Err("Unsupported response_format".into()),
    };
    if input
        .get("logit_bias")
        .is_some_and(|value| !value.is_null() && value != &json!({}))
    {
        return Err("Requested output constraint is not supported by MLXL3".into());
    }
    // SERVER-2026-12-03-SEED: an integer; negative values keep their two's-complement bits.
    let seed = match input.get("seed") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .or_else(|| value.as_i64().map(|seed| seed as u64))
                .ok_or("seed must be an integer")?,
        ),
    };
    if response_schema.is_some() && !stops.is_empty() {
        return Err("response_format and stop must be used separately".into());
    }
    let raw_messages = input["messages"]
        .as_array()
        .ok_or("messages must be an array")?;
    if raw_messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    let mut messages = Vec::with_capacity(raw_messages.len());
    // The function each earlier call id named: a tool result is rendered with it.
    let mut called = HashMap::new();
    for message in raw_messages {
        let role = message["role"].as_str().ok_or("message role is missing")?;
        // ISSUE-195: OpenAI clients echo `"tool_calls": null` or `[]` (and `"function_call": null`)
        // on plain text turns. The legacy `function_call` is not supported.
        if !matches!(role, "system" | "user" | "assistant" | "tool")
            || message
                .get("function_call")
                .is_some_and(|call| !call.is_null())
        {
            return Err("MLXL3 requires chat messages without legacy function calls".into());
        }
        let calls = message_tool_calls(message, role, &mut called)?;
        // An assistant message that only calls tools has `"content": null` (or none).
        let filled;
        let message = if calls.is_some() && message["content"].is_null() {
            let mut copy = message.clone();
            copy["content"] = json!("");
            filled = copy;
            &filled
        } else {
            message
        };
        // ISSUE-195: earlier thinking goes to the chat template verbatim (it trims, as the
        // reference does) instead of being dropped; elsewhere no template reads it, so reject it.
        let reasoning = match message.get("reasoning_content") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) if role == "assistant" => Some(text),
            Some(Value::String(_)) => {
                return Err("reasoning_content is only supported on assistant messages".into());
            }
            Some(_) => return Err("reasoning_content must be a string".into()),
        };
        #[cfg(feature = "chat")]
        mlxl3_native::vision_input::validate_content(message).map_err(|e| e.to_string())?;
        let content = match &message["content"] {
            Value::Array(parts) if parts.iter().all(|p| p["type"] == "text") => {
                json!(
                    parts
                        .iter()
                        .map(|p| p["text"].as_str().unwrap())
                        .collect::<String>()
                )
            }
            content => content.clone(),
        };
        let mut converted = json!({"role":role,"content":content});
        if let Some(thinking) = reasoning {
            converted["reasoning_content"] = json!(thinking);
        }
        if let Some(calls) = calls {
            converted["tool_calls"] = Value::Array(calls);
        }
        if role == "tool" {
            let (id, name) = tool_result_name(message, &called)?;
            if let Some(id) = id {
                converted["tool_call_id"] = json!(id);
            }
            if let Some(name) = name {
                converted["name"] = json!(name);
            }
        }
        messages.push(converted);
    }
    let raw_max_tokens = input
        .get("max_completion_tokens")
        .or_else(|| input.get("max_tokens"))
        .or_else(|| input.get("n_predict"));
    let max_tokens = match raw_max_tokens {
        Some(value) => value.as_i64().ok_or("max_tokens must be an integer")?,
        None => -1,
    };
    if max_tokens != -1 && max_tokens <= 0 {
        return Err("max_tokens must be positive".into());
    }
    if input
        .get("temperature")
        .is_some_and(|value| !value.is_null() && !value.is_number())
        || input
            .get("top_k")
            .is_some_and(|value| !value.is_null() && value.as_u64().is_none())
        || input
            .get("repeat_penalty")
            .is_some_and(|value| !value.is_null() && !value.is_number())
        || input
            .get("repetition_penalty")
            .is_some_and(|value| !value.is_null() && !value.is_number())
        || input
            .get("top_p")
            .is_some_and(|value| !value.is_null() && !value.is_number())
        || input
            .get("presence_penalty")
            .is_some_and(|value| !value.is_null() && !value.is_number())
    {
        return Err("Invalid MLXL3 sampling parameters".into());
    }
    let bounded = |key: &str, low: f64, high: f64| {
        let value = &input[key];
        if value.is_null() {
            return Ok(0.);
        }
        value
            .as_f64()
            .filter(|&n| (low..=high).contains(&n) && (n == 0. || n as f32 != 0.))
            .ok_or_else(|| format!("{key} must be a number between {low} and {high}"))
    };
    let min_p = bounded("min_p", 0., 1.)?;
    let frequency_penalty = bounded("frequency_penalty", -2., 2.)?;
    let temperature = input["temperature"].as_f64().unwrap_or(0.0);
    let top_k = input["top_k"].as_u64().unwrap_or(0);
    let penalty = input["repeat_penalty"]
        .as_f64()
        .or_else(|| input["repetition_penalty"].as_f64())
        .unwrap_or(1.0);
    // The bridge's `Sampler::new` takes top_p in (0, 1] and presence_penalty in [-2, 2];
    // both are sampled since the bridge gained them, so pass them instead of refusing.
    let top_p = input["top_p"].as_f64().unwrap_or(1.0);
    let presence_penalty = input["presence_penalty"].as_f64().unwrap_or(0.0);
    // The bridge consumes f32: reject overflow/underflow before any prefill starts.
    let bridge_penalty = penalty as f32;
    let bridge_top_p = top_p as f32;
    let bridge_presence = presence_penalty as f32;
    if !(0.0..=2.0).contains(&temperature)
        || !bridge_penalty.is_finite()
        || bridge_penalty <= 0.0
        || !(bridge_top_p > 0.0 && bridge_top_p <= 1.0)
        || !(-2.0..=2.0).contains(&bridge_presence)
    {
        return Err("Invalid MLXL3 sampling parameters".into());
    }
    if response_schema.is_some() && client_tools.is_some() {
        return Err("response_format and tools must be used separately".into());
    }
    let preserve_thinking = chat_template_preserve_thinking(input)?;
    let reasoning_effort = reasoning_effort(input)?;
    let mut request = json!({"type":"generate","request_id":NEXT_REQUEST.fetch_add(1, Ordering::Relaxed).to_string(),
        "messages":messages,"max_tokens":max_tokens,"temperature":temperature,
        "min_p":min_p,"frequency_penalty":frequency_penalty,
        "top_k":top_k,"repetition_penalty":penalty,"top_p":top_p,"presence_penalty":presence_penalty,
        "response_schema":response_schema,
        // SPEED-2026-12-05-SERVE-PCACHE: one stable key, so the bridge resumes its prompt cache from
        // one request to the next (it still requires the same leading tokens). Without it the bridge
        // keys the cache by the request id and never resumes it.
        "conversation_id":SERVE_CONVERSATION});
    if let Some(preserve) = preserve_thinking {
        // Absent stays absent: the bridge then renders with its default (`true`), as before.
        request["preserve_thinking"] = json!(preserve);
    }
    if let Some(level) = reasoning_effort {
        // Absent stays absent: the bridge then renders with the template's own default.
        request["reasoning_effort"] = json!(level);
    }
    if !stops.is_empty() {
        request["stop"] = json!(stops);
    }
    if let Some(seed) = seed {
        request["seed"] = json!(seed);
    }
    if let Some(tools) = client_tools {
        request["client_tools"] = Value::Array(tools);
        // Read by `generate`, never sent to the bridge.
        request["parallel_tool_calls"] = json!(input["parallel_tool_calls"] != false);
    }
    Ok(request)
}

/// The function tools the model is offered: `tools` with `tool_choice` absent, `null` or
/// `"auto"`. `"none"` (or no tools) offers none. A forced call (`"required"` or a named
/// function) is rejected: nothing in the engine can make the model call a tool.
fn client_tools(input: &Value) -> Result<Option<Vec<Value>>, String> {
    let tools = match input.get("tools") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(tools)) => tools.as_slice(),
        Some(_) => return Err("tools must be an array".into()),
    };
    let tools = mlxl3_native::tool_call::client_tools(tools).map_err(|error| error.to_string())?;
    if input
        .get("parallel_tool_calls")
        .is_some_and(|value| !value.is_null() && !value.is_boolean())
    {
        return Err("parallel_tool_calls must be a boolean".into());
    }
    let offered = match input.get("tool_choice") {
        None | Some(Value::Null) => true,
        Some(Value::String(choice)) if choice == "auto" => true,
        Some(Value::String(choice)) if choice == "none" => false,
        Some(Value::String(choice)) if choice == "required" => {
            return Err("tool_choice \"required\" is not supported by MLXL3; use \"auto\"".into());
        }
        Some(Value::Object(_)) => {
            return Err(
                "tool_choice naming a function is not supported by MLXL3; use \"auto\"".into(),
            );
        }
        Some(_) => return Err("Invalid tool_choice".into()),
    };
    Ok((offered && !tools.is_empty()).then_some(tools))
}

/// An assistant message's OpenAI `tool_calls`, as the chat templates read them (`arguments`
/// as a JSON object); each id is recorded with its function name. `null` or `[]`: none.
fn message_tool_calls(
    message: &Value,
    role: &str,
    called: &mut HashMap<String, String>,
) -> Result<Option<Vec<Value>>, String> {
    let calls = match message.get("tool_calls") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(calls)) if calls.is_empty() => return Ok(None),
        Some(Value::Array(calls)) => calls,
        Some(_) => return Err("tool_calls must be an array".into()),
    };
    if role != "assistant" {
        return Err("only assistant messages can contain tool_calls".into());
    }
    calls
        .iter()
        .map(|call| {
            let id = call["id"]
                .as_str()
                .filter(|id| !id.is_empty())
                .ok_or("each tool call requires an id")?;
            if call.get("type").is_some_and(|kind| kind != "function") {
                return Err("tool calls must have type \"function\"".into());
            }
            let name = call["function"]["name"]
                .as_str()
                .filter(|name| !name.is_empty())
                .ok_or("each tool call requires a function name")?;
            // OpenAI sends the arguments as JSON text; some clients send the object itself.
            // (Parsed into a serde_json map, the keys are rendered sorted, as returned.)
            let arguments = match &call["function"]["arguments"] {
                Value::String(text) if text.trim().is_empty() => json!({}),
                Value::String(text) => serde_json::from_str(text)
                    .map_err(|_| format!("the arguments of tool call {id:?} are not valid JSON"))?,
                Value::Null => json!({}),
                arguments => arguments.clone(),
            };
            if !arguments.is_object() {
                return Err(format!(
                    "the arguments of tool call {id:?} must be a JSON object"
                ));
            }
            if called.insert(id.to_owned(), name.to_owned()).is_some() {
                return Err(format!("duplicate tool call id {id:?}"));
            }
            Ok(json!({"id":id, "type":"function", "function":{"name":name, "arguments":arguments}}))
        })
        .collect::<Result<Vec<_>, String>>()
        .map(Some)
}

/// A tool message's call id and the function it answers, which the templates name: the
/// call with that id earlier in the request, else the message's own `name` (a client may have
/// trimmed the call from its history). Neither: an unnamed result, as before tool support.
fn tool_result_name<'a>(
    message: &'a Value,
    called: &'a HashMap<String, String>,
) -> Result<(Option<&'a str>, Option<&'a str>), String> {
    let id = match message.get("tool_call_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(id)) => Some(id.as_str()),
        Some(_) => return Err("tool_call_id must be a string".into()),
    };
    let own = match message.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(name)) if !name.is_empty() => Some(name.as_str()),
        Some(_) => return Err("the name of a tool message must be a non-empty string".into()),
    };
    let name = id.and_then(|id| called.get(id)).map(String::as_str).or(own);
    Ok((id, name))
}

/// `chat_template_kwargs` as other OpenAI-style servers spell it, restricted to what this server passes to
/// the chat template: `{"preserve_thinking": bool}`. Absent, `null` or an empty object keeps
/// the default. Anything else is rejected instead of being ignored. A template that never reads
/// `preserve_thinking` renders the same either way.
fn chat_template_preserve_thinking(input: &Value) -> Result<Option<bool>, String> {
    // `null` is absent, as for the other optional fields.
    let Some(kwargs) = input.get("chat_template_kwargs").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let kwargs = kwargs
        .as_object()
        .ok_or("chat_template_kwargs must be an object")?;
    if let Some(key) = kwargs
        .keys()
        .find(|key| key.as_str() != "preserve_thinking")
    {
        return Err(format!(
            "chat_template_kwargs.{key} is not supported by MLXL3"
        ));
    }
    match kwargs.get("preserve_thinking") {
        None => Ok(None),
        Some(Value::Bool(preserve)) => Ok(Some(*preserve)),
        Some(_) => Err("chat_template_kwargs.preserve_thinking must be a boolean".into()),
    }
}

/// The OpenAI `reasoning_effort` request field, passed to the bridge as it is: one of
/// `tokenizer::REASONING_EFFORTS` (`none` turns thinking off). Absent or `null` keeps the chat
/// template's default.
fn reasoning_effort(input: &Value) -> Result<Option<&str>, String> {
    let Some(value) = input.get("reasoning_effort").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let level = value.as_str().ok_or("reasoning_effort must be a string")?;
    #[cfg(feature = "chat")]
    if mlxl3_native::tokenizer::accepts_reasoning_effort(level) {
        return Ok(Some(level));
    }
    Err(format!(
        "reasoning_effort {level:?} is not supported by MLXL3"
    ))
}

/// A level the bridge accepts can still be one the loaded model's chat template raises on (the
/// Qwen3.8 guard). A bridge reports at ready the levels a probe of its template does not reject;
/// refusing the others here answers 400 before inference instead of a bridge failure after it.
/// Best effort: without that report, or for a template whose guard depends on the request's
/// messages or tools, the bridge decides as before.
fn template_reasoning_effort(request: &Value, bridge_info: &Value) -> Result<(), String> {
    let (Some(level), Some(rendered)) = (
        request["reasoning_effort"].as_str(),
        bridge_info[REASONING_EFFORT_TEMPLATE_LEVELS].as_array(),
    ) else {
        return Ok(());
    };
    if rendered.is_empty() || rendered.iter().any(|known| known == level) {
        return Ok(());
    }
    let rendered: Vec<&str> = rendered.iter().filter_map(Value::as_str).collect();
    Err(format!(
        "reasoning_effort {level:?} is not supported by this model's chat template (supported: {})",
        rendered.join(", ")
    ))
}

struct Output {
    answer: String,
    thinking: String,
    stats: TokenUsage,
    reason: mlxl3_native::GenerationStopReason,
    /// OpenAI `tool_calls` (ids, `arguments` as JSON text); not empty: the turn ended on them.
    tool_calls: Vec<Value>,
    /// The stop sequence the answer was cut at.
    stop_sequence: Option<String>,
}

impl Output {
    fn finish_reason(&self) -> &'static str {
        if self.tool_calls.is_empty() {
            self.reason.openai_finish_reason()
        } else {
            "tool_calls"
        }
    }

    /// The non-streamed assistant message. Content is `null` when only tools are called.
    fn message(&self) -> Value {
        let mut message =
            json!({"role":"assistant","content":self.answer,"reasoning_content":self.thinking});
        if !self.tool_calls.is_empty() {
            if self.answer.is_empty() {
                message["content"] = Value::Null;
            }
            message["tool_calls"] = json!(self.tool_calls);
        }
        message
    }
}

/// The stop reason and OpenAI tool calls of a bridge `complete` event. `"tool_calls"` comes
/// with at least one call (a name and its arguments); every other reason with none. With
/// `parallel` false only the first call is returned. None: the event is invalid.
fn bridge_tool_calls(
    event: &Value,
    id: &str,
    parallel: bool,
) -> Option<(mlxl3_native::GenerationStopReason, Vec<Value>)> {
    let reason = event["stop_reason"].as_str()?;
    let calls = match event.get("tool_calls") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(calls)) => calls.as_slice(),
        Some(_) => return None,
    };
    if reason != "tool_calls" {
        return calls
            .is_empty()
            .then_some(mlxl3_native::GenerationStopReason::parse(reason)?)
            .map(|reason| (reason, Vec::new()));
    }
    if calls.is_empty() {
        return None;
    }
    let calls = calls
        .iter()
        .take(if parallel { calls.len() } else { 1 })
        .enumerate()
        .map(|(index, call)| {
            let name = call["name"].as_str().filter(|name| !name.is_empty())?;
            let arguments = call.get("arguments").filter(|value| !value.is_null())?;
            Some(json!({"id":call_id(id, index), "type":"function",
                "function":{"name":name, "arguments":arguments.to_string()}}))
        })
        .collect::<Option<Vec<_>>>()?;
    Some((mlxl3_native::GenerationStopReason::Eos, calls))
}

/// The id of call `index` of a reply: the same when it is announced and when it ends.
fn call_id(id: &str, index: usize) -> String {
    format!(
        "call_{}_{index}",
        id.strip_prefix("chatcmpl-").unwrap_or(id)
    )
}

struct TokenUsage {
    prompt: u64,
    completion: u64,
    /// Prompt tokens the bridge's prompt cache already held (at most `prompt`).
    cached: u64,
    prefill_seconds: f64,
    decode_seconds: f64,
}

impl TokenUsage {
    fn desktop_timing(&self, stats: &Value) -> Value {
        json!({"type":"desktop_timing","prompt":self.prompt,"cached":self.cached,
            "output":self.completion,"prefill":self.prefill_seconds,"decode":self.decode_seconds,
            "ttft":stats["ttft_seconds"].as_f64()})
    }

    fn new(prompt: u64, completion: u64, maximum: Option<u64>) -> Option<Self> {
        if prompt == 0 || maximum.is_some_and(|maximum| completion > maximum) {
            return None;
        }
        Some(Self {
            prompt,
            completion,
            cached: 0,
            prefill_seconds: 0.0,
            decode_seconds: 0.0,
        })
    }

    fn parse(stats: &Value, maximum: Option<u64>) -> Option<Self> {
        let mut usage = Self::new(
            stats["prompt_tokens"].as_u64()?,
            stats["generated_tokens"].as_u64()?,
            maximum,
        )?;
        // Optional timings and cache counts: absent or invalid values stay 0.
        usage.cached = stats["cached_prompt_tokens"]
            .as_u64()
            .unwrap_or(0)
            .min(usage.prompt);
        let seconds = |key: &str| {
            stats[key]
                .as_f64()
                .filter(|value| value.is_finite() && *value >= 0.0)
                .unwrap_or(0.0)
        };
        usage.prefill_seconds = seconds("prefill_seconds");
        usage.decode_seconds = seconds("decode_seconds");
        Some(usage)
    }
}

type Reply = oneshot::Sender<Result<(Output, OwnedSemaphorePermit), String>>;

async fn send_bytes(
    sender: &mut hyper::body::Sender,
    bytes: &[u8],
    wait: Duration,
) -> Result<(), String> {
    let deadline = Instant::now() + wait;
    // Bound each producer-channel frame; Hyper and the socket have their own buffers.
    for chunk in bytes.chunks(16 * 1024) {
        if Instant::now() >= deadline {
            return Err("HTTP client write timed out".into());
        }
        timeout_at(deadline, sender.send_data(Bytes::copy_from_slice(chunk)))
            .await
            .map_err(|_| "HTTP client write timed out".to_owned())?
            .map_err(|err| err.to_string())?;
    }
    Ok(())
}

fn completion_response(
    value: Value,
    permit: OwnedSemaphorePermit,
    wait: Duration,
) -> Response<Body> {
    let (mut sender, body) = Body::channel();
    tokio::spawn(async move {
        let _permit = permit;
        if send_bytes(&mut sender, value.to_string().as_bytes(), wait)
            .await
            .is_err()
        {
            sender.abort();
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "application/json")
        .body(body)
        .expect("valid completion response")
}

async fn response_closed(sender: &mut Option<Sink>, reply: &mut Option<Reply>) {
    if let Some(Sink { sender, .. }) = sender {
        // Hyper0.14 registers the close waker in poll_ready, even when writable.
        std::future::poll_fn(|cx| match sender.poll_ready(cx) {
            Poll::Ready(Err(_)) => Poll::Ready(()),
            _ => Poll::Pending,
        })
        .await;
    } else if let Some(reply) = reply {
        reply.closed().await;
    } else {
        std::future::pending::<()>().await;
    }
}

async fn read_event(
    reader: &mut BufReader<ChildStdout>,
    line: &mut Vec<u8>,
    maximum: usize,
) -> Result<Value, String> {
    let remaining = maximum
        .checked_sub(line.len())
        .ok_or("Bridge event exceeds 64 MiB")?;
    // read_until is cancellation safe: partial JSON survives into cancellation drainage.
    let n = (&mut *reader)
        .take(remaining as u64 + 1)
        .read_until(b'\n', line)
        .await
        .map_err(|err| err.to_string())?;
    if n == 0 {
        return Err("MLXL3 bridge exited during generation".into());
    }
    if line.len() > maximum || line.last() != Some(&b'\n') {
        return Err("Bridge event exceeds 64 MiB or is truncated".into());
    }
    let event =
        serde_json::from_slice(line).map_err(|err| format!("Invalid MLXL3 bridge event: {err}"))?;
    line.clear();
    Ok(event)
}

async fn cancel_and_drain(
    state: &State,
    bridge: &mut Bridge,
    request_id: &Value,
    line: &mut Vec<u8>,
) {
    state.request_cancel().await;
    let deadline = Instant::now() + state.limits.drain;
    loop {
        if Instant::now() >= deadline {
            state.invalidate().await;
            return;
        }
        match timeout_at(
            deadline,
            read_event(&mut bridge.stdout, line, state.limits.event_bytes),
        )
        .await
        {
            Ok(Ok(event)) => {
                if &event["request_id"] != request_id {
                    continue;
                }
                if matches!(
                    event["type"].as_str(),
                    Some("complete" | "cancelled" | "error")
                ) {
                    return;
                }
                // Only this ack follows the flag reset; never flood signals while draining deltas.
                if event["type"] == "generation_mode" {
                    state.request_cancel().await;
                }
            }
            failure => {
                eprintln!("MLXL3 cancellation drainage failed: {failure:?}");
                state.invalidate().await;
                return;
            }
        }
    }
}

async fn generate(
    state: &State,
    mut request: Value,
    ctx: &Ctx,
    sink: &mut Option<Sink>,
    reply: &mut Option<Reply>,
) -> Result<Output, String> {
    let schema = request["response_schema"]
        .as_str()
        .map(mlxl3_native::structured::Schema::parse)
        .transpose()
        .map_err(|error| error.to_string())?;
    // An HTTP option only: the bridge request does not carry it.
    let parallel = request
        .as_object_mut()
        .and_then(|request| request.remove("parallel_tool_calls"))
        != Some(json!(false));
    // SERVER-2026-12-03-STOP: the bridge ends the round on a stop sequence; the answer shown
    // here stops before it. A tail that could still become one is held back meanwhile.
    let stops: Vec<String> = request["stop"]
        .as_array()
        .map(|stops| {
            stops
                .iter()
                .filter_map(|stop| stop.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let tool_id = ctx.id.strip_prefix("msg_").unwrap_or(&ctx.id).to_owned();
    // The resident bridge serves one generation at a time.
    let mut bridge = state.bridge.lock().await;
    if reply.as_ref().is_some_and(Reply::is_closed) {
        return Err("HTTP client disconnected".into());
    }
    if let Some(sink) = sink.as_mut() {
        let start = sink.wire.start(ctx);
        sink.send(start, state.limits.send).await?;
    }
    let deadline = Instant::now() + state.limits.generation;
    let written = timeout(state.limits.write, async {
        bridge
            .stdin
            .write_all(format!("{request}\n").as_bytes())
            .await?;
        bridge.stdin.flush().await
    })
    .await;
    if !matches!(written, Ok(Ok(()))) {
        state.invalidate().await;
        return Err("MLXL3 bridge write failed or timed out".into());
    }
    let mut answer = String::new();
    let mut thinking = String::new();
    // Bytes of `answer` already sent; after a stop sequence, `answer` ends there.
    let mut shown = 0usize;
    let mut stop_sequence: Option<String> = None;
    // AGENT-2026-12-05-PI-TOOLCALL-TIMEOUT: the first call went out by its name while written
    let mut announced = false;
    let mut line = Vec::new();
    loop {
        if Instant::now() >= deadline {
            cancel_and_drain(state, &mut bridge, &request["request_id"], &mut line).await;
            return Err("MLXL3 generation timed out".into());
        }
        let event_deadline = (Instant::now() + state.limits.event).min(deadline);
        let event = tokio::select! {
            _ = response_closed(sink, reply) => {
                cancel_and_drain(state, &mut bridge, &request["request_id"], &mut line).await;
                return Err("HTTP client disconnected".into());
            }
            event = timeout_at(event_deadline, read_event(&mut bridge.stdout, &mut line, state.limits.event_bytes)) => event,
        };
        let event = match event {
            Ok(Ok(event)) => event,
            Ok(Err(err)) => {
                state.invalidate().await;
                return Err(err);
            }
            Err(_) => {
                cancel_and_drain(state, &mut bridge, &request["request_id"], &mut line).await;
                return Err("MLXL3 generation timed out".into());
            }
        };
        if event["request_id"] != request["request_id"] {
            continue;
        }
        match event["type"].as_str() {
            Some("delta") => {
                let Some(text) = event["text"].as_str() else {
                    state.invalidate().await;
                    return Err("Invalid bridge delta".into());
                };
                if text.len()
                    > state
                        .limits
                        .output_bytes
                        .saturating_sub(answer.len() + thinking.len())
                {
                    cancel_and_drain(state, &mut bridge, &request["request_id"], &mut line).await;
                    return Err("MLXL3 response exceeds 16 MiB".into());
                }
                let is_thinking = event["phase"] == "thinking";
                // What this delta lets the client see now.
                let visible = if is_thinking {
                    thinking.push_str(text);
                    text.to_owned()
                } else if stop_sequence.is_some() {
                    // Past a stop sequence: the bridge is ending the round.
                    String::new()
                } else {
                    answer.push_str(text);
                    let until =
                        match mlxl3_native::stop_sequences::earliest(&answer[shown..], &stops) {
                            Some((at, index)) => {
                                stop_sequence = Some(stops[index].clone());
                                answer.truncate(shown + at);
                                answer.len()
                            }
                            None => {
                                shown
                                    + mlxl3_native::stop_sequences::safe_len(
                                        &answer[shown..],
                                        &stops,
                                    )
                            }
                        };
                    let visible = answer[shown..until].to_owned();
                    shown = until;
                    visible
                };
                if let Some(sink) = sink.as_mut().filter(|_| schema.is_none())
                    && !visible.is_empty()
                {
                    let bytes = sink.wire.delta(ctx, &visible, is_thinking);
                    if let Err(err) = sink.send(bytes, state.limits.send).await {
                        cancel_and_drain(state, &mut bridge, &request["request_id"], &mut line)
                            .await;
                        return Err(err);
                    }
                }
            }
            Some("generation_status") => {
                // Out-of-band for the local Desktop parent. Never forward prompt
                // text, tool names or IDs, or change the client's SSE stream.
                if let Some((completed, total)) = prefill_counts(&event)
                    && std::env::var("MLXL3_DESKTOP_PROGRESS").as_deref() == Ok("1")
                {
                    use std::io::Write;
                    let _ = writeln!(
                        std::io::stderr().lock(),
                        "{}",
                        json!({"type":"desktop_prefill","completed":completed,"total":total})
                    );
                }
                let Some(sink) = sink.as_mut() else { continue };
                let name = event["tool_name"].as_str().filter(|_| {
                    event["phase"] == "tool_preparation" && !announced && schema.is_none()
                });
                let bytes = match name
                    .and_then(|name| sink.wire.announce_call(ctx, &call_id(&tool_id, 0), name))
                {
                    Some(bytes) => {
                        announced = true;
                        bytes
                    }
                    None => sink.wire.keepalive(ctx, announced),
                };
                if !bytes.is_empty()
                    && let Err(err) = sink.send(bytes, state.limits.send).await
                {
                    cancel_and_drain(state, &mut bridge, &request["request_id"], &mut line).await;
                    return Err(err);
                }
            }
            Some("complete") => {
                let Some((reason, tool_calls)) = bridge_tool_calls(&event, &tool_id, parallel)
                else {
                    state.invalidate().await;
                    return Err("Missing or invalid bridge stop_reason".into());
                };
                let Some(stats) =
                    TokenUsage::parse(&event["stats"], request["max_tokens"].as_u64())
                else {
                    state.invalidate().await;
                    return Err("Missing or invalid bridge token usage".into());
                };
                // pi may buffer tool calls. Report the bridge clock before the
                // completion goes on the wire, on the private Desktop channel only.
                if std::env::var("MLXL3_DESKTOP_PROGRESS").as_deref() == Ok("1") {
                    use std::io::Write;
                    let _ = writeln!(
                        std::io::stderr().lock(),
                        "{}",
                        stats.desktop_timing(&event["stats"])
                    );
                }
                // A held-back tail that never became a stop sequence is part of the answer.
                let rest = answer[shown..].to_owned();
                if let Some(schema) = &schema {
                    answer = schema
                        .validate(&answer)
                        .map_err(|error| error.to_string())?;
                    thinking.clear();
                    if let Some(sink) = sink.as_mut() {
                        let bytes = sink.wire.delta(ctx, &answer, false);
                        sink.send(bytes, state.limits.send).await?;
                    }
                } else if let Some(sink) = sink.as_mut()
                    && !rest.is_empty()
                {
                    let bytes = sink.wire.delta(ctx, &rest, false);
                    sink.send(bytes, state.limits.send).await?;
                }
                if let Some(sink) = sink
                    .as_mut()
                    .filter(|_| !tool_calls.is_empty() || announced)
                {
                    let bytes = sink.wire.tool_calls(ctx, &tool_calls, announced);
                    sink.send(bytes, state.limits.send).await?;
                }
                return Ok(Output {
                    answer,
                    thinking,
                    stats,
                    reason: if stop_sequence.is_some() {
                        mlxl3_native::GenerationStopReason::Eos
                    } else {
                        reason
                    },
                    tool_calls,
                    stop_sequence,
                });
            }
            Some("error") => {
                return Err(bounded_error(
                    event["message"].as_str().unwrap_or("generation failed"),
                )
                .into());
            }
            Some("cancelled") => return Err("generation cancelled".into()),
            _ => {}
        }
    }
}

/// SPEED-2026-12-05-SERVE-PCACHE: the prompt-cache key of every HTTP request.
pub(crate) const SERVE_CONVERSATION: &str = "openai-serve";

fn usage(stats: &TokenUsage) -> Value {
    json!({"prompt_tokens":stats.prompt,"completion_tokens":stats.completion,
        "total_tokens":total_tokens(stats.prompt, stats.completion),
        "prompt_tokens_details":{"cached_tokens":stats.cached}})
}

fn total_tokens(prompt: u64, completion: u64) -> u64 {
    prompt.saturating_add(completion)
}

#[cfg(kani)]
mod proofs {
    use super::total_tokens;

    #[kani::proof]
    #[kani::unwind(19)]
    fn public_level_names_are_one_to_sixteen_lower_case_letters() {
        let bytes: [u8; 17] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= bytes.len());
        if let Ok(level) = std::str::from_utf8(&bytes[..len]) {
            let mut lower = true;
            let mut i = 0;
            while i < len {
                lower &= bytes[i].is_ascii_lowercase();
                i += 1;
            }
            assert_eq!(
                super::public_level_name(level),
                (1..=16).contains(&len) && lower
            );
            kani::cover!(len == 6 && super::public_level_name(level));
            kani::cover!(len == 17 && lower && !super::public_level_name(level));
            kani::cover!(len == 0);
        }
    }

    #[kani::proof]
    #[kani::unwind(64)]
    fn origin_suffix_cannot_escape_loopback_authority() {
        let first: u8 = kani::any();
        let second: u8 = kani::any();
        let mut bytes = *b"http://localhost00";
        bytes[16] = first;
        bytes[17] = second;
        if let Ok(origin) = std::str::from_utf8(&bytes) {
            let allowed = super::origin_allowed(origin);
            assert_eq!(allowed, first == b':' && second.is_ascii_digit());
            kani::cover!(first == b':' && second == b'8' && allowed);
            kani::cover!(first == b'/' && second == b'x' && !allowed);
        }
    }

    #[kani::proof]
    fn validated_usage_respects_budget_without_total_overflow() {
        let prompt: u64 = kani::any();
        let completion: u64 = kani::any();
        let maximum: Option<u64> = kani::any();
        let usage = super::TokenUsage::new(prompt, completion, maximum);
        assert_eq!(
            usage.is_some(),
            prompt > 0 && maximum.is_none_or(|limit| completion <= limit)
        );
        if let Some(usage) = usage {
            let total = total_tokens(usage.prompt, usage.completion);
            assert!(total >= usage.prompt && total >= usage.completion);
            if let Some(exact) = prompt.checked_add(completion) {
                assert_eq!(total, exact);
            } else {
                assert_eq!(total, u64::MAX);
            }
        }
        kani::cover!(prompt > 0 && completion == 0 && maximum == Some(1));
        kani::cover!(prompt == 0 && completion > 0);
        kani::cover!(maximum.is_some_and(|limit| completion > limit));
    }

    #[kani::proof]
    fn usage_total_never_wraps() {
        let prompt: u64 = kani::any();
        let completion: u64 = kani::any();
        let total = total_tokens(prompt, completion);
        assert!(total >= prompt && total >= completion);
        if let Some(exact) = prompt.checked_add(completion) {
            assert_eq!(total, exact);
        } else {
            assert_eq!(total, u64::MAX);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Bridge, Limits, Speculation, State, bridge_capabilities, bridge_request, handle,
        template_reasoning_effort,
    };
    use hyper::{Body, Request, StatusCode, body::to_bytes};
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, atomic::AtomicBool};
    use tokio::{
        io::BufReader,
        process::Command,
        sync::{Mutex, Semaphore},
    };

    /// APP-2026-12-06-AGENT-MTP-SAMPLING: `/v1/capabilities` forwards the bridge's sampled-MTP
    /// announcement as a boolean, and only as a boolean.
    #[test]
    fn capabilities_forward_mtp_sampling() {
        for value in [true, false] {
            let info =
                bridge_capabilities(&json!({"mtp_supported":true,"mtp_sampling_supported":value}));
            assert_eq!(info["mtp_sampling_supported"], json!(value));
            assert_eq!(info["mtp_supported"], json!(true));
        }
        assert!(
            bridge_capabilities(&json!({"mtp_supported":true}))
                .get("mtp_sampling_supported")
                .is_none()
        );
        assert!(
            bridge_capabilities(&json!({"mtp_sampling_supported":"yes"}))
                .get("mtp_sampling_supported")
                .is_none()
        );
    }

    #[test]
    fn image_request_preserves_parts_and_rejects_remote_urls() {
        let parts = json!([{"type":"text","text":"before"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
            {"type":"text","text":"after"}]);
        let request = bridge_request(
            &json!({"model":"small","messages":[{"role":"user","content":parts}]}),
            "small",
        )
        .unwrap();
        assert_eq!(request["messages"][0]["content"], parts);
        assert!(
            bridge_request(
                &json!({"model":"small","messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"https://example.invalid/image.png"}}]}]}),
                "small"
            )
            .is_err()
        );
        assert!(
            bridge_request(
                &json!({"model":"small","messages":[{"role":"assistant","content":parts}]}),
                "small"
            )
            .is_err()
        );
    }

    #[test]
    fn text_request_maps_to_bridge_and_unsupported_inputs_fail() {
        let request = bridge_request(&json!({"model":"small","messages":[{"role":"user",
            "content":[{"type":"text","text":"Hello"},{"type":"text","text":" world"}]}],"max_tokens":12}), "small").unwrap();
        assert_eq!(request["messages"][0]["content"], "Hello world");
        assert_eq!(request["max_tokens"], 12);
        assert!(
            bridge_request(
                &json!({"model":"small","messages":[{"role":"user",
            "content":[{"type":"image_url","image_url":{"url":"data:"}}]}]}),
                "small"
            )
            .is_err()
        );
        assert!(
            bridge_request(
                &json!({"model":"small","messages":[{"role":"user","content":"Hi"}],
            "tools":[{"type":"function"}]}),
                "small"
            )
            .is_err()
        );
        assert!(
            bridge_request(
                &json!({"model":"small","messages":[{"role":"user","content":"Hi"}],
            "top_p":0.5}),
                "small"
            )
            .is_ok()
        );
        assert!(
            bridge_request(
                &json!({"model":"small","messages":[{"role":"user","content":"Hi"}],
            "top_p":1}),
                "small"
            )
            .is_ok()
        );
    }

    #[test]
    fn structured_requests_validate_schema_before_inference() {
        let mut request = json!({"model":"small","messages":[{"role":"user","content":"Hi"}],
            "response_format":{"type":"json_schema","json_schema":{"name":"result","strict":true,
                "schema":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false}}}});
        let mapped = bridge_request(&request, "small").unwrap();
        assert!(
            mapped["response_schema"]
                .as_str()
                .unwrap()
                .contains("additionalProperties")
        );
        request["response_format"] = json!({"type":"json_object"});
        assert_eq!(
            bridge_request(&request, "small").unwrap()["response_schema"],
            r#"{"type":"object"}"#
        );
        for format in [
            json!({"type":"json_schema"}),
            json!({"type":"json_schema","json_schema":{"schema":{"$ref":"x"}}}),
            json!({"type":"unknown"}),
        ] {
            request["response_format"] = format;
            assert!(bridge_request(&request, "small").is_err());
        }
    }

    #[tokio::test]
    async fn structured_http_never_publishes_invalid_bridge_output() {
        // Exercise real pipes and HTTP/SSE with a deliberately nonconforming bridge.
        for (text, valid) in [
            (r#"{"name":"Ada"}"#, true),
            (r#"{"wrong":"Ada"}"#, false),
            ("", false),
            (r#"{"name":"Ada""#, false),
        ] {
            for stream in [false, true] {
                let script = r#"import json,sys
for line in sys.stdin:
    request=json.loads(line)
    print(json.dumps(dict(type='delta', request_id=request['request_id'], phase='answer', text=sys.argv[1])),flush=True)
    print(json.dumps(dict(type='complete', request_id=request['request_id'], stop_reason='eos', stats={'prompt_tokens':2,'generated_tokens':1})),flush=True)
"#;
                let mut child = Command::new("python3")
                    .arg("-u")
                    .arg("-c")
                    .arg(script)
                    .arg(text)
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .kill_on_drop(true)
                    .spawn()
                    .unwrap();
                let state = Arc::new(State {
                    model: "small".into(),
                    api_key: String::new(),
                    bridge_info: json!({}),
                    bridge: Mutex::new(Bridge {
                        stdin: child.stdin.take().unwrap(),
                        stdout: BufReader::new(child.stdout.take().unwrap()),
                    }),
                    child: Arc::new(Mutex::new(child)),
                    admission: Arc::new(Semaphore::new(1)),
                    waiting: AtomicUsize::new(0),
                    speculation: Speculation::default(),
                    healthy: AtomicBool::new(true),
                    limits: Limits::default(),
                });
                let input = json!({"model":"small","messages":[{"role":"user","content":"Hello"}],"stream":stream,
                    "response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","required":["name"]}}}});
                let response = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    handle(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .body(Body::from(input.to_string()))
                            .unwrap(),
                        state.clone(),
                    ),
                )
                .await
                .unwrap()
                .unwrap();
                assert_eq!(
                    response.status(),
                    if stream || valid {
                        StatusCode::OK
                    } else {
                        StatusCode::BAD_GATEWAY
                    }
                );
                let body = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    to_bytes(response.into_body()),
                )
                .await
                .unwrap()
                .unwrap();
                let body = String::from_utf8(body.to_vec()).unwrap();
                if valid {
                    assert!(body.contains("Ada"));
                } else {
                    assert!(body.contains("error"));
                    assert!(!body.contains("wrong"));
                    assert!(!body.contains("Ada"));
                    assert!(!body.contains("[DONE]"));
                }
                state.invalidate().await;
            }
        }
    }

    #[test]
    fn top_p_and_presence_penalty_follow_the_bridge_sampler_contract() {
        // Oracle: the bridge's own acceptance (`Sampler::new` on the f32 values it deserializes).
        let base = json!({"model":"small","messages":[{"role":"user","content":"Hi"}]});
        let request = bridge_request(&base, "small").unwrap();
        assert_eq!(
            (
                request["top_p"].as_f64(),
                request["presence_penalty"].as_f64()
            ),
            (Some(1.0), Some(0.0))
        );
        let mut accepted = 0;
        let tops = [
            0.0,
            -0.1,
            1e-50,
            1e-40,
            1e-7,
            0.05,
            0.5,
            0.95,
            1.0,
            1.0 + 1e-12,
            1.0000001,
            1.5,
            1e300,
        ];
        let presences = [
            -1e300,
            -2.5,
            -2.0000001,
            -2.0,
            -0.5,
            0.0,
            1.5,
            2.0,
            2.0 + 1e-12,
            2.0000002,
            3.0,
        ];
        for &top_p in &tops {
            for &presence in &presences {
                let mut body = base.clone();
                body["temperature"] = json!(0.7);
                body["top_p"] = json!(top_p);
                body["presence_penalty"] = json!(presence);
                let bridge = mlxl3_native::sampling::Sampler::new(
                    0.7,
                    0,
                    top_p as f32,
                    1.0,
                    presence as f32,
                );
                let server = bridge_request(&body, "small");
                assert_eq!(
                    server.is_ok(),
                    bridge.is_ok(),
                    "top_p={top_p} presence={presence}"
                );
                if let Ok(request) = server {
                    accepted += 1;
                    assert_eq!(request["top_p"].as_f64(), Some(top_p));
                    assert_eq!(request["presence_penalty"].as_f64(), Some(presence));
                }
            }
        }
        assert!(accepted > 0 && accepted < tops.len() * presences.len());
        for (key, value) in [
            ("top_p", json!("0.9")),
            ("presence_penalty", json!(true)),
            ("top_p", json!([1])),
        ] {
            let mut body = base.clone();
            body[key] = value;
            assert!(bridge_request(&body, "small").is_err(), "{key}");
        }
        let mut body = base.clone();
        body["top_p"] = json!(null);
        body["presence_penalty"] = json!(null);
        let request = bridge_request(&body, "small").unwrap();
        assert_eq!(
            (
                request["top_p"].as_f64(),
                request["presence_penalty"].as_f64()
            ),
            (Some(1.0), Some(0.0))
        );
    }

    #[test]
    fn malformed_and_silently_ignored_options_are_rejected() {
        let base = json!({"model":"small","messages":[{"role":"user","content":"Hi"}]});
        for (key, value) in [
            ("min_p", json!(-0.1)),
            ("min_p", json!(1.000000001)),
            ("min_p", json!("0.1")),
            ("min_p", json!(1e-50)),
            ("frequency_penalty", json!(true)),
            ("frequency_penalty", json!(-2.01)),
            ("max_tokens", json!("many")),
            ("max_tokens", json!(0)),
            ("temperature", json!(3)),
            ("repeat_penalty", json!("high")),
            ("stream", json!("true")),
            ("stream_options", json!({"include_usage":"yes"})),
            ("tools", json!({"type":"function"})),
        ] {
            let mut request = base.clone();
            request[key] = value;
            assert!(bridge_request(&request, "small").is_err(), "accepted {key}");
        }
        assert!(bridge_request(&json!([]), "small").is_err());
    }

    #[tokio::test]
    async fn http_routes_enforce_session_key_and_validate_before_inference() {
        let mut child = Command::new("/bin/cat")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let state = Arc::new(State {
            model: "small".into(),
            api_key: "secret".into(),
            bridge_info: json!({}),

            bridge: Mutex::new(Bridge {
                stdin: child.stdin.take().unwrap(),
                stdout: BufReader::new(child.stdout.take().unwrap()),
            }),
            child: Arc::new(Mutex::new(child)),
            admission: Arc::new(Semaphore::new(1)),
            waiting: AtomicUsize::new(0),
            speculation: Speculation::default(),
            healthy: AtomicBool::new(true),
            limits: Limits::default(),
        });
        let health = handle(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
            state.clone(),
        )
        .await
        .unwrap();
        assert_eq!(health.status(), StatusCode::OK);
        let preflight = handle(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/chat/completions")
                .header("origin", "http://localhost:3000")
                .header(
                    "access-control-request-headers",
                    "authorization,content-type",
                )
                .body(Body::empty())
                .unwrap(),
            state.clone(),
        )
        .await
        .unwrap();
        assert_eq!(preflight.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            preflight.headers()["access-control-allow-origin"],
            "http://localhost:3000"
        );
        assert_eq!(
            preflight.headers()["access-control-allow-headers"],
            "authorization, content-type, x-api-key, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access"
        );
        let unauthorized = handle(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
            state.clone(),
        )
        .await
        .unwrap();
        assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);
        let models = handle(
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer secret")
                .body(Body::empty())
                .unwrap(),
            state.clone(),
        )
        .await
        .unwrap();
        assert_eq!(models.status(), StatusCode::OK);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(
                &to_bytes(models.into_body()).await.unwrap()
            )
            .unwrap()["data"][0]["id"],
            "small"
        );
        let invalid = handle(Request::builder().method("POST").uri("/v1/chat/completions")
            .header("authorization", "Bearer secret")
            .body(Body::from(json!({"model":"small","messages":[{"role":"user","content":"Hi"}],"min_p":1.1}).to_string())).unwrap(), state.clone()).await.unwrap();
        assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);
        state.invalidate().await;
    }

    #[tokio::test]
    async fn finish_reason_honors_explicit_budget() {
        let script = r#"import json,sys
for line in sys.stdin:
 r=json.loads(line)
 print(json.dumps({'type':'complete','request_id':r['request_id'],'stop_reason':'max_tokens','context_full':False,'stats':{'prompt_tokens':2,'generated_tokens':1}}),flush=True)
"#;
        let mut child = Command::new("python3")
            .args(["-u", "-c", script])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let state = Arc::new(State {
            model: "small".into(),
            api_key: String::new(),
            bridge_info: json!({}),

            bridge: Mutex::new(Bridge {
                stdin: child.stdin.take().unwrap(),
                stdout: BufReader::new(child.stdout.take().unwrap()),
            }),
            child: Arc::new(Mutex::new(child)),
            admission: Arc::new(Semaphore::new(1)),
            waiting: AtomicUsize::new(0),
            speculation: Speculation::default(),
            healthy: AtomicBool::new(true),
            limits: Limits::default(),
        });
        let response = handle(Request::builder().method("POST").uri("/v1/chat/completions")
            .body(Body::from(json!({"model":"small","messages":[{"role":"user","content":"Hi"}],"max_tokens":1}).to_string())).unwrap(),state.clone()).await.unwrap();
        let payload: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body()).await.unwrap()).unwrap();
        state.invalidate().await;
        assert_eq!(payload["choices"][0]["finish_reason"], "length");
    }

    fn history(assistant: serde_json::Value) -> serde_json::Value {
        json!({"model":"small","messages":[
            {"role":"user","content":"What is 17 times 23?"}, assistant,
            {"role":"user","content":"And plus one?"}]})
    }

    #[test]
    fn assistant_reasoning_history_reaches_the_bridge_verbatim() {
        // ISSUE-195: thinking sent back by a client must reach the chat template, not vanish.
        let thinking = "17 times 23 is 17 times 20 plus 17 times 3, so 391.";
        let mapped = bridge_request(
            &history(json!({"role":"assistant","content":"391","reasoning_content":thinking})),
            "small",
        )
        .unwrap();
        assert_eq!(
            mapped["messages"][1],
            json!({"role":"assistant","content":"391","reasoning_content":thinking})
        );
        assert_eq!(mapped["messages"].as_array().unwrap().len(), 3);
        // Verbatim, including empty or padded text: the template trims it, as the reference does.
        for text in ["", " \n", "\n<b>raw</b> 🦀 </think>\n"] {
            let mapped = bridge_request(
                &history(json!({"role":"assistant","content":"391","reasoning_content":text})),
                "small",
            )
            .unwrap();
            assert_eq!(mapped["messages"][1]["reasoning_content"], text);
        }
        for assistant in [
            json!({"role":"assistant","content":"391"}),
            json!({"role":"assistant","content":"391","reasoning_content":null}),
        ] {
            assert_eq!(
                bridge_request(&history(assistant), "small").unwrap()["messages"][1],
                json!({"role":"assistant","content":"391"})
            );
        }
        // Not a string, or on a turn no template reads it from: rejected rather than dropped.
        for value in [json!(1), json!(true), json!({}), json!(["391"])] {
            assert!(
                bridge_request(
                    &history(json!({"role":"assistant","content":"391","reasoning_content":value})),
                    "small"
                )
                .is_err(),
                "accepted reasoning_content {value}"
            );
        }
        for role in ["system", "user", "tool"] {
            let mut request = history(json!({"role":"assistant","content":"391"}));
            request["messages"][0] = json!({"role":role,"content":"Hi","reasoning_content":"x"});
            assert!(
                bridge_request(&request, "small").is_err(),
                "accepted {role} reasoning"
            );
            request["messages"][0]["reasoning_content"] = json!(null);
            assert!(bridge_request(&request, "small").is_ok(), "rejected {role}");
        }
    }

    #[test]
    fn absent_tool_calls_are_text_and_malformed_tool_calls_are_rejected() {
        // ISSUE-195: the OpenAI SDK echoes `"tool_calls": null` or `[]` on plain text turns.
        for (key, value) in [
            ("tool_calls", json!(null)),
            ("tool_calls", json!([])),
            ("function_call", json!(null)),
        ] {
            for role in ["assistant", "user"] {
                let mut message = json!({"role":role,"content":"391"});
                message[key] = value.clone();
                let mapped = bridge_request(&history(message), "small")
                    .unwrap_or_else(|error| panic!("rejected {role} {key}={value}: {error}"));
                assert_eq!(mapped["messages"][1], json!({"role":role,"content":"391"}));
            }
        }
        let call = |arguments: serde_json::Value| json!([{"id":"c","type":"function","function":{"name":"f","arguments":arguments}}]);
        for (key, value, error) in [
            ("tool_calls", json!([null]), "each tool call requires an id"),
            ("tool_calls", json!({}), "tool_calls must be an array"),
            ("tool_calls", json!("none"), "tool_calls must be an array"),
            ("tool_calls", json!(false), "tool_calls must be an array"),
            (
                "tool_calls",
                json!([{"id":"","type":"function","function":{"name":"f","arguments":"{}"}}]),
                "each tool call requires an id",
            ),
            (
                "tool_calls",
                json!([{"id":"c","type":"custom","function":{"name":"f","arguments":"{}"}}]),
                "type \"function\"",
            ),
            (
                "tool_calls",
                json!([{"id":"c","type":"function","function":{"arguments":"{}"}}]),
                "requires a function name",
            ),
            ("tool_calls", call(json!("{\"a\":")), "are not valid JSON"),
            ("tool_calls", call(json!("[1]")), "must be a JSON object"),
            ("tool_calls", call(json!("3")), "must be a JSON object"),
            ("tool_calls", call(json!([1])), "must be a JSON object"),
            (
                "tool_calls",
                json!([{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}},
                    {"id":"c","type":"function","function":{"name":"g","arguments":"{}"}}]),
                "duplicate tool call id",
            ),
            (
                "function_call",
                json!({"name":"f","arguments":"{}"}),
                "without legacy function calls",
            ),
            (
                "function_call",
                json!("auto"),
                "without legacy function calls",
            ),
        ] {
            let mut message = json!({"role":"assistant","content":"391"});
            message[key] = value.clone();
            let message = bridge_request(&history(message), "small").unwrap_err();
            assert!(message.contains(error), "{key}={value}: {message}");
        }
        // Only an assistant writes calls.
        let mut request = history(json!({"role":"assistant","content":"391"}));
        request["messages"][0]["tool_calls"] = call(json!("{}"));
        assert_eq!(
            bridge_request(&request, "small").unwrap_err(),
            "only assistant messages can contain tool_calls"
        );
    }

    #[test]
    fn openai_tool_history_reaches_the_templates_as_objects_with_names() {
        let request = json!({"model":"small","messages":[
            {"role":"user","content":"List the files, then read a.rs."},
            {"role":"assistant","content":null,"reasoning_content":"Two calls.","tool_calls":[
                {"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}},
                {"id":"call_2","function":{"name":"read","arguments":{"path":"a.rs"}}},
                {"id":"call_3","type":"function","function":{"name":"noop","arguments":""}}]},
            {"role":"tool","tool_call_id":"call_2","content":[{"type":"text","text":"fn main"},{"type":"text","text":"() {}"}]},
            {"role":"tool","tool_call_id":"call_1","content":"a.rs"},
            {"role":"tool","tool_call_id":"call_3","name":"other","content":""},
            {"role":"tool","tool_call_id":"trimmed","name":"grep","content":"none"},
            {"role":"tool","content":"unnamed"},
            {"role":"assistant","content":"Done.","tool_calls":null}]});
        let mapped = bridge_request(&request, "small").unwrap();
        assert_eq!(
            mapped["messages"],
            json!([
                {"role":"user","content":"List the files, then read a.rs."},
                {"role":"assistant","content":"","reasoning_content":"Two calls.","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"bash","arguments":{"command":"ls"}}},
                    {"id":"call_2","type":"function","function":{"name":"read","arguments":{"path":"a.rs"}}},
                    {"id":"call_3","type":"function","function":{"name":"noop","arguments":{}}}]},
                {"role":"tool","tool_call_id":"call_2","name":"read","content":"fn main() {}"},
                {"role":"tool","tool_call_id":"call_1","name":"bash","content":"a.rs"},
                // the call the id names wins over the message's own name
                {"role":"tool","tool_call_id":"call_3","name":"noop","content":""},
                {"role":"tool","tool_call_id":"trimmed","name":"grep","content":"none"},
                {"role":"tool","content":"unnamed"},
                {"role":"assistant","content":"Done."}])
        );
        // Calls with text are kept as written; no tools offered: no client tools sent.
        assert!(mapped.get("client_tools").is_none());
        assert!(mapped.get("parallel_tool_calls").is_none());
        for (message, error) in [
            (
                json!({"role":"tool","tool_call_id":1,"content":"x"}),
                "tool_call_id must be a string",
            ),
            (
                json!({"role":"tool","name":"","content":"x"}),
                "non-empty string",
            ),
            (
                json!({"role":"tool","name":1,"content":"x"}),
                "non-empty string",
            ),
        ] {
            let request = json!({"model":"small","messages":[message]});
            let message = bridge_request(&request, "small").unwrap_err();
            assert!(message.contains(error), "{message}");
        }
    }

    #[test]
    fn tools_and_tool_choice_select_what_the_model_is_offered() {
        let tool = json!({"type":"function","function":{"name":"bash","description":"Run",
            "parameters":{"type":"object","properties":{"command":{"type":"string"}}},"strict":true}});
        let base =
            json!({"model":"small","messages":[{"role":"user","content":"Hi"}],"tools":[tool]});
        let mapped = bridge_request(&base, "small").unwrap();
        assert_eq!(
            mapped["client_tools"],
            json!([{"type":"function","function":{"name":"bash","description":"Run",
                "parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}])
        );
        assert_eq!(mapped["parallel_tool_calls"], true);
        for (field, value, offered, parallel) in [
            ("tool_choice", json!("auto"), true, true),
            ("tool_choice", json!(null), true, true),
            ("tool_choice", json!("none"), false, true),
            ("parallel_tool_calls", json!(false), true, false),
            ("parallel_tool_calls", json!(true), true, true),
            ("parallel_tool_calls", json!(null), true, true),
        ] {
            let mut request = base.clone();
            request[field] = value.clone();
            let mapped = bridge_request(&request, "small").unwrap();
            assert_eq!(
                mapped.get("client_tools").is_some(),
                offered,
                "{field}={value}"
            );
            if offered {
                assert_eq!(mapped["parallel_tool_calls"], parallel, "{field}={value}");
            }
        }
        // No tools: nothing offered, whatever the choice.
        for tools in [json!(null), json!([])] {
            let mut request = base.clone();
            request["tools"] = tools;
            request["tool_choice"] = json!("auto");
            assert!(
                bridge_request(&request, "small")
                    .unwrap()
                    .get("client_tools")
                    .is_none()
            );
        }
        for (field, value, error) in [
            (
                "tool_choice",
                json!("required"),
                "\"required\" is not supported",
            ),
            (
                "tool_choice",
                json!({"type":"function","function":{"name":"bash"}}),
                "naming a function is not supported",
            ),
            ("tool_choice", json!("any"), "Invalid tool_choice"),
            ("tool_choice", json!(1), "Invalid tool_choice"),
            ("parallel_tool_calls", json!("yes"), "must be a boolean"),
            ("tools", json!({}), "tools must be an array"),
            ("tools", json!([{"type":"function"}]), "function object"),
            (
                "response_format",
                json!({"type":"json_object"}),
                "response_format and tools must be used separately",
            ),
        ] {
            let mut request = base.clone();
            request[field] = value.clone();
            let message = bridge_request(&request, "small").unwrap_err();
            assert!(message.contains(error), "{field}={value}: {message}");
        }
        // JSON output without offered tools stays allowed.
        let mut request = base.clone();
        request["tool_choice"] = json!("none");
        request["response_format"] = json!({"type":"json_object"});
        assert!(bridge_request(&request, "small").is_ok());
    }

    #[test]
    fn bridge_tool_calls_become_openai_calls_or_invalidate_the_event() {
        use mlxl3_native::GenerationStopReason::{Eos, MaxTokens};
        let calls = json!([{"name":"bash","arguments":{"command":"ls"}},
            {"name":"read","arguments":{"path":"a.rs"}}]);
        let event = json!({"stop_reason":"tool_calls","tool_calls":calls});
        let (reason, openai) = super::bridge_tool_calls(&event, "chatcmpl-7-3", true).unwrap();
        assert_eq!(reason, Eos);
        assert_eq!(
            openai,
            [
                json!({"id":"call_7-3_0","type":"function",
                    "function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}}),
                json!({"id":"call_7-3_1","type":"function",
                    "function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}),
            ]
        );
        let (_, single) = super::bridge_tool_calls(&event, "chatcmpl-7-3", false).unwrap();
        assert_eq!(single, openai[..1]);
        for (event, expected) in [
            (json!({"stop_reason":"eos"}), Some(Eos)),
            (
                json!({"stop_reason":"max_tokens","tool_calls":[]}),
                Some(MaxTokens),
            ),
            (json!({"stop_reason":"eos","tool_calls":null}), Some(Eos)),
            // a reason without its calls, or calls with another reason
            (json!({"stop_reason":"tool_calls"}), None),
            (json!({"stop_reason":"tool_calls","tool_calls":[]}), None),
            (json!({"stop_reason":"eos","tool_calls":calls}), None),
            (json!({"stop_reason":"tool_calls","tool_calls":{}}), None),
            (
                json!({"stop_reason":"tool_calls","tool_calls":[{"name":"","arguments":{}}]}),
                None,
            ),
            (
                json!({"stop_reason":"tool_calls","tool_calls":[{"arguments":{}}]}),
                None,
            ),
            (
                json!({"stop_reason":"tool_calls","tool_calls":[{"name":"f"}]}),
                None,
            ),
            (
                json!({"stop_reason":"tool_calls","tool_calls":[{"name":"f","arguments":null}]}),
                None,
            ),
            (json!({"stop_reason":"unknown"}), None),
            (json!({}), None),
        ] {
            assert_eq!(
                super::bridge_tool_calls(&event, "chatcmpl-1", true).map(|(reason, calls)| {
                    assert!(calls.is_empty());
                    reason
                }),
                expected,
                "{event}"
            );
        }
    }

    #[tokio::test]
    async fn http_sends_openai_sdk_history_to_the_bridge() {
        // Real pipes and HTTP/SSE: the bridge echoes the messages it received as its answer.
        let script = r#"import json,sys
for line in sys.stdin:
    r=json.loads(line)
    print(json.dumps(dict(type='delta', request_id=r['request_id'], phase='answer', text=json.dumps(r['messages']))),flush=True)
    print(json.dumps(dict(type='complete', request_id=r['request_id'], stop_reason='eos', stats={'prompt_tokens':2,'generated_tokens':1})),flush=True)
"#;
        let mut child = Command::new("python3")
            .args(["-u", "-c", script])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let state = Arc::new(State {
            model: "small".into(),
            api_key: String::new(),
            bridge_info: json!({}),
            bridge: Mutex::new(Bridge {
                stdin: child.stdin.take().unwrap(),
                stdout: BufReader::new(child.stdout.take().unwrap()),
            }),
            child: Arc::new(Mutex::new(child)),
            admission: Arc::new(Semaphore::new(1)),
            waiting: AtomicUsize::new(0),
            speculation: Speculation::default(),
            healthy: AtomicBool::new(true),
            limits: Limits::default(),
        });
        let thinking = "17 times 20 plus 17 times 3";
        let sent = json!([
            {"role":"system","content":"Be brief.","tool_calls":null},
            {"role":"user","content":"What is 17 times 23?"},
            {"role":"assistant","content":"391","reasoning_content":thinking,
                "tool_calls":[],"function_call":null},
            {"role":"user","content":"And plus one?"}]);
        let expected = json!([
            {"role":"system","content":"Be brief."},
            {"role":"user","content":"What is 17 times 23?"},
            {"role":"assistant","content":"391","reasoning_content":thinking},
            {"role":"user","content":"And plus one?"}]);
        let post = |body: serde_json::Value| {
            let state = state.clone();
            async move {
                let response = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    handle(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                        state,
                    ),
                )
                .await
                .unwrap()
                .unwrap();
                let status = response.status();
                let body = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    to_bytes(response.into_body()),
                )
                .await
                .unwrap()
                .unwrap();
                (status, String::from_utf8(body.to_vec()).unwrap())
            }
        };
        let (status, body) = post(json!({"model":"small","messages":sent})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let payload: serde_json::Value = serde_json::from_str(&body).unwrap();
        let echoed: serde_json::Value = serde_json::from_str(
            payload["choices"][0]["message"]["content"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(echoed, expected);
        let (status, body) = post(json!({"model":"small","messages":sent,"stream":true})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.contains(thinking) && body.contains("[DONE]"), "{body}");
        // Rejected before inference: the next request still gets its own echo.
        let mut calls = sent.clone();
        calls[2]["tool_calls"] = json!({});
        let (status, body) = post(json!({"model":"small","messages":calls})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.contains("tool_calls must be an array"), "{body}");
        let (status, body) = post(json!({"model":"small","messages":sent})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.contains(thinking), "{body}");
        state.invalidate().await;
    }

    #[test]
    fn reasoning_effort_is_forwarded_as_sent_or_rejected() {
        let base = |effort: Option<serde_json::Value>| {
            let mut request = json!({"model":"small","messages":[{"role":"user","content":"Hi"}]});
            if let Some(effort) = effort {
                request["reasoning_effort"] = effort;
            }
            bridge_request(&request, "small")
        };
        // ISSUE-196: absent and `null` add nothing, so the template keeps its own default.
        for absent in [None, Some(json!(null))] {
            let mapped = base(absent).unwrap();
            assert!(mapped.get("reasoning_effort").is_none(), "{mapped}");
        }
        #[cfg(feature = "chat")]
        for level in mlxl3_native::tokenizer::REASONING_EFFORTS {
            let mapped = base(Some(json!(level))).unwrap();
            assert_eq!(mapped["reasoning_effort"], json!(level));
            assert_eq!(mapped["type"], "generate");
            assert_eq!(mapped["messages"][0]["content"], "Hi");
        }
        for (effort, error) in [
            (
                json!(""),
                r#"reasoning_effort "" is not supported by MLXL3"#,
            ),
            (
                json!("ultra"),
                r#"reasoning_effort "ultra" is not supported by MLXL3"#,
            ),
            (
                json!("High"),
                r#"reasoning_effort "High" is not supported by MLXL3"#,
            ),
            (
                json!("0.9"),
                r#"reasoning_effort "0.9" is not supported by MLXL3"#,
            ),
            (json!(0.9), "reasoning_effort must be a string"),
            (json!(true), "reasoning_effort must be a string"),
            (json!(["low"]), "reasoning_effort must be a string"),
            (json!({"effort":"low"}), "reasoning_effort must be a string"),
        ] {
            assert_eq!(base(Some(effort.clone())).unwrap_err(), error, "{effort}");
        }
    }

    #[test]
    fn template_reasoning_effort_refuses_only_reported_gaps() {
        let request = |effort: Option<&str>| match effort {
            Some(effort) => json!({"type":"generate","reasoning_effort":effort}),
            None => json!({"type":"generate"}),
        };
        let qwen38 = json!({"reasoning_effort_template_levels":["none","low","medium","xhigh"]});
        for level in [
            None,
            Some("none"),
            Some("low"),
            Some("medium"),
            Some("xhigh"),
        ] {
            assert!(
                template_reasoning_effort(&request(level), &qwen38).is_ok(),
                "{level:?}"
            );
        }
        for level in ["minimal", "high", "max"] {
            assert_eq!(
                template_reasoning_effort(&request(Some(level)), &qwen38).unwrap_err(),
                format!(
                    "reasoning_effort {level:?} is not supported by this model's chat template (supported: none, low, medium, xhigh)"
                )
            );
        }
        // No report (an engine that does not send one) or a malformed one: the bridge decides.
        for info in [json!({}), json!({"reasoning_effort_template_levels":"all"})] {
            assert!(template_reasoning_effort(&request(Some("high")), &info).is_ok());
        }
        // An empty report says nothing (a bridge never sends one): the bridge decides.
        let empty = json!({"reasoning_effort_template_levels":[]});
        for level in [None, Some("low")] {
            assert!(template_reasoning_effort(&request(level), &empty).is_ok());
        }
    }

    #[cfg(feature = "chat")]
    #[tokio::test]
    async fn http_forwards_reasoning_effort_to_the_bridge_or_answers_400() {
        // Real pipes and HTTP/SSE: the bridge answers with the `reasoning_effort` it received.
        // It reports four levels at ready, as a bridge does for a template with that guard.
        let script = r#"import json,sys
for line in sys.stdin:
    r=json.loads(line)
    print(json.dumps(dict(type='delta', request_id=r['request_id'], phase='answer', text='got=' + json.dumps(r.get('reasoning_effort', 'absent')))),flush=True)
    print(json.dumps(dict(type='complete', request_id=r['request_id'], stop_reason='eos', stats={'prompt_tokens':2,'generated_tokens':1})),flush=True)
"#;
        let mut child = Command::new("python3")
            .args(["-u", "-c", script])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let state = Arc::new(State {
            model: "small".into(),
            api_key: String::new(),
            bridge_info: bridge_capabilities(
                &json!({"reasoning_effort_template_levels":["none","low","medium","xhigh"]}),
            ),
            bridge: Mutex::new(Bridge {
                stdin: child.stdin.take().unwrap(),
                stdout: BufReader::new(child.stdout.take().unwrap()),
            }),
            child: Arc::new(Mutex::new(child)),
            admission: Arc::new(Semaphore::new(1)),
            waiting: AtomicUsize::new(0),
            speculation: Speculation::default(),
            healthy: AtomicBool::new(true),
            limits: Limits::default(),
        });
        let post = |effort: Option<serde_json::Value>, stream: bool| {
            let state = state.clone();
            async move {
                let mut body = json!({"model":"small","stream":stream,
                    "messages":[{"role":"user","content":"Hi"}]});
                if let Some(effort) = effort {
                    body["reasoning_effort"] = effort;
                }
                let response = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    handle(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                        state,
                    ),
                )
                .await
                .unwrap()
                .unwrap();
                let status = response.status();
                let body = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    to_bytes(response.into_body()),
                )
                .await
                .unwrap()
                .unwrap();
                (status, String::from_utf8(body.to_vec()).unwrap())
            }
        };
        for stream in [false, true] {
            for (effort, got) in [
                (None, r#"got=\"absent\""#),
                (Some(json!(null)), r#"got=\"absent\""#),
                (Some(json!("none")), r#"got=\"none\""#),
                (Some(json!("low")), r#"got=\"low\""#),
                (Some(json!("medium")), r#"got=\"medium\""#),
                (Some(json!("xhigh")), r#"got=\"xhigh\""#),
                // The level belongs to one request: the next one is back to absent.
                (None, r#"got=\"absent\""#),
            ] {
                let (status, body) = post(effort.clone(), stream).await;
                assert_eq!(status, StatusCode::OK, "{effort:?} {body}");
                assert!(body.contains(got), "{effort:?} stream={stream} {body}");
            }
            for (effort, error) in [
                // A level the bridge takes and this model's template does not.
                (
                    json!("high"),
                    "is not supported by this model's chat template (supported: none, low, medium, xhigh)",
                ),
                (
                    json!("max"),
                    "is not supported by this model's chat template",
                ),
                (json!("ultra"), "is not supported by MLXL3"),
                (json!(1), "reasoning_effort must be a string"),
            ] {
                let (status, body) = post(Some(effort.clone()), stream).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{effort} {body}");
                assert!(body.contains(error), "{effort} {body}");
                assert!(body.contains("invalid_request_error"), "{body}");
                // Refused before inference: the bridge is still in step for the next request.
                let (status, body) = post(Some(json!("low")), stream).await;
                assert_eq!(status, StatusCode::OK, "{body}");
                assert!(body.contains(r#"got=\"low\""#), "{body}");
            }
        }
        state.invalidate().await;
    }

    #[test]
    fn chat_template_kwargs_forward_preserve_thinking_or_are_rejected() {
        let base = |kwargs: Option<serde_json::Value>| {
            let mut request = json!({"model":"small","messages":[{"role":"user","content":"Hi"}]});
            if let Some(kwargs) = kwargs {
                request["chat_template_kwargs"] = kwargs;
            }
            bridge_request(&request, "small")
        };
        // ISSUE-196: absent (and an empty object) add nothing, so the bridge keeps its default.
        for absent in [None, Some(json!(null)), Some(json!({}))] {
            let mapped = base(absent).unwrap();
            assert!(mapped.get("preserve_thinking").is_none(), "{mapped}");
        }
        for value in [true, false] {
            let mapped = base(Some(json!({"preserve_thinking":value}))).unwrap();
            assert_eq!(mapped["preserve_thinking"], json!(value));
            assert_eq!(mapped["type"], "generate");
            assert_eq!(mapped["messages"][0]["content"], "Hi");
        }
        for (kwargs, error) in [
            (json!(false), "chat_template_kwargs must be an object"),
            (
                json!("preserve_thinking"),
                "chat_template_kwargs must be an object",
            ),
            (
                json!([{"preserve_thinking":false}]),
                "chat_template_kwargs must be an object",
            ),
            (
                json!({"preserve_thinking":"false"}),
                "chat_template_kwargs.preserve_thinking must be a boolean",
            ),
            (
                json!({"preserve_thinking":0}),
                "chat_template_kwargs.preserve_thinking must be a boolean",
            ),
            (
                json!({"preserve_thinking":null}),
                "chat_template_kwargs.preserve_thinking must be a boolean",
            ),
            (
                json!({"enable_thinking":false}),
                "chat_template_kwargs.enable_thinking is not supported by MLXL3",
            ),
            (
                json!({"preserve_thinking":false,"reasoning_effort":"low"}),
                "chat_template_kwargs.reasoning_effort is not supported by MLXL3",
            ),
        ] {
            assert_eq!(base(Some(kwargs.clone())).unwrap_err(), error, "{kwargs}");
        }
        // A top-level template variable is still an unknown request field.
        assert_eq!(
            bridge_request(
                &json!({"model":"small","messages":[{"role":"user","content":"Hi"}],
                    "preserve_thinking":false}),
                "small"
            )
            .unwrap_err(),
            "preserve_thinking is not supported by MLXL3"
        );
    }

    #[tokio::test]
    async fn http_forwards_preserve_thinking_to_the_bridge_or_answers_400() {
        // Real pipes and HTTP/SSE: the bridge answers with the `preserve_thinking` it received.
        let script = r#"import json,sys
for line in sys.stdin:
    r=json.loads(line)
    print(json.dumps(dict(type='delta', request_id=r['request_id'], phase='answer', text='got=' + json.dumps(r.get('preserve_thinking', 'absent')))),flush=True)
    print(json.dumps(dict(type='complete', request_id=r['request_id'], stop_reason='eos', stats={'prompt_tokens':2,'generated_tokens':1})),flush=True)
"#;
        let mut child = Command::new("python3")
            .args(["-u", "-c", script])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let state = Arc::new(State {
            model: "small".into(),
            api_key: String::new(),
            bridge_info: json!({}),
            bridge: Mutex::new(Bridge {
                stdin: child.stdin.take().unwrap(),
                stdout: BufReader::new(child.stdout.take().unwrap()),
            }),
            child: Arc::new(Mutex::new(child)),
            admission: Arc::new(Semaphore::new(1)),
            waiting: AtomicUsize::new(0),
            speculation: Speculation::default(),
            healthy: AtomicBool::new(true),
            limits: Limits::default(),
        });
        let post = |kwargs: Option<serde_json::Value>, stream: bool| {
            let state = state.clone();
            async move {
                let mut body = json!({"model":"small","stream":stream,
                    "messages":[{"role":"user","content":"Hi"}]});
                if let Some(kwargs) = kwargs {
                    body["chat_template_kwargs"] = kwargs;
                }
                let response = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    handle(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                        state,
                    ),
                )
                .await
                .unwrap()
                .unwrap();
                let status = response.status();
                let body = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    to_bytes(response.into_body()),
                )
                .await
                .unwrap()
                .unwrap();
                (status, String::from_utf8(body.to_vec()).unwrap())
            }
        };
        for stream in [false, true] {
            for (kwargs, got) in [
                (None, r#"got=\"absent\""#),
                (Some(json!(null)), r#"got=\"absent\""#),
                (Some(json!({})), r#"got=\"absent\""#),
                (Some(json!({"preserve_thinking":true})), "got=true"),
                (Some(json!({"preserve_thinking":false})), "got=false"),
                // The option belongs to one request: the next one is back to absent.
                (None, r#"got=\"absent\""#),
            ] {
                let (status, body) = post(kwargs.clone(), stream).await;
                assert_eq!(status, StatusCode::OK, "{kwargs:?} {body}");
                assert!(body.contains(got), "{kwargs:?} stream={stream} {body}");
            }
            for (kwargs, error) in [
                (
                    json!({"preserve_thinking":"false"}),
                    "chat_template_kwargs.preserve_thinking must be a boolean",
                ),
                (
                    json!({"enable_thinking":false}),
                    "chat_template_kwargs.enable_thinking is not supported by MLXL3",
                ),
                (json!([]), "chat_template_kwargs must be an object"),
            ] {
                let (status, body) = post(Some(kwargs.clone()), stream).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{kwargs} {body}");
                assert!(body.contains(error), "{kwargs} {body}");
                // Rejected before inference: the bridge is still in step for the next request.
                let (status, body) = post(Some(json!({"preserve_thinking":false})), stream).await;
                assert_eq!(status, StatusCode::OK, "{body}");
                assert!(body.contains("got=false"), "{body}");
            }
        }
        state.invalidate().await;
    }

    #[cfg(feature = "chat")]
    #[test]
    #[ignore = "requires MLXL3_TOKENIZER_MODEL and local Python transformers; no download"]
    fn local_transformers_render_preserve_thinking_like_reference() {
        // ISSUE-196 oracle: the same raw OpenAI request through Hugging Face
        // `apply_chat_template(preserve_thinking=...)`, against this server's mapping of
        // `chat_template_kwargs` and the bridge's rendering of the forwarded value.
        let model = std::env::var("MLXL3_TOKENIZER_MODEL").expect("set MLXL3_TOKENIZER_MODEL");
        let tokenizer =
            mlxl3_native::tokenizer::ChatTokenizer::load(std::path::Path::new(&model)).unwrap();
        let thinking = "17 times 23 is 17 times 20 plus 17 times 3, which is 340 plus 51, so 391.";
        let messages = json!([{"role":"user","content":"What is 17 times 23?"},
            {"role":"assistant","content":"391","reasoning_content":thinking},
            {"role":"user","content":"And plus one?"},
            {"role":"assistant","content":"392"},
            {"role":"user","content":"Thanks."}]);
        let mut lengths = Vec::new();
        for (kwargs, reference_flag) in [
            (None, "True"),
            (Some(json!({"preserve_thinking":true})), "True"),
            (Some(json!({"preserve_thinking":false})), "False"),
        ] {
            let output = std::process::Command::new(
                std::env::var("MLXL3_TEST_PYTHON").unwrap_or("python3".into()),
            )
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .arg("-c")
            .arg(
                r#"
import json, sys
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=False)
prompt = t.apply_chat_template(json.loads(sys.argv[2]), tokenize=False, add_generation_prompt=True, preserve_thinking=(sys.argv[3] == 'True'))
print(json.dumps({'prompt': prompt, 'ids': t.encode(prompt, add_special_tokens=False)}))
"#,
            )
            .arg(&model)
            .arg(messages.to_string())
            .arg(reference_flag)
            .output()
            .unwrap();
            assert!(
                output.status.success(),
                "transformers failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let reference: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            let mut request = json!({"model":"small","messages":messages});
            if let Some(kwargs) = kwargs {
                request["chat_template_kwargs"] = kwargs;
            }
            let mapped = bridge_request(&request, "small").unwrap();
            let (prepared, images) = mlxl3_native::vision_input::prepare_messages_as(
                mapped["messages"].as_array().unwrap(),
                None,
            )
            .unwrap();
            assert!(images.is_empty());
            let prompt = tokenizer
                .render_values_with_template_options(
                    &serde_json::Value::Array(prepared),
                    Some(&[]),
                    None,
                    mlxl3_native::tokenizer::resolve_preserve_thinking(
                        mapped["preserve_thinking"].as_bool(),
                    ),
                )
                .unwrap();
            assert_eq!(prompt, reference["prompt"].as_str().unwrap());
            let ids = tokenizer.encode(&prompt).unwrap();
            assert_eq!(json!(ids), reference["ids"]);
            lengths.push(ids.len());
        }
        // Default and explicit true agree; false drops the earlier turns' think blocks.
        assert_eq!(lengths[0], lengths[1], "{lengths:?}");
        assert!(lengths[2] < lengths[0], "{lengths:?}");
    }

    #[cfg(feature = "chat")]
    #[test]
    #[ignore = "requires MLXL3_TOKENIZER_MODEL and local Python transformers; no download"]
    fn local_transformers_render_openai_history_like_reference() {
        // ISSUE-195 oracle: the client's raw OpenAI messages through Hugging Face
        // `apply_chat_template(preserve_thinking=True)`, against this server's mapping and the
        // bridge's own rendering (`prepare_messages_as`, then the template with no tools).
        let model = std::env::var("MLXL3_TOKENIZER_MODEL").expect("set MLXL3_TOKENIZER_MODEL");
        let tokenizer =
            mlxl3_native::tokenizer::ChatTokenizer::load(std::path::Path::new(&model)).unwrap();
        let thinking = "17 times 23 is 17 times 20 plus 17 times 3, which is 340 plus 51, so 391.";
        let cases = [
            json!([{"role":"user","content":"What is 17 times 23?"},
                {"role":"assistant","content":"391"},
                {"role":"user","content":"And plus one?"}]),
            json!([{"role":"user","content":"What is 17 times 23?"},
                {"role":"assistant","content":"391","reasoning_content":thinking},
                {"role":"user","content":"And plus one?"}]),
            json!([{"role":"system","content":"Be brief.","tool_calls":null},
                {"role":"user","content":"What is 17 times 23?"},
                {"role":"assistant","content":"391","reasoning_content":thinking,"tool_calls":[]},
                {"role":"user","content":"And plus one?"},
                {"role":"assistant","content":"392","reasoning_content":" \n","tool_calls":null,
                    "function_call":null},
                {"role":"user","content":"Thanks."}]),
        ];
        let mut lengths = Vec::new();
        for messages in cases {
            let output = std::process::Command::new(
                std::env::var("MLXL3_TEST_PYTHON").unwrap_or("python3".into()),
            )
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .arg("-c")
            .arg(
                r#"
import json, sys
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=False)
prompt = t.apply_chat_template(json.loads(sys.argv[2]), tokenize=False, add_generation_prompt=True, preserve_thinking=True)
print(json.dumps({'prompt': prompt, 'ids': t.encode(prompt, add_special_tokens=False)}))
"#,
            )
            .arg(&model)
            .arg(messages.to_string())
            .output()
            .unwrap();
            assert!(
                output.status.success(),
                "transformers failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let reference: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            let mapped =
                bridge_request(&json!({"model":"small","messages":messages}), "small").unwrap();
            let (prepared, images) = mlxl3_native::vision_input::prepare_messages_as(
                mapped["messages"].as_array().unwrap(),
                None,
            )
            .unwrap();
            assert!(images.is_empty());
            let prompt = tokenizer
                .render_values_with_effort(&serde_json::Value::Array(prepared), Some(&[]), None)
                .unwrap();
            assert_eq!(prompt, reference["prompt"].as_str().unwrap());
            let ids = tokenizer.encode(&prompt).unwrap();
            assert!(!ids.is_empty());
            assert_eq!(json!(ids), reference["ids"]);
            lengths.push(ids.len());
        }
        // The thinking is really in the prompt, not an empty think block.
        assert!(lengths[1] > lengths[0], "{lengths:?}");
    }

    #[cfg(feature = "chat")]
    #[test]
    #[ignore = "requires MLXL3_TOKENIZER_MODEL and local Python transformers; no download"]
    fn local_transformers_render_openai_tool_history_like_reference() {
        // Oracle: Hugging Face `apply_chat_template(tools=...)` on the client's OpenAI request,
        // with each call's JSON `arguments` decoded as the transformers chat-template docs
        // require, against this server's mapping and the bridge's rendering with client tools.
        // A template's bare `tool | tojson` stays compact in the engine (`python_tojson`, for
        // MCP tools too): the reference's declarations are rewritten to it, nothing else.
        let model = std::env::var("MLXL3_TOKENIZER_MODEL").expect("set MLXL3_TOKENIZER_MODEL");
        let tokenizer =
            mlxl3_native::tokenizer::ChatTokenizer::load(std::path::Path::new(&model)).unwrap();
        let tools = json!([
            {"type":"function","function":{"name":"bash","description":"Run a shell command",
                "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                    "required":["command"]}}},
            {"type":"function","function":{"name":"read","description":"Read a file",
                "parameters":{"type":"object","properties":{"path":{"type":"string"},
                    "limit":{"type":"integer"}}}}}]);
        let cases = [
            json!([{"role":"system","content":"You are a coding agent."},
                {"role":"user","content":"What is in a.rs?"}]),
            json!([{"role":"system","content":"You are a coding agent."},
                {"role":"user","content":"What is in a.rs?"},
                {"role":"assistant","content":null,"tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}},
                    // arguments as this server returns them: keys sorted (serde_json maps); a
                    // client's own key order is not kept
                    {"id":"call_2","type":"function","function":{"name":"read","arguments":"{\"limit\":20,\"path\":\"a.rs\"}"}}]},
                {"role":"tool","tool_call_id":"call_1","content":"a.rs\nb.rs"},
                {"role":"tool","tool_call_id":"call_2","content":"fn main() {}"}]),
            json!([{"role":"user","content":"What is in a.rs?"},
                {"role":"assistant","content":"Let me look.","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]},
                {"role":"tool","tool_call_id":"call_1","content":"fn main() {}"},
                {"role":"assistant","content":"An empty main."},
                {"role":"user","content":"Thanks."}]),
        ];
        let mut lengths = Vec::new();
        for messages in cases {
            let output = std::process::Command::new(
                std::env::var("MLXL3_TEST_PYTHON").unwrap_or("python3".into()),
            )
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .arg("-c")
            .arg(
                r#"
import json, sys
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=False)
messages = json.loads(sys.argv[2])
for message in messages:
    for call in message.get('tool_calls') or []:
        call['function']['arguments'] = json.loads(call['function']['arguments'])
tools = json.loads(sys.argv[3])
prompt = t.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True, preserve_thinking=True)
# Known engine contract (tokenizer::python_tojson): `tojson` without options stays compact.
for tool in tools:
    prompt = prompt.replace(json.dumps(tool, ensure_ascii=False), json.dumps(tool, ensure_ascii=False, separators=(',', ':')))
print(json.dumps({'prompt': prompt, 'ids': t.encode(prompt, add_special_tokens=False)}))
"#,
            )
            .arg(&model)
            .arg(messages.to_string())
            .arg(tools.to_string())
            .output()
            .unwrap();
            assert!(
                output.status.success(),
                "transformers failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let reference: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            let mapped = bridge_request(
                &json!({"model":"small","messages":messages,"tools":tools}),
                "small",
            )
            .unwrap();
            let offered =
                mlxl3_native::tool_call::client_tools(mapped["client_tools"].as_array().unwrap())
                    .unwrap();
            let (literal, offered) = tokenizer
                .literal_messages(mapped["messages"].as_array().unwrap(), &offered)
                .unwrap();
            let (prepared, images) =
                mlxl3_native::vision_input::prepare_messages_as(&literal, None).unwrap();
            assert!(images.is_empty());
            let prompt = tokenizer
                .render_values_with_template_options(
                    &serde_json::Value::Array(prepared),
                    Some(&offered),
                    None,
                    mlxl3_native::tokenizer::resolve_preserve_thinking(None),
                )
                .unwrap();
            assert_eq!(prompt, reference["prompt"].as_str().unwrap());
            let ids = tokenizer.encode(&prompt).unwrap();
            assert_eq!(json!(ids), reference["ids"]);
            lengths.push(ids.len());
        }
        // The tools and the calls are really in the prompts.
        assert!(lengths[1] > lengths[0], "{lengths:?}");
    }
}

#[cfg(test)]
#[path = "openai_tests.rs"]
mod transport_tests;
