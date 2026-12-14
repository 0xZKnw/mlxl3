//! CPU-only HTTP/process fixtures. Never loads a model or calls MLX.
use super::*;
use hyper::{Client, Method, body::to_bytes};
use std::process::Stdio;
use tokio::{net::TcpStream, task::JoinHandle};

const FAKE: &str = r#"
import json,os,signal,sys,time
cancelled=False
log=sys.argv[1]
def record(value):
 with open(log,'a') as f: f.write(json.dumps(value)+'\n')
def stop(*args):
 global cancelled
 cancelled=True
signal.signal(signal.SIGUSR1,stop)
for line in sys.stdin:
 request=json.loads(line)
 cancelled=False
 mode=request['messages'][0]['content']
 record({'request':mode,'sampling':{k:request.get(k) for k in ('min_p','frequency_penalty')}})
 rid=request['request_id']
 def emit(kind,**kwargs):
  data=(json.dumps({'type':kind,'request_id':rid,**kwargs})+'\n').encode()
  while data:
   try: written=os.write(sys.stdout.fileno(),data)
   except InterruptedError: continue
   data=data[written:]
 if mode=='eof': sys.exit(0)
 if mode=='invalid': print('not-json',flush=True); continue
 if mode=='oversize': print('x'*5000,flush=True); continue
 if mode=='partial':
  sys.stdout.write(json.dumps({'type':'cancelled','request_id':rid})[:-1]);sys.stdout.flush()
  record({'partial':True})
  while not cancelled: time.sleep(.002)
  record({'signal':'cancel'})
  print('}',flush=True)
  continue
 if mode=='ignore':
  while True: time.sleep(.01)
 if mode=='flood':
  while True: emit('generation_mode')
 if mode=='wait':
  emit('generation_mode')
  while not cancelled: time.sleep(.002)
  record({'signal':'cancel'})
  emit('delta',text='obsolete',phase='answer')
  emit('cancelled')
  continue
 if mode=='silent':
  while not cancelled: time.sleep(.002)
  record({'signal':'cancel'})
  emit('cancelled')
  continue
 if mode=='backpressure':
  for i in range(100):
   if cancelled: break
   emit('delta',text='x'*1000,phase='answer')
  if cancelled: record({'signal':'cancel'});emit('cancelled');continue
 if mode=='large': emit('delta',text='x'*100000,phase='answer')
 if mode=='tcp-large': emit('delta',text='x'*(12*1024*1024),phase='answer')
 if mode=='output-limit': emit('delta',text='x'*3000,phase='answer')
 if mode=='error': emit('error',message='fixture error');continue
 if mode=='big-error': emit('error',message='é'*6000);continue
 if mode.startswith('tools-'):
  record({'tools':mode,'client_tools':request.get('client_tools'),'parallel':'parallel_tool_calls' in request})
  if mode!='tools-only': emit('delta',text='Checking.',phase='answer')
  calls=[{'name':'bash','arguments':{'command':'ls'}},{'name':'read','arguments':{'path':'a.rs'}}]
  if mode=='tools-without-calls': calls=[]
  if mode.startswith('tools-announce'):
   emit('generation_status',phase='prefill',text='Reading context')
   emit('generation_status',phase='tool_preparation',text='Preparing tool call · 3 tokens')
   for n in (9,20): emit('generation_status',phase='tool_preparation',text=f'Preparing tool call · {n} tokens',tool_name='bash')
  if mode=='tools-announce-unreadable':
   emit('complete',stop_reason='eos',stats={'prompt_tokens':2,'generated_tokens':1})
   continue
  emit('complete',stop_reason='tool_calls',tool_calls=calls,stats={'prompt_tokens':2,'generated_tokens':1})
  continue
 if mode.startswith('echo'):
  record({'echo':request['messages'],'stop':request.get('stop'),'seed':request.get('seed'),
   'reasoning_effort':request.get('reasoning_effort'),'mtp':request.get('mtp'),
   'dflash2':request.get('dflash2'),'client_tools':request.get('client_tools'),
   'max_tokens':request.get('max_tokens'),'temperature':request.get('temperature'),
   'response_schema':request.get('response_schema'),'conversation_id':request.get('conversation_id')})
 if mode.startswith('think'):
  emit('delta',text='pondering',phase='thinking')
  emit('delta',text='Answer.',phase='answer')
  emit('complete',stop_reason='eos',stats={'prompt_tokens':2,'generated_tokens':1,'cached_prompt_tokens':1,'prefill_seconds':0.5,'decode_seconds':0.25})
  continue
 if mode.startswith('stopper'):
  record({'stopper':request.get('stop')})
  for piece in ['Hello wor','ld E','ND tail']: emit('delta',text=piece,phase='answer')
  emit('complete',stop_reason='eos',stats={'prompt_tokens':2,'generated_tokens':1})
  continue
 if mode.startswith('nearmiss'):
  for piece in ['Hello E','N','d']: emit('delta',text=piece,phase='answer')
  emit('complete',stop_reason='eos',stats={'prompt_tokens':2,'generated_tokens':1})
  continue
 if mode.startswith('slow'): time.sleep(.3)
 if mode.startswith('stats-'):
  stats={'prompt_tokens':2,'generated_tokens':1}
  if mode=='stats-null': stats=None
  if mode=='stats-bool': stats['generated_tokens']=True
  if mode=='stats-prompt-zero': stats['prompt_tokens']=0
  if mode=='stats-prompt-missing': del stats['prompt_tokens']
  if mode=='stats-generated-negative': stats['generated_tokens']=-1
  if mode=='stats-generated-over': stats['generated_tokens']=3
  if mode=='stats-zero': stats['generated_tokens']=0
  emit('complete',stop_reason='eos',stats=stats)
  continue
 emit('delta',text='fresh:'+mode,phase='answer')
 reason=mode if mode in ('eos','max_tokens','context_full','unknown') else 'eos'
 extra={} if mode=='missing' else {'stop_reason':reason}
 emit('complete',context_full=False,stats={'prompt_tokens':2,'generated_tokens':1},**extra)
"#;

struct Fixture {
    state: Arc<State>,
    folder: tempfile::TempDir,
    address: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    server: Option<JoinHandle<()>>,
}

impl Fixture {
    async fn new() -> Self {
        Self::with_limits(Limits {
            body: Duration::from_millis(100),
            write: Duration::from_millis(100),
            event: Duration::from_millis(300),
            generation: Duration::from_secs(2),
            send: Duration::from_millis(100),
            drain: Duration::from_millis(300),
            body_bytes: 4096,
            event_bytes: 4096,
            output_bytes: 2048,
            queue: Duration::from_millis(500),
            queue_depth: 0,
        })
        .await
    }

    async fn with_limits(limits: Limits) -> Self {
        Self::with_key(limits, "secret").await
    }

    async fn with_key(limits: Limits, api_key: &str) -> Self {
        Self::with_program(limits, api_key, FAKE).await
    }

    async fn with_program(limits: Limits, api_key: &str, program: &str) -> Self {
        Self::with_ready(limits, api_key, program,
            json!({"runtime_version":"1.4.5","bridge_protocol":1,"model_context_limit":131072,"mtp_supported":true,"dflash_supported":false,"runtime_executable":"/private/secret","api_key":"secret"})).await
    }

    async fn with_ready(limits: Limits, api_key: &str, program: &str, ready: Value) -> Self {
        let folder = tempfile::tempdir().unwrap();
        let log = folder.path().join("events.jsonl");
        let mut child = Command::new("python3")
            .args(["-u", "-c", program, log.to_str().unwrap()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(
                std::fs::File::create(folder.path().join("stderr.txt")).unwrap(),
            ))
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let state = Arc::new(State {
            model: "small".into(),
            api_key: api_key.into(),
            bridge_info: bridge_capabilities(&ready),

            bridge: Mutex::new(Bridge {
                stdin: child.stdin.take().unwrap(),
                stdout: BufReader::new(child.stdout.take().unwrap()),
            }),
            child: Arc::new(Mutex::new(child)),
            admission: Arc::new(Semaphore::new(1)),
            waiting: AtomicUsize::new(0),
            speculation: Speculation::default(),
            healthy: AtomicBool::new(true),
            limits,
        });
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let service_state = state.clone();
        let service = make_service_fn(move |_| {
            let state = service_state.clone();
            async move { Ok::<_, Infallible>(service_fn(move |request| handle(request, state.clone()))) }
        });
        let (shutdown, receiver) = oneshot::channel();
        let server = Server::builder(transport::Incoming::new(listener, limits.send).unwrap())
            .http1_header_read_timeout(limits.body)
            .serve(service)
            .with_graceful_shutdown(async {
                let _ = receiver.await;
            });
        let server = tokio::spawn(async {
            let _ = server.await;
        });
        Self {
            state,
            folder,
            address,
            shutdown: Some(shutdown),
            server: Some(server),
        }
    }

    fn records(&self) -> String {
        std::fs::read_to_string(self.folder.path().join("events.jsonl")).unwrap_or_default()
    }

    async fn wait_for(&self, needle: &str) {
        timeout(Duration::from_secs(3), async {
            while !self.records().contains(needle) {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("fake bridge did not reach expected state");
    }

    async fn released(&self) {
        timeout(Duration::from_secs(3), async {
            while self.state.admission.available_permits() == 0 {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("admission was not released");
    }

    async fn call(&self, mode: &str, stream: bool) -> Response<Body> {
        handle(completion_request(mode, stream), self.state.clone())
            .await
            .unwrap()
    }

    async fn raw(&self, mode: &str, stream: bool) -> TcpStream {
        let mut socket = TcpStream::connect(self.address).await.unwrap();
        let body = completion_body(mode, stream);
        socket.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len()).as_bytes()).await.unwrap();
        socket
    }

    async fn finish(mut self) {
        self.state.invalidate().await;
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(mut server) = self.server.take()
            && timeout(Duration::from_secs(2), &mut server).await.is_err()
        {
            server.abort();
            let _ = server.await;
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(server) = self.server.take() {
            server.abort();
        }
        // Assertion failures also kill/reap the owned fake child before dropping the runtime.
        if let Ok(mut child) = self.state.child.try_lock() {
            let _ = child.start_kill();
            let deadline = std::time::Instant::now() + Duration::from_secs(1);
            while matches!(child.try_wait(), Ok(None)) && std::time::Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

fn completion_body(mode: &str, stream: bool) -> String {
    json!({"model":"small","messages":[{"role":"user","content":mode}],"max_tokens":1,
        "stream":stream,"stream_options":{"include_usage":true}})
    .to_string()
}

fn completion_request(mode: &str, stream: bool) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("authorization", "Bearer secret")
        .body(Body::from(completion_body(mode, stream)))
        .unwrap()
}

async fn assert_fresh(fixture: &Fixture) {
    let response = fixture.call("eos", false).await;
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "records={} stderr={}",
        fixture.records(),
        std::fs::read_to_string(fixture.folder.path().join("stderr.txt")).unwrap_or_default()
    );
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body()).await.unwrap()).unwrap();
    assert_eq!(value["choices"][0]["message"]["content"], "fresh:eos");
    assert_eq!(value["choices"][0]["finish_reason"], "stop");
    fixture.released().await;
}

#[tokio::test]
async fn explicit_terminal_reason_controls_streaming_and_nonstreaming() {
    let fixture = Fixture::new().await;
    for (reason, finish) in [
        ("eos", "stop"),
        ("max_tokens", "length"),
        ("context_full", "length"),
    ] {
        for stream in [false, true] {
            let response = fixture.call(reason, stream).await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body()).await.unwrap();
            let body = String::from_utf8(bytes.to_vec()).unwrap();
            if stream {
                assert!(
                    body.contains(&format!("\"finish_reason\":\"{finish}\"")),
                    "{body}"
                );
                assert!(body.contains("data: [DONE]"));
                assert!(body.contains("\"total_tokens\":3"));
            } else {
                let value: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(value["choices"][0]["finish_reason"], finish);
            }
            fixture.released().await;
        }
    }
    fixture.finish().await;
}

#[tokio::test]
async fn missing_unknown_eof_invalid_or_oversize_bridge_is_not_reused() {
    for mode in ["missing", "unknown", "eof", "invalid", "oversize"] {
        let fixture = Fixture::new().await;
        let response = fixture.call(mode, false).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{mode}");
        assert!(!fixture.state.healthy.load(Ordering::Acquire), "{mode}");
        assert_eq!(
            fixture.call("eos", false).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        let ready = handle(
            Request::builder()
                .uri("/ready")
                .body(Body::empty())
                .unwrap(),
            fixture.state.clone(),
        )
        .await
        .unwrap();
        assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
        let health = handle(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
            fixture.state.clone(),
        )
        .await
        .unwrap();
        assert_eq!(health.status(), StatusCode::OK);
        fixture.finish().await;
    }
}

#[tokio::test]
async fn admission_rejects_before_reading_slow_body_and_recovers_after_timeout() {
    let fixture = Fixture::new().await;
    let (_sender, body) = Body::channel();
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("authorization", "Bearer secret")
        .body(body)
        .unwrap();
    let state = fixture.state.clone();
    let first = tokio::spawn(async move { handle(request, state).await.unwrap() });
    timeout(Duration::from_secs(1), async {
        while fixture.state.admission.available_permits() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let (_sender2, body2) = Body::channel();
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("authorization", "Bearer secret")
        .body(body2)
        .unwrap();
    let rejected = timeout(
        Duration::from_millis(50),
        handle(request, fixture.state.clone()),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(rejected.headers()["retry-after"], "1");
    let busy = handle(
        Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap(),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
    let response = first.await.unwrap();
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(response.headers()["connection"], "close");
    assert!(fixture.records().is_empty());
    assert_fresh(&fixture).await;
    fixture.finish().await;
}

#[tokio::test]
async fn oversized_and_failed_http_bodies_never_reach_bridge() {
    let fixture = Fixture::new().await;
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("authorization", "Bearer secret")
        .body(Body::from(vec![b'x'; 4097]))
        .unwrap();
    assert_eq!(
        handle(request, fixture.state.clone())
            .await
            .unwrap()
            .status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
    let (sender, body) = Body::channel();
    sender.abort();
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("authorization", "Bearer secret")
        .body(body)
        .unwrap();
    assert_eq!(
        handle(request, fixture.state.clone())
            .await
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert!(fixture.records().is_empty());
    assert_fresh(&fixture).await;
    fixture.finish().await;
}

#[tokio::test]
async fn tcp_disconnect_before_first_delta_drains_then_next_request_is_clean() {
    for stream in [false, true] {
        for mode in ["wait", "partial"] {
            let limits = Limits {
                event: Duration::from_secs(10),
                generation: Duration::from_secs(10),
                drain: Duration::from_millis(200),
                ..Limits::default()
            };
            let fixture = Fixture::with_limits(limits).await;
            let socket = fixture.raw(mode, stream).await;
            fixture
                .wait_for(if mode == "partial" {
                    "\"partial\": true"
                } else {
                    "\"request\": \"wait\""
                })
                .await;
            drop(socket);
            timeout(
                Duration::from_millis(500),
                fixture.wait_for("\"signal\": \"cancel\""),
            )
            .await
            .expect("disconnect was not detected before the ten-second event deadline");
            fixture.released().await;
            assert!(
                fixture.state.healthy.load(Ordering::Acquire),
                "{mode}/{stream}"
            );
            assert_fresh(&fixture).await;
            fixture.finish().await;
        }
    }
}

#[tokio::test]
async fn disconnect_or_timeout_without_terminal_marks_bridge_unhealthy() {
    let fixture = Fixture::new().await;
    let socket = fixture.raw("ignore", false).await;
    fixture.wait_for("\"request\": \"ignore\"").await;
    drop(socket);
    fixture.released().await;
    assert!(!fixture.state.healthy.load(Ordering::Acquire));
    assert_eq!(
        fixture.call("eos", false).await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    fixture.finish().await;
}

#[tokio::test]
async fn silent_bridge_timeout_cancels_and_drains_a_terminal() {
    let fixture = Fixture::new().await;
    assert_eq!(
        fixture.call("silent", false).await.status(),
        StatusCode::BAD_GATEWAY
    );
    fixture.wait_for("\"signal\": \"cancel\"").await;
    fixture.released().await;
    assert_fresh(&fixture).await;
    fixture.finish().await;
}

#[tokio::test]
async fn backpressure_and_output_limit_are_bounded_and_do_not_signal_next_request() {
    let limits = Limits {
        output_bytes: 1024 * 1024,
        send: Duration::from_millis(100),
        drain: Duration::from_millis(500),
        ..Limits::default()
    };
    let fixture = Fixture::with_limits(limits).await;
    let response = fixture.call("backpressure", true).await;
    let mut body = response.into_body();
    assert!(body.data().await.unwrap().is_ok()); // Consume role, then stop polling.
    fixture.wait_for("\"request\": \"backpressure\"").await;
    timeout(Duration::from_secs(1), fixture.released())
        .await
        .expect("HTTP backpressure did not release admission within its deadline");
    drop(body);
    assert_fresh(&fixture).await;
    fixture.finish().await;
    let fixture = Fixture::new().await;
    let response = fixture.call("output-limit", false).await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    fixture.released().await;
    assert_fresh(&fixture).await;
    fixture.finish().await;
}

#[tokio::test]
async fn health_checks_reap_an_idle_dead_child() {
    let fixture = Fixture::new().await;
    fixture.state.child.lock().await.kill().await.unwrap();
    let ready = handle(
        Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap(),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
    fixture.finish().await;
}

#[tokio::test]
async fn origins_and_authentication_agree_for_preflight_errors_and_real_http() {
    let fixture = Fixture::new().await;
    let client = Client::new();
    for origin in [
        None,
        Some("http://localhost:3000"),
        Some("https://127.0.0.1"),
        Some("http://[::1]:8080"),
    ] {
        let mut request = Request::builder()
            .uri(format!("http://{}/v1/models", fixture.address))
            .header("authorization", "Bearer secret");
        if let Some(origin) = origin {
            request = request.header("origin", origin);
        }
        let response = client
            .request(request.body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .get("access-control-allow-origin")
                .map(|v| v.to_str().unwrap()),
            origin
        );
        assert_eq!(response.headers()["vary"], "Origin");
        to_bytes(response.into_body()).await.unwrap();
    }
    for origin in [
        "null",
        "https://evil.example",
        "http://localhost.evil",
        "http://localhost:bad",
        "http://localhost/path",
        "http://user@localhost",
        "http://127.1",
        "file://localhost",
    ] {
        for method in [Method::GET, Method::OPTIONS] {
            let response = handle(
                Request::builder()
                    .method(method)
                    .uri("/v1/models")
                    .header("origin", origin)
                    .header("authorization", "Bearer secret")
                    .body(Body::empty())
                    .unwrap(),
                fixture.state.clone(),
            )
            .await
            .unwrap();
            assert_eq!(response.status(), StatusCode::FORBIDDEN, "{origin}");
            assert!(
                response
                    .headers()
                    .get("access-control-allow-origin")
                    .is_none()
            );
        }
    }
    for auth in [None, Some("secret"), Some("Bearer wrong")] {
        let mut request = Request::builder()
            .uri("/v1/models")
            .header("origin", "http://localhost");
        if let Some(auth) = auth {
            request = request.header("authorization", auth);
        }
        let response = handle(request.body(Body::empty()).unwrap(), fixture.state.clone())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            response.headers()["access-control-allow-origin"],
            "http://localhost"
        );
    }
    let response = handle(
        Request::builder()
            .method(Method::OPTIONS)
            .uri("/v1/chat/completions")
            .header("origin", "http://localhost")
            .header("access-control-request-method", "POST")
            .header(
                "access-control-request-headers",
                "authorization, content-type",
            )
            .body(Body::empty())
            .unwrap(),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        response.headers()["access-control-allow-origin"],
        "http://localhost"
    );
    drop(client);
    fixture.finish().await;
}

#[test]
fn loopback_origin_parser_rejects_authority_confusion() {
    for origin in [
        "http://localhost",
        "https://localhost:65535",
        "http://127.0.0.1:0",
        "http://[::1]",
    ] {
        assert!(origin_allowed(origin));
    }
    for origin in [
        "http://localhost:",
        "http://localhost:65536",
        "http://localhost:1/",
        "http://localhost?x",
        "http://localhost#x",
        "http://[::1]evil",
        "http://localhost:1@evil",
    ] {
        assert!(!origin_allowed(origin));
    }
}

fn tool_request(mode: &str, stream: bool, extra: Value) -> Request<Body> {
    let mut body = json!({"model":"small","messages":[{"role":"user","content":mode}],
        "stream":stream,"tools":[{"type":"function","function":{"name":"bash",
            "parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}]});
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("authorization", "Bearer secret")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// The SSE `data:` values before `[DONE]`.
fn sse_values(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter_map(|event| event.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

#[tokio::test]
async fn tool_calls_reach_openai_clients_streamed_and_whole() {
    let fixture = Fixture::new().await;
    let expected = json!([
        {"type":"function","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}},
        {"type":"function","function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]);
    let without_ids = |calls: &Value| {
        let mut calls = calls.clone();
        for call in calls.as_array_mut().unwrap() {
            let id = call.as_object_mut().unwrap().remove("id").unwrap();
            assert!(id.as_str().unwrap().starts_with("call_"), "{id}");
            call.as_object_mut().unwrap().remove("index");
        }
        calls
    };
    // Whole: the calls, the text written with them, finish_reason "tool_calls".
    let response = handle(
        tool_request("tools-text", false, json!({})),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body()).await.unwrap()).unwrap();
    let choice = &value["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "Checking.");
    assert_eq!(without_ids(&choice["message"]["tool_calls"]), expected);
    let ids: Vec<_> = choice["message"]["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|call| call["id"].as_str().unwrap().to_owned())
        .collect();
    assert_ne!(ids[0], ids[1]);
    fixture.released().await;
    // Only calls: `content` is null, as OpenAI returns it.
    let response = handle(
        tool_request("tools-only", false, json!({})),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body()).await.unwrap()).unwrap();
    assert_eq!(value["choices"][0]["message"]["content"], Value::Null);
    assert_eq!(value["choices"][0]["finish_reason"], "tool_calls");
    fixture.released().await;
    // parallel_tool_calls false: the first call only.
    let response = handle(
        tool_request("tools-text", false, json!({"parallel_tool_calls":false})),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body()).await.unwrap()).unwrap();
    assert_eq!(
        without_ids(&value["choices"][0]["message"]["tool_calls"]),
        json!([expected[0]])
    );
    fixture.released().await;
    // Streamed: text deltas, one chunk with every call (with its index), then the finish.
    let response = handle(
        tool_request(
            "tools-text",
            true,
            json!({"stream_options":{"include_usage":true}}),
        ),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = String::from_utf8(to_bytes(response.into_body()).await.unwrap().to_vec()).unwrap();
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    let values = sse_values(&body);
    let deltas: Vec<_> = values
        .iter()
        .filter_map(|value| value["choices"].get(0))
        .collect();
    assert_eq!(deltas[0]["delta"], json!({"role":"assistant"}));
    assert_eq!(deltas[1]["delta"], json!({"content":"Checking."}));
    let calls = &deltas[2]["delta"]["tool_calls"];
    assert_eq!(
        calls
            .as_array()
            .unwrap()
            .iter()
            .map(|call| call["index"].clone())
            .collect::<Vec<_>>(),
        [json!(0), json!(1)]
    );
    assert_eq!(without_ids(calls), expected);
    assert_eq!(deltas[3]["finish_reason"], "tool_calls");
    assert_eq!(deltas.len(), 4, "{body}");
    assert_eq!(values.last().unwrap()["usage"]["total_tokens"], 3);
    fixture.released().await;
    // What the bridge got: the normalized tools, never the HTTP-only option.
    let records: Vec<Value> = fixture
        .records()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .filter(|record: &Value| record.get("tools").is_some())
        .collect();
    assert_eq!(records.len(), 4);
    for record in &records {
        assert_eq!(record["parallel"], false);
        assert_eq!(
            record["client_tools"],
            json!([{"type":"function","function":{"name":"bash",
                "parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}])
        );
    }
    // tool_choice "none": no tools reach the bridge.
    let response = handle(
        tool_request("eos", false, json!({"tool_choice":"none"})),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body()).await.unwrap()).unwrap();
    assert_eq!(value["choices"][0]["finish_reason"], "stop");
    assert!(value["choices"][0]["message"].get("tool_calls").is_none());
    fixture.released().await;
    fixture.finish().await;
}

/// AGENT-2026-12-05-PI-TOOLCALL-TIMEOUT: while the model writes a call, the stream announces it
/// by its name and final id, then shows signs of life; at the end the announced call gets only
/// its arguments. A client joining `tool_calls` deltas by index gets the same calls as before.
#[tokio::test]
async fn a_call_being_written_is_announced_and_the_stream_is_never_silent() {
    let fixture = Fixture::new().await;
    let response = handle(
        tool_request("tools-announce", true, json!({})),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = String::from_utf8(to_bytes(response.into_body()).await.unwrap().to_vec()).unwrap();
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    // The prompt read and the call before its name: SSE comments, which clients ignore.
    assert_eq!(
        body.split("\n\n")
            .filter(|event| *event == ": working")
            .count(),
        2,
        "{body}"
    );
    let comment = body.find(": working").unwrap();
    let deltas: Vec<Value> = sse_values(&body)
        .iter()
        .filter_map(|value| value["choices"].get(0).cloned())
        .collect();
    assert_eq!(deltas[1]["delta"], json!({"content":"Checking."}));
    let announce = &deltas[2]["delta"]["tool_calls"];
    let id = announce[0]["id"].as_str().unwrap().to_owned();
    assert!(id.starts_with("call_") && id.ends_with("_0"), "{id}");
    assert_eq!(
        announce,
        &json!([{"index":0,"id":id,"type":"function","function":{"name":"bash","arguments":""}}])
    );
    assert!(comment < body.find("\"name\":\"bash\"").unwrap());
    assert_eq!(
        deltas[3]["delta"]["tool_calls"],
        json!([{"index":0,"function":{"arguments":""}}])
    );
    let last = &deltas[4]["delta"]["tool_calls"];
    assert_eq!(
        last[0],
        json!({"index":0,"function":{"arguments":"{\"command\":\"ls\"}"}})
    );
    assert_eq!(last[1]["index"], 1);
    assert_eq!(last[1]["function"]["name"], "read");
    assert_ne!(last[1]["id"], json!(id));
    assert_eq!(deltas[5]["finish_reason"], "tool_calls");
    assert_eq!(deltas.len(), 6, "{body}");
    // Joined by index, as clients do: each call once, with its name once and whole arguments.
    let mut joined: Vec<(String, String, String)> = Vec::new();
    for delta in &deltas {
        for call in delta["delta"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let index = call["index"].as_u64().unwrap() as usize;
            if joined.len() <= index {
                joined.resize(index + 1, Default::default());
            }
            joined[index].0 += call["id"].as_str().unwrap_or("");
            joined[index].1 += call["function"]["name"].as_str().unwrap_or("");
            joined[index].2 += call["function"]["arguments"].as_str().unwrap();
        }
    }
    assert_eq!(
        joined[0],
        (id, "bash".into(), "{\"command\":\"ls\"}".into())
    );
    assert_eq!(joined[1].1, "read");
    assert_eq!(json_of(&joined[1].2), json!({"path":"a.rs"}));
    fixture.released().await;

    // Calls that turn out unreadable: the announced call closes with empty arguments.
    let response = handle(
        tool_request("tools-announce-unreadable", true, json!({})),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    let body = String::from_utf8(to_bytes(response.into_body()).await.unwrap().to_vec()).unwrap();
    let deltas: Vec<Value> = sse_values(&body)
        .iter()
        .filter_map(|value| value["choices"].get(0).cloned())
        .collect();
    assert_eq!(
        deltas[deltas.len() - 2]["delta"]["tool_calls"],
        json!([{"index":0,"function":{"arguments":"{}"}}]),
        "{body}"
    );
    assert_eq!(deltas.last().unwrap()["finish_reason"], "stop");
    fixture.released().await;

    // Whole: unchanged, no announcement.
    let response = handle(
        tool_request("tools-announce", false, json!({})),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body()).await.unwrap()).unwrap();
    assert_eq!(value["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        value["choices"][0]["message"]["tool_calls"][0]["function"],
        json!({"name":"bash","arguments":"{\"command\":\"ls\"}"})
    );
    fixture.released().await;

    // Anthropic: `ping` events while waiting, then the tool_use blocks as before.
    let streamed = json!({"model":"m","max_tokens":64,"stream":true,
        "messages":[{"role":"user","content":"tools-announce"}],
        "tools":[{"name":"bash","input_schema":{"type":"object","properties":{"command":{"type":"string"}}}}]});
    let (status, sse) = send(&fixture, post("/v1/messages", streamed, X_API_KEY)).await;
    assert_eq!(status, StatusCode::OK, "{sse}");
    let events = anthropic_events(&sse);
    assert_eq!(
        events.iter().filter(|(name, _)| name == "ping").count(),
        4,
        "{sse}"
    );
    let tools: Vec<&Value> = events
        .iter()
        .filter(|(name, data)| {
            name == "content_block_start" && data["content_block"]["type"] == "tool_use"
        })
        .map(|(_, data)| &data["content_block"]["name"])
        .collect();
    assert_eq!(tools, [&json!("bash"), &json!("read")]);
    fixture.released().await;
    fixture.finish().await;
}

#[tokio::test]
async fn a_tool_calls_end_without_calls_invalidates_the_bridge() {
    for stream in [false, true] {
        let fixture = Fixture::new().await;
        let response = handle(
            tool_request("tools-without-calls", stream, json!({})),
            fixture.state.clone(),
        )
        .await
        .unwrap();
        let status = response.status();
        let body =
            String::from_utf8(to_bytes(response.into_body()).await.unwrap().to_vec()).unwrap();
        if stream {
            assert_eq!(status, StatusCode::OK);
            assert!(body.contains("invalid bridge stop_reason"), "{body}");
            assert!(
                !body.contains("[DONE]") && !body.contains("tool_calls\":["),
                "{body}"
            );
        } else {
            assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
        }
        assert!(!fixture.state.healthy.load(Ordering::Acquire));
        fixture.finish().await;
    }
}

#[tokio::test]
async fn forced_tool_choices_are_rejected_before_the_bridge() {
    let fixture = Fixture::new().await;
    for choice in [
        json!("required"),
        json!({"type":"function","function":{"name":"bash"}}),
    ] {
        let response = handle(
            tool_request("tools-text", false, json!({"tool_choice":choice})),
            fixture.state.clone(),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        fixture.released().await;
    }
    assert!(!fixture.records().contains("tools-text"));
    assert_fresh(&fixture).await;
    fixture.finish().await;
}

#[tokio::test]
async fn capabilities_describe_validator_and_hide_private_ready_fields() {
    let fixture = Fixture::new().await;
    let unauthorized = handle(
        Request::builder()
            .uri("/v1/capabilities")
            .body(Body::empty())
            .unwrap(),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);
    let response = handle(
        Request::builder()
            .uri("/v1/capabilities")
            .header("authorization", "Bearer secret")
            .body(Body::empty())
            .unwrap(),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let caps: Value =
        serde_json::from_slice(&to_bytes(response.into_body()).await.unwrap()).unwrap();
    assert_eq!(caps["bridge"]["mtp_supported"], true);
    assert_eq!(caps["api"]["mtp"], false);
    assert_eq!(caps["api"]["json_schema"], true);
    assert_eq!(caps["api"]["validated_json"], true);
    assert_eq!(caps["api"]["constrained_decoding"], false);
    for format in [
        json!({"type":"json_object"}),
        json!({"type":"json_schema","json_schema":{"schema":{"type":"object"}}}),
    ] {
        let mut body: Value = serde_json::from_str(&completion_body("eos", false)).unwrap();
        body["response_format"] = format;
        assert!(bridge_request(&body, "small").is_ok());
    }
    assert_eq!(caps["bridge"]["runtime_version"], "1.4.5");
    assert!(caps["bridge"].get("runtime_executable").is_none());
    assert!(caps["bridge"].get("api_key").is_none());
    // Every advertised chat template key is accepted with a boolean; any other key is not.
    assert_eq!(
        caps["api"]["chat_template_kwargs"],
        json!(["preserve_thinking"])
    );
    for key in caps["api"]["chat_template_kwargs"].as_array().unwrap() {
        let mut body: Value = serde_json::from_str(&completion_body("eos", false)).unwrap();
        body["chat_template_kwargs"] = json!({key.as_str().unwrap(): false});
        assert!(bridge_request(&body, "small").is_ok(), "{key}");
    }
    let mut body: Value = serde_json::from_str(&completion_body("eos", false)).unwrap();
    body["chat_template_kwargs"] = json!({"enable_thinking": false});
    assert!(bridge_request(&body, "small").is_err());
    // `reasoning_effort` is advertised exactly when the validator takes it.
    let mut body: Value = serde_json::from_str(&completion_body("eos", false)).unwrap();
    body["reasoning_effort"] = json!("low");
    assert_eq!(
        caps["api"]["reasoning_effort"],
        json!(bridge_request(&body, "small").is_ok())
    );
    assert_eq!(caps["api"]["reasoning_effort"], cfg!(feature = "chat"));
    // SERVER-2026-12-03: stop sequences and seeds are advertised and accepted.
    for (flag, field, value) in [
        ("stop_sequences", "stop", json!(["halt"])),
        ("seed", "seed", json!(1)),
    ] {
        assert_eq!(caps["api"][flag], true);
        let mut body: Value = serde_json::from_str(&completion_body("eos", false)).unwrap();
        body[field] = value;
        assert!(bridge_request(&body, "small").is_ok(), "{flag}");
    }
    // Speculation is the server's choice (`serve --mtp-head`), not a request field.
    for (flag, field, value) in [
        ("logit_bias", "logit_bias", json!({"1":1})),
        ("multiple_choices", "n", json!(2)),
        ("mtp", "mtp", json!(true)),
        ("dflash", "dflash2", json!(true)),
    ] {
        assert_eq!(caps["api"][flag], false);
        let mut body: Value = serde_json::from_str(&completion_body("eos", false)).unwrap();
        body[field] = value;
        assert!(bridge_request(&body, "small").is_err(), "{flag}");
    }
    // Advertised tool choices are exactly the accepted ones.
    assert_eq!(caps["api"]["tool_calls"], true);
    for choice in ["auto", "none", "required"] {
        let mut body: Value = serde_json::from_str(&completion_body("eos", false)).unwrap();
        body["tools"] = json!([{"type":"function","function":{"name":"f"}}]);
        body["tool_choice"] = json!(choice);
        assert_eq!(
            bridge_request(&body, "small").is_ok(),
            caps["api"]["tool_choice"]
                .as_array()
                .unwrap()
                .contains(&json!(choice)),
            "{choice}"
        );
    }
    assert_eq!(caps["api"]["sampling"]["frequency_penalty"], true);
    let mut body: Value = serde_json::from_str(&completion_body("eos", false)).unwrap();
    body["frequency_penalty"] = json!(3);
    assert!(bridge_request(&body, "small").is_err());
    let mut body: Value = serde_json::from_str(&completion_body("eos", true)).unwrap();
    body["temperature"] = json!(0.7);
    body["top_k"] = json!(37);
    body["repetition_penalty"] = json!(1.12);
    body["top_p"] = json!(0.95);
    body["min_p"] = json!(0.1);
    body["frequency_penalty"] = json!(-2);
    body["presence_penalty"] = json!(1.5);
    assert!(bridge_request(&body, "small").is_ok());
    for field in [
        "temperature",
        "top_k",
        "repetition_penalty",
        "top_p",
        "min_p",
        "frequency_penalty",
        "presence_penalty",
    ] {
        assert_eq!(caps["api"]["sampling"][field], true);
    }
    for field in ["chat_completions", "stream", "stream_usage", "text_only"] {
        assert_eq!(caps["api"][field], true);
    }
    body["messages"] =
        json!([{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:"}}]}]);
    assert_eq!(caps["api"]["images"], false);
    assert!(bridge_request(&body, "small").is_err());
    fixture.finish().await;
}

#[tokio::test]
async fn model_capabilities_gate_image_requests_and_preserve_backend() {
    for (backend, images) in [("direct-metal", false), ("qwen", false), ("lfm3", true)] {
        let fixture = Fixture::with_ready(
            Limits::default(),
            "secret",
            &FAKE.replace("mode=request['messages'][0]['content']", "mode='eos'"),
            json!({"backend":backend,"images_supported":images}),
        )
        .await;
        let caps = api_capabilities(&fixture.state);
        assert_eq!(caps["api"]["images"], images);
        assert_eq!(caps["api"]["text_only"], !images);
        assert_eq!(caps["bridge"]["backend"], backend);
        let body = json!({"model":"small","messages":[{"role":"user","content":[
            {"type":"text","text":"eos"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="}}
        ]}]});
        // Adapter contract only; the fixture is not an image decoder/model.
        assert!(bridge_request(&body, "small").is_ok());
        let response = handle(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
            fixture.state.clone(),
        )
        .await
        .unwrap();
        if images {
            assert_eq!(response.status(), StatusCode::OK);
        } else {
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        drop(response);
        fixture.finish().await;
    }
}

#[test]
fn bridge_metadata_whitelist_rejects_bad_types_and_private_strings() {
    let info = bridge_capabilities(
        &json!({"runtime_version":"/private/secret","mlx_version":"x".repeat(65),
        "mtp_supported":"true","dflash_supported":false,"memory_saver_supported":true,
        "bridge_protocol":-1,"model_context_limit":2147483648u64,"runtime_executable":"hidden"}),
    );
    assert_eq!(
        info,
        json!({"dflash_supported":false,"memory_saver_supported":true})
    );
    // Reasoning levels: only short lower-case names are republished, and only from an array.
    let info = bridge_capabilities(&json!({REASONING_EFFORT_TEMPLATE_LEVELS:
        ["none", "low", 3, "", "Medium", "x-high", "abcdefghijklmnopq", "xhigh", null]}));
    assert_eq!(
        info,
        json!({REASONING_EFFORT_TEMPLATE_LEVELS:["none", "low", "xhigh"]})
    );
    for malformed in [json!("all"), json!(true), json!({"low":true})] {
        assert_eq!(
            bridge_capabilities(&json!({REASONING_EFFORT_TEMPLATE_LEVELS:malformed})),
            json!({})
        );
    }
}

#[cfg(feature = "chat")]
#[tokio::test]
async fn ready_template_levels_refuse_other_reasoning_efforts_over_http() {
    // The production path from a bridge's ready line to the 400: a child prints a ready event
    // with the levels its template renders, then echoes the level of each generate request.
    let child = startup_child(
        r#"import json,sys
print(json.dumps({"type":"ready","reasoning_effort_template_levels":["none","low","medium","xhigh"]}),flush=True)
for line in sys.stdin:
    r=json.loads(line)
    if r.get("type") != "generate": continue
    print(json.dumps(dict(type='delta', request_id=r['request_id'], phase='answer', text='got=' + json.dumps(r.get('reasoning_effort', 'absent')))),flush=True)
    print(json.dumps(dict(type='complete', request_id=r['request_id'], stop_reason='eos', stats={'prompt_tokens':2,'generated_tokens':1})),flush=True)
"#,
    )
    .await;
    let listener = startup_listener();
    let address = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel();
    let process = child.clone();
    let server = tokio::spawn(async move {
        serve_resident(
            process,
            listener,
            "small",
            "",
            Limits::default(),
            Speculation::default(),
            Duration::from_secs(5),
            async {
                let _ = stopped.await;
            },
        )
        .await
    });
    timeout(Duration::from_secs(5), async {
        while Client::new()
            .get(format!("http://{address}/ready").parse().unwrap())
            .await
            .is_err()
        {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    let get = Client::new()
        .get(format!("http://{address}/v1/capabilities").parse().unwrap())
        .await
        .unwrap();
    let caps: Value = serde_json::from_slice(&to_bytes(get.into_body()).await.unwrap()).unwrap();
    assert_eq!(
        caps["bridge"][REASONING_EFFORT_TEMPLATE_LEVELS],
        json!(["none", "low", "medium", "xhigh"])
    );
    assert_eq!(caps["api"]["reasoning_effort"], true);
    let post = |effort: Value| async move {
        let response = timeout(
            Duration::from_secs(5),
            Client::new().request(
                Request::builder()
                    .method(Method::POST)
                    .uri(format!("http://{address}/v1/chat/completions"))
                    .body(Body::from(
                        json!({"model":"small","reasoning_effort":effort,
                            "messages":[{"role":"user","content":"Hi"}]})
                        .to_string(),
                    ))
                    .unwrap(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body()).await.unwrap();
        (status, String::from_utf8(body.to_vec()).unwrap())
    };
    let (status, body) = post(json!("medium")).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains(r#"got=\"medium\""#), "{body}");
    let (status, body) = post(json!("high")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body.contains(
            "is not supported by this model's chat template (supported: none, low, medium, xhigh)"
        ),
        "{body}"
    );
    let (status, body) = post(json!("xhigh")).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains(r#"got=\"xhigh\""#), "{body}");
    stop.send(()).unwrap();
    timeout(Duration::from_secs(5), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn host_validation_is_required_only_for_keyless_sessions() {
    let fixture = Fixture::with_key(Limits::default(), "").await;
    for host in [
        None,
        Some("localhost:8080"),
        Some("LOCALHOST"),
        Some("127.42.8.3:1"),
        Some("[::1]:65535"),
    ] {
        let mut request = Request::builder().uri("/v1/models");
        if let Some(host) = host {
            request = request.header("host", host);
        }
        assert_eq!(
            handle(request.body(Body::empty()).unwrap(), fixture.state.clone())
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
    }
    for host in [
        "evil.example",
        "localhost:bad",
        "127.0.0.1:65536",
        "user@localhost",
        "localhost/path",
        "localhost?x",
        "localhost#x",
        "::1",
        "[localhost]",
        "[127.0.0.1]",
    ] {
        let request = Request::builder()
            .uri("/health")
            .header("host", host)
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            handle(request, fixture.state.clone())
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN,
            "{host}"
        );
    }
    let duplicate = Request::builder()
        .uri("/health")
        .header("host", "localhost")
        .header("host", "evil.example")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        handle(duplicate, fixture.state.clone())
            .await
            .unwrap()
            .status(),
        StatusCode::FORBIDDEN
    );
    fixture.finish().await;
    let fixture = Fixture::new().await;
    let response = handle(
        Request::builder()
            .uri("/v1/models")
            .header("host", "custom.lan:1234")
            .header("authorization", "Bearer secret")
            .body(Body::empty())
            .unwrap(),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let response = handle(
        Request::builder()
            .uri("/v1/models")
            .header("host", "custom.lan:1234")
            .body(Body::empty())
            .unwrap(),
        fixture.state.clone(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    fixture.finish().await;
}

#[test]
fn penalties_representable_only_in_f64_are_rejected_before_prefill() {
    for penalty in [1e300, 1e-300] {
        let mut input: Value = serde_json::from_str(&completion_body("eos", false)).unwrap();
        input["repetition_penalty"] = json!(penalty);
        assert!(bridge_request(&input, "small").is_err(), "{penalty}");
    }
}

#[tokio::test]
async fn a_partial_bridge_write_is_bounded_and_poisons_the_session() {
    let limits = Limits {
        write: Duration::from_millis(30),
        drain: Duration::from_millis(200),
        ..Limits::default()
    };
    let fixture = Fixture::with_program(limits, "secret", "import time; time.sleep(30)").await;
    let response = timeout(
        Duration::from_secs(1),
        fixture.call(&"x".repeat(512 * 1024), false),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(!fixture.state.healthy.load(Ordering::Acquire));
    assert_eq!(
        fixture.call("eos", false).await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    fixture.finish().await;
}

#[tokio::test]
async fn nonstreaming_backpressure_keeps_admission_bounded_until_abort() {
    let limits = Limits {
        send: Duration::from_millis(100),
        ..Limits::default()
    };
    let fixture = Fixture::with_limits(limits).await;
    let response = fixture.call("large", false).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    let first = body.data().await.unwrap().unwrap();
    assert!(first.len() <= 16 * 1024);
    assert_eq!(fixture.state.admission.available_permits(), 0);
    fixture.released().await;
    assert!(fixture.state.healthy.load(Ordering::Acquire));
    drop(body);
    assert_fresh(&fixture).await;
    fixture.finish().await;
}

/// RUSTSEC-2026-0258 (h2 unbounded empty DATA frames) and the HTTP/1 header deadline:
/// the server must not speak cleartext HTTP/2 (h2c prior knowledge) at all.
#[tokio::test]
async fn cleartext_http2_prior_knowledge_is_refused() {
    use tokio::io::AsyncReadExt;
    let fixture = Fixture::new().await;
    let mut socket = TcpStream::connect(fixture.address).await.unwrap();
    // Connection preface, then an empty SETTINGS frame (length 0, type 4, no flags, stream 0).
    socket
        .write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\0\0\0\x04\0\0\0\0\0")
        .await
        .unwrap();
    let mut response = Vec::new();
    timeout(Duration::from_secs(3), socket.read_to_end(&mut response))
        .await
        .expect("the server kept an HTTP/2 connection open")
        .unwrap();
    // An HTTP/2 server answers with its own SETTINGS frame (type byte 4 at offset 3).
    assert!(
        response.is_empty() || response.starts_with(b"HTTP/1."),
        "HTTP/2 answer: {:?}",
        &response[..response.len().min(16)]
    );
    assert_eq!(fixture.state.admission.available_permits(), 1);
    assert!(fixture.records().is_empty());
    fixture.finish().await;
}

#[tokio::test]
async fn slow_headers_close_without_claiming_generation_admission() {
    use tokio::io::AsyncReadExt;
    let fixture = Fixture::new().await;
    let mut socket = TcpStream::connect(fixture.address).await.unwrap();
    socket
        .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost:")
        .await
        .unwrap();
    let mut response = Vec::new();
    timeout(Duration::from_secs(1), socket.read_to_end(&mut response))
        .await
        .unwrap()
        .unwrap();
    assert!(response.is_empty() || String::from_utf8_lossy(&response).contains("408"));
    assert_eq!(fixture.state.admission.available_permits(), 1);
    assert!(fixture.records().is_empty());
    fixture.finish().await;
}

#[tokio::test]
async fn continuous_stale_events_cannot_extend_generation_deadline() {
    let limits = Limits {
        generation: Duration::from_millis(50),
        drain: Duration::from_millis(100),
        ..Limits::default()
    };
    let fixture = Fixture::with_limits(limits).await;
    let response = timeout(Duration::from_secs(1), fixture.call("flood", false))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(!fixture.state.healthy.load(Ordering::Acquire));
    fixture.finish().await;
}

#[tokio::test]
async fn malformed_usage_is_a_protocol_error_without_false_completion() {
    for mode in [
        "stats-null",
        "stats-bool",
        "stats-prompt-zero",
        "stats-prompt-missing",
        "stats-generated-negative",
        "stats-generated-over",
    ] {
        for stream in [false, true] {
            let fixture = Fixture::new().await;
            let response = fixture.call(mode, stream).await;
            assert_eq!(
                response.status(),
                if stream {
                    StatusCode::OK
                } else {
                    StatusCode::BAD_GATEWAY
                },
                "{mode}"
            );
            let text =
                String::from_utf8(to_bytes(response.into_body()).await.unwrap().to_vec()).unwrap();
            assert!(text.contains("error"), "{mode}: {text}");
            assert!(
                !text.contains("\"finish_reason\":\"stop\""),
                "{mode}: {text}"
            );
            assert!(
                !text.contains("\"finish_reason\":\"length\""),
                "{mode}: {text}"
            );
            assert!(!fixture.state.healthy.load(Ordering::Acquire), "{mode}");
            let ready = handle(
                Request::builder()
                    .uri("/ready")
                    .body(Body::empty())
                    .unwrap(),
                fixture.state.clone(),
            )
            .await
            .unwrap();
            assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
            fixture.finish().await;
        }
    }
    let fixture = Fixture::new().await;
    let response = fixture.call("stats-zero", false).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body()).await.unwrap()).unwrap();
    assert_eq!(value["usage"]["completion_tokens"], 0);
    assert_eq!(value["choices"][0]["finish_reason"], "stop");
    fixture.finish().await;
}

#[tokio::test]
async fn bridge_errors_have_a_bounded_valid_utf8_http_body() {
    for stream in [false, true] {
        let fixture = Fixture::with_limits(Limits {
            event_bytes: 65536,
            ..Limits::default()
        })
        .await;
        let response = fixture.call("big-error", stream).await;
        assert_eq!(
            response.status(),
            if stream {
                StatusCode::OK
            } else {
                StatusCode::BAD_GATEWAY
            }
        );
        let text =
            String::from_utf8(to_bytes(response.into_body()).await.unwrap().to_vec()).unwrap();
        assert!(text.len() < 5000, "error response was {} bytes", text.len());
        assert!(text.contains("é"));
        assert!(!text.contains("finish_reason\":\"stop"));
        fixture.released().await;
        assert_fresh(&fixture).await;
        fixture.finish().await;
    }
}

#[test]
fn listen_addresses_accept_loopback_ipv4_and_ipv6_without_dns() {
    for host in ["127.0.0.1", "127.99.1.2", "::1", "[::1]"] {
        let address = listen_addr(host, 0, "").unwrap();
        assert!(address.ip().is_loopback());
        assert_eq!(address.port(), 0);
        assert_eq!(listen_addr(host, 65535, "").unwrap().port(), 65535);
    }
    for host in ["::", "[::]", "192.0.2.1"] {
        assert!(listen_addr(host, 8080, "").is_err());
        assert!(listen_addr(host, 8080, "secret").is_ok());
    }
    for host in [
        "localhost",
        "::1]",
        "[::1",
        "[127.0.0.1]",
        "[::1]:80",
        "::1/path",
        "127.0.0.1:80",
        "",
    ] {
        assert!(listen_addr(host, 8080, "secret").is_err(), "{host}");
    }
}

async fn startup_child(program: &str) -> Arc<Mutex<Child>> {
    Arc::new(Mutex::new(
        Command::new("python3")
            .args(["-u", "-c", program])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap(),
    ))
}

fn startup_listener() -> TcpListener {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    listener
}

#[tokio::test]
async fn startup_timeout_invalid_ready_and_missing_pipes_reap_the_child() {
    for (program, message, wait) in [
        ("import time; time.sleep(30)", "model load timed out", 30),
        (
            "import time; print('bad-json',flush=True); time.sleep(30)",
            "Invalid MLXL3 bridge event",
            1000,
        ),
        (
            "import time; print('{\"type\":\"error\",\"message\":\"fixture load failure\"}',flush=True); time.sleep(30)",
            "fixture load failure",
            1000,
        ),
    ] {
        let child = startup_child(program).await;
        let result = timeout(
            Duration::from_secs(2),
            serve_resident(
                child.clone(),
                startup_listener(),
                "small",
                "",
                Limits {
                    drain: Duration::from_millis(200),
                    ..Limits::default()
                },
                Speculation::default(),
                Duration::from_millis(wait),
                std::future::pending(),
            ),
        )
        .await
        .unwrap();
        assert!(format!("{:#}", result.unwrap_err()).contains(message));
        assert!(child.lock().await.try_wait().unwrap().is_some());
    }
    let child = startup_child("import time; time.sleep(30)").await;
    drop(child.lock().await.stdin.take());
    let result = serve_resident(
        child.clone(),
        startup_listener(),
        "small",
        "",
        Limits::default(),
        Speculation::default(),
        Duration::from_secs(1),
        std::future::pending(),
    )
    .await;
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("stdin unavailable")
    );
    assert!(child.lock().await.try_wait().unwrap().is_some());
}

#[tokio::test]
async fn shutdown_after_ready_reaps_child_and_joins_stderr() {
    let child=startup_child("import sys,time; print('{\"type\":\"ready\"}',flush=True);sys.stderr.write('fixture stderr\\n');sys.stderr.flush();time.sleep(30)").await;
    let listener = startup_listener();
    let address = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel();
    let process = child.clone();
    let server = tokio::spawn(async move {
        serve_resident(
            process,
            listener,
            "small",
            "",
            Limits::default(),
            Speculation::default(),
            Duration::from_secs(1),
            async {
                let _ = stopped.await;
            },
        )
        .await
    });
    timeout(Duration::from_secs(2), async {
        loop {
            if let Ok(response) = Client::new()
                .get(format!("http://{address}/ready").parse().unwrap())
                .await
            {
                assert_eq!(response.status(), StatusCode::OK);
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    stop.send(()).unwrap();
    timeout(Duration::from_secs(2), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(child.lock().await.try_wait().unwrap().is_some());
}

#[cfg(unix)]
#[tokio::test]
async fn sigterm_during_startup_kills_and_reaps_bridge() {
    const SWITCH: &str = "MLXL3_API_SIGNAL_FIXTURE";
    if let Some(folder) = std::env::var_os(SWITCH) {
        let folder = std::path::PathBuf::from(folder);
        let shutdown = shutdown_signal().unwrap();
        let pid_path = folder.join("bridge-pid");
        let program = format!(
            "import os,time;open({:?},'w').write(str(os.getpid()));time.sleep(30)",
            pid_path
        );
        let child = startup_child(&program).await;
        serve_resident(
            child.clone(),
            startup_listener(),
            "small",
            "",
            Limits {
                drain: Duration::from_millis(300),
                ..Limits::default()
            },
            Speculation::default(),
            Duration::from_secs(10),
            shutdown,
        )
        .await
        .unwrap();
        assert!(child.lock().await.try_wait().unwrap().is_some());
        std::fs::write(folder.join("reaped"), b"yes").unwrap();
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let mut fixture = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "openai::transport_tests::sigterm_during_startup_kills_and_reaps_bridge",
            "--nocapture",
        ])
        .env(SWITCH, folder.path())
        .stdout(Stdio::null())
        .stderr(Stdio::from(
            std::fs::File::create(folder.path().join("stderr.log")).unwrap(),
        ))
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    timeout(Duration::from_secs(3), async {
        while !folder.path().join("bridge-pid").exists() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        unsafe { libc::kill(fixture.id().unwrap() as i32, libc::SIGTERM) },
        0
    );
    let status = timeout(Duration::from_secs(2), fixture.wait())
        .await
        .unwrap()
        .unwrap();
    assert!(
        status.success(),
        "{}",
        std::fs::read_to_string(folder.path().join("stderr.log")).unwrap()
    );
    assert_eq!(std::fs::read(folder.path().join("reaped")).unwrap(), b"yes");
}

#[cfg(unix)]
#[tokio::test]
async fn a_real_nonreading_tcp_client_is_closed_before_it_resumes_reading() {
    use std::os::fd::AsRawFd;
    let fixture = Fixture::with_limits(Limits {
        send: Duration::from_secs(2),
        ..Limits::default()
    })
    .await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let mut socket = TcpStream::connect(address).await.unwrap();
    let receive: i32 = 4096;
    assert_eq!(
        unsafe {
            libc::setsockopt(
                socket.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_RCVBUF,
                (&receive as *const i32).cast(),
                std::mem::size_of_val(&receive) as libc::socklen_t,
            )
        },
        0
    );
    let state = fixture.state.clone();
    let mut server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let io = transport::DeadlineIo::new(stream, Duration::from_millis(150));
        hyper::server::conn::Http::new()
            .serve_connection(
                io,
                service_fn(move |request| handle(request, state.clone())),
            )
            .await
    });
    let body = completion_body("tcp-large", false);
    socket.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len()).as_bytes()).await.unwrap();
    // No HTTP byte is read: completion of the connection proves transport closure,
    // unlike a Body::Sender abort that Hyper may only see after flushing its buffer.
    let result = timeout(Duration::from_secs(3), &mut server).await;
    if result.is_err() {
        server.abort();
        let _ = server.await;
        panic!("stalled TCP connection survived its deadline");
    }
    let error = result.unwrap().unwrap().unwrap_err();
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&error);
    let mut timed_out = false;
    while let Some(error) = source {
        timed_out |= error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|e| e.kind() == std::io::ErrorKind::TimedOut);
        source = error.source();
    }
    assert!(timed_out, "{error:?}");
    drop(socket);
    fixture.released().await;
    assert_fresh(&fixture).await;
    fixture.finish().await;
}

// ---- SERVER-2026-12-03: Anthropic, Ollama, stop, seed, queue, keys ----

fn post(path: &str, body: Value, header: (&str, &str)) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(path)
        .header(header.0, header.1)
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn get(path: &str) -> Request<Body> {
    Request::builder()
        .method(Method::GET)
        .uri(path)
        .header("authorization", "Bearer secret")
        .body(Body::empty())
        .unwrap()
}

const BEARER: (&str, &str) = ("authorization", "Bearer secret");
const X_API_KEY: (&str, &str) = ("x-api-key", "secret");

async fn send(fixture: &Fixture, request: Request<Body>) -> (StatusCode, String) {
    let response = handle(request, fixture.state.clone()).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body()).await.unwrap();
    fixture.released().await;
    (status, String::from_utf8(body.to_vec()).unwrap())
}

fn json_of(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|error| panic!("{error}: {body}"))
}

/// `(event name, data)` pairs of an Anthropic SSE body.
fn anthropic_events(body: &str) -> Vec<(String, Value)> {
    body.split("\n\n")
        .filter(|event| !event.is_empty())
        .map(|event| {
            let (name, data) = event.split_once('\n').unwrap();
            let name = name.strip_prefix("event: ").unwrap().to_owned();
            (name, json_of(data.strip_prefix("data: ").unwrap()))
        })
        .collect()
}

/// The records the fake bridge wrote under `key`, in order.
fn recorded(fixture: &Fixture, key: &str) -> Vec<Value> {
    fixture
        .records()
        .lines()
        .map(json_of)
        .filter_map(|record| record.get(key).cloned())
        .collect()
}

#[tokio::test]
async fn anthropic_messages_answer_whole_and_streamed_with_thinking_blocks() {
    let fixture = Fixture::new().await;
    let body = json!({"model":"claude-sonnet-4-5","max_tokens":1,"metadata":{"user_id":"u"},
        "messages":[{"role":"user","content":[{"type":"text","text":"think","cache_control":{"type":"ephemeral"}}]}]});
    let (status, whole) = send(&fixture, post("/v1/messages", body.clone(), X_API_KEY)).await;
    assert_eq!(status, StatusCode::OK, "{whole}");
    let whole = json_of(&whole);
    assert_eq!(whole["type"], "message");
    assert_eq!(whole["model"], "small", "replies name the served model");
    assert!(whole["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(
        whole["content"],
        json!([{"type":"thinking","thinking":"pondering","signature":""},
            {"type":"text","text":"Answer."}])
    );
    assert_eq!(whole["stop_reason"], "end_turn");
    assert_eq!(whole["stop_sequence"], Value::Null);
    assert_eq!(whole["usage"]["input_tokens"], 1);
    assert_eq!(whole["usage"]["cache_read_input_tokens"], 1);
    assert_eq!(whole["usage"]["output_tokens"], 1);

    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let (status, sse) = send(&fixture, post("/v1/messages", streamed, BEARER)).await;
    assert_eq!(status, StatusCode::OK);
    let events = anthropic_events(&sse);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    for (name, data) in &events {
        assert_eq!(&data["type"], name.as_str(), "event name and type agree");
    }
    assert_eq!(events[1].1["content_block"]["type"], "thinking");
    assert_eq!(
        events[2].1["delta"],
        json!({"type":"thinking_delta","thinking":"pondering"})
    );
    assert_eq!(events[4].1["index"], 1);
    assert_eq!(
        events[5].1["delta"],
        json!({"type":"text_delta","text":"Answer."})
    );
    assert_eq!(events[7].1["delta"]["stop_reason"], "end_turn");
    assert_eq!(events[7].1["usage"]["output_tokens"], 1);
    fixture.finish().await;
}

#[tokio::test]
async fn anthropic_tools_round_trip_through_the_bridge() {
    let fixture = Fixture::new().await;
    let tools = json!([{"name":"bash","description":"Run","input_schema":{"type":"object","properties":{"command":{"type":"string"}}}},
        {"type":"web_search_20250305","name":"web_search","max_uses":3}]);
    let body = json!({"model":"m","max_tokens":1,"tools":tools,"tool_choice":{"type":"auto","disable_parallel_tool_use":false},
        "messages":[{"role":"user","content":"tools-both"}]});
    let (status, whole) = send(&fixture, post("/v1/messages", body.clone(), X_API_KEY)).await;
    assert_eq!(status, StatusCode::OK, "{whole}");
    let whole = json_of(&whole);
    assert_eq!(whole["stop_reason"], "tool_use");
    let content = whole["content"].as_array().unwrap();
    assert_eq!(content[0], json!({"type":"text","text":"Checking."}));
    assert_eq!(content[1]["type"], "tool_use");
    assert!(content[1]["id"].as_str().unwrap().starts_with("toolu_"));
    assert_eq!(content[1]["name"], "bash");
    assert_eq!(content[1]["input"], json!({"command":"ls"}));
    assert_eq!(content[2]["input"], json!({"path":"a.rs"}));
    // only the custom tool reaches the bridge, as an OpenAI function
    let offered = recorded(&fixture, "client_tools");
    assert_eq!(offered[0].as_array().unwrap().len(), 1);
    assert_eq!(offered[0][0]["function"]["name"], "bash");

    let mut streamed = body;
    streamed["stream"] = json!(true);
    let (_, sse) = send(&fixture, post("/v1/messages", streamed, X_API_KEY)).await;
    let events = anthropic_events(&sse);
    let starts: Vec<&Value> = events
        .iter()
        .filter(|(name, _)| name == "content_block_start")
        .map(|(_, data)| &data["content_block"])
        .collect();
    assert_eq!(starts[0]["type"], "text");
    assert_eq!(starts[1]["type"], "tool_use");
    assert_eq!(starts[1]["input"], json!({}));
    let partial: Vec<Value> = events
        .iter()
        .filter(|(_, data)| data["delta"]["type"] == "input_json_delta")
        .map(|(_, data)| json_of(data["delta"]["partial_json"].as_str().unwrap()))
        .collect();
    assert_eq!(partial, [json!({"command":"ls"}), json!({"path":"a.rs"})]);
    let delta = &events
        .iter()
        .find(|(name, _)| name == "message_delta")
        .unwrap()
        .1;
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");

    // The client's next turn: its tool_use and tool_result blocks become OpenAI history.
    let history = json!({"model":"m","max_tokens":1,"system":[{"type":"text","text":"echo-history"}],
        "tools":tools,"thinking":{"type":"disabled"},
        "messages":[{"role":"user","content":"list"},
            {"role":"assistant","content":[{"type":"thinking","thinking":"plan","signature":"s"},
                {"type":"text","text":"Checking."},
                {"type":"tool_use","id":"toolu_1","name":"bash","input":{"command":"ls"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"a.rs"}]},
                {"type":"tool_result","tool_use_id":"toolu_1b","is_error":true,"content":"boom"},
                {"type":"text","text":"and?"}]}]});
    let (status, body) = send(&fixture, post("/v1/messages", history, X_API_KEY)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let echo = recorded(&fixture, "echo").pop().unwrap();
    assert_eq!(echo[0], json!({"role":"system","content":"echo-history"}));
    assert_eq!(echo[2]["reasoning_content"], "plan");
    assert_eq!(
        echo[2]["tool_calls"][0]["function"]["arguments"],
        json!({"command":"ls"})
    );
    assert_eq!(
        echo[3],
        json!({"role":"tool","content":"a.rs","tool_call_id":"toolu_1","name":"bash"})
    );
    assert_eq!(echo[4]["content"], "Error: boom");
    assert_eq!(echo[5], json!({"role":"user","content":"and?"}));
    assert_eq!(
        recorded(&fixture, "reasoning_effort").pop().unwrap(),
        "none",
        "thinking disabled turns reasoning off"
    );
    fixture.finish().await;
}

#[tokio::test]
async fn anthropic_errors_use_the_anthropic_shape() {
    let fixture = Fixture::new().await;
    let (status, body) = send(
        &fixture,
        post(
            "/v1/messages",
            json!({"messages":[]}),
            ("x-api-key", "wrong"),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        json_of(&body),
        json!({"type":"error","error":{"type":"authentication_error","message":"Invalid API key"}})
    );
    for bad in [
        json!({"messages":[{"role":"developer","content":"x"}]}),
        json!({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://x"}}]}]}),
        json!({"messages":[],"tool_choice":{"type":"sometimes"}}),
        json!({"messages":[],"invented":true}),
        json!({"messages":[],"stop_sequences":[""]}),
    ] {
        let (status, body) = send(&fixture, post("/v1/messages", bad.clone(), X_API_KEY)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
        assert_eq!(
            json_of(&body)["error"]["type"],
            "invalid_request_error",
            "{bad}"
        );
    }
    assert!(
        !fixture.records().contains("\"request\""),
        "nothing reached the bridge"
    );
    fixture.finish().await;
}

#[tokio::test]
async fn stop_sequences_end_the_answer_before_the_match_on_every_api() {
    let fixture = Fixture::new().await;
    // OpenAI, whole and streamed: the bridge gets the list, the client never sees "END".
    let body = json!({"model":"small","max_tokens":1,"stop":"END",
        "messages":[{"role":"user","content":"stopper"}]});
    let (status, whole) = send(&fixture, post("/v1/chat/completions", body.clone(), BEARER)).await;
    assert_eq!(status, StatusCode::OK, "{whole}");
    let whole = json_of(&whole);
    assert_eq!(whole["choices"][0]["message"]["content"], "Hello world ");
    assert_eq!(whole["choices"][0]["finish_reason"], "stop");
    assert_eq!(recorded(&fixture, "stopper").pop().unwrap(), json!(["END"]));
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let (_, sse) = send(&fixture, post("/v1/chat/completions", streamed, BEARER)).await;
    let pieces: Vec<String> = sse_values(&sse)
        .iter()
        .filter_map(|chunk| {
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    assert_eq!(pieces.concat(), "Hello world ");
    assert!(
        pieces.iter().all(|piece| !piece.contains('E')),
        "{pieces:?}"
    );
    // Anthropic names the sequence.
    let anthropic = json!({"max_tokens":1,"stop_sequences":["END","never"],
        "messages":[{"role":"user","content":"stopper"}]});
    let (_, whole) = send(&fixture, post("/v1/messages", anthropic, X_API_KEY)).await;
    let whole = json_of(&whole);
    assert_eq!(whole["content"][0]["text"], "Hello world ");
    assert_eq!(whole["stop_reason"], "stop_sequence");
    assert_eq!(whole["stop_sequence"], "END");
    // Ollama options.stop, streamed by default.
    let ollama = json!({"model":"x","options":{"stop":["END"]},
        "messages":[{"role":"user","content":"stopper"}]});
    let (_, lines) = send(&fixture, post("/api/chat", ollama, BEARER)).await;
    let lines: Vec<Value> = lines.lines().map(json_of).collect();
    let text: String = lines
        .iter()
        .filter_map(|line| line["message"]["content"].as_str())
        .collect();
    assert_eq!(text, "Hello world ");
    assert_eq!(lines.last().unwrap()["done_reason"], "stop");
    // A held-back tail that does not become a stop sequence is delivered at the end.
    let near = json!({"model":"small","max_tokens":1,"stream":true,"stop":["END"],
        "messages":[{"role":"user","content":"nearmiss"}]});
    let (_, sse) = send(&fixture, post("/v1/chat/completions", near, BEARER)).await;
    let text: String = sse_values(&sse)
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "Hello ENd");
    // Invalid lists never reach the bridge.
    for stop in [json!(""), json!([1]), json!(vec!["x"; 17])] {
        let mut bad = body.clone();
        bad["stop"] = stop.clone();
        let (status, _) = send(&fixture, post("/v1/chat/completions", bad, BEARER)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{stop}");
    }
    fixture.finish().await;
}

#[tokio::test]
async fn min_p_and_frequency_survive_both_http_routes() {
    let fixture = Fixture::new().await;
    for route in ["/v1/chat/completions", "/api/chat"] {
        let options = json!({"temperature":0.8,"min_p":0.125,"frequency_penalty":-0.75});
        let mut body =
            json!({"model":"small","stream":false,"messages":[{"role":"user","content":"eos"}]});
        if route == "/api/chat" {
            body["options"] = options;
        } else {
            body.as_object_mut()
                .unwrap()
                .extend(options.as_object().unwrap().clone());
        }
        let (status, response) = send(&fixture, post(route, body, BEARER)).await;
        assert_eq!(status, StatusCode::OK, "{route} {response}");
    }
    let requests = recorded(&fixture, "sampling");
    assert_eq!(requests.len(), 2);
    for sent in requests {
        assert_eq!(sent["min_p"], 0.125);
        assert_eq!(sent["frequency_penalty"], -0.75);
    }
    fixture.finish().await;
}

#[tokio::test]
async fn seeds_metadata_and_any_model_name_are_accepted() {
    let fixture = Fixture::new().await;
    let body = json!({"model":"gpt-4o","user":"me","store":false,"metadata":{"a":"b"},
        "logprobs":false,"seed":-1,"max_tokens":1,
        "messages":[{"role":"user","content":"echo-openai"}]});
    let (status, whole) = send(
        &fixture,
        post("/v1/chat/completions", body, ("x-api-key", "secret")),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{whole}");
    assert_eq!(json_of(&whole)["model"], "small");
    assert_eq!(recorded(&fixture, "seed").pop().unwrap(), json!(u64::MAX));
    // still refused: options that would change the answer
    for (key, value) in [
        ("min_p", json!(1.1)),
        ("logprobs", json!(true)),
        ("seed", json!("7")),
    ] {
        let mut bad = json!({"messages":[{"role":"user","content":"echo"}]});
        bad[key] = value;
        let (status, _) = send(&fixture, post("/v1/chat/completions", bad, BEARER)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{key}");
    }
    // a key sent twice, or two different keys, is refused
    let mut both = post(
        "/v1/chat/completions",
        json!({"messages":[{"role":"user","content":"eos"}]}),
        BEARER,
    );
    both.headers_mut().insert(
        "x-api-key",
        hyper::header::HeaderValue::from_static("other"),
    );
    let (status, _) = send(&fixture, both).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    fixture.finish().await;
}

#[tokio::test]
async fn ollama_endpoints_list_show_and_generate() {
    let fixture = Fixture::new().await;
    let root = Request::builder().uri("/").body(Body::empty()).unwrap();
    let (status, text) = send(&fixture, root).await;
    assert_eq!(
        (status, text.as_str()),
        (StatusCode::OK, "MLXL3 is running")
    );
    let (_, tags) = send(&fixture, get("/api/tags")).await;
    assert_eq!(json_of(&tags)["models"][0]["name"], "small");
    let (_, version) = send(&fixture, get("/api/version")).await;
    assert!(json_of(&version)["version"].is_string());
    let (status, show) = send(
        &fixture,
        post("/api/show", json!({"model":"small"}), BEARER),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let show = json_of(&show);
    assert!(
        show["capabilities"]
            .as_array()
            .unwrap()
            .contains(&json!("completion"))
    );
    assert_eq!(show["model_info"]["mlxl3.context_length"], 131072);

    // /api/chat, whole: message, counters and durations in nanoseconds
    let chat = json!({"model":"llama3.2","stream":false,"options":{"seed":7,"num_ctx":4096,"num_predict":1},
        "messages":[{"role":"user","content":"think"}]});
    let (status, whole) = send(&fixture, post("/api/chat", chat, BEARER)).await;
    assert_eq!(status, StatusCode::OK, "{whole}");
    let whole = json_of(&whole);
    assert_eq!(
        whole["message"],
        json!({"role":"assistant","content":"Answer.","thinking":"pondering"})
    );
    assert_eq!(whole["done"], true);
    assert_eq!(whole["done_reason"], "stop");
    assert_eq!(whole["prompt_eval_count"], 2);
    assert_eq!(whole["eval_count"], 1);
    assert_eq!(whole["prompt_eval_duration"], 500_000_000u64);
    assert_eq!(whole["eval_duration"], 250_000_000u64);
    assert!(whole["created_at"].as_str().unwrap().ends_with('Z'));

    // /api/chat streams by default: NDJSON lines, one done line last
    let (_, lines) = send(
        &fixture,
        post(
            "/api/chat",
            json!({"messages":[{"role":"user","content":"think"}]}),
            BEARER,
        ),
    )
    .await;
    let lines: Vec<Value> = lines.lines().map(json_of).collect();
    assert_eq!(lines[0]["message"]["thinking"], "pondering");
    assert_eq!(lines[1]["message"]["content"], "Answer.");
    assert!(lines[..2].iter().all(|line| line["done"] == false));
    assert_eq!(lines.last().unwrap()["done"], true);

    // /api/generate: the empty load request answers at once; a prompt streams `response`
    let (_, loaded) = send(
        &fixture,
        post("/api/generate", json!({"model":"x"}), BEARER),
    )
    .await;
    assert_eq!(json_of(&loaded)["done_reason"], "load");
    let (_, lines) = send(
        &fixture,
        post("/api/generate", json!({"prompt":"think"}), BEARER),
    )
    .await;
    let lines: Vec<Value> = lines.lines().map(json_of).collect();
    assert_eq!(lines[0]["thinking"], "pondering");
    assert_eq!(lines[1]["response"], "Answer.");
    // Ollama error shape
    let (status, body) = send(
        &fixture,
        post(
            "/api/chat",
            json!({"messages":[{"role":"user","content":"eos"}],"options":{"min_p":-0.2}}),
            BEARER,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(json_of(&body)["error"].as_str().unwrap().contains("min_p"));
    // Ollama tool calls: arguments as objects
    let (_, whole) = send(
        &fixture,
        post(
            "/api/chat",
            json!({"stream":false,"tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}],
                "messages":[{"role":"user","content":"tools-both"}]}),
            BEARER,
        ),
    )
    .await;
    assert_eq!(
        json_of(&whole)["message"]["tool_calls"][0],
        json!({"function":{"name":"bash","arguments":{"command":"ls"}}})
    );
    fixture.finish().await;
}

#[tokio::test]
async fn a_busy_bridge_queues_requests_up_to_the_queue_depth() {
    let fixture = Fixture::with_limits(Limits {
        body: Duration::from_millis(500),
        write: Duration::from_millis(500),
        event: Duration::from_secs(2),
        generation: Duration::from_secs(4),
        send: Duration::from_millis(500),
        drain: Duration::from_millis(500),
        body_bytes: 4096,
        event_bytes: 4096,
        output_bytes: 2048,
        queue: Duration::from_secs(3),
        queue_depth: 1,
    })
    .await;
    let request = |mode: &str| {
        post(
            "/v1/chat/completions",
            json!({"messages":[{"role":"user","content":mode}],"max_tokens":1}),
            BEARER,
        )
    };
    let first = tokio::spawn(handle(request("slow-a"), fixture.state.clone()));
    fixture.wait_for("slow-a").await;
    let second = tokio::spawn(handle(request("slow-b"), fixture.state.clone()));
    timeout(Duration::from_secs(1), async {
        while fixture.state.waiting.load(Ordering::Acquire) == 0 {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("second request did not queue");
    // the queue is full: the third is told to retry
    let third = handle(request("eos"), fixture.state.clone()).await.unwrap();
    assert_eq!(third.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(third.headers()["retry-after"], "1");
    for (task, mode) in [(first, "slow-a"), (second, "slow-b")] {
        let response = task.await.unwrap().unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let value =
            json_of(std::str::from_utf8(&to_bytes(response.into_body()).await.unwrap()).unwrap());
        assert_eq!(
            value["choices"][0]["message"]["content"],
            format!("fresh:{mode}")
        );
    }
    assert_eq!(fixture.state.waiting.load(Ordering::Acquire), 0);
    fixture.released().await;
    fixture.finish().await;
}

#[test]
fn speculation_is_added_to_every_generation_as_configured() {
    let greedy = json!({"temperature":0.0,"repetition_penalty":1.0,"presence_penalty":0.0});
    let sampled = json!({"temperature":0.7,"repetition_penalty":1.0,"presence_penalty":0.0});
    let mut request = sampled.clone();
    Speculation::default().apply(&mut request, &json!({}));
    assert_eq!(request, sampled, "nothing configured: unchanged");
    let mtp = Speculation {
        mtp_head: Some("/m/head".into()),
        mtp_depth: 2,
        ..Speculation::default()
    };
    let mut request = sampled.clone();
    mtp.apply(&mut request, &json!({}));
    assert_eq!(
        (
            &request["mtp"],
            &request["mtp_head_path"],
            &request["mtp_depth"]
        ),
        (&json!(true), &json!("/m/head"), &json!(2))
    );
    let dflash = Speculation {
        dflash_draft: Some("/d".into()),
        dflash_mode: 3,
        ..Speculation::default()
    };
    let mut request = greedy.clone();
    dflash.apply(&mut request, &json!({}));
    assert_eq!(
        (&request["dflash2"], &request["dflash_mode"]),
        (&json!(true), &json!(3))
    );
    // a greedy-only DFlash2 target decodes sampled requests plainly
    let mut request = sampled.clone();
    dflash.apply(&mut request, &json!({"dflash_sampling_supported":false}));
    assert!(request.get("dflash2").is_none());
    let mut request = sampled.clone();
    dflash.apply(&mut request, &json!({"dflash_sampling_supported":true}));
    assert_eq!(request["dflash2"], true);
}

// ---- SERVER-2026-12-03-EMBED: /v1/embeddings, /api/embed, /api/embeddings ----

/// An embedding bridge: each text becomes `[len, 1, 0.5]`; the first text picks a failure.
const FAKE_EMBED: &str = r#"
import json,sys
log=sys.argv[1]
for line in sys.stdin:
 request=json.loads(line)
 with open(log,'a') as f: f.write(json.dumps({'request':request})+'\n')
 rid=request['request_id']
 def emit(kind,**kwargs): print(json.dumps({'type':kind,'request_id':rid,**kwargs}),flush=True)
 if request['type']!='embed':
  emit('error',message='this model makes embeddings only'); continue
 texts=request['input']
 first=texts[0]
 if first=='too-long': emit('error',message='input 0 has 999 tokens',invalid_request=True); continue
 if first=='broken': emit('error',message='device lost'); continue
 rows=[[float(len(t)),1.0,0.5] for t in texts]
 if first=='short': rows=rows[1:]
 if first=='ragged': rows[0]=rows[0][:2]
 if first=='text': rows[0]=['x',1,2]
 emit('embeddings',data=rows,prompt_tokens=sum(len(t)+1 for t in texts))
"#;

async fn embedding_fixture() -> Fixture {
    Fixture::with_ready(
        Limits {
            body: Duration::from_millis(100),
            write: Duration::from_millis(100),
            event: Duration::from_millis(300),
            generation: Duration::from_secs(2),
            send: Duration::from_millis(100),
            drain: Duration::from_millis(300),
            body_bytes: 4096,
            event_bytes: 4096,
            output_bytes: 2048,
            queue: Duration::from_millis(500),
            queue_depth: 0,
        },
        "secret",
        FAKE_EMBED,
        json!({"runtime_version":"1.4.5","bridge_protocol":1,"model_context_limit":512,
            "context_limit":512,"embeddings_supported":true,"chat_supported":false,
            "embedding_dimensions":3}),
    )
    .await
}

#[tokio::test]
async fn openai_embeddings_keep_input_order_usage_and_base64_floats() {
    let fixture = embedding_fixture().await;
    let (status, body) = send(
        &fixture,
        post(
            "/v1/embeddings",
            json!({"model":"text-embedding-3-small","input":["ab","hello"],
            "user":"u","dimensions":3}),
            BEARER,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let body = json_of(&body);
    assert_eq!(body["object"], "list");
    assert_eq!(body["model"], "small");
    assert_eq!(
        body["data"][0],
        json!({"object":"embedding","index":0,"embedding":[2.0,1.0,0.5]})
    );
    assert_eq!(body["data"][1]["index"], 1);
    assert_eq!(body["data"][1]["embedding"], json!([5.0, 1.0, 0.5]));
    assert_eq!(body["usage"], json!({"prompt_tokens":9,"total_tokens":9}));
    let sent = recorded(&fixture, "request");
    assert_eq!(sent[0]["input"], json!(["ab", "hello"]));
    assert_eq!(sent[0]["truncate"], true);

    // a lone string, as base64 little-endian f32
    let (status, body) = send(
        &fixture,
        post(
            "/v1/embeddings",
            json!({"input":"abc","encoding_format":"base64"}),
            X_API_KEY,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(json_of(&body)["data"][0]["embedding"].as_str().unwrap())
        .unwrap();
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(floats, [3.0, 1.0, 0.5]);
    fixture.finish().await;
}

#[tokio::test]
async fn embedding_requests_are_checked_before_the_bridge() {
    let fixture = embedding_fixture().await;
    for (body, needle) in [
        (json!({"input":[1,2,3]}), "token arrays"),
        (json!({"input":[]}), "1 to 2048"),
        (json!({"input":""}), "must not be empty"),
        (json!({"input":"a","dimensions":4}), "dimensions must be 3"),
        (
            json!({"input":"a","encoding_format":"int8"}),
            "encoding_format",
        ),
        (
            json!({"input":"a","truncate":false}),
            "truncate is not supported",
        ),
        (json!({"prompt":"a"}), "prompt is not supported"),
    ] {
        let (status, text) = send(&fixture, post("/v1/embeddings", body.clone(), BEARER)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {text}");
        assert!(text.contains(needle), "{body}: {text}");
        assert_eq!(json_of(&text)["error"]["type"], "invalid_request_error");
    }
    assert!(
        recorded(&fixture, "request").is_empty(),
        "nothing reached the bridge"
    );
    // the Ollama API keeps its own error shape and accepts its own fields
    let (status, text) = send(
        &fixture,
        post(
            "/api/embed",
            json!({"model":"m","input":"a","truncate":"no"}),
            BEARER,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        json_of(&text)["error"]
            .as_str()
            .unwrap()
            .contains("truncate")
    );
    fixture.finish().await;
}

#[tokio::test]
async fn ollama_embed_and_legacy_embeddings_answer_in_ollama_shape() {
    let fixture = embedding_fixture().await;
    let (status, body) = send(
        &fixture,
        post(
            "/api/embed",
            json!({"model":"all-minilm","input":["ab","c"],"truncate":false,
            "keep_alive":"5m","options":{}}),
            BEARER,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let body = json_of(&body);
    assert_eq!(
        body["embeddings"],
        json!([[2.0, 1.0, 0.5], [1.0, 1.0, 0.5]])
    );
    assert_eq!(body["prompt_eval_count"], 5);
    assert!(body["total_duration"].as_u64().is_some());
    assert_eq!(recorded(&fixture, "request")[0]["truncate"], false);

    let (status, body) = send(
        &fixture,
        post(
            "/api/embeddings",
            json!({"model":"all-minilm","prompt":"hello"}),
            BEARER,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(json_of(&body), json!({"embedding":[5.0,1.0,0.5]}));

    // /api/show names the embedding capability only
    let (_, show) = send(&fixture, post("/api/show", json!({"model":"m"}), BEARER)).await;
    assert_eq!(json_of(&show)["capabilities"], json!(["embedding"]));
    fixture.finish().await;
}

#[tokio::test]
async fn embedding_errors_split_client_and_bridge_faults() {
    let fixture = embedding_fixture().await;
    // a text the request may not truncate: the client's fault, bridge stays healthy
    let (status, text) = send(
        &fixture,
        post(
            "/api/embed",
            json!({"input":"too-long","truncate":false}),
            BEARER,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
    assert!(
        json_of(&text)["error"]
            .as_str()
            .unwrap()
            .contains("999 tokens")
    );
    assert!(fixture.state.healthy.load(Ordering::Acquire));
    // a bridge error is a gateway error
    let (status, _) = send(
        &fixture,
        post("/v1/embeddings", json!({"input":"broken"}), BEARER),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert!(fixture.state.healthy.load(Ordering::Acquire));
    fixture.finish().await;
    // malformed vectors: wrong count, ragged rows or non-numbers poison the bridge
    for first in ["short", "ragged", "text"] {
        let fixture = embedding_fixture().await;
        let (status, text) = send(
            &fixture,
            post("/v1/embeddings", json!({"input":[first, "second"]}), BEARER),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_GATEWAY, "{first}: {text}");
        assert!(
            text.contains("Invalid bridge embeddings"),
            "{first}: {text}"
        );
        assert!(!fixture.state.healthy.load(Ordering::Acquire), "{first}");
        fixture.finish().await;
    }
}

#[tokio::test]
async fn chat_and_embedding_models_refuse_each_others_endpoints() {
    let fixture = embedding_fixture().await;
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"messages":[{"role":"user","content":"hi"}]}),
        ),
        (
            "/v1/messages",
            json!({"max_tokens":1,"messages":[{"role":"user","content":"hi"}]}),
        ),
        (
            "/api/chat",
            json!({"messages":[{"role":"user","content":"hi"}]}),
        ),
    ] {
        let (status, text) = send(&fixture, post(path, body, BEARER)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
        assert!(text.contains("embeddings only"), "{path}: {text}");
    }
    assert!(recorded(&fixture, "request").is_empty());
    fixture.finish().await;

    let fixture = Fixture::new().await;
    for path in ["/v1/embeddings", "/api/embed", "/api/embeddings"] {
        let (status, text) = send(
            &fixture,
            post(path, json!({"input":"a","prompt":"a"}), BEARER),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
        assert!(text.contains("does not make embeddings"), "{path}: {text}");
    }
    let (_, show) = send(&fixture, post("/api/show", json!({}), BEARER)).await;
    assert!(
        !json_of(&show)["capabilities"]
            .as_array()
            .unwrap()
            .contains(&json!("embedding"))
    );
    fixture.finish().await;
}

/// The request shape Claude Code 2.1 sends (captured from its traffic, values replaced):
/// adaptive thinking shown as "omitted", `output_config.effort`, deferred tools, cached system
/// blocks, `context_management`, `?beta=true`.
#[tokio::test]
async fn claude_code_shaped_requests_are_accepted_with_omitted_thinking() {
    let fixture = Fixture::new().await;
    let body = |content: &str, stream: bool| {
        json!({"model":"mlxl3","max_tokens":32000,"stream":stream,
            "thinking":{"type":"adaptive","display":"omitted"},
            "output_config":{"effort":"high"},
            "context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},
            "metadata":{"user_id":"user_x"},
            // the fake bridge reads its mode from the first (system) message
            "system":[{"type":"text","text":content},
                {"type":"text","text":"Rules.","cache_control":{"type":"ephemeral"}}],
            "tools":[{"name":"Read","description":"Read a file","defer_loading":false,
                    "input_schema":{"type":"object","properties":{"file_path":{"type":"string"}}}},
                {"name":"WebFetch","description":"Fetch","defer_loading":true,
                    "cache_control":{"type":"ephemeral"},
                    "input_schema":{"type":"object","properties":{"url":{"type":"string"}}}}],
            "messages":[{"role":"user","content":[{"type":"text","text":"hi",
                "cache_control":{"type":"ephemeral"}}]},
                {"role":"system","content":[{"type":"text","text":"reminder"}]}]})
    };
    let (status, whole) = send(
        &fixture,
        post("/v1/messages?beta=true", body("think", false), BEARER),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{whole}");
    assert_eq!(
        json_of(&whole)["content"],
        json!([{"type":"thinking","thinking":"","signature":""},{"type":"text","text":"Answer."}]),
        "omitted thinking keeps an empty block"
    );
    let (status, sse) = send(
        &fixture,
        post("/v1/messages?beta=true", body("think", true), BEARER),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{sse}");
    let events = anthropic_events(&sse);
    assert_eq!(
        events[1].1["content_block"],
        json!({"type":"thinking","thinking":"","signature":""})
    );
    assert_eq!(
        events[2].0, "content_block_stop",
        "no thinking text is streamed"
    );
    assert!(!sse.contains("pondering"));
    assert!(sse.contains("Answer."));
    // every tool is offered, deferred or not; effort leaves the template's own reasoning
    let (status, _) = send(
        &fixture,
        post("/v1/messages", body("echo-cc", false), BEARER),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let echo = recorded(&fixture, "echo");
    let tools = &recorded(&fixture, "client_tools")[0];
    assert_eq!(tools.as_array().map(Vec::len), Some(2), "{tools}");
    assert_eq!(recorded(&fixture, "reasoning_effort")[0], Value::Null);
    assert_eq!(echo[0][0]["content"], "echo-cc\n\nRules.");
    // a later system message joins the user turn it follows
    assert_eq!(echo[0].as_array().unwrap().len(), 2, "{}", echo[0]);
    assert_eq!(echo[0][1]["content"], "hi\n\nreminder");
    // structured output through output_config.format
    let mut formatted = json!({"max_tokens":64,"output_config":{"format":{"type":"json_schema",
        "schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}},
        "messages":[{"role":"user","content":"echo-format"}]});
    let (status, text) = send(&fixture, post("/v1/messages", formatted.clone(), BEARER)).await;
    // the fake bridge answers plain text, which the schema check refuses
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{text}");
    assert!(text.contains("valid JSON"), "{text}");
    let schema = recorded(&fixture, "response_schema");
    assert!(
        schema.last().unwrap().as_str().unwrap().contains("\"ok\""),
        "{schema:?}"
    );
    // unknown settings are still refused
    for (key, value) in [
        ("output_config", json!({"effort":"extreme"})),
        ("output_config", json!({"task_budget":1})),
        ("output_config", json!({"format":{"type":"regex"}})),
        ("thinking", json!({"type":"adaptive","display":"loud"})),
    ] {
        formatted[key] = value.clone();
        let (status, text) = send(&fixture, post("/v1/messages", formatted.clone(), BEARER)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{key}={value}: {text}");
        assert_eq!(json_of(&text)["error"]["type"], "invalid_request_error");
        formatted.as_object_mut().unwrap().remove(key);
    }
    fixture.finish().await;
}

/// SPEED-2026-12-05-SERVE-PCACHE: every HTTP request reaches the bridge under one prompt-cache key
/// (a per-request key would never be resumed), and usage reports the tokens the cache held.
#[tokio::test]
async fn serve_resumes_one_prompt_cache_and_reports_cached_tokens() {
    let fixture = Fixture::new().await;
    for content in ["echo-first", "echo-second"] {
        let body = json!({"max_tokens":1,"messages":[{"role":"user","content":content}]});
        let (status, whole) = send(&fixture, post("/v1/chat/completions", body, BEARER)).await;
        assert_eq!(status, StatusCode::OK, "{whole}");
    }
    let keys = recorded(&fixture, "conversation_id");
    assert_eq!(
        keys,
        vec![json!(SERVE_CONVERSATION), json!(SERVE_CONVERSATION)]
    );
    assert_eq!(SERVE_CONVERSATION, "openai-serve");

    let body = json!({"max_tokens":4,"messages":[{"role":"user","content":"think"}]});
    let (status, whole) = send(&fixture, post("/v1/chat/completions", body, BEARER)).await;
    assert_eq!(status, StatusCode::OK, "{whole}");
    let usage = &json_of(&whole)["usage"];
    assert_eq!(usage["prompt_tokens"], 2);
    assert_eq!(usage["prompt_tokens_details"], json!({"cached_tokens":1}));

    let body = json!({"max_tokens":4,"stream":true,"stream_options":{"include_usage":true},
        "messages":[{"role":"user","content":"think"}]});
    let (status, whole) = send(&fixture, post("/v1/chat/completions", body, BEARER)).await;
    assert_eq!(status, StatusCode::OK, "{whole}");
    let last_usage = whole
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .rfind(|chunk| chunk["usage"].is_object())
        .expect("a usage chunk");
    assert_eq!(
        last_usage["usage"]["prompt_tokens_details"]["cached_tokens"],
        1
    );
    fixture.finish().await;
}

#[test]
fn desktop_progress_accepts_only_consistent_prefill_counts() {
    for (done, total, expected) in [
        (0, 1, true),
        (9, 9, true),
        (1, 0, false),
        (10, 9, false),
        (-1, 4, false),
        (1, 2147483648_i64, false),
    ] {
        let v = json!({"phase":"prefill", "completed":done, "total":total});
        assert_eq!(super::prefill_counts(&v).is_some(), expected);
    }
    for v in [
        json!({"phase":"prefill"}),
        json!({"completed":1,"total":3}),
        json!({"phase":"tool","completed":2,"total":4}),
    ] {
        assert_eq!(super::prefill_counts(&v), None);
    }
}

#[test]
fn desktop_timings_are_scalar_and_separate_from_openai_usage() {
    let stats = json!({"prompt_tokens":50,"cached_prompt_tokens":42,"generated_tokens":3,
        "ttft_seconds":0.2,"prefill_seconds":0.1,"decode_seconds":0.5,"text":"private"});
    let u = TokenUsage::parse(&stats, None).unwrap();
    assert_eq!(
        u.desktop_timing(&stats),
        json!({"type":"desktop_timing","prompt":50,"cached":42,
        "output":3,"ttft":0.2,"prefill":0.1,"decode":0.5})
    );
    assert!(usage(&u).get("ttft").is_none());
}
