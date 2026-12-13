use super::*;

/// The Swift oracle (`MLXL3_SVG_ORACLE=<dir>` with `scan.jsonl`, `result.jsonl`, `path.jsonl`
/// and the app's answers `swift-*.jsonl`, `swift-result.en.jsonl`).
#[test]
#[ignore]
fn swift_oracle() {
    let dir = PathBuf::from(std::env::var("MLXL3_SVG_ORACLE").expect("MLXL3_SVG_ORACLE"));
    let lines = |name: &str| {
        std::fs::read_to_string(dir.join(name))
            .unwrap()
            .lines()
            .map(String::from)
            .collect::<Vec<_>>()
    };
    let json = |l: &str| serde_json::from_str::<serde_json::Value>(l).unwrap();
    let mut differences = Vec::new();
    let (inputs, answers) = (lines("scan.jsonl"), lines("swift-scan.jsonl"));
    assert_eq!(inputs.len(), answers.len());
    for (i, (input, answer)) in inputs.iter().zip(&answers).enumerate() {
        let text = json(input)["text"].as_str().unwrap().to_string();
        let got = scan(&text);
        let got = serde_json::json!([got.as_ref().map(|g| g.0.clone()), got.as_ref().map(|g| g.1)]);
        if got != json(answer) {
            differences.push(format!(
                "scan {i}: {text:?}\n  swift {answer}\n  rune  {got}"
            ))
        }
    }
    let base64 = |s: &str| -> Vec<u8> {
        let table = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = Vec::new();
        let (mut acc, mut bits) = (0u32, 0);
        for c in s.bytes().filter(|c| *c != b'=') {
            acc = acc << 6 | table.iter().position(|t| *t == c).unwrap() as u32;
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push((acc >> bits) as u8)
            }
        }
        out
    };
    let (inputs, answers) = (lines("result.jsonl"), lines("swift-result.jsonl"));
    let english = lines("swift-result.en.jsonl");
    for (lang, answers) in [("fr", answers), ("en", english)] {
        crate::i18n::set_french(lang == "fr");
        for (i, (input, answer)) in inputs.iter().zip(&answers).enumerate() {
            let c = json(input);
            let line = base64(c["line"].as_str().unwrap());
            let source = PathBuf::from(c["source"].as_str().unwrap());
            let got = match vectorization(&line, &source) {
                Ok(v) => {
                    serde_json::json!({"svg": v.svg, "complete": v.complete, "repeated": v.repeated, "tokens": v.tokens,
                    "seconds": v.seconds.to_bits().to_string(), "decode": v.decode_seconds.to_bits().to_string(),
                    "tps": v.tokens_per_second().map(|t| t.to_bits().to_string()), "filename": v.filename()})
                }
                Err(e) => serde_json::json!({"error": e}),
            };
            // The oracle runs without the app's bundle, so Foundation answers in English; its
            // French wording is the one in Foundation's own `FoundationErrors.loctable`.
            let answer = if lang == "fr" {
                answer
                    .replace(
                        "The data couldn’t be read because it isn’t in the correct format.",
                        "Impossible de lire les données car le format n’est pas correct.",
                    )
                    .replace(
                        "The data couldn’t be read because it is missing.",
                        "Les données n’ont pas pu être lues car elles sont introuvables.",
                    )
            } else {
                answer.clone()
            };
            let answer = &answer;
            if got != json(answer) {
                let want = json(answer);
                let fields: Vec<String> = [
                    "svg", "complete", "repeated", "tokens", "seconds", "decode", "tps",
                    "filename", "error",
                ]
                .iter()
                .filter(|k| got.get(**k) != want.get(**k))
                .map(|k| format!("{k}: swift {:?} rune {:?}", want.get(*k), got.get(*k)))
                .collect();
                differences.push(format!(
                    "result {lang} {i}: {:?}\n  {}",
                    String::from_utf8_lossy(&line),
                    fields.join("\n  ")
                ))
            }
        }
    }
    crate::i18n::set_french(true);
    let (inputs, answers) = (lines("path.jsonl"), lines("swift-path.jsonl"));
    for (i, (input, answer)) in inputs.iter().zip(&answers).enumerate() {
        let path = json(input)["path"].as_str().unwrap().to_string();
        let v = Vectorization {
            svg: String::new(),
            complete: true,
            repeated: false,
            tokens: 0,
            seconds: 0.0,
            decode_seconds: 0.0,
            source: PathBuf::from(&path),
        };
        let got = serde_json::json!([
            v.filename(),
            path_extension(&last_path_component(&crate::macos::file_system_path(&path)))
        ]);
        if got != json(answer) {
            differences.push(format!(
                "path {i}: {path:?}\n  swift {answer}\n  rune  {got}"
            ))
        }
    }
    for d in differences.iter().take(15) {
        eprintln!("{d}")
    }
    eprintln!(
        "svg oracle: {} scans, {} results ×2, {} paths, {} differences",
        inputs.len(),
        lines("result.jsonl").len(),
        lines("path.jsonl").len(),
        differences.len()
    );
    assert!(differences.is_empty());
}

// MARK: the page against stand-ins (after `tests/svg-vectorizer-check.swift`): a fake engine
// runs through the production launch and line reader, a local HTTPS hub serves downloads,
// and every file lives in a throwaway folder (never the app's library or the real model).

use crate::engine::Inbox;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("mlxl3-rune-svg-{tag}-{}", crate::macos::uuid()));
        std::fs::create_dir_all(&p).unwrap();
        Temp(p.canonicalize().unwrap())
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The fake `mlxl3`: what it does depends on the image's name; it records its arguments,
/// its owner pid and its own pid beside the image.
const ENGINE: &str = r##"#!/usr/bin/python3 -I
import json, os, sys, time
args = sys.argv[1:]
image = args[args.index("--image") + 1]
folder, mode = os.path.dirname(image), os.path.splitext(os.path.basename(image))[0]
open(os.path.join(folder, "args.json"), "w").write(json.dumps(args))
open(os.path.join(folder, "owner"), "w").write(os.environ.get("MLXL3_OWNER_PID", ""))
open(os.path.join(folder, "cwd"), "w").write(os.getcwd())
def out(o):
    sys.stdout.write(json.dumps(o) + "\n"); sys.stdout.flush()
doc = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8"><defs><linearGradient id="g"/></defs><rect width="8" height="8" fill="#c00"/><circle cx="4" cy="4" r="2" fill="#00c"/></svg>'
if mode == "ok":
    out({"event": "loaded"})
    out("not an event")
    shown = os.path.join(folder, "shown")
    for i in range(1, len(doc) + 1):
        out({"event": "progress", "tokens": i, "text": "```svg\n" + doc[:i]})
        # Once the first shape is complete, wait (10 s at most) for the page to draw it.
        if doc[:i].endswith('fill="#c00"/>'):
            for _ in range(1000):
                if os.path.exists(shown): break
                time.sleep(0.01)
    out({"event": "done", "svg": doc, "text": doc, "tokens": 1234, "finished": True, "stop_reason": "eos", "encode_seconds": 1.0, "prefill_seconds": 0.5, "decode_seconds": 2.0})
elif mode == "repeat":
    out({"event": "done", "svg": doc[:60], "tokens": 7, "stop_reason": "repetition", "decode_seconds": 0, "seconds": 1})
elif mode == "error":
    out({"event": "error", "message": "load model: no such file"})
    sys.stderr.write("Error: load model: no such file\n"); sys.exit(1)
elif mode == "quiet":
    out({"event": "loaded"}); sys.stdout.write("partial line without end"); sys.exit(3)
elif mode == "big":
    chunk = "x" * 65536
    while True: sys.stdout.write(chunk); sys.stdout.flush()
elif mode == "nodone":
    sys.stdout.write(json.dumps({"event": "progress", "tokens": 3}))
elif mode == "pause":
    out({"event": "loaded"})
    out({"event": "progress", "tokens": 41, "text": doc[:doc.index("<circle")]})
    open(os.path.join(folder, "pid"), "w").write(str(os.getpid()))
    time.sleep(60)
"##;

fn fake_engine(root: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let exe = root.join("bin/mlxl3");
    std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
    std::fs::write(&exe, ENGINE).unwrap();
    std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
    exe
}

fn state(root: &Path) -> State {
    let mut s = State::default();
    s.inbox = Some(Inbox::new(Arc::new(|| {})));
    s.svg.models_root = root.join("ImageModels");
    s.svg.hub_cache = Some(root.join("hub"));
    s.svg.executable = Some(fake_engine(root));
    s.svg.availability = Availability::Installed(root.join("model"));
    s
}

fn pump(s: &mut State, done: impl Fn(&State) -> bool) {
    let start = Instant::now();
    while !done(s) {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "timed out: {:?} {:?} {:?}",
            s.svg.status,
            s.svg.error,
            s.svg.availability
        );
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// An image named after the engine's mode, in its own folder.
fn image(root: &Path, mode: &str) -> PathBuf {
    let folder = root.join(format!("in-{mode}"));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join(format!("{mode}.png"));
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/images/studio-image21-m5.png"),
        &path,
    )
    .unwrap();
    // Only the streaming test makes the engine wait for its drawing.
    std::fs::write(folder.join("shown"), "").unwrap();
    path
}

fn vectorize(s: &mut State, path: &Path) {
    assert!(s.svg_accept(&[path.to_path_buf()]));
    s.svg_run();
    assert!(s.svg.running, "the run did not start");
    pump(s, |s| !s.svg.running);
}

#[test]
fn a_run_streams_the_drawing_and_keeps_the_result() {
    let t = Temp::new("run");
    let mut s = state(&t.0);
    let path = image(&t.0, "ok");
    std::fs::remove_file(path.parent().unwrap().join("shown")).unwrap();
    s.svg.style = Style::Photo;
    assert!(s.svg_accept(std::slice::from_ref(&path)));
    s.svg_run();
    assert_eq!(s.svg.status, "Chargement du modèle…");
    // The status moves on, the drawing is redrawn as shapes complete.
    let mut statuses = vec![s.svg.status.clone()];
    let mut drew = false;
    let start = Instant::now();
    while s.svg.running {
        assert!(start.elapsed() < Duration::from_secs(30));
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        if statuses.last() != Some(&s.svg.status) && !s.svg.status.is_empty() {
            statuses.push(s.svg.status.clone())
        }
        if !drew && s.svg.live_preview.is_some() {
            drew = true;
            std::fs::write(path.parent().unwrap().join("shown"), "").unwrap();
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        statuses.first().map(String::as_str),
        Some("Chargement du modèle…")
    );
    assert!(
        statuses.iter().any(|x| x == "Écriture du SVG…"),
        "{statuses:?}"
    );
    assert!(drew, "the partial document was drawn while it was written");
    assert_eq!(s.svg.error, None);
    let r = s.svg.result.clone().expect("a result");
    assert!(r.svg.starts_with("<svg") && r.svg.ends_with("</svg>") && r.complete && !r.repeated);
    assert_eq!(
        (r.tokens, s.svg.generated_tokens, r.source.clone()),
        (1234, 1234, path.clone())
    );
    assert_eq!(r.filename(), "ok.svg");
    let seconds = crate::macos::format_number(3.5, 1);
    let speed = crate::macos::format_number(617.0, 0);
    assert_eq!(
        r.summary(),
        format!("1234 tokens en {seconds} s · {speed} tok/s")
    );
    assert!(
        matches!(&s.svg.result_preview, Some(Some(_))),
        "the result is drawn"
    );
    assert!(s.svg.status.is_empty() && s.svg.run.is_none());
    // The production arguments, the owner pid for an overridden engine, the working folder.
    let args: Vec<String> = serde_json::from_str(
        &std::fs::read_to_string(path.parent().unwrap().join("args.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(args, arguments(&t.0.join("model"), &path, Style::Photo));
    assert_eq!(args[args.len() - 3], "0.6");
    assert_eq!(
        std::fs::read_to_string(path.parent().unwrap().join("owner")).unwrap(),
        std::process::id().to_string()
    );
    let home = std::env::var("HOME").unwrap();
    assert_eq!(
        std::fs::read_to_string(path.parent().unwrap().join("cwd")).unwrap(),
        std::fs::canonicalize(home).unwrap().display().to_string()
    );
    // A new image clears the result; the style decodes greedily by default.
    let other = image(&t.0, "repeat");
    assert!(s.svg_accept(std::slice::from_ref(&other)));
    assert!(
        s.svg.result.is_none()
            && s.svg.result_preview.is_none()
            && s.svg.live_text.is_empty()
            && s.svg.generated_tokens == 0
    );
    s.svg.style = Style::Graphic;
    s.svg_run();
    pump(&mut s, |s| !s.svg.running);
    let r = s.svg.result.clone().unwrap();
    assert!(r.repeated && r.complete);
    assert_eq!(
        r.summary(),
        "7 tokens · arrêté : le modèle se répétait, dessin gardé avant la boucle"
    );
    let args: Vec<String> = serde_json::from_str(
        &std::fs::read_to_string(other.parent().unwrap().join("args.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(args[args.len() - 3], "0.0");
}

#[test]
fn failures_report_the_engine_error() {
    let t = Temp::new("fail");
    let mut s = state(&t.0);
    vectorize(&mut s, &image(&t.0, "error"));
    assert_eq!(
        s.svg.error.as_deref(),
        Some("Error: load model: no such file\n"),
        "stderr's tail"
    );
    assert!(s.svg.result.is_none() && s.svg.status.is_empty());
    // Nothing on stderr: the unfinished line.
    vectorize(&mut s, &image(&t.0, "quiet"));
    assert_eq!(s.svg.error.as_deref(), Some("partial line without end"));
    // A run with no final event: the last line is not a result.
    vectorize(&mut s, &image(&t.0, "nodone"));
    assert_eq!(
        s.svg.error.as_deref(),
        Some("Réponse du moteur incomplète.")
    );
    // An endless line is cut at 8 MB and the engine stopped.
    vectorize(&mut s, &image(&t.0, "big"));
    assert_eq!(
        s.svg.error.as_deref(),
        Some("La commande mlxl3 a renvoyé une réponse illisible.")
    );
    // An engine that cannot start.
    s.svg.executable = Some(t.0.join("missing/mlxl3"));
    vectorize(&mut s, &image(&t.0, "ok"));
    assert!(
        s.svg
            .error
            .as_deref()
            .is_some_and(|e| e.contains("No such file")),
        "{:?}",
        s.svg.error
    );
    // A new image clears the error.
    assert!(s.svg_accept(&[image(&t.0, "ok")]));
    assert_eq!(s.svg.error, None);
    s.svg.error = Some("again".into());
    // A later run clears the error.
    s.svg.executable = Some(fake_engine(&t.0));
    vectorize(&mut s, &image(&t.0, "ok"));
    assert_eq!(s.svg.error, None);
}

#[test]
fn cancel_keeps_what_was_drawn() {
    let t = Temp::new("cancel");
    let mut s = state(&t.0);
    let path = image(&t.0, "pause");
    assert!(s.svg_accept(std::slice::from_ref(&path)));
    s.svg_run();
    let pid_file = path.parent().unwrap().join("pid");
    pump(&mut s, |s| {
        pid_file.exists() && s.svg.generated_tokens == 41 && s.svg.live_preview.is_some()
    });
    let pid: i32 = std::fs::read_to_string(&pid_file).unwrap().parse().unwrap();
    // Nothing else starts while it runs.
    assert!(!s.svg.can_run() && !s.svg_accept(&[image(&t.0, "ok")]));
    s.svg_download();
    assert!(!s.svg.is_downloading());
    s.svg_cancel();
    pump(&mut s, |s| !s.svg.running);
    assert_eq!(s.svg.error, None);
    let r = s.svg.result.clone().expect("the partial document");
    assert!(!r.complete && r.tokens == 41 && r.svg.ends_with("</svg>") && r.svg.contains("<rect"));
    assert_eq!(
        r.summary(),
        "41 tokens · arrêté avant la fin, SVG fermé tel quel"
    );
    assert!(matches!(&s.svg.result_preview, Some(Some(_))));
    // SIGTERM ended the engine.
    std::thread::sleep(Duration::from_millis(200));
    assert_ne!(unsafe { libc::kill(pid, 0) }, 0, "the engine is gone");
}

#[test]
fn stale_messages_are_ignored() {
    let t = Temp::new("stale");
    let mut s = state(&t.0);
    vectorize(&mut s, &image(&t.0, "ok"));
    let kept = s.svg.result.clone();
    s.svg_receive(Message {
        out: Out::Finished {
            job: s.svg.job + 7,
            result: Err(Some("old".into())),
        },
    });
    s.svg_receive(Message {
        out: Out::Live {
            job: s.svg.job + 7,
            picture: Some((1, 1, vec![0; 4])),
        },
    });
    s.svg_receive(Message {
        out: Out::Loaded { job: s.svg.job },
    });
    assert_eq!(
        (
            s.svg.result.clone(),
            s.svg.error.clone(),
            s.svg.status.clone()
        ),
        (kept, None, String::new())
    );
    // A lookup answered after a newer one, or during a download, changes nothing.
    s.svg.availability = Availability::Downloading(1, 2);
    s.svg_receive(Message {
        out: Out::Lookup {
            request: s.svg.lookup,
            found: None,
        },
    });
    assert_eq!(s.svg.availability, Availability::Downloading(1, 2));
    s.svg.availability = Availability::Checking;
    s.svg_receive(Message {
        out: Out::Lookup {
            request: s.svg.lookup + 1,
            found: None,
        },
    });
    assert_eq!(s.svg.availability, Availability::Checking);
    s.svg_receive(Message {
        out: Out::DownloadProgress {
            completed: 5,
            total: 9,
        },
    });
    assert_eq!(
        s.svg.availability,
        Availability::Checking,
        "progress after the download ended"
    );
}

#[test]
fn accepts_one_image_while_idle() {
    let t = Temp::new("accept");
    let mut s = state(&t.0);
    let png = image(&t.0, "ok");
    let text = t.0.join("notes.txt");
    std::fs::write(&text, "x").unwrap();
    assert!(!s.svg_accept(&[]));
    assert!(
        !s.svg_accept(&[png.clone(), png.clone()]),
        "one image at a time"
    );
    assert!(!s.svg_accept(&[text]), "not an image");
    assert!(!s.svg_accept(&[PathBuf::from("relative.png")]));
    for name in ["a.JPG", "b.heic", "c.svg", "d.tiff", "e.webp"] {
        assert!(s.svg_accept(&[t.0.join(name)]), "{name}");
    }
    assert!(!s.svg_accept(&[t.0.join("noext")]) && !s.svg_accept(&[t.0.join(".png")]));
    assert!(s.svg_accept(std::slice::from_ref(&png)));
    assert_eq!(s.svg.source, Some(png));
    // Without a model, nothing runs.
    s.svg.availability = Availability::Missing;
    assert!(!s.svg.can_run());
    s.svg_run();
    assert!(!s.svg.running);
}

fn sparse(directory: &Path, short: Option<&str>) {
    std::fs::create_dir_all(directory).unwrap();
    for f in files_from(HUB) {
        let file = std::fs::File::create(directory.join(&f.name)).unwrap();
        file.set_len(if short == Some(f.name.as_str()) {
            f.size as u64 - 1
        } else {
            f.size as u64
        })
        .unwrap();
    }
}

#[test]
fn discovery_checks_exact_sizes() {
    let t = Temp::new("discovery");
    let (root, hub) = (t.0.join("ImageModels"), t.0.join("hub"));
    assert_eq!(installed_directory(&root, Some(&hub)), None);
    let snapshots = hub.join("models--0xzknw--Unlimited-SVG-EXL3-8bpw/snapshots");
    // Other revisions sort before the pinned one ("2494…"), so it is preferred, not just first.
    sparse(&snapshots.join("1-later"), None);
    sparse(&snapshots.join("0-earlier"), None);
    assert_eq!(
        installed_directory(&root, Some(&hub)),
        Some(snapshots.join("0-earlier")),
        "revisions in order"
    );
    assert_eq!(installed_directory(&root, None), None);
    sparse(&snapshots.join(REVISION), None);
    assert_eq!(
        installed_directory(&root, Some(&hub)),
        Some(snapshots.join(REVISION)),
        "the pinned revision first"
    );
    sparse(&destination(&root), Some("tokenizer.json"));
    assert_eq!(
        installed_directory(&root, Some(&hub)),
        Some(snapshots.join(REVISION)),
        "a short file is not installed"
    );
    sparse(&destination(&root), None);
    assert_eq!(
        installed_directory(&root, Some(&hub)),
        Some(destination(&root)),
        "the managed folder first"
    );
    // A link resolves to its target, as hub snapshots are.
    let linked = t.0.join("linked");
    std::fs::create_dir_all(&linked).unwrap();
    for f in files_from(HUB) {
        std::os::unix::fs::symlink(destination(&root).join(&f.name), linked.join(&f.name)).unwrap()
    }
    assert!(is_installed(&linked));
    std::fs::remove_file(destination(&root).join("config.json")).unwrap();
    assert!(!is_installed(&linked));

    // The page looks once per visit.
    let mut s = state(&t.0);
    s.svg.availability = Availability::Checking;
    s.page = crate::Page::Image;
    s.image.tab = crate::image::Tab::Generate;
    s.svg_follow_page();
    assert!(!s.svg.looked_up);
    s.image.tab = crate::image::Tab::Svg;
    s.svg_follow_page();
    pump(&mut s, |s| s.svg.availability != Availability::Checking);
    assert_eq!(
        s.svg.availability,
        Availability::Installed(snapshots.join(REVISION))
    );
    let request = s.svg.lookup;
    s.svg_follow_page();
    assert_eq!(s.svg.lookup, request, "no second lookup during a visit");
    s.image.tab = crate::image::Tab::History;
    s.svg_follow_page();
    s.image.tab = crate::image::Tab::Svg;
    s.svg_follow_page();
    assert_ne!(s.svg.lookup, request, "a new visit looks again");
}

#[test]
fn downloads_fail_or_cancel_cleanly() {
    let t = Temp::new("download");
    let work = Temp::new("download-server");
    let served = t.0.join("served");
    let folder = served.join(REPOSITORY).join("resolve").join(REVISION);
    std::fs::create_dir_all(&folder).unwrap();
    // config.json with the wrong bytes: the checksum refuses it.
    std::fs::write(folder.join("config.json"), vec![b'x'; 3400]).unwrap();
    let server = crate::image::tests::https(&served, &work.0);
    let mut s = state(&t.0);
    s.svg.hub = format!("https://127.0.0.1:{}", server.port);
    s.svg.ca = Some(server.ca.clone());
    s.svg.availability = Availability::Missing;
    s.svg_download();
    assert_eq!(
        s.svg.availability,
        Availability::Downloading(0, total_bytes())
    );
    assert!(!s.svg.can_run());
    s.svg_download();
    pump(&mut s, |s| !s.svg.is_downloading());
    let Availability::Failed(message) = &s.svg.availability else {
        panic!("{:?}", s.svg.availability)
    };
    assert!(message.contains("config.json"), "{message}");
    assert!(
        !destination(&s.svg.models_root).exists(),
        "nothing installed"
    );
    // A cancelled download returns to Missing.
    std::fs::remove_file(folder.join("config.json")).unwrap();
    std::fs::write(folder.join("config.json"), vec![b'x'; 3399]).unwrap();
    s.svg.availability = Availability::Missing;
    s.svg_download();
    s.svg_cancel_download();
    pump(&mut s, |s| !s.svg.is_downloading());
    assert_eq!(s.svg.availability, Availability::Missing);
    assert!(s.svg.download_cancel.is_none(), "a new download can start");
    drop(server);
}

#[test]
fn demo_scenes_run_nothing() {
    let t = Temp::new("demo");
    let mut s = state(&t.0);
    s.svg.demo = true;
    s.svg.availability = Availability::Missing;
    s.page = crate::Page::Image;
    s.image.tab = crate::image::Tab::Svg;
    s.svg_follow_page();
    s.svg_refresh();
    s.svg_download();
    assert_eq!(s.svg.availability, Availability::Missing);
    s.svg.availability = Availability::Installed(t.0.join("model"));
    let path = image(&t.0, "ok");
    s.svg.source = Some(path.clone());
    s.svg_run();
    std::thread::sleep(Duration::from_millis(300));
    assert!(!s.svg.running && !path.parent().unwrap().join("args.json").exists());
    assert!(s.inbox.as_ref().unwrap().drain().is_empty());
}

#[test]
fn the_drawing_is_redrawn_only_for_a_new_shape() {
    let t = Temp::new("live");
    let mut s = state(&t.0);
    s.svg.running = true;
    let doc = r##"<svg viewBox="0 0 8 8"><rect width="8" height="8" fill="#c00"/>"##;
    s.svg_update_live(doc.into());
    assert!(s.svg.rendering, "a new shape is drawn");
    pump(&mut s, |s| !s.svg.rendering);
    assert!(s.svg.live_preview.is_some());
    // A document that fails to draw keeps the last drawing; a drawing after the run is dropped.
    s.svg.rendering = true;
    s.svg_receive(Message {
        out: Out::Live {
            job: s.svg.job,
            picture: None,
        },
    });
    assert!(
        s.svg.live_preview.is_some(),
        "an undrawable partial keeps the last picture"
    );
    s.svg.running = false;
    s.svg.live_preview = None;
    s.svg_receive(Message {
        out: Out::Live {
            job: s.svg.job,
            picture: Some((1, 1, vec![0; 4])),
        },
    });
    assert!(s.svg.live_preview.is_none(), "a late drawing is dropped");
    s.svg.running = true;
    s.svg_update_live(doc.into());
    pump(&mut s, |s| !s.svg.rendering);
    // More text inside the next tag completes nothing: no redraw.
    s.svg_update_live(format!("{doc}<circle cx=\"4"));
    assert!(!s.svg.rendering, "no redraw without a new tag");
    // A completed shape while a drawing is in flight waits for it, and only the latest is drawn.
    s.svg_update_live(format!("{doc}<circle cx=\"4\" r=\"2\"/>"));
    assert!(s.svg.rendering);
    s.svg_update_live(format!(
        "{doc}<circle cx=\"4\" r=\"2\"/><circle cx=\"2\" r=\"1\"/>"
    ));
    assert!(
        s.svg
            .render_next
            .as_deref()
            .is_some_and(|d| d.contains("r=\"1\""))
    );
    pump(&mut s, |s| !s.svg.rendering && s.svg.render_next.is_none());
    // Defs alone paint nothing: the code stays on screen.
    let mut fresh = state(&t.0);
    fresh.svg.running = true;
    fresh.svg_update_live("<svg><defs><linearGradient id=\"g\"/></defs>".into());
    assert!(
        !fresh.svg.rendering && fresh.svg.live_preview.is_none() && !fresh.svg.live_text.is_empty()
    );
}

/// A real vectorization through the app's engine: `MLXL3_SVG_REAL=<Unlimited-SVG folder>`,
/// `MLXL3_SVG_REAL_IMAGE=<picture>`, optional `MLXL3_SVG_REAL_OUT=<file.svg>`. Run it alone,
/// with no other model on the GPU.
#[test]
#[ignore]
fn real_vectorization() {
    let (Some(model), Some(picture)) = (
        std::env::var_os("MLXL3_SVG_REAL"),
        std::env::var_os("MLXL3_SVG_REAL_IMAGE"),
    ) else {
        return;
    };
    let t = Temp::new("real");
    let mut s = State::default();
    s.inbox = Some(Inbox::new(Arc::new(|| {})));
    s.svg.models_root = t.0.join("ImageModels");
    s.svg.hub_cache = None;
    s.svg.availability = Availability::Installed(PathBuf::from(model));
    assert!(
        s.svg.executable.is_none() && crate::engine::executable().is_some(),
        "the app's runtime"
    );
    let image = t.0.join("logo.png");
    std::fs::copy(PathBuf::from(picture), &image).unwrap();
    assert!(s.svg_accept(std::slice::from_ref(&image)));
    let start = Instant::now();
    s.svg_run();
    let mut last = String::new();
    while s.svg.running {
        assert!(
            start.elapsed() < Duration::from_secs(900),
            "timed out at {} tokens",
            s.svg.generated_tokens
        );
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        let line = format!(
            "{} · {} tokens · drawn {}",
            s.svg.status,
            s.svg.generated_tokens,
            s.svg.live_preview.is_some()
        );
        if line != last {
            eprintln!("{:6.1} s  {line}", start.elapsed().as_secs_f64());
            last = line
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    eprintln!(
        "{:6.1} s  done: {:?}",
        start.elapsed().as_secs_f64(),
        s.svg.error
    );
    assert_eq!(s.svg.error, None);
    let r = s.svg.result.clone().expect("a result");
    eprintln!(
        "summary: {} · complete {} · repeated {} · {} bytes",
        r.summary(),
        r.complete,
        r.repeated,
        r.svg.len()
    );
    assert!(r.svg.contains("<svg") && r.svg.contains("</svg>") && r.tokens > 0);
    let Some(Some(px)) = &s.svg.result_preview else {
        panic!("the result does not draw")
    };
    let _ = px;
    let (w, h, rgba) = crate::macos::svg_rgba(r.svg.as_bytes(), 256).expect("drawn");
    let distinct: std::collections::HashSet<[u8; 3]> = rgba
        .chunks(4)
        .map(|p| [p[0] >> 4, p[1] >> 4, p[2] >> 4])
        .collect();
    eprintln!("drawn {w}×{h}, {} distinct 4-bit colours", distinct.len());
    assert!(distinct.len() >= 3, "a picture, not a blank");
    if let Some(out) = std::env::var_os("MLXL3_SVG_REAL_OUT") {
        std::fs::write(out, &r.svg).unwrap()
    }
}

/// `URL.pathExtension` and `deletingPathExtension` on dotted names (probed on macOS 27.2).
#[test]
fn extensions_follow_url() {
    for (name, ext, stem) in [
        ("..x.m4a", "m4a", "..x"),
        ("..m4a", "", "..m4a"),
        ("...m4a", "", "...m4a"),
        ("a..m4a", "m4a", "a."),
        (".x.m4a", "m4a", ".x"),
        ("..x.", "", "..x."),
        ("..x y.png", "png", "..x y"),
        ("..x.p g", "", "..x"),
        (".png", "", ".png"),
        ("a.b.png", "png", "a.b"),
    ] {
        assert_eq!(
            (path_extension(name), deleting_path_extension(name)),
            (ext.to_string(), stem.to_string()),
            "{name}"
        );
    }
}
