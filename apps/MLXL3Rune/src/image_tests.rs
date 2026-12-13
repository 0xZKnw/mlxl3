//! The image generator against stand-ins, after `tests/image-generation-check.swift` and
//! `tests/image-model-*-check.swift`: a fake `uv` and renderer run through the production
//! launch, validation and save path, a tiny catalog installs from a local HTTPS server, and
//! every file lives in a throwaway folder (never the app's library, defaults or the real model).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use super::*;
use crate::image_store::{File, Package, Stop, install, staging_directory};

struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let p =
            std::env::temp_dir().join(format!("mlxl3-rune-image-{tag}-{}", crate::macos::uuid()));
        std::fs::create_dir_all(&p).unwrap();
        Temp(p.canonicalize().unwrap())
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sample() -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/images/studio-image21-m5.png"),
    )
    .unwrap()
}

/// `StudioImageFixtures`: a two-file package per variant, its files in `<root>/fixture-remote`.
fn fixtures(root: &Path, base_url: &str) -> Catalog {
    let mut packages = HashMap::new();
    for variant in [Variant::Base, Variant::Turbo] {
        let folder = root.join("fixture-remote").join(variant.raw());
        std::fs::create_dir_all(&folder).unwrap();
        let manifest = if variant == Variant::Base {
            "manifest.json"
        } else {
            "quantization.json"
        };
        let files = [manifest, "weights.safetensors"]
            .iter()
            .map(|name| {
                let data = format!("{}-{name}", variant.raw()).into_bytes();
                std::fs::write(folder.join(name), &data).unwrap();
                File {
                    name: name.to_string(),
                    url: format!("{base_url}/{}/{name}", variant.raw()),
                    size: data.len() as i64,
                    sha256: crate::macos::sha256_hex(&data),
                }
            })
            .collect();
        packages.insert(
            variant,
            Package {
                variant,
                repository: format!("fixture/{}", variant.raw()),
                revision: "a".repeat(40),
                files,
            },
        );
    }
    Catalog {
        models_root: root.join("ImageModels"),
        hub_cache: None,
        packages,
    }
}

fn publish(root: &Path, catalog: &Catalog, variant: Variant, at: &Path) {
    std::fs::create_dir_all(at).unwrap();
    for f in &catalog.packages[&variant].files {
        std::fs::copy(
            root.join("fixture-remote")
                .join(variant.raw())
                .join(&f.name),
            at.join(&f.name),
        )
        .unwrap();
    }
}

/// `StudioImageFixtures.worker(in:)`, plus the renderer's pid for the cancellation check.
fn worker(root: &Path) -> Worker {
    use std::os::unix::fs::PermissionsExt;
    let uv = root.join("fixture-uv");
    let renderer = root.join("fixture-renderer");
    std::fs::write(&uv, "#!/bin/sh\nprintf '%s\\n' /usr/bin/python3\n").unwrap();
    std::fs::write(
        &renderer,
        r#"import argparse, os, shutil, time
from pathlib import Path
parser = argparse.ArgumentParser()
for key in ("model", "output"):
    parser.add_argument("--" + key, required=True, type=Path)
for key in ("variant", "prompt", "size", "steps", "seed"):
    parser.add_argument("--" + key, required=True)
parser.add_argument("--reference-image", type=Path)
parser.add_argument("--low-memory", action="count", default=0)
args = parser.parse_args()
(args.model / "last-reference").write_text(str(args.reference_image or ""))
if args.reference_image:
    (args.model / "last-reference-bytes").write_bytes(args.reference_image.read_bytes())
(args.model / "last-output").write_text(str(args.output))
(args.model / "last-prompt").write_text(args.prompt, encoding="utf-8")
(args.model / "last-variant").write_text(args.variant + ":" + args.steps)
(args.model / "last-size").write_text(args.size)
(args.model / "last-low-memory").write_text(str(args.low_memory))
if args.prompt == "--low-memory":
    raise SystemExit(f"low-memory={args.low_memory}")
if args.prompt == "corrupt":
    args.output.write_bytes(b"bad PNG")
elif args.prompt == "pause":
    (args.model / "pid").write_text(str(os.getpid()))
    (args.model / "started").touch()
    time.sleep(20)
elif args.prompt == "progress":
    print("Loading tokenizer", flush=True)
    for i in range(int(args.steps) + 1):
        print(f"{100 * i // int(args.steps)}%|##| {i}/{args.steps} [00:01<00:00]", flush=True)
        time.sleep(0.3)
    shutil.copyfile(args.model / "sample.png", args.output)
else:
    shutil.copyfile(args.model / "sample.png", args.output)
"#,
    )
    .unwrap();
    for p in [&uv, &renderer] {
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o700)).unwrap()
    }
    Worker {
        launcher: uv,
        script: renderer,
    }
}

/// A scratch defaults domain, removed when the test ends.
struct Domain(String);
impl Drop for Domain {
    fn drop(&mut self) {
        if let Some(d) = crate::defaults::Defaults::open(&self.0) {
            d.remove_domain()
        }
    }
}

fn state(root: &Path, catalog: Catalog) -> (State, Domain) {
    let mut s = State::default();
    s.accel.dry_run = true;
    s.inbox = Some(Inbox::new(Arc::new(|| {})));
    let domain = format!(
        "io.mlxl3.rune.test.{}.image.{}",
        std::process::id(),
        crate::macos::uuid()
    );
    s.defaults = Some(crate::defaults::Defaults::open(&domain).unwrap());
    s.image.history_directory = root.join("Generated Images");
    s.image.worker = Some(worker(root));
    s.image.catalog = catalog;
    s.image.supported = true;
    s.image.low_memory_available = true;
    (s, Domain(domain))
}

/// What the window does each frame, until `done` holds.
fn pump(s: &mut State, done: impl Fn(&State) -> bool) {
    let start = Instant::now();
    while !done(s) {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "timed out: {:?} {:?} {:?}",
            s.image.status,
            s.image.error,
            s.image.availability
        );
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn render(s: &mut State, model: &Path, prompt: &str, size: Size, steps: i64, seed: u32, low: bool) {
    s.image_start(model.to_path_buf(), prompt.into(), size, steps, seed, low);
    assert!(s.image.running, "the render did not start");
    pump(s, |s| !s.image.running);
}

fn read(p: PathBuf) -> String {
    std::fs::read_to_string(p).unwrap()
}

fn autosave(s: &State, on: bool) {
    s.defaults.as_ref().unwrap().set_bool(key::AUTOSAVE, on)
}

#[test]
fn renders_are_previewed_saved_and_counted() {
    let t = Temp::new("history");
    let catalog = fixtures(&t.0, "https://fixture.invalid");
    let model = t.0.join("Qwen-Image-fixture");
    publish(&t.0, &catalog, Variant::Base, &model);
    std::fs::write(model.join("sample.png"), sample()).unwrap();
    let (mut s, _domain) = state(&t.0, catalog);
    let images = s.image.history_directory.clone();
    s.image.variant = Variant::Base;

    assert_eq!(Size::PRESETS.map(|p| p.width), [512, 768, 1024, 2048]);
    for (size, expected) in Size::PRESETS.iter().zip([0, 0, 1, 0]) {
        assert_eq!(s.image.offers_low_memory(*size), expected == 1);
        render(&mut s, &model, "--low-memory", *size, 2, 123, true);
        assert_eq!(
            s.image.error.as_deref(),
            Some(format!("low-memory={expected}").as_str()),
            "the worker's last log line is the error"
        );
        assert_eq!(read(model.join("last-size")), size.width.to_string());
    }
    render(
        &mut s,
        &model,
        "--low-memory",
        Size::square(1024),
        2,
        123,
        false,
    );
    assert_eq!(
        s.image.error.as_deref(),
        Some("low-memory=0"),
        "no explicit choice keeps the worker's default"
    );
    s.image.low_memory_available = false;
    assert!(!s.image.offers_low_memory(Size::square(1024)));
    render(
        &mut s,
        &model,
        "--low-memory",
        Size::square(1024),
        2,
        123,
        true,
    );
    assert_eq!(s.image.error.as_deref(), Some("low-memory=0"));
    s.image.low_memory_available = true;
    assert!(!images.exists(), "nothing is written for a failed render");

    // Auto-save off: an exact preview in memory, the worker's folder removed.
    render(&mut s, &model, "preview", Size::square(512), 2, 12, false);
    let preview = s.image.result.clone().expect("a preview");
    assert!(
        preview.png == sample()
            && preview.seed == 12
            && preview.saved.is_none()
            && s.image.error.is_none()
            && !preview.is_edit
    );
    assert!(
        !Path::new(&read(model.join("last-output")))
            .parent()
            .unwrap()
            .exists(),
        "the work folder is removed"
    );
    assert!(s.image.history.is_empty() && !images.exists());
    let exported = t.0.join("exported.png");
    for _ in 0..2 {
        crate::image_store::write_atomic(&exported, &preview.png).unwrap()
    }
    assert_eq!(std::fs::read(&exported).unwrap(), sample());

    render(&mut s, &model, "corrupt", Size::square(512), 2, 0, false);
    assert_eq!(
        s.image.error.as_deref(),
        Some("Le moteur a produit une image illisible.")
    );
    assert!(s.image.status.is_empty(), "a failure clears the status");
    assert_eq!(
        s.image.result.as_ref().map(|r| &r.id),
        Some(&preview.id),
        "a failed retry keeps the unsaved preview"
    );
    let usage = Usage::new(images.clone());
    let rows = usage.rows().unwrap();
    assert_eq!(
        rows.iter()
            .map(|r| (r.0.as_str(), r.1.as_str()))
            .collect::<Vec<_>>(),
        [(preview.id.as_str(), "base")]
    );
    assert_eq!(s.image.usage_revision, 1);

    autosave(&s, true);
    let prompt = "Lune 🌙, lignes ‘bleues’.\nDeuxième ligne.";
    render(&mut s, &model, prompt, Size::square(512), 2, 0, false);
    let first = s
        .image
        .history
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("{}", s.image.error.as_deref().unwrap_or("no history")));
    assert_eq!(
        s.image.result.as_ref().unwrap().saved.as_ref(),
        Some(&first.file)
    );
    assert!(
        first.prompt.as_deref() == Some(prompt) && first.steps == Some(2) && first.seed == Some(0)
    );
    assert!(
        first.model_name.as_deref() == Some("Qwen-Image-fixture")
            && first.variant == Some(Variant::Base)
            && first.width == 512
            && first.height == 512
    );
    assert_eq!(read(model.join("last-variant")), "base:2");
    assert_eq!(
        std::fs::read(&first.file).unwrap(),
        sample(),
        "the PNG survives publication byte for byte"
    );
    assert!(
        first.name().starts_with("Image-0-")
            && images.join(format!(".{}.json", first.name())).is_file()
    );

    render(&mut s, &model, "--seed", Size::square(512), 50, 0, false);
    assert!(
        s.image.error.is_none() && read(model.join("last-prompt")) == "--seed",
        "a prompt that looks like an option reaches the worker verbatim"
    );
    let second = s.image.history.first().cloned().unwrap();
    assert_eq!(s.image.history, vec![second.clone(), first.clone()]);
    assert!(
        second.prompt.as_deref() == Some("--seed")
            && second.steps == Some(50)
            && second.created_at >= first.created_at
    );
    assert_eq!(
        History::new(images.clone())
            .records(&HashSet::new(), None)
            .unwrap(),
        s.image.history,
        "the history reads back after a relaunch"
    );
    assert_eq!(usage.rows().unwrap().len(), 3);
    assert_eq!(s.image.usage_revision, 3);

    // A render the history cannot keep is still shown and counted, with a warning.
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&images, std::fs::Permissions::from_mode(0o555)).unwrap();
    render(&mut s, &model, "preview", Size::square(512), 40, 9, false);
    std::fs::set_permissions(&images, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(
        s.image
            .result
            .as_ref()
            .is_some_and(|r| r.saved.is_none() && r.png == sample())
    );
    assert!(
        s.image
            .error
            .as_deref()
            .is_some_and(|e| e.starts_with("L’enregistrement automatique a échoué. ")),
        "{:?}",
        s.image.error
    );
    assert!(
        s.image.history.len() == 2
            && usage.rows().unwrap().len() == 4
            && s.image.usage_revision == 4
    );

    // Cancel stops the renderer and reaps it; nothing is saved or counted.
    let count = s.image.history.len();
    s.image_start(
        model.clone(),
        "pause".into(),
        Size::square(512),
        2,
        5,
        false,
    );
    let t0 = Instant::now();
    while !model.join("started").exists() {
        assert!(t0.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(20))
    }
    s.image_cancel();
    pump(&mut s, |s| !s.image.running);
    let pid: i32 = read(model.join("pid")).parse().unwrap();
    assert_eq!(s.image.status, "Génération annulée.");
    assert!(
        s.image.error.is_none()
            && s.image.history.len() == count
            && usage.rows().unwrap().len() == 4
    );
    assert!(unsafe { libc::kill(pid, 0) } != 0, "the renderer is gone");
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "Cancel does not wait for the renderer"
    );
}

#[test]
fn progress_reaches_the_status_and_a_failed_launch_reports() {
    let t = Temp::new("progress");
    let catalog = fixtures(&t.0, "https://fixture.invalid");
    let model = t.0.join("turbo");
    publish(&t.0, &catalog, Variant::Turbo, &model);
    std::fs::write(model.join("sample.png"), sample()).unwrap();
    let (mut s, _domain) = state(&t.0, catalog);
    s.image_start(
        model.clone(),
        "progress".into(),
        Size::square(512),
        8,
        1,
        false,
    );
    let mut seen = vec![s.image.status.clone()];
    let t0 = Instant::now();
    while s.image.running {
        assert!(t0.elapsed() < Duration::from_secs(30));
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e);
            if seen.last() != Some(&s.image.status) {
                seen.push(s.image.status.clone())
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(s.image.error.is_none(), "{:?}", s.image.error);
    assert_eq!(
        seen.first().map(String::as_str),
        Some("Préparation du moteur…")
    );
    assert!(
        seen.iter()
            .any(|x| x.starts_with("Étape ") && x.ends_with(" sur 8")),
        "{seen:?}"
    );
    assert!(
        seen.iter().any(|x| x == "Finalisation de l’image…"),
        "{seen:?}"
    );
    assert!(s.image.status.is_empty());

    // Missing pieces stop before any process starts.
    render(
        &mut s,
        &t.0.join("nowhere"),
        "x",
        Size::square(512),
        8,
        1,
        false,
    );
    assert_eq!(
        s.image.error.as_deref(),
        Some("Choisis le dossier EXL3 Turbo 4 bits contenant quantization.json.")
    );
    render(&mut s, &model, "x", Size::square(640), 8, 1, false);
    assert_eq!(
        s.image.error.as_deref(),
        Some("Choisis une taille d’image proposée pour ce modèle.")
    );
    render(&mut s, &model, "x", Size::square(512), 9, 1, false);
    assert_eq!(s.image.error.as_deref(), Some("Turbo utilise 8 étapes."));
    s.image.worker = Some(Worker {
        launcher: t.0.join("no-uv"),
        script: t.0.join("fixture-renderer"),
    });
    render(&mut s, &model, "x", Size::square(512), 8, 1, false);
    assert!(
        s.image
            .error
            .as_deref()
            .is_some_and(|e| e.contains("No such file")),
        "{:?}",
        s.image.error
    );
    s.image.supported = false;
    render(&mut s, &model, "x", Size::square(512), 8, 1, false);
    assert_eq!(s.image.error.as_deref(), Some(requirement()));
}

#[test]
fn edits_use_turbo_at_512_with_the_reference() {
    let t = Temp::new("edit");
    let catalog = fixtures(&t.0, "https://fixture.invalid");
    let turbo = catalog.destination(Variant::Turbo);
    let base = catalog.destination(Variant::Base);
    publish(&t.0, &catalog, Variant::Turbo, &turbo);
    publish(&t.0, &catalog, Variant::Base, &base);
    std::fs::write(turbo.join("sample.png"), sample()).unwrap();
    let picked = t.0.join("reference with spaces.png");
    std::fs::write(&picked, sample()).unwrap();
    let invalid = t.0.join("invalid.png");
    std::fs::write(&invalid, b"bad image").unwrap();
    let oversized = t.0.join("oversized.png");
    let mut big = sample();
    big.resize(32 * 1024 * 1024 + 1, 0);
    std::fs::write(&oversized, big).unwrap();
    let (mut s, _domain) = state(&t.0, catalog);
    autosave(&s, true);
    let import = |s: &mut State, p: &Path| {
        assert!(s.image_accept_drop(&[p.to_path_buf()]));
        pump(s, |s| !s.image.reference_importing)
    };

    assert!(s.image.variant == Variant::Turbo && !s.image.editing());
    assert!(
        !s.image_accept_drop(&[picked.clone(), invalid.clone()]),
        "one file at a time"
    );
    import(&mut s, &invalid);
    assert!(
        s.image.reference.is_none()
            && s.image.reference_error.as_deref()
                == Some("Choisis une image lisible de 32 Mio maximum.")
    );
    import(&mut s, &picked);
    let reference = s.image.reference.clone().expect("a reference");
    assert!(
        reference.name == "reference with spaces.png"
            && s.image.reference_error.is_none()
            && s.image.editing()
    );
    assert!(
        crate::macos::imageio::verified_png(&reference.png, (512, 512)),
        "the reference is a 512 px PNG"
    );
    std::fs::remove_file(&picked).unwrap();
    import(&mut s, &oversized);
    assert!(
        s.image.reference.as_ref() == Some(&reference) && s.image.reference_error.is_some(),
        "a refused file keeps the original"
    );

    s.image.size = Size::square(2048);
    render(
        &mut s,
        &turbo,
        "--reference-image",
        Size::square(2048),
        8,
        11,
        true,
    );
    assert!(s.image.error.is_none(), "{:?}", s.image.error);
    let reference_path = read(turbo.join("last-reference"));
    assert!(
        !reference_path.is_empty() && !Path::new(&reference_path).exists(),
        "the reference copy is removed"
    );
    assert_eq!(
        std::fs::read(turbo.join("last-reference-bytes")).unwrap(),
        reference.png
    );
    assert_eq!(
        (
            read(turbo.join("last-prompt")).as_str(),
            read(turbo.join("last-size")).as_str()
        ),
        ("--reference-image", "512")
    );
    assert_eq!(
        read(turbo.join("last-low-memory")),
        "0",
        "only the effective size selects low memory"
    );
    assert_eq!(s.image.size, Size::square(2048));
    assert!(s.image.result.as_ref().unwrap().is_edit && s.image.history.first().unwrap().is_edit);
    let restored = History::new(s.image.history_directory.clone())
        .records(&HashSet::new(), None)
        .unwrap();
    assert!(restored.len() == 1 && restored[0].is_edit);

    s.image.request_edit_reference();
    assert!(s.image.editing() && s.image.reference.is_none() && !s.image.can_start());
    render(
        &mut s,
        &turbo,
        "missing reference",
        Size::square(512),
        8,
        12,
        false,
    );
    assert_eq!(
        s.image.error.as_deref(),
        Some("Ajoute l’image à retoucher.")
    );
    s.image_select_variant(Variant::Base);
    assert!(
        !s.image_accept_drop(std::slice::from_ref(&invalid)),
        "Base does not import references"
    );
    render(
        &mut s,
        &base,
        "incompatible variant",
        Size::square(512),
        8,
        12,
        false,
    );
    assert_eq!(s.image.error.as_deref(), Some("La retouche utilise Turbo."));
    assert_eq!(s.image.history.len(), 1);
    s.image_select_variant(Variant::Turbo);
    s.image.remove_reference();
    render(
        &mut s,
        &turbo,
        "new picture",
        Size::square(512),
        8,
        13,
        false,
    );
    assert!(
        s.image.error.is_none()
            && read(turbo.join("last-reference")).is_empty()
            && !s.image.result.as_ref().unwrap().is_edit
    );
    assert!(s.image.history.len() == 2 && !s.image.history[0].is_edit);
}

#[test]
fn the_history_scan_reads_again_after_a_save() {
    let t = Temp::new("rescan");
    let (mut s, _domain) = state(&t.0, fixtures(&t.0, "https://fixture.invalid"));
    let images = s.image.history_directory.clone();
    std::fs::create_dir_all(&images).unwrap();
    std::fs::write(
        images.join("Image-1-6F1C2A9E-4B7D-4E21-9A3C-5D8E7F102B44.png"),
        sample(),
    )
    .unwrap();
    s.image_refresh_history();
    assert!(s.image.loading_history);
    // An image saved while the scan runs: the scan's result is stale.
    s.image.history_revision += 1;
    std::fs::write(
        images.join("Image-2-6F1C2A9E-4B7D-4E21-9A3C-5D8E7F102B45.png"),
        sample(),
    )
    .unwrap();
    pump(&mut s, |s| !s.image.loading_history);
    assert_eq!(s.image.history.len(), 2, "the stale scan is read again");
    // A picture removed meanwhile closes its detail.
    s.image.selected = Some(images.join("gone.png"));
    s.image_refresh_history();
    pump(&mut s, |s| !s.image.loading_history);
    assert!(s.image.selected.is_none());
    // Leaving the page drops a scan in flight.
    s.page = crate::Page::Image;
    s.image.tab = Tab::History;
    s.image.history_shown = true;
    s.image_refresh_history();
    s.image.tab = Tab::Generate;
    s.image.looked_up = Some(s.image.variant);
    s.image_follow_page();
    assert!(!s.image.loading_history && !s.image.history_shown);
    std::thread::sleep(Duration::from_millis(200));
    for e in s.inbox.as_ref().unwrap().drain() {
        s.apply(e)
    }
    assert!(!s.image.loading_history);
}

/// What the window runs each frame, then Back: the mode under Images is the one it opened over.
#[test]
fn back_returns_to_the_mode_under_the_page() {
    let t = Temp::new("back");
    let (mut s, _domain) = state(&t.0, fixtures(&t.0, "https://fixture.invalid"));
    for mode in [
        crate::Page::Agent,
        crate::Page::Server,
        crate::Page::Decision,
    ] {
        s.page = mode;
        s.mode = mode;
        s.open_images();
        for _ in 0..3 {
            s.server_follow_page();
            s.decision_follow_page();
            s.image_follow_page()
        }
        assert_eq!(
            (s.page, s.mode),
            (crate::Page::Image, mode),
            "opening Images keeps the mode"
        );
        s.open_models();
        s.close_models();
        assert_eq!(s.page, mode, "Models over an idle page returns to the mode");
        s.open_images();
        s.image_back();
        for _ in 0..3 {
            s.server_follow_page();
            s.decision_follow_page();
            s.image_follow_page()
        }
        assert_eq!((s.page, s.mode, s.image.shown), (mode, mode, false));
    }
}

/// Cancel is ignored once the image is being finished; before that it is recorded.
#[test]
fn cancel_is_ignored_while_finishing() {
    let t = Temp::new("finish");
    let (mut s, _domain) = state(&t.0, fixtures(&t.0, "https://fixture.invalid"));
    let control = Arc::new(std::sync::Mutex::new(Control {
        cancelled: false,
        finalizing: true,
        pid: None,
    }));
    s.image.control = Some(control.clone());
    s.image_cancel();
    assert!(!control.lock().unwrap().cancelled);
    control.lock().unwrap().finalizing = false;
    s.image_cancel();
    assert!(control.lock().unwrap().cancelled);
}

/// Demo scenes never run the worker, a download or a lookup, whatever is pressed.
#[test]
fn demo_scenes_run_nothing() {
    let t = Temp::new("demo");
    let (mut s, _domain) = state(&t.0, fixtures(&t.0, "https://fixture.invalid"));
    s.image.demo = true;
    s.image.availability = Availability::Missing(1);
    s.image_download();
    s.image.availability = Availability::Installed(t.0.clone());
    s.image.prompt = TextEdit::new("x");
    s.image_generate();
    s.image_select_folder(t.0.clone());
    s.image_refresh_model();
    s.image_refresh_history();
    assert!(!s.image_accept_drop(&[t.0.join("a.png")]) || !s.image.reference_importing);
    s.page = crate::Page::Image;
    s.image.tab = Tab::History;
    s.image_follow_page();
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        s.inbox.as_ref().unwrap().drain().is_empty(),
        "no work started"
    );
    assert!(
        !s.image.running
            && !s.image.loading_history
            && s.image.availability == Availability::Installed(t.0.clone())
    );
}

#[test]
fn page_guards_and_settings() {
    let t = Temp::new("guards");
    let (mut s, _domain) = state(&t.0, fixtures(&t.0, "https://fixture.invalid"));
    s.image.supported = false;
    s.open_images();
    assert!(
        !s.image.shown && s.page != crate::Page::Image,
        "no page without the hardware"
    );
    s.image.supported = true;
    s.open_images();
    assert!(s.image.shown && s.page == crate::Page::Image && s.base_page() == crate::Page::Image);
    s.open_models();
    assert!(!s.image.shown, "Models hides an idle Images page");
    s.close_models();
    assert_eq!(s.page, s.mode);
    s.open_images();
    s.image.running = true;
    assert!(s.storage_has_active_work());
    s.open_models();
    assert!(s.image.shown, "a render keeps its page under Models");
    s.close_models();
    assert_eq!(s.page, crate::Page::Image);
    s.image.running = false;

    s.image.tab = Tab::History;
    s.image.selected = Some(t.0.join("a.png"));
    s.image_back();
    assert!(
        s.image.shown && s.image.selected.is_none(),
        "Back closes the opened picture first"
    );
    s.image_back();
    assert!(!s.image.shown && s.page == s.mode);

    // The Generate button.
    s.image.availability = Availability::Installed(t.0.clone());
    s.image.prompt = TextEdit::new("  ");
    assert!(!s.image.can_start());
    s.image.prompt = TextEdit::new("a fox");
    assert!(s.image.can_start());
    s.image.reference_importing = true;
    assert!(!s.image.can_start() && !s.image.can_import_reference());
    s.image.reference_importing = false;
    s.image.availability = Availability::Downloading {
        completed: 1,
        total: 2,
    };
    assert!(!s.image.can_start() && !s.image.can_import_reference());
    s.image_select_variant(Variant::Base);
    assert_eq!(
        s.image.variant,
        Variant::Turbo,
        "no variant change during a download"
    );

    // Low memory, per variant.
    s.image.availability = Availability::Missing(1);
    assert!(s.image.offers_low_memory(Size::square(2048)));
    s.image_select_variant(Variant::Base);
    assert!(s.image.variant == Variant::Base && s.image.availability == Availability::Checking);
    assert_eq!(
        s.defaults.as_ref().unwrap().string(key::VARIANT).as_deref(),
        Some("base")
    );
    assert!(
        !s.image.offers_low_memory(Size::square(2048))
            && s.image.offers_low_memory(Size::square(1024))
    );
    s.image.set_low_memory(true);
    assert!(s.image.low_memory_base && !s.image.low_memory_turbo);
    assert_eq!(s.image.steps(), 40);

    // The seed field.
    s.image.seed_text = TextEdit::new("4294967295");
    s.image.sync_seed();
    assert_eq!(s.image.seed, u32::MAX);
    for bad in ["4294967296", "-1", "+5", " 7", "", "1e3"] {
        s.image.seed_text = TextEdit::new(bad);
        s.image.sync_seed();
        assert_eq!(s.image.seed, u32::MAX, "{bad:?} is not a seed");
    }

    // Reuse: only complete, supported settings.
    let record = Record {
        file: t.0.join("Image-7-x.png"),
        created_at: 0.0,
        prompt: Some("p".into()),
        model_name: None,
        variant: Some(Variant::Base),
        width: 768,
        height: 768,
        steps: Some(30),
        seed: Some(7),
        is_edit: false,
    };
    s.image.availability = Availability::Missing(1);
    s.image.tab = Tab::History;
    s.image.selected = Some(record.file.clone());
    s.image_reuse(&Record {
        width: 640,
        ..record.clone()
    });
    assert_eq!(s.image.seed, u32::MAX, "an unsupported size is not reused");
    s.image_reuse(&Record {
        seed: None,
        ..record.clone()
    });
    assert_eq!(s.image.seed, u32::MAX);
    s.image_reuse(&record);
    assert!(
        s.image.prompt.text == "p"
            && s.image.base_steps == 30
            && s.image.seed == 7
            && s.image.size == Size::square(768)
    );
    assert!(s.image.tab == Tab::Generate && s.image.selected.is_none() && !s.image.editing());
    s.image_reuse(&Record {
        is_edit: true,
        variant: Some(Variant::Turbo),
        steps: Some(8),
        ..record.clone()
    });
    assert!(s.image.editing() && s.image.variant == Variant::Turbo && s.image.reference.is_none());
}

#[test]
fn deadlines_renew_only_for_2048_steps() {
    let start = Instant::now();
    let hour = Duration::from_secs(3600);
    let mut d = Deadline::new(start, hour, Some(Size::square(2048)), Some(8));
    assert!(d.is_active(start + Duration::from_secs(3000), Some(1)));
    assert!(
        d.is_active(start + Duration::from_secs(6000), None),
        "a new step renewed the deadline"
    );
    assert!(d.is_active(start + Duration::from_secs(6500), Some(1)));
    assert!(
        !d.is_active(start + Duration::from_secs(6601), Some(1)),
        "the same step does not renew it"
    );
    let mut d = Deadline::new(start, hour, Some(Size::square(2048)), Some(8));
    assert!(d.is_active(start + Duration::from_secs(10), Some(9)));
    assert_eq!(d.end, start + hour, "a step past the total does not renew");
    let mut d = Deadline::new(start, hour, Some(Size::square(1024)), Some(8));
    assert!(d.is_active(start + Duration::from_secs(3000), Some(3)));
    assert!(
        !d.is_active(start + hour, Some(4)),
        "other sizes have one deadline"
    );
}

#[test]
fn progress_reads_the_newest_bar() {
    assert_eq!(
        progress("Loading tokenizer\n 25%|##  | 2/8 [00:01<00:03]\n", 8),
        Some(("Étape 2 sur 8".into(), Some(2)))
    );
    assert_eq!(
        progress("100%|####| 8/8 [00:04<00:00]\r\n", 8),
        Some(("Finalisation de l’image…".into(), Some(8)))
    );
    assert_eq!(
        progress("50%|##| 4/8 [x]\nLoading edit encoder", 8),
        Some(("Préparation de l’encodeur d’images…".into(), None))
    );
    assert_eq!(
        progress("50%|##| 4/9 [x]\nLoading tokenizer…", 8),
        Some(("Chargement de l’encodeur de texte et du VAE…".into(), None))
    );
    assert_eq!(progress("50%|##| 4/9 [x]", 8), None, "another bar's total");
    assert_eq!(progress("50%|##| 9/8 [x]", 8), None);
    assert_eq!(progress("1000%|##| 4/8 [x]", 8), None);
    assert_eq!(
        progress("50%|##| 4/8", 8),
        None,
        "the bar needs its trailing space"
    );
    assert_eq!(progress("", 8), None);
}

/// `ImageModelDownload` with an injected transfer: resume, damage, cancel, repair, refusal.
#[test]
fn installs_resume_and_verify() {
    let t = Temp::new("install");
    let catalog = fixtures(&t.0, "https://fixture.invalid");
    let package = catalog.packages[&Variant::Turbo].clone();
    let destination = catalog.destination(Variant::Turbo);
    let remote = t.0.join("fixture-remote/turbo");
    let calls = std::sync::Mutex::new(Vec::<String>::new());
    let cancel = AtomicBool::new(false);
    let copy = |f: &File, target: &Path, report: &dyn Fn(i64)| -> Result<(), Stop> {
        calls.lock().unwrap().push(f.name.clone());
        std::fs::copy(remote.join(&f.name), target).map_err(|e| Stop::Failed(e.to_string()))?;
        report(f.size);
        Ok(())
    };
    let progress = std::sync::Mutex::new(Vec::new());
    let report = |c: i64, total: i64| progress.lock().unwrap().push((c, total));

    // Cancelled during the second file: the first waits in the staging folder.
    let first_then_cancel = |f: &File, target: &Path, r: &dyn Fn(i64)| {
        if f.name == package.files[1].name {
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            return Err(Stop::Cancelled);
        }
        copy(f, target, r)
    };
    assert_eq!(
        install(
            &package.files,
            &destination,
            &report,
            &cancel,
            &first_then_cancel
        ),
        Err(Stop::Cancelled)
    );
    assert!(
        !destination.exists()
            && staging_directory(&destination)
                .join(&package.files[0].name)
                .is_file()
    );
    assert!(catalog.has_partial_download(Variant::Turbo, &AtomicBool::new(false)));
    cancel.store(false, std::sync::atomic::Ordering::Relaxed);
    calls.lock().unwrap().clear();
    install(&package.files, &destination, &report, &cancel, &copy).unwrap();
    assert_eq!(
        *calls.lock().unwrap(),
        [package.files[1].name.clone()],
        "only the missing file is fetched again"
    );
    assert!(package.is_installed(&destination) && !staging_directory(&destination).exists());
    let total = package.total_bytes();
    assert_eq!(progress.lock().unwrap().last(), Some(&(total, total)));
    assert_eq!(
        catalog.installed_directory(Variant::Turbo, None),
        Some(destination.clone())
    );

    // A damaged shard is repaired in place.
    std::fs::write(
        destination.join("weights.safetensors"),
        b"turbo-weights.safetensorX",
    )
    .unwrap();
    calls.lock().unwrap().clear();
    install(&package.files, &destination, &report, &cancel, &copy).unwrap();
    assert_eq!(*calls.lock().unwrap(), ["weights.safetensors"]);
    assert!(package.is_installed(&destination));

    // A transfer that returns the wrong bytes publishes nothing.
    let other = catalog.destination(Variant::Base);
    let base = catalog.packages[&Variant::Base].clone();
    let damaged = |_: &File, target: &Path, _: &dyn Fn(i64)| {
        std::fs::write(target, b"nope").unwrap();
        Ok(())
    };
    assert_eq!(
        install(&base.files, &other, &report, &cancel, &damaged),
        Err(Stop::Failed(
            "Le fichier manifest.json est incomplet ou endommagé.".into()
        ))
    );
    assert!(!other.exists() && !staging_directory(&other).join(".incoming").exists());

    // An unexpected file in the staging folder stops the publication.
    let stage = staging_directory(&other);
    std::fs::create_dir_all(&stage).unwrap();
    std::fs::write(stage.join("stray.bin"), b"?").unwrap();
    let base_remote = t.0.join("fixture-remote/base");
    let copy_base = |f: &File, target: &Path, _: &dyn Fn(i64)| {
        std::fs::copy(base_remote.join(&f.name), target)
            .map(|_| ())
            .map_err(|e| Stop::Failed(e.to_string()))
    };
    assert_eq!(
        install(&base.files, &other, &report, &cancel, &copy_base),
        Err(Stop::Failed(
            "Le dossier de reprise contient des fichiers inattendus.".into()
        ))
    );
    std::fs::remove_file(stage.join("stray.bin")).unwrap();
    install(&base.files, &other, &report, &cancel, &copy_base).unwrap();
    assert!(base.is_installed(&other));

    // The catalog's own checks come first.
    let mut bad = base.files.clone();
    bad[0].url = "http://fixture.invalid/manifest.json".into();
    assert_eq!(
        install(&bad, &t.0.join("x"), &report, &cancel, &copy_base),
        Err(Stop::Failed("Catalogue de téléchargement invalide.".into()))
    );
    let mut twice = base.files.clone();
    twice[1].name = "MANIFEST.json".into();
    assert_eq!(
        install(&twice, &t.0.join("x"), &report, &cancel, &copy_base),
        Err(Stop::Failed("Catalogue de téléchargement invalide.".into())),
        "names differing by case collide"
    );

    // A transfer that completes after Cancel is not kept.
    let fresh = t.0.join("fresh/Qwen");
    let late = |f: &File, target: &Path, r: &dyn Fn(i64)| {
        let out = copy_base(f, target, r);
        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        out
    };
    assert_eq!(
        install(&base.files, &fresh, &report, &cancel, &late),
        Err(Stop::Cancelled)
    );
    cancel.store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(!fresh.exists() && !staging_directory(&fresh).join(&base.files[0].name).exists());
    assert!(!t.0.join("x").exists());
}

/// A local HTTPS server (self-signed, trusted through `--cacert`) serving `root`.
pub(crate) struct Server {
    child: std::process::Child,
    pub port: u16,
    pub ca: PathBuf,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub(crate) fn https(root: &Path, work: &Path) -> Server {
    let (cert, key) = (work.join("c.pem"), work.join("k.pem"));
    let ok = std::process::Command::new("/usr/bin/openssl")
        .args([
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
        ])
        .arg(&key)
        .arg("-out")
        .arg(&cert)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .unwrap();
    assert!(ok.success());
    let script = work.join("server.py");
    std::fs::write(&script, "import functools, http.server, ssl, sys\nroot, cert, key = sys.argv[1:4]\n\
        h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)\n\
        s = http.server.ThreadingHTTPServer(('127.0.0.1', 0), h)\n\
        c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); c.load_cert_chain(cert, key)\n\
        s.socket = c.wrap_socket(s.socket, server_side=True)\nprint(s.server_address[1], flush=True)\ns.serve_forever()\n").unwrap();
    let mut child = std::process::Command::new("/usr/bin/python3")
        .arg("-I")
        .arg(&script)
        .arg(root)
        .arg(&cert)
        .arg(&key)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut line = String::new();
    std::io::BufRead::read_line(
        &mut std::io::BufReader::new(child.stdout.take().unwrap()),
        &mut line,
    )
    .unwrap();
    Server {
        child,
        port: line.trim().parse().expect("the server's port"),
        ca: cert,
    }
}

#[test]
fn the_page_downloads_over_https_and_looks_models_up() {
    let t = Temp::new("download");
    let work = Temp::new("download-server");
    let server = https(&t.0.join("fixture-remote"), &work.0);
    let catalog = fixtures(&t.0, &format!("https://127.0.0.1:{}", server.port));
    let (mut s, _domain) = state(&t.0, catalog.clone());
    s.image.ca = Some(server.ca.clone());
    s.page = crate::Page::Image;
    s.image_follow_page();
    pump(&mut s, |s| s.image.availability != Availability::Checking);
    let total = catalog.packages[&Variant::Turbo].total_bytes();
    assert_eq!(s.image.availability, Availability::Missing(total));
    s.image_download();
    assert!(s.image.is_downloading());
    pump(&mut s, |s| !s.image.is_downloading());
    let destination = catalog.destination(Variant::Turbo);
    assert_eq!(
        s.image.availability,
        Availability::Installed(destination.clone())
    );
    assert!(catalog.packages[&Variant::Turbo].is_installed(&destination));

    // A file the server does not have: the download fails and keeps its size.
    s.image_select_variant(Variant::Base);
    s.image_follow_page();
    pump(&mut s, |s| s.image.availability != Availability::Checking);
    std::fs::remove_file(t.0.join("fixture-remote/base/weights.safetensors")).unwrap();
    s.image_download();
    pump(&mut s, |s| !s.image.is_downloading());
    let base_total = catalog.packages[&Variant::Base].total_bytes();
    // The server's error page is longer than the file: cancelled, as the app's delegate does.
    assert_eq!(
        s.image.availability,
        Availability::Failed("Le téléchargement a été annulé.".into(), base_total)
    );
    assert!(
        catalog.has_partial_download(Variant::Base, &AtomicBool::new(false)),
        "the manifest waits in the staging folder"
    );
    s.image.availability = Availability::Missing(0);
    s.image_refresh_model();
    pump(&mut s, |s| s.image.availability != Availability::Missing(0));
    assert_eq!(
        s.image.availability,
        Availability::Paused(base_total),
        "an interrupted download resumes"
    );

    // A shorter error page is a bad response; a transfer can be cancelled.
    let missing = File {
        name: "missing".into(),
        url: format!("https://127.0.0.1:{}/missing", server.port),
        size: 1_000_000,
        sha256: "0".repeat(64),
    };
    let curl = crate::image_store::Curl {
        cancel: Arc::new(AtomicBool::new(false)),
        ca: Some(server.ca.clone()),
    };
    assert_eq!(
        curl.fetch(&missing, &work.0.join("missing"), &|_| {}),
        Err(Stop::Failed("Réponse du serveur invalide.".into()))
    );
    let untrusted = crate::image_store::Curl {
        cancel: Arc::new(AtomicBool::new(false)),
        ca: None,
    };
    let manifest = &catalog.packages[&Variant::Turbo].files[0];
    assert!(
        matches!(untrusted.fetch(manifest, &work.0.join("u"), &|_| {}), Err(Stop::Failed(m)) if m.contains("certificate")),
        "an untrusted certificate is refused"
    );
    curl.cancel
        .store(true, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        curl.fetch(manifest, &work.0.join("c"), &|_| {}),
        Err(Stop::Cancelled)
    );

    // A chosen folder: the snapshot root or Turbo's `4bit`.
    s.image_select_variant(Variant::Turbo);
    s.image.availability = Availability::Missing(total);
    let snapshot = t.0.join("snapshot");
    publish(&t.0, &catalog, Variant::Turbo, &snapshot.join("4bit"));
    s.image_select_folder(snapshot.clone());
    pump(
        &mut s,
        |s| matches!(&s.image.availability, Availability::Installed(p) if p.ends_with("4bit")),
    );
    assert_eq!(
        s.defaults.as_ref().unwrap().string(key::TURBO_FOLDER),
        Some(snapshot.join("4bit").display().to_string())
    );
    s.image_select_folder(t.0.join("empty"));
    pump(&mut s, |s| s.image.folder_error.is_some());
    assert_eq!(
        s.image.folder_error.as_deref(),
        Some("Choisis le dossier complet de la version sélectionnée.")
    );
    drop(server);
}

/// The history scan, progress parser and edit reference against the app's own, compiled
/// from its sources: `MLXL3_IMAGE_ORACLE=<folder>` holding `data/cases`, `data/progress.jsonl`,
/// `data/refs` and the Swift outputs `swift-records.jsonl`, `swift-progress.jsonl`, `swift-refs.jsonl`.
#[test]
#[ignore = "needs the Swift image oracle's output"]
fn swift_oracle() {
    use serde_json::{Value, json};
    let root = PathBuf::from(std::env::var("MLXL3_IMAGE_ORACLE").expect("set MLXL3_IMAGE_ORACLE"));
    let mut failures = Vec::new();
    let (mut records, mut with_settings) = (0, 0);
    for line in std::fs::read_to_string(root.join("swift-records.jsonl"))
        .unwrap()
        .lines()
    {
        let want: Value = serde_json::from_str(line).unwrap();
        let dir = want["dir"].as_str().unwrap();
        let got =
            match History::new(root.join("data/cases").join(dir)).records(&HashSet::new(), None) {
                Ok(rs) => rs,
                Err(e) => {
                    failures.push(format!("{dir}: rust error {e}"));
                    continue;
                }
            };
        let rows = want["records"].as_array().unwrap();
        if rows.len() != got.len() {
            failures.push(format!(
                "{dir}: {} records, swift {}",
                got.len(),
                rows.len()
            ));
            continue;
        }
        for (r, w) in got.iter().zip(rows) {
            records += 1;
            if r.prompt.is_some() {
                with_settings += 1
            }
            let bits: u64 = w[1].as_str().unwrap().parse().unwrap();
            // A date without settings is the file's, read through two APIs: equal to the microsecond.
            let date_ok = if r.prompt.is_some() {
                r.created_at.to_bits() == bits
            } else {
                (r.created_at - f64::from_bits(bits)).abs() < 1e-6
            };
            let mine = json!([
                r.name(),
                w[1],
                r.prompt,
                r.model_name,
                r.variant.map(|v| v.raw()),
                r.width,
                r.height,
                r.steps,
                r.seed,
                r.is_edit
            ]);
            let mut m = mine.clone();
            m[1] = w[1].clone();
            if !date_ok || m != *w {
                failures.push(format!(
                    "{dir}: rust {mine} ({}) swift {w}",
                    r.created_at.to_bits()
                ))
            }
        }
    }
    let mut steps = 0;
    let cases = std::fs::read_to_string(root.join("data/progress.jsonl")).unwrap();
    for (case, want) in cases.lines().zip(
        std::fs::read_to_string(root.join("swift-progress.jsonl"))
            .unwrap()
            .lines(),
    ) {
        let c: Value = serde_json::from_str(case).unwrap();
        let p = progress(c["log"].as_str().unwrap(), c["steps"].as_i64().unwrap());
        let got = json!([p.as_ref().map(|p| &p.0), p.as_ref().and_then(|p| p.1)]);
        let want: Value = serde_json::from_str(want).unwrap();
        if got != want {
            failures.push(format!("progress {c}: rust {got} swift {want}"))
        }
        steps += 1;
    }
    let mut refs = 0;
    for want in std::fs::read_to_string(root.join("swift-refs.jsonl"))
        .unwrap()
        .lines()
    {
        let want: Value = serde_json::from_str(want).unwrap();
        let name = want[0].as_str().unwrap();
        let got = match Reference::load(&root.join("data/refs").join(name)) {
            Ok(r) => json!([name, r.name, crate::macos::sha256_hex(&r.png)]),
            Err(e) => json!([name, e]),
        };
        if got != want {
            failures.push(format!("reference: rust {got} swift {want}"))
        }
        refs += 1;
    }
    eprintln!(
        "image oracle: {records} records ({with_settings} with settings), {steps} logs, {refs} references, {} differences",
        failures.len()
    );
    for f in failures.iter().take(15) {
        eprintln!("{f}")
    }
    assert!(failures.is_empty());
}

/// A real Turbo render through the production path (`uv`, the repository's `render.py`, the GPU):
/// `MLXL3_IMAGE_REAL=<Turbo folder> MLXL3_IMAGE_REAL_OUT=<copy.png> cargo test real_turbo_render -- --ignored --nocapture`.
/// History, usage and defaults are temporary; only uv's own cache is shared with the app.
#[test]
#[ignore]
fn real_turbo_render() {
    let model = PathBuf::from(std::env::var("MLXL3_IMAGE_REAL").expect("MLXL3_IMAGE_REAL"));
    let t = Temp::new("real");
    let (mut s, _domain) = state(&t.0, Catalog::bundled());
    s.image.worker = None;
    s.image.variant = Variant::Turbo;
    autosave(&s, true);
    let started = Instant::now();
    s.image_start(
        model.clone(),
        "A blue ceramic teapot on a linen tablecloth, soft morning light".into(),
        Size::square(512),
        8,
        1234,
        true,
    );
    assert!(s.image.running);
    let mut statuses: Vec<String> = Vec::new();
    while s.image.running {
        assert!(
            started.elapsed() < Duration::from_secs(3600),
            "timed out: {:?}",
            s.image.status
        );
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        if statuses.last() != Some(&s.image.status) && !s.image.status.is_empty() {
            eprintln!(
                "[{:>6.1}s] {}",
                started.elapsed().as_secs_f64(),
                s.image.status
            );
            statuses.push(s.image.status.clone());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    eprintln!(
        "[{:>6.1}s] done, error: {:?}",
        started.elapsed().as_secs_f64(),
        s.image.error
    );
    assert_eq!(s.image.error, None);
    assert!(
        statuses.iter().any(|t| t.contains("8")),
        "a step count was shown: {statuses:?}"
    );
    let records = History::new(s.image.history_directory.clone())
        .records(&Default::default(), None)
        .unwrap();
    assert_eq!(records.len(), 1);
    let r = &records[0];
    assert_eq!(
        (r.width, r.height, r.steps, r.seed),
        (512, 512, Some(8), Some(1234))
    );
    let bytes = std::fs::read(&r.file).unwrap();
    let (w, h, rgba) =
        crate::macos::imageio::thumbnail_rgba(None, Some(&bytes), 512).expect("the PNG decodes");
    assert_eq!((w, h, rgba.len()), (512, 512, 512 * 512 * 4));
    let mean = rgba
        .chunks(4)
        .map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64)
        .sum::<u64>() as f64
        / (512.0 * 512.0 * 3.0);
    let distinct = rgba
        .chunks(4)
        .map(|p| (p[0] >> 4, p[1] >> 4, p[2] >> 4))
        .collect::<std::collections::HashSet<_>>()
        .len();
    eprintln!(
        "mean {mean:.1}, {distinct} distinct colours (4-bit), {} bytes",
        bytes.len()
    );
    assert!(
        mean > 5.0 && mean < 250.0 && distinct > 50,
        "not a blank or uniform image"
    );
    assert_eq!(
        Usage::new(s.image.history_directory.clone())
            .rows()
            .unwrap()
            .len(),
        1
    );
    if let Ok(out) = std::env::var("MLXL3_IMAGE_REAL_OUT") {
        std::fs::copy(&r.file, out).unwrap();
    }
}
