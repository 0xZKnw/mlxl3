use std::collections::HashMap;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;

use super::*;
use crate::engine_store::{self as es, EngineError};

fn sha(bytes: &[u8]) -> String {
    crate::macos::sha256_hex(bytes)
}

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn temp(tag: &str) -> Dir {
    let d = std::env::temp_dir().join(format!("mlxl3-rune-{tag}-{}", crate::macos::uuid()));
    std::fs::create_dir_all(&d).unwrap();
    Dir(d)
}

// MARK: versions and release selection

#[test]
fn versions_and_engine_identities_order_as_the_app() {
    let v = |s: &str| Version::parse(s);
    assert_eq!(v("1.0"), v("1"));
    assert_eq!(v(" v2.5.20\n"), Some(Version(vec![2, 5, 20])));
    assert!(
        v("V1.2.3").is_some()
            && v("1.2.3.4").is_none()
            && v("01.2").is_none()
            && v("1..2").is_none()
            && v("").is_none()
            && v("1.2.x").is_none()
    );
    assert!(v("2.5.20") > v("2.5.9") && v("2.10") > v("2.9.9") && v("1.0.0") == v("1"));
    assert!(v("99999999999999999999").is_none(), "Int overflow");
    let e = |s: &str| EngineIdentity::parse(s).unwrap();
    assert!(
        EngineIdentity::parse("1.2").is_none()
            && EngineIdentity::parse("1.2.3-beta.0").is_none()
            && EngineIdentity::parse("1.2.3-beta.01").is_none()
    );
    assert!(
        EngineIdentity::parse("1.2.3-beta.2-legacy").is_none()
            && EngineIdentity::parse("v1.2.3").is_none()
            && EngineIdentity::parse("1.2.3-beta.").is_none()
    );
    assert_eq!(e("engine-v1.2.3-beta.4").raw, "1.2.3-beta.4");
    assert!(
        e("1.2.3-beta.1") < e("1.2.3-beta.2")
            && e("1.2.3-beta.9") < e("1.2.3")
            && e("1.2.3") < e("1.2.4-beta.1")
    );
    // Legacy: newer than a beta of its base, older than its stable.
    assert!(e("1.2.3-beta.5") < e("1.2.3-legacy") && e("1.2.3-legacy") < e("1.2.3"));
    assert!(
        e("1.2.3-legacy").partial_cmp(&e("1.2.3-legacy")) == Some(std::cmp::Ordering::Equal)
            && e("1.2.3") == e("engine-v1.2.3")
    );
}

const DIGEST: &str = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn asset(tag: &str, name: &str, digest: Option<&str>) -> serde_json::Value {
    json!({"name": name, "browser_download_url": format!("https://github.com/0xZKnw/trellis/releases/download/{tag}/{name}"), "size": 1000, "digest": digest})
}
fn release(tag: &str, prerelease: bool, assets: Vec<serde_json::Value>) -> serde_json::Value {
    json!({"tag_name": tag, "name": format!("Trellis {tag}"), "body": "notes", "html_url": format!("https://github.com/0xZKnw/trellis/releases/tag/{tag}"),
        "draft": false, "prerelease": prerelease, "assets": assets})
}
fn app(tag: &str, build: i64, prerelease: bool) -> serde_json::Value {
    release(
        tag,
        prerelease,
        vec![asset(
            tag,
            &format!("MLXL3-Desktop-{tag}-b{build}-Apple-Silicon.dmg"),
            Some(DIGEST),
        )],
    )
}

#[test]
fn trellis_stable_replaces_the_beta_and_requires_the_renamed_repository() {
    let stable = app("v3.0.0", 136, false);
    let list = json!([app("v3.0.0-beta.16", 135, true), stable]);
    for beta in [true, false] {
        let picked = select_release(&serde_json::to_vec(&list).unwrap(), Channel::App, beta)
            .unwrap()
            .unwrap();
        assert_eq!(picked.tag, "v3.0.0");
    }
    for path in ["/html_url", "/assets/0/browser_download_url"] {
        let mut stale = stable.clone();
        let url = stale.pointer_mut(path).unwrap();
        *url = json!(url.as_str().unwrap().replace("/trellis/", "/mlxl3/"));
        assert!(
            select_release(&serde_json::to_vec(&stale).unwrap(), Channel::App, false)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn the_newest_trusted_release_of_each_channel_is_chosen() {
    let list = json!([
        app("v2.5.19", 7, false),
        app("v2.5.20", 3, false),
        app("v2.5.21-beta.1", 1, true),
        app("v2.5.22", 1, true),
        release(
            "engine-v1.4.0",
            false,
            vec![asset(
                "engine-v1.4.0",
                "MLXL3-Engine-v1.4.0-arm64.tar.gz",
                Some(DIGEST)
            )]
        ),
        release(
            "engine-v1.5.0-beta.2",
            true,
            vec![asset(
                "engine-v1.5.0-beta.2",
                "MLXL3-Engine-v1.5.0-beta.2-arm64.tar.gz",
                Some(DIGEST)
            )]
        ),
    ]);
    let data = serde_json::to_vec(&list).unwrap();
    let stable = select_release(&data, Channel::App, false).unwrap().unwrap();
    assert_eq!(
        (
            stable.version.as_str(),
            stable.build(),
            stable.title.as_str()
        ),
        ("2.5.20", 3, "Trellis v2.5.20")
    );
    assert_eq!(
        select_release(&data, Channel::App, true)
            .unwrap()
            .unwrap()
            .tag,
        "v2.5.21-beta.1",
        "a prerelease without -beta. is never offered"
    );
    assert_eq!(
        select_release(&data, Channel::Engine, false)
            .unwrap()
            .unwrap()
            .tag,
        "engine-v1.4.0"
    );
    assert_eq!(
        select_release(&data, Channel::Engine, true)
            .unwrap()
            .unwrap()
            .tag,
        "engine-v1.5.0-beta.2"
    );
    // A single object (`/releases/latest`), and a build number that decides between equal versions.
    let one = serde_json::to_vec(&app("v2.5.20", 4, false)).unwrap();
    assert_eq!(
        select_release(&one, Channel::App, false)
            .unwrap()
            .unwrap()
            .build(),
        4
    );
    let two = serde_json::to_vec(&json!([
        app("v2.5.20", 9, false),
        app("v2.5.20", 10, false)
    ]))
    .unwrap();
    assert_eq!(
        select_release(&two, Channel::App, false)
            .unwrap()
            .unwrap()
            .build(),
        10
    );
    // Equal releases: the first one listed, as `max(by:)` keeps it.
    let (mut a, mut b) = (app("v2.5.20", 9, false), app("v2.5.20", 9, false));
    a["name"] = json!("first");
    b["name"] = json!("second");
    let tie = serde_json::to_vec(&json!([a, b])).unwrap();
    assert_eq!(
        select_release(&tie, Channel::App, false)
            .unwrap()
            .unwrap()
            .title,
        "first"
    );
    assert_eq!(
        select_release(b"not json", Channel::App, false),
        Err(Error::Decoding)
    );
    assert_eq!(select_release(b"[]", Channel::App, false), Ok(None));
}

#[test]
fn drafts_untrusted_links_and_bad_assets_are_skipped() {
    let tag = "v3.0.0";
    let mut draft = app(tag, 1, false);
    draft["draft"] = json!(true);
    let mut page = app(tag, 1, false);
    page["html_url"] = json!("https://github.com.evil/0xZKnw/trellis/releases/tag/v3.0.0");
    let mut other = app(tag, 1, false);
    other["assets"][0]["browser_download_url"] = json!(
        "https://github.com/someone/mlxl3/releases/download/v3.0.0/MLXL3-Desktop-v3.0.0-b1-Apple-Silicon.dmg"
    );
    let no_digest = release(
        tag,
        false,
        vec![asset(
            tag,
            "MLXL3-Desktop-v3.0.0-b1-Apple-Silicon.dmg",
            None,
        )],
    );
    let short = release(
        tag,
        false,
        vec![asset(
            tag,
            "MLXL3-Desktop-v3.0.0-b1-Apple-Silicon.dmg",
            Some("sha256:abc"),
        )],
    );
    let wrong_name = release(
        tag,
        false,
        vec![asset(
            tag,
            "MLXL3-Desktop-v3.0.0-b1-Intel.dmg",
            Some(DIGEST),
        )],
    );
    let mut big = app(tag, 1, false);
    big["assets"][0]["size"] = json!(1_500_000_001i64);
    let mut empty = app(tag, 1, false);
    empty["assets"][0]["size"] = json!(0);
    for (case, r) in [
        ("draft", draft),
        ("page", page),
        ("other repo", other),
        ("no digest", no_digest),
        ("short digest", short),
        ("name", wrong_name),
        ("big", big),
        ("empty", empty),
    ] {
        let data = serde_json::to_vec(&json!([r, app("v2.0.0", 1, false)])).unwrap();
        assert_eq!(
            select_release(&data, Channel::App, false)
                .unwrap()
                .unwrap()
                .version,
            "2.0.0",
            "{case}"
        );
    }
    // A float size that is exactly an integer decodes, as JSONDecoder's Int64 does.
    let mut float = app(tag, 1, false);
    float["assets"][0]["size"] = json!(1000.0);
    assert_eq!(
        select_release(&serde_json::to_vec(&float).unwrap(), Channel::App, false)
            .unwrap()
            .unwrap()
            .asset
            .size,
        1000
    );
}

#[test]
fn only_exact_github_links_are_trusted() {
    let p = "/0xZKnw/trellis/releases/tag/v1.0.0";
    assert!(trusted_url(
        "https://github.com/0xZKnw/trellis/releases/tag/v1.0.0",
        p
    ));
    assert!(
        trusted_url("https://github.com/0xZKnw/trellis/releases/tag/v1.0.0/", p),
        "URL.path drops the trailing slash"
    );
    assert!(
        trusted_url("https://github.com/0xZKnw/trellis/releases/tag/v1%2E0.0", p),
        "URL.path decodes"
    );
    for bad in [
        "http://github.com/0xZKnw/trellis/releases/tag/v1.0.0",
        "https://github.com:443/0xZKnw/trellis/releases/tag/v1.0.0",
        "https://user@github.com/0xZKnw/trellis/releases/tag/v1.0.0",
        "https://github.com/0xZKnw/trellis/releases/tag/v1.0.0?x=1",
        "https://github.com/0xZKnw/trellis/releases/tag/v1.0.0#top",
        "https://www.github.com/0xZKnw/trellis/releases/tag/v1.0.0",
        "https://github.com/0xZKnw/trellis/releases/tag/v1.0.1",
        "github.com/0xZKnw/trellis/releases/tag/v1.0.0",
    ] {
        assert!(!trusted_url(bad, p), "{bad}");
    }
    assert!(
        valid_digest(DIGEST)
            && valid_digest(&DIGEST.to_uppercase().replace("SHA256", "sha256"))
            && !valid_digest(&DIGEST[..70])
            && !valid_digest(&DIGEST.replace("sha256", "sha512"))
    );
}

// MARK: the installer's failure record

#[test]
fn a_failure_record_is_read_once_and_only_for_a_newer_release() {
    assert_eq!(
        InstallFailure::from_record("2.5.20 12 24"),
        Some(InstallFailure {
            version: "2.5.20".into(),
            build: 12,
            code: 24
        })
    );
    for bad in [
        "2.5.20 12 0",
        "2.5.20 12 256",
        "2.5.20 12",
        "2.5.20  12 24",
        "v2.5.20 12 24",
        "2.5.20 -1 24",
        "2.5.20 1234567890 24",
        "2.5.20 12 24 1",
    ] {
        assert_eq!(InstallFailure::from_record(bad), None, "{bad}");
    }
    let f = InstallFailure::from_record("2.5.20 12 22").unwrap();
    assert_eq!(
        f.reason(),
        crate::i18n::l(
            "Trellis ne s’est pas fermé à temps",
            "Trellis did not quit in time"
        )
    );
    assert!(f.message().contains("2.5.20") && f.message().contains("(code 22)"));
    assert_eq!(
        InstallFailure::from_record("1.0.0 1 99").unwrap().reason(),
        crate::i18n::l("erreur inattendue", "unexpected error")
    );
    let d = temp("failure");
    let record = d.0.join("update-failure");
    std::fs::write(&record, "2.5.20 12 24\n").unwrap();
    assert_eq!(
        take_install_failure(&record, "2.5.19", 99).map(|f| f.code),
        Some(24)
    );
    assert!(!record.exists(), "shown once");
    std::fs::write(&record, "2.5.20 12 24\n").unwrap();
    assert_eq!(
        take_install_failure(&record, "2.5.20", 12),
        None,
        "this app already is that release"
    );
    assert!(!record.exists(), "a stale record is removed too");
    std::fs::write(&record, "2.5.20 13 24").unwrap();
    assert!(
        take_install_failure(&record, "2.5.20", 12).is_some(),
        "a newer build of the same version"
    );
    let target = d.0.join("target");
    std::fs::write(&target, "2.5.20 13 24").unwrap();
    std::os::unix::fs::symlink(&target, &record).unwrap();
    assert_eq!(
        take_install_failure(&record, "1.0.0", 0),
        None,
        "never through a link"
    );
    assert!(target.exists());
}

#[test]
fn the_cache_keeps_one_download_of_each_family() {
    let d = temp("cache");
    let names = [
        "MLXL3-Desktop-v2.5.19-b1-Apple-Silicon.dmg",
        "MLXL3-Desktop-v2.5.20-b2-Apple-Silicon.dmg",
        "MLXL3-Engine-v1.4.0-arm64.tar.gz",
        "notes.txt",
    ];
    for n in names {
        std::fs::write(d.0.join(n), n).unwrap()
    }
    std::fs::create_dir(d.0.join("MLXL3-Desktop-v2.5.18-b1-Apple-Silicon.dmg")).unwrap();
    prune_cache(&d.0, &d.0.join(names[1]));
    let mut left: Vec<String> = std::fs::read_dir(&d.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    left.sort();
    assert_eq!(
        left,
        vec![
            "MLXL3-Desktop-v2.5.18-b1-Apple-Silicon.dmg",
            names[1],
            names[2],
            "notes.txt"
        ],
        "a directory is never removed"
    );
}

// MARK: checking and downloading

struct Fake {
    releases: Mutex<Result<Vec<u8>, Error>>,
    files: HashMap<String, Vec<u8>>,
    downloads: AtomicUsize,
    delay: Duration,
}

impl Transport for Fake {
    fn releases(&self, _: &str, _: &str) -> Result<Vec<u8>, Error> {
        self.releases.lock().unwrap().clone()
    }
    fn download(
        &self,
        url: &str,
        target: &Path,
        size: i64,
        cancel: &AtomicBool,
        report: &dyn Fn(i64),
    ) -> Result<(), Error> {
        self.downloads.fetch_add(1, AtomicOrdering::SeqCst);
        std::thread::sleep(self.delay);
        if cancel.load(AtomicOrdering::Relaxed) {
            return Err(Error::Other("cancelled".into()));
        }
        let bytes = self.files.get(url).ok_or(Error::Other("404".into()))?;
        report(bytes.len() as i64 / 2);
        if bytes.len() as i64 > size {
            return Err(Error::Other("too big".into()));
        }
        std::fs::write(target, bytes).unwrap();
        report(bytes.len() as i64);
        Ok(())
    }
}

struct Harness {
    s: State,
    dir: Dir,
    fake: Arc<Fake>,
}

fn url(tag: &str, name: &str) -> String {
    format!("https://github.com/0xZKnw/trellis/releases/download/{tag}/{name}")
}

fn harness(dmg: &[u8], published_digest_of: &[u8], engine: Option<(&str, &[u8])>) -> Harness {
    let dir = temp("updates");
    let dmg_name = "MLXL3-Desktop-v2.5.20-b12-Apple-Silicon.dmg";
    let mut list = vec![
        json!({"tag_name": "v2.5.20", "name": null, "body": "## New\n- faster", "html_url": "https://github.com/0xZKnw/trellis/releases/tag/v2.5.20",
        "draft": false, "prerelease": false, "assets": [{"name": dmg_name, "browser_download_url": url("v2.5.20", dmg_name), "size": dmg.len(), "digest": format!("sha256:{}", sha(published_digest_of))}]}),
    ];
    let mut files = HashMap::from([(url("v2.5.20", dmg_name), dmg.to_vec())]);
    if let Some((tag, bytes)) = engine {
        let name = format!(
            "MLXL3-Engine-{}-arm64.tar.gz",
            tag.trim_start_matches("engine-")
        );
        list.push(json!({"tag_name": tag, "html_url": format!("https://github.com/0xZKnw/trellis/releases/tag/{tag}"), "draft": false, "prerelease": false,
            "assets": [{"name": name, "browser_download_url": url(tag, &name), "size": bytes.len(), "digest": format!("sha256:{}", sha(bytes))}]}));
        files.insert(url(tag, &name), bytes.to_vec());
    }
    let fake = Arc::new(Fake {
        releases: Mutex::new(Ok(serde_json::to_vec(&list).unwrap())),
        files,
        downloads: AtomicUsize::new(0),
        delay: Duration::ZERO,
    });
    let mut s = State::default();
    s.inbox = Some(crate::engine::Inbox::new(Arc::new(|| {})));
    s.updates.paths = Paths {
        cache: dir.0.join("cache"),
        engines: dir.0.join("engines"),
        failure_record: None,
        releases_url: "fake".into(),
        resources: None,
    };
    s.updates.transport = fake.clone();
    s.updates.current_version = "2.5.19".into();
    s.updates.current_build = 10;
    s.updates.app_path = None;
    Harness { s, dir, fake }
}

fn pump(s: &mut State, done: impl Fn(&State) -> bool) {
    let start = Instant::now();
    while !done(s) {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "timed out: {:?} / {:?}",
            s.updates.state,
            s.updates.engine_state
        );
        for e in s.inbox.as_ref().unwrap().drain() {
            s.apply(e)
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn settled(s: &State) -> bool {
    !s.updates.busy()
}

#[test]
fn a_newer_app_is_downloaded_verified_and_ready_and_the_engine_is_up_to_date() {
    let mut h = harness(
        b"dmg-bytes",
        b"dmg-bytes",
        Some(("engine-v1.0.0", b"engine")),
    );
    assert!(!h.s.updates.has_available_update());
    h.s.check_for_updates();
    assert_eq!(
        (h.s.updates.state.clone(), h.s.updates.engine_state.clone()),
        (Phase::Checking, Phase::Checking)
    );
    pump(&mut h.s, settled);
    let u = &h.s.updates;
    let Phase::Ready(release, image) = &u.state else {
        panic!("{:?}", u.state)
    };
    assert_eq!(
        (
            release.tag.as_str(),
            release.build(),
            release.title.as_str()
        ),
        ("v2.5.20", 12, "v2.5.20"),
        "a null name falls back on the tag"
    );
    assert_eq!(std::fs::read(image).unwrap(), b"dmg-bytes");
    assert!(image.starts_with(h.dir.0.join("cache")));
    // The bundled engine of a bare build is the app's version: 1.0.0 is older.
    assert!(
        matches!(u.engine_state, Phase::UpToDate { .. }),
        "{:?}",
        u.engine_state
    );
    assert_eq!(u.engine_version, "2.5.19");
    assert!(u.has_app_update() && u.has_ready_update() && !u.has_engine_update());
    assert_eq!(
        u.progress.as_ref().map(|p| (p.completed, p.verifying)),
        Some((9, true)),
        "the last report is the verification"
    );
    // A second check reuses the verified copy without downloading again.
    h.s.check_for_updates();
    pump(&mut h.s, settled);
    assert!(h.s.updates.state.ready().is_some());
    assert_eq!(h.fake.downloads.load(AtomicOrdering::SeqCst), 1);
}

#[test]
fn a_checksum_mismatch_fails_and_leaves_nothing_in_the_cache() {
    let mut h = harness(b"dmg-bytes", b"other-bytes", None);
    h.s.check_for_updates();
    pump(&mut h.s, settled);
    assert_eq!(
        h.s.updates.state,
        Phase::Failed(Error::IntegrityCheckFailed.message())
    );
    assert!(
        std::fs::read_dir(h.dir.0.join("cache"))
            .unwrap()
            .next()
            .is_none(),
        "the staged download is removed"
    );
    assert_eq!(
        h.s.updates.engine_state,
        Phase::UpToDate {
            checked_at: "12:00".into()
        },
        "no engine release"
    );
}

#[test]
fn a_github_failure_fails_both_and_an_older_app_is_up_to_date() {
    let mut h = harness(b"x", b"x", None);
    *h.fake.releases.lock().unwrap() = Err(Error::ReleaseLookupFailed);
    h.s.check_for_updates();
    pump(&mut h.s, settled);
    let message = Error::ReleaseLookupFailed.message();
    assert_eq!(
        (h.s.updates.state.clone(), h.s.updates.engine_state.clone()),
        (Phase::Failed(message.clone()), Phase::Failed(message))
    );
    let mut h = harness(b"x", b"x", None);
    h.s.updates.current_version = "2.5.20".into();
    h.s.updates.current_build = 12;
    h.s.check_for_updates();
    pump(&mut h.s, settled);
    assert!(
        matches!(h.s.updates.state, Phase::UpToDate { .. })
            && h.s.updates.latest.is_some()
            && !h.s.updates.has_app_update()
    );
    assert_eq!(h.fake.downloads.load(AtomicOrdering::SeqCst), 0);
}

#[test]
fn a_newer_engine_downloads_and_a_channel_switch_drops_what_was_found() {
    let mut h = harness(b"x", b"x", Some(("engine-v3.0.0", b"engine-archive")));
    h.s.updates.current_version = "2.5.20".into();
    h.s.updates.current_build = 12;
    h.s.check_for_updates();
    pump(&mut h.s, settled);
    let Phase::Ready(engine, archive) = h.s.updates.engine_state.clone() else {
        panic!("{:?}", h.s.updates.engine_state)
    };
    assert_eq!(
        (engine.tag.as_str(), std::fs::read(&archive).unwrap()),
        ("engine-v3.0.0", b"engine-archive".to_vec())
    );
    assert!(h.s.updates.has_engine_update() && h.s.updates.has_available_update());
    h.s.set_update_channel(crate::prefs::Channel::Beta);
    let u = &h.s.updates;
    assert!(
        u.state == Phase::Idle
            && u.engine_state == Phase::Idle
            && u.latest.is_none()
            && u.engine_release.is_none()
            && !u.has_available_update()
    );
    assert_eq!(h.s.prefs.channel, crate::prefs::Channel::Beta);
}

#[test]
fn a_stale_check_cannot_overwrite_a_newer_one() {
    let mut h = harness(b"dmg", b"dmg", None);
    h.s.check_for_updates();
    let first = h.s.updates.op;
    h.s.set_update_channel(crate::prefs::Channel::Beta);
    assert!(!h.s.updates.cancel.load(AtomicOrdering::Relaxed) && h.s.updates.op == first + 1);
    // Whatever the first thread still reports belongs to an operation that no longer exists.
    h.s.update_receive(Msg::App {
        op: first,
        phase: Phase::Failed("late".into()),
        latest: None,
    });
    h.s.update_receive(Msg::Progress {
        op: first,
        engine: false,
        progress: Progress {
            completed: 1,
            total: 2,
            verifying: false,
            rate: None,
        },
    });
    assert_eq!(
        (h.s.updates.state.clone(), h.s.updates.progress.clone()),
        (Phase::Idle, None)
    );
}

#[test]
fn progress_counts_only_while_downloading_and_a_verified_copy_is_not_reset() {
    let mut h = harness(b"x", b"x", None);
    let r = select_release(
        &h.fake.releases.lock().unwrap().clone().unwrap(),
        Channel::App,
        false,
    )
    .unwrap()
    .unwrap();
    let op = h.s.updates.op;
    let p = |completed, verifying| Progress {
        completed,
        total: 10,
        verifying,
        rate: None,
    };
    h.s.update_receive(Msg::Progress {
        op,
        engine: false,
        progress: p(1, false),
    });
    assert_eq!(h.s.updates.progress, None, "not downloading");
    h.s.updates.state = Phase::Downloading(r);
    h.s.update_receive(Msg::Progress {
        op,
        engine: false,
        progress: p(0, true),
    });
    h.s.update_receive(Msg::Progress {
        op,
        engine: false,
        progress: p(5, false),
    });
    assert_eq!(
        h.s.updates.progress,
        Some(p(0, true)),
        "the cache check is not replaced by a fresh download's bytes"
    );
    h.s.update_receive(Msg::Progress {
        op,
        engine: false,
        progress: p(0, false),
    });
    h.s.update_receive(Msg::Progress {
        op,
        engine: false,
        progress: p(5, false),
    });
    assert_eq!(h.s.updates.progress, Some(p(5, false)));
}

#[test]
fn installing_needs_an_app_bundle_and_waits_for_the_generation() {
    let mut h = harness(b"dmg-bytes", b"dmg-bytes", None);
    h.s.check_for_updates();
    pump(&mut h.s, settled);
    assert!(h.s.updates.state.ready().is_some());
    h.s.active = Some(crate::Active {
        request_id: "r".into(),
        conversation: "c".into(),
        message: "m".into(),
        started: 0.0,
    });
    assert!(!h.s.can_install_update());
    h.s.install_update();
    assert!(
        h.s.updates.state.ready().is_some(),
        "nothing starts during a generation"
    );
    h.s.active = None;
    h.s.install_update();
    assert!(
        h.s.updates.installing(),
        "a second click must not start another installer"
    );
    pump(&mut h.s, |s| matches!(s.updates.state, Phase::Failed(_)));
    assert_eq!(
        h.s.updates.state,
        Phase::Failed(Error::NotRunningFromApp.message())
    );
    assert!(!h.s.updates.restart_requested);
    // An app that is not a bundle refuses before anything is mounted.
    let image = h.dir.0.join("x.dmg");
    std::fs::write(&image, b"dmg-bytes").unwrap();
    let r = h.s.updates.latest.clone().unwrap();
    assert_eq!(
        stage_installer(&image, &h.dir.0.join("MLXL3"), "2.5.19", 10, &r),
        Err(Error::NotRunningFromApp)
    );
    let readonly = h.dir.0.join("ro");
    std::fs::create_dir(&readonly).unwrap();
    std::fs::set_permissions(
        &readonly,
        std::os::unix::fs::PermissionsExt::from_mode(0o555),
    )
    .unwrap();
    assert_eq!(
        stage_installer(
            &image,
            &readonly.join("MLXL3 Desktop.app"),
            "2.5.19",
            10,
            &r
        ),
        Err(Error::ApplicationNotWritable)
    );
    std::fs::set_permissions(
        &readonly,
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .unwrap();
    std::fs::write(&image, b"tampered").unwrap();
    assert_eq!(
        stage_installer(&image, &h.dir.0.join("MLXL3 Desktop.app"), "2.5.19", 10, &r),
        Err(Error::IntegrityCheckFailed)
    );
}

#[test]
fn the_installer_script_is_the_apps_and_parses() {
    let swift = include_str!("../../MLXL3Studio/Sources/MLXL3Studio/UpdateManager.swift");
    assert!(swift.contains(INSTALLER_SCRIPT));
    assert!(INSTALLER_SCRIPT.starts_with("#!/bin/zsh\nset -u\n"));
    assert!(
        INSTALLER_SCRIPT.find("replacing=1").unwrap()
            < INSTALLER_SCRIPT
                .find(r#"/bin/mv "$destination_app" "$backup_app""#)
                .unwrap()
    );
    assert!(
        INSTALLER_SCRIPT.contains("Contents/MacOS/MLXL3Studio"),
        "the bundle executable keeps the SwiftUI name"
    );
    let d = temp("script");
    let path = d.0.join("install.zsh");
    std::fs::write(&path, INSTALLER_SCRIPT).unwrap();
    run_process("/bin/zsh", &["-n", &path.to_string_lossy()], 1 << 20, 10.0).unwrap();
}

#[test]
fn helper_processes_are_bounded_and_report_their_error() {
    assert_eq!(
        run_process("/bin/echo", &["a b", "$HOME"], 1 << 20, 5.0).unwrap(),
        b"a b $HOME\n",
        "arguments are not re-parsed"
    );
    assert_eq!(
        run_process("/bin/sh", &["-c", "echo nope >&2; exit 3"], 1 << 20, 5.0),
        Err("nope".into())
    );
    assert_eq!(
        run_process("/bin/sleep", &["5"], 1 << 20, 0.2),
        Err("Update helper timed out".into())
    );
    assert!(
        run_process("/bin/sh", &["-c", "head -c 4096 /dev/zero"], 512, 5.0).is_err(),
        "output past the limit"
    );
}

// MARK: managed engines (`EngineRuntimeStore`)

fn manifest(version: &str, files: &[(&str, &[u8])]) -> Vec<u8> {
    let records: serde_json::Map<String, serde_json::Value> = files
        .iter()
        .map(|(n, b)| (n.to_string(), json!({"size": b.len(), "sha256": sha(b)})))
        .collect();
    serde_json::to_vec(&json!({"schema": 1, "version": version, "release_tag": format!("engine-v{version}"), "bridge_protocol": 1, "architecture": "arm64",
        "minimum_macos": "13.0", "minimum_app_version": "1.2.0", "files": records})).unwrap()
}

fn engine_files(version: &str) -> Vec<(&'static str, Vec<u8>)> {
    let script = format!(
        "#!/bin/sh\necho '{{\"backend\":\"mlx\",\"bridge_protocol\":1,\"version\":\"{version}\",\"mlx_enabled\":true}}'\n"
    );
    vec![
        ("mlxl3", script.into_bytes()),
        ("libmlx.dylib", b"mlx".to_vec()),
        ("libjaccl.dylib", b"jaccl".to_vec()),
        ("mlx.metallib", b"metal".to_vec()),
    ]
}

/// An engine folder as an install leaves it; returns the pointer that names it.
fn install_engine(root: &Path, version: &str, archive: &str) -> es::Pointer {
    let files = engine_files(version);
    let refs: Vec<(&str, &[u8])> = files.iter().map(|(n, b)| (*n, b.as_slice())).collect();
    let m = manifest(version, &refs);
    let pointer = es::Pointer {
        version: version.into(),
        release_tag: Some(format!("engine-v{version}")),
        archive_sha256: Some(archive.into()),
        manifest_sha256: Some(sha(&m)),
    };
    let dir = root.join(pointer.directory_name());
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("engine.json"), &m).unwrap();
    for (n, b) in &files {
        std::fs::write(dir.join(n), b).unwrap()
    }
    std::fs::set_permissions(
        dir.join("mlxl3"),
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .unwrap();
    pointer
}

fn point(root: &Path, p: &es::Pointer) {
    std::fs::write(
        root.join("current.json"),
        serde_json::to_string(p).unwrap().replace('/', "\\/"),
    )
    .unwrap()
}

const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

#[test]
fn a_verified_newer_engine_is_used_and_any_doubt_falls_back_on_the_bundle() {
    let d = temp("engines");
    let root = &d.0;
    assert_eq!(es::resolve("2.5.20", root, "1.2.0"), None, "no pointer");
    let p = install_engine(root, "1.3.0", A);
    point(root, &p);
    let exe = root.join(p.directory_name()).join("mlxl3");
    assert_eq!(
        es::resolve("2.5.20", root, "1.2.0").as_deref(),
        Some(exe.as_path())
    );
    assert_eq!(es::installed_version("2.5.20", root, "1.2.0"), "1.3.0");
    assert_eq!(
        es::resolve("2.5.20", root, "1.3.0"),
        None,
        "not newer than the bundle"
    );
    assert_eq!(
        es::resolve("2.5.20", root, "1.3.0-beta.4").as_deref(),
        Some(exe.as_path()),
        "a stable beats a beta of its base"
    );
    assert_eq!(
        es::resolve("1.1.0", root, "1.2.0"),
        None,
        "the app is older than the engine's minimum"
    );
    assert_eq!(
        es::installed_version("2.5.20", root, "1.3.0"),
        "1.3.0",
        "the bundle's own identity"
    );
    // Tampered bytes, a disabled engine, a runtime that does not say what the manifest says.
    let lib = root.join(p.directory_name()).join("libmlx.dylib");
    std::fs::write(&lib, b"MLX").unwrap();
    assert_eq!(es::resolve("2.5.20", root, "1.2.0"), None, "integrity");
    std::fs::write(&lib, b"mlx").unwrap();
    assert!(
        !es::reject(&root.join("elsewhere/mlxl3"), root),
        "an executable that is not the managed one disables nothing"
    );
    assert!(!root.join(p.directory_name()).join("disabled").exists());
    assert!(
        es::reject(&exe, root),
        "the failing managed engine is disabled"
    );
    assert_eq!(es::resolve("2.5.20", root, "1.2.0"), None);
    assert!(!es::reject(&exe, root), "nothing left to disable");
    std::fs::remove_file(root.join(p.directory_name()).join("disabled")).unwrap();
    std::fs::write(&exe, "#!/bin/sh\necho '{\"backend\":\"mlx\",\"bridge_protocol\":1,\"version\":\"9.9.9\",\"mlx_enabled\":true}'\n").unwrap();
    assert_eq!(
        es::resolve("2.5.20", root, "1.2.0"),
        None,
        "runtime-info must match (and the hash too)"
    );
    // A pointer with a release tag that does not match its version is refused outright.
    let mut wrong = p.clone();
    wrong.release_tag = Some("engine-v1.3.1".into());
    point(root, &wrong);
    assert_eq!(
        es::read_pointer(&root.join("current.json")),
        Err(EngineError::Incompatible)
    );
}

#[test]
fn publishing_moves_the_stage_keeps_the_previous_engine_and_refuses_a_downgrade() {
    let d = temp("publish");
    let root = d.0.join("Engines");
    std::fs::create_dir_all(&root).unwrap();
    let old = install_engine(&root, "1.2.5", B);
    let older = install_engine(&root, "1.2.1", A);
    point(&root, &older);
    point(&root, &old);
    std::fs::rename(root.join("current.json"), root.join("previous.json")).unwrap();
    point(&root, &old);
    let stage_parent = d.0.join("stage");
    let staged = install_engine(&stage_parent, "1.4.0", A);
    let stage = stage_parent.join(staged.directory_name());
    let r = |v: &str| Release {
        version: v.into(),
        tag: format!("engine-v{v}"),
        title: String::new(),
        notes: String::new(),
        page_url: String::new(),
        asset: Asset {
            name: String::new(),
            download_url: String::new(),
            size: 1,
            digest: Some(format!("sha256:{A}")),
        },
    };
    es::publish_validated_stage(&stage, &r("1.4.0"), "2.5.20", &root).unwrap();
    let current = es::read_pointer(&root.join("current.json")).unwrap();
    assert_eq!(
        (current.version.as_str(), current.directory_name()),
        ("1.4.0", format!("engine-v1.4.0-{A}"))
    );
    assert_eq!(es::read_pointer(&root.join("previous.json")).unwrap(), old);
    assert!(!stage.exists() && root.join(current.directory_name()).join("mlxl3").exists());
    assert!(
        !root.join(older.directory_name()).exists(),
        "neither current nor previous: pruned"
    );
    assert!(root.join(old.directory_name()).exists());
    let text = std::fs::read_to_string(root.join("current.json")).unwrap();
    assert!(
        text.starts_with(
            "{\"version\":\"1.4.0\",\"releaseTag\":\"engine-v1.4.0\",\"archiveSHA256\":"
        ),
        "JSONEncoder's order: {text}"
    );
    let back = install_engine(&stage_parent, "1.3.0", B);
    assert_eq!(
        es::publish_validated_stage(
            &stage_parent.join(back.directory_name()),
            &r("1.3.0"),
            "2.5.20",
            &root
        ),
        Err(EngineError::Incompatible.message().into())
    );
    let mut wrong = r("1.4.0");
    wrong.tag = "engine-v1.4.1".into();
    assert!(
        es::publish_validated_stage(
            &stage_parent.join(back.directory_name()),
            &wrong,
            "2.5.20",
            &root
        )
        .is_err()
    );
}

#[test]
fn manifests_and_folder_names_are_checked_like_the_app() {
    let files = engine_files("1.3.0");
    let refs: Vec<(&str, &[u8])> = files.iter().map(|(n, b)| (*n, b.as_slice())).collect();
    let m: es::Manifest = serde_json::from_slice(&manifest("1.3.0", &refs)).unwrap();
    assert!(m.validate("2.5.20", Some("1.3.0"), "15.0.0").is_ok());
    assert!(
        m.validate("2.5.20", Some("1.3.1"), "15.0.0").is_err()
            && m.validate("1.1.9", None, "15.0.0").is_err()
            && m.validate("2.5.20", None, "12.9.9").is_err()
    );
    let mut low = m.clone();
    low.version = "1.1.9".into();
    low.release_tag = None;
    assert!(
        low.validate("2.5.20", None, "15.0.0").is_err(),
        "engines before 1.2.0 are refused"
    );
    let mut extra = m.clone();
    extra.files.insert(
        "evil".into(),
        es::FileRecord {
            size: 1,
            sha256: A.into(),
        },
    );
    assert!(extra.validate("2.5.20", None, "15.0.0").is_err());
    let mut native = m.clone();
    native.schema = 2;
    native.backend = Some("metal".into());
    assert!(
        native.validate("2.5.20", None, "15.0.0").is_err(),
        "the native engine stays disabled"
    );
    assert!(m.validate_runtime_info(Some(&json!({"backend": "mlx", "bridge_protocol": 1, "version": "1.3.0", "mlx_enabled": true}))).is_ok());
    for bad in [
        json!({"backend": "metal", "bridge_protocol": 1, "version": "1.3.0", "mlx_enabled": true}),
        json!({"backend": "mlx", "bridge_protocol": 2, "version": "1.3.0", "mlx_enabled": true}),
        json!({"backend": "mlx", "bridge_protocol": 1, "version": "1.3.0", "mlx_enabled": false}),
        json!({"backend": "mlx", "bridge_protocol": 1.5, "version": "1.3.0", "mlx_enabled": true}),
    ] {
        assert!(m.validate_runtime_info(Some(&bad)).is_err(), "{bad}");
    }
    assert!(m.validate_runtime_info(None).is_err());
    assert!(
        es::is_engine_directory_name("v1.2.3")
            && es::is_engine_directory_name(&format!("engine-v1.2.3-beta.2-{A}"))
    );
    assert!(
        !es::is_engine_directory_name("v1.2")
            && !es::is_engine_directory_name(&format!("engine-v1.2.3-{}", &A[1..]))
            && !es::is_engine_directory_name(&format!("engine-v1.2.3-{}", A.to_uppercase()))
    );
    assert!(
        !es::is_engine_directory_name("current.json")
            && !es::is_engine_directory_name(&format!("engine-vX-{A}"))
    );
}

/// `MLXL3_UPDATE_ORACLE`: `cases.jsonl` and the answers of the verbatim `UpdateManager.swift` types in `swift.jsonl`.
#[test]
#[ignore = "needs MLXL3_UPDATE_ORACLE (cases.jsonl + swift.jsonl from UpdateManager.swift)"]
fn swift_oracle() {
    use serde_json::Value;
    let dir = PathBuf::from(std::env::var("MLXL3_UPDATE_ORACLE").expect("MLXL3_UPDATE_ORACLE"));
    let cases = std::fs::read_to_string(dir.join("cases.jsonl")).unwrap();
    let answers = std::fs::read_to_string(dir.join("swift.jsonl")).unwrap();
    crate::i18n::set_french(false);
    let ver = |v: Option<Version>| v.map(|v| json!(v.0)).unwrap_or(Value::Null);
    let ident = |e: &Option<EngineIdentity>| {
        e.as_ref()
            .map(|e| json!({"v": e.version.0, "raw": e.raw, "beta": e.beta, "legacy": e.legacy}))
            .unwrap_or(Value::Null)
    };
    let (mut n, mut bad) = (0, Vec::new());
    for (case, answer) in cases.lines().zip(answers.lines()) {
        let c: Value = serde_json::from_str(case).unwrap();
        let swift: Value = serde_json::from_str::<Value>(answer).unwrap()["r"].clone();
        let s = |k: &str| c[k].as_str().unwrap().to_string();
        let ours = match c["kind"].as_str().unwrap() {
            "version" => {
                let (a, b) = (Version::parse(&s("a")), Version::parse(&s("b")));
                let mut d = json!({"a": ver(a.clone()), "b": ver(b.clone())});
                if let (Some(a), Some(b)) = (a, b) { d["lt"] = json!(a < b); d["eq"] = json!(a == b) }
                d
            }
            "identity" => {
                let (a, b) = (EngineIdentity::parse(&s("a")), EngineIdentity::parse(&s("b")));
                let mut d = json!({"a": ident(&a), "b": ident(&b)});
                if let (Some(a), Some(b)) = (&a, &b) { d["lt"] = json!(a < b); d["gt"] = json!(b < a) }
                d
            }
            "trusted" => json!(trusted_url(&s("url"), &s("path"))),
            "digest" => json!(valid_digest(&s("d"))),
            "failure" => InstallFailure::from_record(&s("record")).map(|f| json!({"version": f.version, "build": f.build, "code": f.code, "message": f.message()})).unwrap_or(Value::Null),
            "select" => {
                let channel = if s("channel") == "app" { Channel::App } else { Channel::Engine };
                match select_release(s("data").as_bytes(), channel, c["beta"].as_bool().unwrap()) {
                    Err(_) => json!("error"),
                    Ok(None) => json!("none"),
                    Ok(Some(x)) => json!({"version": x.version, "tag": x.tag, "title": x.title, "notes": x.notes, "page": x.page_url, "asset": x.asset.name,
                        "url": x.asset.download_url, "size": x.asset.size, "digest": x.asset.digest.clone().unwrap_or_default(), "build": x.build(), "beta": x.beta_number()}),
                }
            }
            k => panic!("{k}"),
        };
        n += 1;
        if ours != swift {
            bad.push(format!("{case}\n  swift {swift}\n  rune  {ours}"))
        }
    }
    assert!(n >= 6000, "{n} cases");
    assert!(
        bad.is_empty(),
        "{} of {n} differ:\n{}",
        bad.len(),
        bad.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
}

static FALLBACK_EXE: Mutex<Option<PathBuf>> = Mutex::new(None);
fn fallback_exe() -> Option<PathBuf> {
    FALLBACK_EXE.lock().unwrap().clone().filter(|p| p.exists())
}

/// A managed engine whose bridge prints `bridge_lines`; returns its root, executable and pointer.
fn managed_engine(d: &Dir, bridge_lines: &str) -> (PathBuf, PathBuf, es::Pointer) {
    let root = d.0.join("Engines");
    let p = install_engine(&root, "1.3.0", A);
    let exe = root.join(p.directory_name()).join("mlxl3");
    // `runtime-info` agrees with the manifest; the bridge says what the test wants.
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in runtime-info) echo '{{\"backend\":\"mlx\",\"bridge_protocol\":1,\"version\":\"1.3.0\",\"mlx_enabled\":true}}';;\n*) {bridge_lines}; exec /bin/sleep 20;; esac\n"
    );
    std::fs::write(&exe, &script).unwrap();
    let files: Vec<(&str, Vec<u8>)> = engine_files("1.3.0")
        .into_iter()
        .map(|(n, b)| {
            if n == "mlxl3" {
                (n, script.as_bytes().to_vec())
            } else {
                (n, b)
            }
        })
        .collect();
    let refs: Vec<(&str, &[u8])> = files.iter().map(|(n, b)| (*n, b.as_slice())).collect();
    let m = manifest("1.3.0", &refs);
    std::fs::write(root.join(p.directory_name()).join("engine.json"), &m).unwrap();
    let mut pointer = p.clone();
    pointer.manifest_sha256 = Some(sha(&m));
    point(&root, &pointer);
    assert_eq!(
        es::resolve("2.5.20", &root, "1.2.0").as_deref(),
        Some(exe.as_path())
    );
    (root, exe, p)
}

/// Starts the bridge on `exe` and collects events until it ends.
fn bridge_until_end(
    root: &Path,
    exe: &Path,
) -> (
    crate::engine::Bridge,
    u32,
    Vec<crate::engine::Event>,
    crate::engine::Inbox,
) {
    *FALLBACK_EXE.lock().unwrap() = Some(exe.to_path_buf());
    let inbox = crate::engine::Inbox::new(Arc::new(|| {}));
    let bridge = crate::engine::Bridge::start_in("m", 0, &inbox, root, fallback_exe).unwrap();
    let pid = bridge.pid();
    let start = Instant::now();
    let mut seen = Vec::new();
    while !seen.iter().any(|e| {
        matches!(
            e,
            crate::engine::Event::RuntimeFallback { .. } | crate::engine::Event::Exited { .. }
        )
    }) {
        assert!(start.elapsed() < Duration::from_secs(10), "{seen:?}");
        seen.extend(inbox.drain());
        std::thread::sleep(Duration::from_millis(5));
    }
    *FALLBACK_EXE.lock().unwrap() = None;
    (bridge, pid, seen, inbox)
}

#[test]
fn a_managed_engine_on_another_protocol_is_disabled_and_the_bundled_one_loads() {
    // An engine that already said `ready` on our protocol is not quarantined for a later line.
    let d = temp("fallback-ready");
    let (root, exe, p) = managed_engine(
        &d,
        "echo '{\"type\":\"ready\",\"model\":\"m\",\"bridge_protocol\":1}'; echo '{\"type\":\"ready\",\"model\":\"m\",\"bridge_protocol\":2}'",
    );
    let (_bridge, _, seen, _) = bridge_until_end(&root, &exe);
    assert!(
        seen.iter().any(|e| matches!(
            e,
            crate::engine::Event::Exited {
                message: Some(_),
                ..
            }
        )),
        "{seen:?}"
    );
    assert!(!root.join(p.directory_name()).join("disabled").exists());
    // `ready` on another protocol first: disabled, and the window falls back.
    let d = temp("fallback");
    let (root, exe, p) = managed_engine(
        &d,
        "echo '{\"type\":\"ready\",\"model\":\"m\",\"bridge_protocol\":2}'",
    );
    let (bridge, pid, seen, inbox) = bridge_until_end(&root, &exe);
    assert!(
        seen.iter()
            .any(|e| *e == crate::engine::Event::RuntimeFallback { pid }),
        "{seen:?}"
    );
    assert!(
        !seen
            .iter()
            .any(|e| matches!(e, crate::engine::Event::Ready { .. })),
        "the refused `ready` is not shown"
    );
    assert!(root.join(p.directory_name()).join("disabled").exists());
    assert_eq!(
        es::resolve("2.5.20", &root, "1.2.0"),
        None,
        "the bundled engine is used again"
    );
    // The window loads the model again and says why.
    let mut s = State::default();
    s.inbox = Some(inbox);
    s.updates.paths.engines = root.clone();
    s.updates.current_version = "2.5.20".into();
    s.bridge_executable = Some(PathBuf::from("/usr/bin/true"));
    s.ws.model = Some("m".into());
    s.bridge = Some(bridge);
    s.apply(crate::engine::Event::RuntimeFallback { pid });
    assert!(matches!(s.engine, crate::EngineState::Loading(_)));
    assert_eq!(
        s.warning.as_deref(),
        Some(crate::i18n::l(
            "Le moteur installé est incompatible. Le moteur intégré est utilisé.",
            "The managed engine is incompatible. Using the bundled engine."
        ))
    );
    assert_eq!(s.updates.engine_version, s.updates.bundled_version());
    // Only a launch error that says the file cannot run disables an engine.
    for (code, expected) in [
        (libc::ENOEXEC, true),
        (libc::ENOENT, true),
        (libc::EACCES, true),
        (libc::ENOMEM, false),
        (libc::EAGAIN, false),
    ] {
        assert_eq!(
            es::is_executable_launch_failure(&std::io::Error::from_raw_os_error(code)),
            expected,
            "{code}"
        );
    }
    assert!(!es::is_executable_launch_failure(&std::io::Error::other(
        "x"
    )));
}

#[test]
fn installer_runs_outside_the_desktop_process_group() {
    let dir = temp("detach");
    let file = dir.0.join("group");
    spawn_detached(&[
        "/bin/zsh".into(),
        "-c".into(),
        r#"/bin/ps -o pgid= -p $$ > "$1""#.into(),
        "test".into(),
        file.display().to_string(),
    ])
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(group) = std::fs::read_to_string(&file)
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
        {
            assert_ne!(
                group,
                std::process::Command::new("/bin/ps")
                    .args(["-o", "pgid=", "-p", &std::process::id().to_string()])
                    .output()
                    .map(|o| String::from_utf8_lossy(&o.stdout)
                        .trim()
                        .parse::<i32>()
                        .unwrap())
                    .unwrap()
            );
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn failed_history_save_blocks_installation() {
    let mut h = harness(b"dmg-bytes", b"dmg-bytes", None);
    h.s.check_for_updates();
    pump(&mut h.s, settled);
    assert!(h.s.updates.state.ready().is_some());
    let path = h.dir.0.join("conversations.json");
    std::fs::write(&path, b"{").unwrap();
    h.s.path = Some(path.clone());
    h.s.updates.engine_state = h.s.updates.state.clone();
    h.s.install_update();
    assert!(
        h.s.updates.engine_state.ready().is_some(),
        "must not launch installer after a failed save"
    );
    assert!(h.s.warning.is_some());
    assert!(
        h.s.updates.state.ready().is_some(),
        "an unsaved workspace must block the installer"
    );
    assert_eq!(std::fs::read(path).unwrap(), b"{");
}

#[test]
fn restart_rechecks_drafts_entered_while_staging() {
    let mut h = harness(b"app", b"app", None);
    h.s.path = Some(h.dir.0.join("conversations.json"));
    assert!(h.s.try_save_history());
    h.s.draft = rune::TextEdit::new("x".repeat(65537));
    h.s.restart_for_update();
    assert!(!h.s.updates.restart_requested && !h.s.quit_requested);
    assert!(matches!(h.s.updates.state, Phase::Failed(_)));
}
