//! The task store against the app's own `AgentProjectStore` (the Swift oracle in
//! `MLXL3_STORE_ORACLE`), and the cases worth keeping without it.

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::*;

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("mlxl3-rune-store-{}", crate::macos::uuid()));
        std::fs::create_dir_all(&p).unwrap();
        Temp(p.canonicalize().unwrap())
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        // Read-only folders a scenario made are opened again before removal.
        let _ = std::process::Command::new("/bin/chmod")
            .args(["-R", "u+rwx"])
            .arg(&self.0)
            .status();
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One scenario, run as the oracle runs it.
struct Run {
    root: PathBuf,
    store: Store,
}

impl Run {
    fn new(root: &Path, direct: bool) -> Run {
        for d in ["src", "proj"] {
            std::fs::create_dir_all(root.join(d)).unwrap()
        }
        let store = if direct {
            Store::new(&root.join("proj"), Some(&root.join("meta/studio")))
        } else {
            Store::new(&root.join("task/files"), None)
        };
        Run {
            root: root.to_path_buf(),
            store,
        }
    }
    fn place(&self, w: Option<&str>) -> PathBuf {
        match w.unwrap_or("ws") {
            "src" => self.root.join("src"),
            "proj" => self.root.join("proj"),
            "root" => self.root.clone(),
            _ => self.store.workspace.clone(),
        }
    }
    fn ids(&self) -> BTreeMap<String, String> {
        let all = self.store.versions().unwrap_or_default();
        all.iter()
            .rev()
            .enumerate()
            .map(|(i, v)| (v.id.clone(), format!("#{i}")))
            .collect()
    }
    fn clean(&self, text: &str) -> String {
        let mut t = text.replace(&*self.root.to_string_lossy(), "$R");
        for (id, token) in self.ids() {
            t = t
                .replace(&id, &token)
                .replace(&id[..8], &token)
                .replace(&id[..7], &token)
        }
        t
    }
    fn rev(&self, v: &Value) -> String {
        if let Some(s) = v.as_str() {
            return s.to_string();
        }
        let i = v.as_u64().unwrap_or(0) as usize;
        self.store
            .versions()
            .ok()
            .and_then(|a| a.get(i).map(|c| c.id.clone()))
            .unwrap_or_else(|| "0".repeat(40))
    }
    fn normalized(&self, s: &ProjectState) -> Value {
        let m = self.ids();
        let mut o = serde_json::to_value(s).unwrap();
        if let Some(b) = &s.baseline {
            o["baseline"] = json!(m.get(b).cloned().unwrap_or("?".into()))
        }
        if let Some(c) = &s.message_checkpoints {
            o["messageCheckpoints"] = json!(
                c.iter()
                    .map(|(k, v)| (k.clone(), m.get(v).cloned().unwrap_or("?".into())))
                    .collect::<BTreeMap<_, _>>()
            )
        }
        if let Some(a) = &s.active_command_turn {
            o["activeCommandTurn"] = json!(a.to_uppercase())
        }
        if let Some(src) = &s.source {
            o["source"] = json!(src.replace(&*self.root.to_string_lossy(), "$R"))
        }
        sorted(o)
    }
    fn snapshot(&self) -> Value {
        let mut out = vec![];
        fn walk(r: &Run, dir: &Path, rel: &str, out: &mut Vec<Value>) {
            let Ok(rd) = std::fs::read_dir(dir) else {
                return;
            };
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let path = if rel.is_empty() {
                    name.clone()
                } else {
                    format!("{rel}/{name}")
                };
                if name == "history.git" {
                    continue;
                }
                let meta = std::fs::symlink_metadata(e.path()).unwrap();
                let mut o = json!({"path": path, "mode": meta.permissions().mode() & 0o777});
                if meta.file_type().is_symlink() {
                    o["link"] = json!(std::fs::read_link(e.path()).unwrap().to_string_lossy())
                } else if meta.is_dir() {
                    o["dir"] = json!(true);
                    out.push(o);
                    walk(r, &e.path(), &path, out);
                    continue;
                } else if name == "project.json" {
                    o["state"] =
                        serde_json::from_slice::<ProjectState>(&std::fs::read(e.path()).unwrap())
                            .map(|s| r.normalized(&s))
                            .unwrap_or(json!("unreadable"))
                } else if name.starts_with("git-error-") {
                    o["gitlog"] = json!(true)
                } else {
                    o["sha"] = json!(digest(&std::fs::read(e.path()).unwrap_or_default()))
                }
                out.push(o);
            }
        }
        walk(self, &self.root, "", &mut out);
        // Swift sorts the relative paths as Strings.
        out.sort_by(|a, b| swift_order(a["path"].as_str().unwrap(), b["path"].as_str().unwrap()));
        json!(out)
    }

    fn op(&self, op: &Value) -> Result<Value, String> {
        let s = &self.store;
        let path = op["path"].as_str().unwrap_or("");
        // The oracle makes its files through `URL`, whose file-system representation is
        // decomposed: a file it writes as « café » is named `cafe\u{301}` on disk.
        let named = |p: &str| -> String {
            use unicode_normalization::UnicodeNormalization;
            p.nfd().collect()
        };
        let path_on_disk = named(path);
        let path = if FS_OPS.contains(&op["op"].as_str().unwrap()) {
            path_on_disk.as_str()
        } else {
            path
        };
        let w = op["where"].as_str();
        let fs = |r: std::io::Result<()>| r.map(|_| json!("ok")).map_err(|e| format!("fs: {e}"));
        let b64 = |k: &str| crate::attachment::base64_decode(op[k].as_str().unwrap()).unwrap();
        Ok(match op["op"].as_str().unwrap() {
            "put" => {
                let url = self.place(w).join(path);
                std::fs::create_dir_all(url.parent().unwrap()).map_err(|e| format!("fs: {e}"))?;
                std::fs::write(&url, b64("b64")).map_err(|e| format!("fs: {e}"))?;
                fs(std::fs::set_permissions(
                    &url,
                    std::fs::Permissions::from_mode(op["mode"].as_u64().unwrap_or(0o644) as u32),
                ))?
            }
            "fill" => {
                let dir = self.place(w).join(path);
                std::fs::create_dir_all(&dir).map_err(|e| format!("fs: {e}"))?;
                for i in 0..op["count"].as_u64().unwrap() {
                    std::fs::write(
                        dir.join(format!("f{i}.txt")),
                        vec![65u8; op["size"].as_u64().unwrap() as usize],
                    )
                    .unwrap()
                }
                json!("ok")
            }
            "mkdir" => fs(std::fs::create_dir_all(self.place(w).join(path)))?,
            "link" => fs(std::os::unix::fs::symlink(
                named(op["target"].as_str().unwrap()),
                self.place(w).join(path),
            ))?,
            "hard" => {
                let b = self.place(w);
                match std::fs::hard_link(
                    b.join(named(op["target"].as_str().unwrap())),
                    b.join(path),
                ) {
                    Ok(_) => json!("ok"),
                    Err(_) => json!("fail"),
                }
            }
            "rm" => {
                let p = self.place(w).join(path);
                fs(if p.is_dir() && !p.is_symlink() {
                    std::fs::remove_dir_all(p)
                } else {
                    std::fs::remove_file(p)
                })?
            }
            "chmod" => {
                let _ = std::fs::set_permissions(
                    self.place(w).join(path),
                    std::fs::Permissions::from_mode(op["mode"].as_u64().unwrap() as u32),
                );
                json!("ok")
            }
            "snapshot" => self.snapshot(),
            "state" => self.normalized(&s.state()?),
            "ensure" => {
                s.ensure_state()?;
                json!("ok")
            }
            "checkpoint" => json!(self.clean(&s.checkpoint(
                op["title"].as_str().unwrap(),
                op["force"].as_bool().unwrap_or(true)
            )?)),
            "versions" => json!(
                s.versions()?
                    .iter()
                    .map(|v| self.clean(&v.title))
                    .collect::<Vec<_>>()
            ),
            "paths" => json!(s.paths(&self.rev(&op["rev"]))?),
            "contents" => json!(crate::decision::base64(
                &s.contents(path, &self.rev(&op["rev"]))?
            )),
            "diff" => json!(self.clean(&s.diff(
                &self.rev(&op["before"]),
                &self.rev(&op["after"]),
                op["path"].as_str()
            )?)),
            "save" => {
                s.save_file(path, op["text"].as_str().unwrap(), &self.rev(&op["rev"]))?;
                json!("ok")
            }
            "restore" => {
                s.restore(&self.rev(&op["rev"]))?;
                json!("ok")
            }
            "apply" => {
                s.apply(&self.rev(&op["rev"]))?;
                json!("ok")
            }
            "import" => {
                s.import_project(&self.place(Some(w.unwrap_or("src"))))?;
                json!("ok")
            }
            "files" => {
                let folder = w.map(|w| self.place(Some(w)));
                let f = s.files(
                    folder.as_deref(),
                    op["importing"].as_bool().unwrap_or(false),
                )?;
                json!({"paths": f.paths, "skipped": f.skipped, "tooLarge": f.too_large})
            }
            "perms" => {
                let p: Permissions =
                    serde_json::from_str(op["json"].as_str().unwrap()).map_err(|e| {
                        if e.to_string().starts_with("missing field") {
                            data_missing()
                        } else {
                            data_format()
                        }
                    })?;
                s.set_permissions(p)?;
                json!("ok")
            }
            "materialize" => {
                let revision = self.rev(&op["rev"]);
                let dest = s.materialize(&revision)?;
                assert_eq!(
                    std::fs::read_to_string(dest.join(".mlxl3-preview-complete")).unwrap(),
                    revision,
                    "the marker names its revision"
                );
                let mut files = vec![];
                fn walk(d: &Path, rel: &str, out: &mut Vec<String>) {
                    for e in std::fs::read_dir(d).unwrap().flatten() {
                        let name = e.file_name().to_string_lossy().into_owned();
                        let r = if rel.is_empty() {
                            name
                        } else {
                            format!("{rel}/{name}")
                        };
                        if e.path().is_dir() {
                            walk(&e.path(), &r, out)
                        } else {
                            out.push(format!("{r}:{}", digest(&std::fs::read(e.path()).unwrap())))
                        }
                    }
                }
                walk(&dest, "", &mut files);
                files.sort_by(|a, b| swift_order(a, b));
                json!([self.clean(&dest.to_string_lossy()), files])
            }
            "zip" => {
                let dest = self
                    .root
                    .join(format!("export-{}.zip", crate::macos::uuid()));
                s.export_zip(&dest, &self.rev(&op["rev"]))?;
                let out = std::process::Command::new("/usr/bin/zipinfo")
                    .arg("-1")
                    .arg(&dest)
                    .output()
                    .unwrap();
                let _ = std::fs::remove_file(&dest);
                let mut names: Vec<String> = String::from_utf8_lossy(&out.stdout)
                    .split('\n')
                    .filter(|l| !l.is_empty())
                    .map(String::from)
                    .collect();
                names.sort_by(|a, b| swift_order(a, b));
                json!(names)
            }
            "message" => json!(s.checkpoint_message(
                &op["id"].as_str().unwrap().to_uppercase(),
                op["starting"].as_bool().unwrap_or(false)
            )?),
            "turn" => match s.turn_result(
                &op["user"].as_str().unwrap().to_uppercase(),
                &op["assistant"].as_str().unwrap().to_uppercase(),
            )? {
                None => Value::Null,
                Some(r) => {
                    let m = self.ids();
                    json!({"before": m.get(&r.before).cloned().unwrap_or("?".into()), "after": m.get(&r.after).cloned().unwrap_or("?".into()),
                        "files": r.files.iter().map(|f| json!([f.path, f.added, f.deleted])).collect::<Vec<_>>(),
                        "commands": {"commands": r.commands.commands, "tests": r.commands.tests}, "newDocument": r.new_document})
                }
            },
            "deliver" => match s.turn_result(
                &op["user"].as_str().unwrap().to_uppercase(),
                &op["assistant"].as_str().unwrap().to_uppercase(),
            )? {
                None => Value::Null,
                Some(r) => json!(crate::decision::base64(&s.deliverable_contents(path, &r)?)),
            },
            "receipt" => {
                let folder = s
                    .metadata
                    .join("command-receipts")
                    .join(op["turn"].as_str().unwrap().to_uppercase());
                std::fs::write(
                    folder.join(op["name"].as_str().unwrap()),
                    format!(
                        "{{\"testCommand\":{},\"outcome\":\"{}\"}}",
                        op["test"],
                        op["outcome"].as_str().unwrap()
                    ),
                )
                .map_err(|e| format!("fs: {e}"))?;
                json!("ok")
            }
            "fork" => {
                let dest = self.root.join("fork/files");
                let retain: Vec<String> = op["retain"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_uppercase())
                    .collect();
                s.fork(&dest, &op["at"].as_str().unwrap().to_uppercase(), &retain)?;
                let branch = Store::new(&dest, None);
                let latest = branch.versions()?[0].id.clone();
                json!({"versions": branch.versions()?.iter().map(|v| self.clean(&v.title)).collect::<Vec<_>>(), "paths": branch.paths(&latest)?, "files": branch.files(None, false)?.paths})
            }
            "valid" => json!(valid_path(path)),
            "editor" => json!(editor_text(&b64("b64"))),
            "working" => json!(
                self.clean(
                    &Store::working_folder(
                        &self.place(w),
                        &[self.root.join("task"), self.root.join("meta/data")]
                    )?
                    .to_string_lossy()
                )
            ),
            other => panic!("op {other}"),
        })
    }
}

/// A preview's folder is named by its commit, and its completion marker holds that commit:
/// both differ between two runs (commit dates). `materialize` checks the marker itself.
fn revisions_hidden(v: &Value) -> String {
    let text = v.to_string().replace("/private$R", "$R");
    let text = regex::Regex::new(r"git-error-[0-9A-F-]{36}\.log")
        .unwrap()
        .replace_all(&text, "git-error-<id>.log")
        .into_owned();
    let marker =
        regex::Regex::new(r"(\.mlxl3-preview-complete(?:\\?\x22,\x22sha\x22:\x22|:))[0-9a-f]{64}")
            .unwrap();
    let text = marker.replace_all(&text, "${1}<revision>");
    regex::Regex::new(r"previews/[0-9a-f]{40}")
        .unwrap()
        .replace_all(&text, "previews/<commit>")
        .into_owned()
}

/// JSON objects with sorted keys, as the oracle prints them.
fn sorted(v: Value) -> Value {
    match v {
        Value::Object(m) => {
            let b: BTreeMap<String, Value> = m.into_iter().map(|(k, v)| (k, sorted(v))).collect();
            json!(b)
        }
        Value::Array(a) => Value::Array(a.into_iter().map(sorted).collect()),
        v => v,
    }
}

/// Foundation's own errors print in English in the command-line oracle; the app (and this
/// port) show them in French when the app is.
fn foundation_in_french(text: &str) -> String {
    let pairs = [
        (
            "The item couldn’t be saved because the file name is invalid.",
            "Impossible d’enregistrer l’élément car le nom de fichier n’est pas valide.",
        ),
        (
            "The file couldn’t be opened because it isn’t in the correct format.",
            "Impossible d’ouvrir le fichier car son format n’est pas correct.",
        ),
        (
            "The file couldn’t be opened because you don’t have permission to view it.",
            "Impossible d’ouvrir le fichier car vous ne disposez pas de l’autorisation nécessaire pour l’afficher.",
        ),
        (
            "The file couldn’t be saved because you don’t have permission.",
            "Impossible d’enregistrer le fichier car vous ne disposez pas d’autorisation.",
        ),
        (
            "The file couldn’t be saved because a file with the same name already exists.",
            "Le fichier n’a pu être enregistré car un autre porte déjà ce nom.",
        ),
        (
            "The item couldn’t be opened because it is too large.",
            "Impossible d’ouvrir l’élément car il est trop volumineux.",
        ),
        (
            "The file couldn’t be opened.",
            "Impossible d’ouvrir le fichier.",
        ),
        (
            "The operation couldn’t be completed. ",
            "L’opération n’a pas pu s’achever. ",
        ),
        (
            "The data couldn’t be read because it isn’t in the correct format.",
            "Impossible de lire les données car le format n’est pas correct.",
        ),
        (
            "The data couldn’t be read because it is missing.",
            "Les données n’ont pas pu être lues car elles sont introuvables.",
        ),
    ];
    let mut t = text.to_string();
    for (en, fr) in pairs {
        t = t.replace(en, fr)
    }
    regex::Regex::new(r"^The file “(.*)” doesn’t exist\.$")
        .unwrap()
        .replace(&t, "Le fichier « $1 » n’existe pas.")
        .into_owned()
}

const FS_OPS: [&str; 7] = ["put", "fill", "mkdir", "link", "hard", "rm", "chmod"];

#[test]
#[ignore]
fn swift_oracle() {
    let Some(root) = std::env::var_os("MLXL3_STORE_ORACLE").map(PathBuf::from) else {
        return;
    };
    let mut differences = vec![];
    let (mut scenarios, mut compared) = (0, 0);
    let mut names: Vec<PathBuf> = std::fs::read_dir(root.join("scen"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .collect();
    names.sort();
    for file in names {
        let scenario: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
        let name = file.file_stem().unwrap().to_string_lossy().into_owned();
        let french = scenario["lang"] == "fr";
        crate::i18n::set_french(french);
        let want: Vec<Value> =
            std::fs::read_to_string(root.join("data").join(format!("{name}.jsonl")))
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
        let t = Temp::new();
        let run = Run::new(&t.0, scenario["direct"].as_bool().unwrap_or(false));
        let ops = scenario["ops"].as_array().unwrap();
        assert_eq!(ops.len(), want.len(), "{name}");
        scenarios += 1;
        for (i, (op, want)) in ops.iter().zip(&want).enumerate() {
            let got = run.op(op);
            compared += 1;
            let fs_op = FS_OPS.contains(&op["op"].as_str().unwrap());
            let same = match (&got, want.get("ok"), want.get("err")) {
                (Ok(v), Some(w), _) => {
                    revisions_hidden(&sorted(v.clone())) == revisions_hidden(&sorted(w.clone()))
                }
                (Err(_), None, Some(_)) if fs_op => true,
                (Err(e), None, Some(w)) => {
                    let w = w.as_str().unwrap();
                    revisions_hidden(&json!(run.clean(e)))
                        == revisions_hidden(&json!(if french {
                            foundation_in_french(w)
                        } else {
                            w.to_string()
                        }))
                }
                _ => false,
            };
            if !same {
                let (w, g) = (
                    match want.get("ok") {
                        Some(v) => revisions_hidden(&sorted(v.clone())),
                        None => want.to_string(),
                    },
                    match &got {
                        Ok(v) => revisions_hidden(&sorted(v.clone())),
                        Err(e) => format!("err {}", run.clean(e)),
                    },
                );
                let at = w.chars().zip(g.chars()).take_while(|(a, b)| a == b).count();
                let around = |t: &str| {
                    t.chars()
                        .skip(at.saturating_sub(60))
                        .take(160)
                        .collect::<String>()
                        .escape_debug()
                        .to_string()
                };
                differences.push(format!(
                    "{name} #{i} {op}\n  swift …{}\n  rune  …{}",
                    around(&w),
                    around(&g)
                ))
            }
        }
    }
    eprintln!(
        "store oracle: {scenarios} scenarios, {compared} operations, {} differences",
        differences.len()
    );
    for d in differences.iter().take(25) {
        eprintln!("{d}")
    }
    assert!(
        scenarios >= 60 && compared > 1000,
        "the oracle's scenarios were run"
    );
    assert!(differences.is_empty());
}

/// Swift compares names by canonical equivalence: a file the disk names decomposed is the
/// one git lists precomposed (`core.precomposeunicode`). Restoring once refused such a file
/// as « too large for the history ».
#[test]
fn decomposed_names_are_the_names_git_lists() {
    let t = Temp::new();
    let store = Store::new(&t.0.join("task/files"), None);
    std::fs::create_dir_all(&store.workspace).unwrap();
    std::fs::write(store.workspace.join("cafe\u{301}.html"), "one").unwrap();
    let first = store.checkpoint("one", true).unwrap();
    assert_eq!(
        store.paths(&first).unwrap(),
        ["caf\u{e9}.html"],
        "git precomposes the name"
    );
    std::fs::write(store.workspace.join("cafe\u{301}.html"), "two").unwrap();
    store.checkpoint("two", true).unwrap();
    store.restore(&first).unwrap();
    assert_eq!(
        std::fs::read_to_string(store.workspace.join("cafe\u{301}.html")).unwrap(),
        "one"
    );

    let mut hashes = BTreeMap::new();
    set_hash(&mut hashes, "cafe\u{301}", "a".into());
    set_hash(&mut hashes, "caf\u{e9}", "b".into());
    assert_eq!(hashes.len(), 1, "one key, as a Swift dictionary");
    assert_eq!(
        hashes.get("cafe\u{301}").map(String::as_str),
        Some("b"),
        "the key held stays"
    );
    assert_eq!(hash_of(&hashes, "caf\u{e9}").map(String::as_str), Some("b"));
    remove_hash(&mut hashes, "caf\u{e9}");
    assert!(hashes.is_empty());
}

#[test]
fn restore_never_overwrites_a_file_the_history_does_not_hold() {
    let t = Temp::new();
    let store = Store::new(&t.0.join("task/files"), None);
    std::fs::create_dir_all(&store.workspace).unwrap();
    std::fs::write(store.workspace.join("a.txt"), "small").unwrap();
    let first = store.checkpoint("one", true).unwrap();
    // Grown past the history's limit, the file is no longer versioned: restoring would lose it.
    let big = vec![b'x'; FILE_MAX + 1];
    std::fs::write(store.workspace.join("a.txt"), &big).unwrap();
    let before = store.versions().unwrap().len();
    assert_eq!(store.restore(&first), Err(unversioned_conflict("a.txt")));
    assert_eq!(
        std::fs::read(store.workspace.join("a.txt")).unwrap(),
        big,
        "the file is left as it was"
    );
    assert_eq!(
        store.versions().unwrap().len(),
        before,
        "no checkpoint either"
    );
    std::fs::remove_file(store.workspace.join("a.txt")).unwrap();
    store.restore(&first).unwrap();
    assert_eq!(
        std::fs::read_to_string(store.workspace.join("a.txt")).unwrap(),
        "small",
        "an absent file is restored"
    );
}
