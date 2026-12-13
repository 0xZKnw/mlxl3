//! Tool calls against the app's own `ToolCallPresentation` (the Swift oracle in
//! `MLXL3_TOOL_ORACLE`), and the app's own checks (`ChatTimelineCheck.checkToolPresentation`).

use serde_json::{Value, json};

use super::*;

fn tool(
    name: &str,
    server: Option<&str>,
    arguments: Option<&str>,
    state: ToolState,
    result: Option<&str>,
) -> (ToolActivity, Presentation) {
    let a = ToolActivity {
        id: "x".into(),
        server_name: server.map(String::from),
        tool_name: name.into(),
        state,
        result: result.map(String::from),
        arguments: arguments.map(String::from),
    };
    let p = Presentation::new(&a);
    (a, p)
}
fn done(name: &str, arguments: &str) -> Presentation {
    tool(
        name,
        Some("sandbox"),
        Some(arguments),
        ToolState::Complete,
        None,
    )
    .1
}

#[test]
fn the_apps_own_checks() {
    crate::i18n::set_french(false);
    // `"\(value)"` as Foundation writes it (outputs of Swift probes, lot 13).
    assert_eq!(
        described(&json!([
            "",
            "ab_1.$/",
            "a b",
            "AB1",
            "é",
            "🙂",
            "a\tb\u{8}\\\"",
            "\u{0}x",
            "a\rb"
        ])),
        "(\n    \"\",\n    \"ab_1.$/\",\n    \"a b\",\n    AB1,\n    \"\\U00e9\",\n    \"\\Ud83d\\Ude42\",\n    \"a\\tb\\b\\\\\\\"\",\n    \"x\",\n    \"a\rb\"\n)"
    );
    assert_eq!(
        described(&json!([[1, {"k": "v"}], [], {}])),
        "(\n        (\n        1,\n                {\n            k = v;\n        }\n    ),\n        (\n    ),\n        {\n    }\n)"
    );
    assert_eq!(
        described(&json!({"k": [1, 2], "e": [], "d": {}})),
        "{\n    d =     {\n    };\n    e =     (\n    );\n    k =     (\n        1,\n        2\n    );\n}"
    );
    assert_eq!(
        described(&json!([
            null,
            -1,
            0.30000000000000004,
            1e15,
            123456789012345678_i64,
            1e-7,
            2.5e-5,
            1.5,
            3.0,
            -0.0,
            true,
            12345678901234567890_u64
        ])),
        "(\n    \"<null>\",\n    \"-1\",\n    \"0.3\",\n    1000000000000000,\n    123456789012345678,\n    \"1e-07\",\n    \"2.5e-05\",\n    \"1.5\",\n    3,\n    \"-0\",\n    1,\n    12345678901234567890\n)"
    );
    assert_eq!(
        described(&json!({"b": 1, "a": 2, "B": 3, "_": 4, "10": 5, "9": 6, "é": 7, "a b": 8})),
        "{\n    10 = 5;\n    9 = 6;\n    B = 3;\n    \"_\" = 4;\n    a = 2;\n    \"a b\" = 8;\n    b = 1;\n    \"\\U00e9\" = 7;\n}"
    );
    assert_eq!(
        (
            described(&json!(0.30000000000000004)),
            described(&json!(1e16)),
            described(&json!(123456789012345678.0))
        ),
        ("0.3".into(), "1e+16".into(), "1.234567890123457e+17".into())
    );
    let script = done(
        "javascript",
        "// Inventory\n\n  const files = list();\nreturn files",
    );
    assert_eq!(
        (script.kind, script.detail.as_deref(), script.monospaced),
        (Kind::Javascript, Some("const files = list();"), true)
    );
    assert_eq!(
        (
            script.title.as_str(),
            script.detail_covers_arguments,
            script.source.as_deref()
        ),
        ("Ran JavaScript", false, None)
    );
    assert_eq!(
        done("javascript", r#"{"code":"return 1"}"#)
            .detail
            .as_deref(),
        Some("return 1")
    );
    assert_eq!(done("javascript", "// only a comment").detail, None);

    let read = done("sandbox.read_file", r#"{"path":"src/stats.pl"}"#);
    assert_eq!(
        (read.kind, read.title.as_str(), read.detail.as_deref()),
        (Kind::ReadFile, "Read", Some("src/stats.pl"))
    );
    assert!(
        read.is_path && read.monospaced && read.detail_covers_arguments && read.outcome.is_none()
    );
    assert_eq!(
        tool(
            "read_file",
            Some("sandbox"),
            Some(r#"{"path":"a"}"#),
            ToolState::Running,
            None
        )
        .1
        .title,
        "Reading"
    );
    let failed = tool(
        "read_file",
        Some("sandbox"),
        Some(r#"{"path":"a"}"#),
        ToolState::Failed,
        None,
    )
    .1;
    assert_eq!(
        (failed.title.as_str(), failed.outcome.as_deref()),
        ("Read file", Some("Failed"))
    );
    assert_eq!(
        done("write_file", r#"{"content":"x\ny","path":"b.txt"}"#)
            .detail
            .as_deref(),
        Some("b.txt")
    );
    assert!(!done("write_file", r#"{"content":"x\ny","path":"b.txt"}"#).detail_covers_arguments);
    assert!(
        done("list_files", "{}").detail.is_none()
            && done("list_files", "{}").detail_covers_arguments
    );

    let grep = done(
        "grep",
        r#"{"path":"src","pattern":"def \\w+","include":"*.py"}"#,
    );
    assert_eq!(
        (
            grep.kind,
            grep.title.as_str(),
            grep.detail.as_deref(),
            grep.is_path
        ),
        (Kind::Search, "Searched", Some("def \\w+"), false)
    );
    let bash = tool(
        "bash",
        Some("sandbox"),
        Some(r#"{"command":"sh test.sh"}"#),
        ToolState::Complete,
        Some("FAIL\n[exit code: 1]"),
    )
    .1;
    assert_eq!(bash.outcome.as_deref(), Some("Exit 1"));
    assert_eq!(
        tool(
            "bash",
            None,
            Some("{}"),
            ToolState::Complete,
            Some("y\n[stopped by the time or output limit] [exit code: 143]")
        )
        .1
        .outcome
        .as_deref(),
        Some("Stopped")
    );
    assert_eq!(
        tool(
            "bash",
            None,
            Some("{}"),
            ToolState::Complete,
            Some("[exit code: 9]\n[exit code: 0]")
        )
        .1
        .outcome,
        None,
        "only the last line counts"
    );
    assert_eq!(
        done("job_output", r#"{"job_id":3,"wait":true}"#)
            .detail
            .as_deref(),
        Some("#3")
    );
    assert_eq!(
        done("job_kill", r#"{"job_id":3}"#).title,
        "Stopped background job"
    );
    assert_eq!(
        tool(
            "run",
            None,
            Some(r#"{"command":"x"}"#),
            ToolState::Failed,
            Some("Exit status: banana")
        )
        .1
        .outcome
        .as_deref(),
        Some("Failed")
    );

    let search = tool(
        "web_search_exa",
        Some("exa"),
        Some(r#"{"numResults":5,"query":"mlx\n  prompt cache"}"#),
        ToolState::Complete,
        None,
    )
    .1;
    assert_eq!(
        (search.kind, search.title.as_str(), search.detail.as_deref()),
        (Kind::Mcp, "Web search", Some("“mlx prompt cache”"))
    );
    assert_eq!(
        (search.source.as_deref(), search.symbol),
        (Some("exa"), "magnifyingglass")
    );
    assert_eq!(
        tool(
            "exa.web_search_exa",
            Some("exa"),
            None,
            ToolState::Complete,
            None
        )
        .1,
        tool(
            "web_search_exa",
            Some("exa"),
            None,
            ToolState::Complete,
            None
        )
        .1
    );
    assert_eq!(
        tool(
            "getPullRequest",
            Some("github"),
            Some(r#"{"number":4}"#),
            ToolState::Complete,
            None
        )
        .1
        .title,
        "Get pull request"
    );
    assert_eq!(
        tool("github", Some("github"), None, ToolState::Complete, None)
            .1
            .title,
        "Github"
    );
    assert_eq!(
        tool("fetch_url", Some("web"), None, ToolState::Complete, None)
            .1
            .symbol,
        "globe"
    );
    assert_eq!(
        tool(
            "run_job",
            Some("my-sandbox"),
            None,
            ToolState::Complete,
            None
        )
        .1
        .source,
        None
    );
    let long = tool(
        "search",
        Some("s"),
        Some(&format!("{{\"query\":\"{}\"}}", "é".repeat(400))),
        ToolState::Complete,
        None,
    )
    .1;
    assert_eq!(
        long.detail.as_deref().map(|d| d.chars().count()),
        Some(MAXIMUM_DETAIL + 2)
    );
    let truncated = tool(
        "search",
        Some("s"),
        Some(r#"{"query":"abc…"#),
        ToolState::Complete,
        None,
    )
    .1;
    assert_eq!(
        (
            truncated.detail.as_deref(),
            truncated.detail_covers_arguments
        ),
        (Some(r#"{"query":"abc…"#), false)
    );

    let input = |name: &str, arguments: Option<&str>| {
        let (a, p) = tool(name, Some("sandbox"), arguments, ToolState::Complete, None);
        p.input(&a)
    };
    assert_eq!(input("read_file", Some(r#"{"path":"a"}"#)), None);
    assert_eq!(input("list_files", Some("{}")), None);
    assert_eq!(input("run", None), None);
    assert_eq!(
        input(
            "edit",
            Some(r#"{"file_path":"a","old_string":"x = 1\ny = \"2\"","new_string":"x = 3"}"#)
        ),
        Some(("Change".into(), "- x = 1\n- y = \"2\"\n+ x = 3".into()))
    );
    assert_eq!(
        input(
            "javascript",
            Some(r#"{"code":"write('a.py', text)","text":"x = 1\n"}"#)
        )
        .map(|i| i.1),
        Some("write('a.py', text)\n\n— text —\nx = 1\n".into())
    );
    assert_eq!(
        input("javascript", Some(r#"{"code":"x","text":"t","path":"a"}"#)).map(|i| i.1),
        Some(r#"{"code":"x","text":"t","path":"a"}"#.into())
    );
    crate::i18n::set_french(true);
}

#[test]
fn keys_sort_as_foundation_sorts_them() {
    // `JSONSerialization` with `.sortedKeys` on this Mac (scratchpad probe `keys.swift`).
    let mut keys = vec![
        "a", "Z", "é", "k", "b", "path", "query", "B", "e", "f", "10", "9", "ａ", "E", "éa", "ea",
        "eb", "Éb", "_x", "-y", "x2", "x10", "ß", "ss", "z", "o",
    ];
    keys.sort_by(|a, b| sorted_keys_order(a, b));
    assert_eq!(
        keys,
        [
            "_x", "-y", "9", "10", "a", "ａ", "b", "B", "e", "E", "é", "ea", "éa", "eb", "Éb", "f",
            "k", "o", "path", "query", "ss", "ß", "x2", "x10", "z", "Z"
        ]
    );
}

#[test]
fn saved_activities_decode_as_the_app_decodes_them() {
    let a = ToolActivity::from_json(&json!({"id": "1", "toolName": "read", "state": "complete", "serverName": null, "arguments": "{}"})).unwrap();
    assert_eq!(
        (a.server_name, a.arguments.as_deref(), a.result),
        (None, Some("{}"), None)
    );
    assert!(
        ToolActivity::from_json(&json!({"id": "1", "toolName": "read", "state": "done"})).is_none(),
        "an unknown state fails to decode"
    );
    assert!(
        ToolActivity::from_json(
            &json!({"id": "1", "toolName": "read", "state": "running", "result": 3})
        )
        .is_none()
    );
}

/// `MLXL3_TOOL_ORACLE=<dir>` with `cases-<seed>.jsonl` and `swift-<lang>-<seed>.jsonl`.
#[test]
#[ignore]
fn swift_oracle() {
    let Some(dir) = std::env::var_os("MLXL3_TOOL_ORACLE").map(std::path::PathBuf::from) else {
        return;
    };
    let (mut compared, mut differences) = (0, vec![]);
    for seed in [1, 2] {
        let cases: Vec<Value> = std::fs::read_to_string(dir.join(format!("cases-{seed}.jsonl")))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        for lang in ["fr", "en"] {
            crate::i18n::set_french(lang == "fr");
            let want: Vec<Value> =
                std::fs::read_to_string(dir.join(format!("swift-{lang}-{seed}.jsonl")))
                    .unwrap()
                    .lines()
                    .map(|l| serde_json::from_str(l).unwrap())
                    .collect();
            assert_eq!(cases.len(), want.len());
            for (c, w) in cases.iter().zip(&want) {
                let state = match c["state"].as_str().unwrap() {
                    "running" => ToolState::Running,
                    "failed" => ToolState::Failed,
                    _ => ToolState::Complete,
                };
                let (a, p) = tool(
                    c["name"].as_str().unwrap(),
                    c["server"].as_str(),
                    c["arguments"].as_str(),
                    state,
                    c["result"].as_str(),
                );
                let kind = format!("{:?}", p.kind);
                let got = json!({"kind": kind[..1].to_lowercase() + &kind[1..], "symbol": p.symbol, "title": p.title, "monospaced": p.monospaced,
                    "isPath": p.is_path, "covers": p.detail_covers_arguments, "detail": p.detail, "source": p.source, "outcome": p.outcome,
                    "input": p.input(&a).map(|(t, x)| json!([t, x]))});
                compared += 1;
                if got != *w {
                    differences.push(format!("{lang} {c}\n  swift {w}\n  rune  {got}"))
                }
            }
        }
    }
    crate::i18n::set_french(true);
    eprintln!(
        "tool oracle: {compared} cases, {} differences",
        differences.len()
    );
    for d in differences.iter().take(20) {
        eprintln!("{d}")
    }
    assert!(compared >= 12_000);
    assert!(differences.is_empty());
}
