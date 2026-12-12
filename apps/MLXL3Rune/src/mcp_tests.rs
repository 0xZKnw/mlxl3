//! `mcp.json` as the app reads and writes it, the page's form, and the validation against the
//! app's own `MCPManager.swift` (oracle in `MLXL3_MCP_ORACLE`).

use std::os::unix::fs::PermissionsExt;

use serde_json::json;

use super::*;
use crate::mcp_view::{Fields, check_answer, fields_of, sync, with_transport};

fn temp() -> PathBuf {
    let d = std::env::temp_dir().join(format!("rune-mcp-{}", crate::store::uuid()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn call_timeouts_are_what_the_engine_accepts() {
    for (v, ok) in [
        (None, true),
        (Some(json!(null)), true),
        (Some(json!(1)), true),
        (Some(json!(120)), true),
        (Some(json!(0)), false),
        (Some(json!(121)), false),
        (Some(json!(-1)), false),
        (Some(json!(1.5)), false),
        (Some(json!("5")), false),
        (Some(json!(true)), false),
    ] {
        assert_eq!(valid_call_timeout(v.as_ref()), ok, "{v:?}");
    }
}

#[test]
fn servers_are_saved_privately_and_atomically() {
    let d = temp();
    let path = d.join("conf/mcp.json");
    assert_eq!(servers(&path).unwrap().len(), 0, "no file: no server");
    save_server(
        "exa-2",
        Some(r#"{"url":"https://mcp.exa.ai/mcp","enabled":true}"#),
        &path,
    )
    .unwrap();
    save_server(
        "local",
        Some(r#"{"command":"npx","args":["-y","pkg"]}"#),
        &path,
    )
    .unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(
        text,
        "{\n  \"mcpServers\" : {\n    \"exa-2\" : {\n      \"enabled\" : true,\n      \"url\" : \"https:\\/\\/mcp.exa.ai\\/mcp\"\n    },\n    \"local\" : {\n      \"args\" : [\n        \"-y\",\n        \"pkg\"\n      ],\n      \"command\" : \"npx\"\n    }\n  },\n  \"version\" : 1\n}"
    );
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(d.join("conf/mcp.lock").exists());
    assert_eq!(
        servers(&path).unwrap().keys().cloned().collect::<Vec<_>>(),
        ["exa-2", "local"]
    );
    save_server("local", None, &path).unwrap();
    assert_eq!(servers(&path).unwrap().len(), 1);
    for bad in ["", "a b", "é", "a/b"] {
        assert_eq!(save_server(bad, None, &path), Err(invalid()), "{bad:?}")
    }
    assert_eq!(
        save_server("x", Some(r#"{"url":"http://example.com"}"#), &path),
        Err(invalid())
    );
    assert!(
        std::fs::read_dir(d.join("conf")).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")),
        "no temporary file left"
    );
    // A file the app cannot read is never replaced.
    std::fs::write(&path, r#"{"version":2,"mcpServers":{}}"#).unwrap();
    assert_eq!(
        save_server("y", Some(r#"{"command":"x"}"#), &path),
        Err(invalid())
    );
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        r#"{"version":2,"mcpServers":{}}"#
    );
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn exa_is_added_once_and_an_unreadable_file_is_kept() {
    let d = temp();
    let path = d.join("a/mcp.json");
    ensure_exa(&path).unwrap();
    assert_eq!(
        servers(&path).unwrap()["exa"],
        json!({"url": "https://mcp.exa.ai/mcp", "enabled": true})
    );
    save_server(
        "exa",
        Some(r#"{"url":"https://other.example/mcp","enabled":false}"#),
        &path,
    )
    .unwrap();
    ensure_exa(&path).unwrap();
    assert_eq!(
        servers(&path).unwrap()["exa"]["enabled"],
        json!(false),
        "the user's Exa stays"
    );
    std::fs::write(&path, "{nope").unwrap();
    assert!(ensure_exa(&path).is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{nope");
    for other in [
        r#"{"version": 2, "mcpServers": {}}"#,
        r#"{"version": 1, "mcpServers": []}"#,
        r#"{"mcpServers": {}}"#,
    ] {
        std::fs::write(&path, other).unwrap();
        assert!(ensure_exa(&path).is_err(), "{other}");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            other,
            "a file of another version is never rewritten"
        );
    }
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn the_form_and_the_json_follow_each_other() {
    let start = fields_of("{\n  \"url\": \"\",\n  \"enabled\": true\n}");
    let typed = sync(
        &start,
        &Fields {
            url: "https://a.b/mcp".into(),
            ..start.clone()
        },
    );
    assert_eq!(
        typed.config,
        "{\n  \"enabled\" : true,\n  \"url\" : \"https:\\/\\/a.b\\/mcp\"\n}"
    );
    let local = fields_of(&with_transport(&typed.config, false));
    assert_eq!(
        (
            local.url.as_str(),
            local.command.as_str(),
            local.args.as_str()
        ),
        ("", "", "")
    );
    assert!(!local.config.contains("url"));
    let args = sync(
        &local,
        &Fields {
            args: "-y\npkg".into(),
            ..local.clone()
        },
    );
    assert_eq!(
        serde_json::from_str::<Value>(&args.config).unwrap()["args"],
        json!(["-y", "pkg"])
    );
    let cleared = sync(
        &args,
        &Fields {
            args: String::new(),
            ..args.clone()
        },
    );
    assert_eq!(
        serde_json::from_str::<Value>(&cleared.config).unwrap()["args"],
        json!([])
    );
    // An edit of the JSON wins and refreshes the fields.
    let edited = sync(
        &cleared,
        &Fields {
            config: r#"{"command":"uvx","args":["a"]}"#.into(),
            ..cleared.clone()
        },
    );
    assert_eq!(
        (edited.command.as_str(), edited.args.as_str()),
        ("uvx", "a")
    );
    assert_eq!(
        check_answer(br#"{"tools":[{"function":{"name":"t"}}],"errors":{"z":"b","a":"c"}}"#)
            .unwrap(),
        (
            vec![Tool {
                name: "t".into(),
                description: None
            }],
            "a: c\nz: b".into()
        )
    );
    assert!(check_answer(b"{}").is_err() && check_answer(b"not json").is_err());
}

#[test]
#[ignore]
fn swift_oracle() {
    let Some(dir) = std::env::var_os("MLXL3_MCP_ORACLE").map(PathBuf::from) else {
        return;
    };
    let cases: Vec<String> = std::fs::read_to_string(dir.join("cases.txt"))
        .unwrap()
        .split('\n')
        .filter(|l| !l.is_empty())
        .map(String::from)
        .collect();
    let want: Vec<String> = std::fs::read_to_string(dir.join("swift.txt"))
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(cases.len(), want.len());
    let mut differences = vec![];
    for (c, w) in cases.iter().zip(&want) {
        let got = if check_server(c).is_ok() {
            "ok"
        } else {
            "invalid"
        };
        if got != w {
            differences.push(format!("{c}\n  swift {w}  rune {got}"))
        }
    }
    eprintln!(
        "mcp oracle: {} cases, {} ok, {} differences",
        cases.len(),
        want.iter().filter(|w| *w == "ok").count(),
        differences.len()
    );
    for d in differences.iter().take(12) {
        eprintln!("{d}")
    }
    assert!(cases.len() >= 3000 && differences.is_empty());
}
