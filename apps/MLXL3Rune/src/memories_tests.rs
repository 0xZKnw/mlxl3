//! Memories against the app's own `Memories.swift` (oracle in `MLXL3_MEMORY_ORACLE`).

use serde_json::{Value, json};

use super::*;

fn entry(id: &str, text: &str) -> MemoryEntry {
    MemoryEntry {
        id: id.into(),
        text: text.into(),
        created_at: json!(0),
    }
}
const A: &str = "00000000-0000-0000-0000-00000000000A";
const B: &str = "00000000-0000-0000-0000-00000000000B";

#[test]
fn the_apps_rules() {
    assert_eq!(normalized("  a \n  b \r\n\n c  ").as_deref(), Some("a b c"));
    assert_eq!(normalized(" \n\t "), None);
    assert_eq!(normalized(&"x".repeat(500)).map(|t| t.len()), Some(500));
    assert_eq!(normalized(&"x".repeat(501)), None);
    assert_eq!(
        normalized(&"e\u{301}".repeat(500)).map(|t| t.chars().count()),
        Some(1000),
        "characters, not scalars"
    );
    assert!(valid(&[entry(A, "a"), entry(B, "b")]));
    assert!(
        !valid(&[entry(A, "a"), entry(&A.to_lowercase(), "b")]),
        "one id twice"
    );
    assert!(!valid(&[entry(A, " a")]), "not normalized");
    let block_text = block(
        &[entry(A, "first"), entry(B, "second")],
        &[B.to_lowercase(), "nope".into()],
    );
    assert_eq!(block_text, format!("{INSTRUCTION}\n- second"));
    assert_eq!(block(&[entry(A, "first")], &[]), "");
    assert_eq!(
        restored(Some(&[
            entry(A, "a"),
            entry(A, "b"),
            entry("bad", "c"),
            entry(B, " d")
        ])),
        [entry(A, "a")]
    );
    let many: Vec<MemoryEntry> = (0..70)
        .map(|i| entry(&format!("00000000-0000-0000-0000-{i:012}"), "m"))
        .collect();
    assert_eq!(restored(Some(&many)).len(), MAX_ENTRIES);
    assert!(refusal(&many).is_some());
    crate::i18n::set_french(false);
    assert_eq!(text_error("  "), "The memory is empty.");
    assert_eq!(
        summary(&[entry(A, "abc")]),
        "1 memory · 3 / 4000 characters"
    );
    crate::i18n::set_french(true);
}

#[test]
#[ignore]
fn swift_oracle() {
    let Some(dir) = std::env::var_os("MLXL3_MEMORY_ORACLE").map(std::path::PathBuf::from) else {
        return;
    };
    let cases: Vec<Value> = std::fs::read_to_string(dir.join("cases.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let want: Vec<Value> = std::fs::read_to_string(dir.join("swift.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap()["r"].clone())
        .collect();
    assert_eq!(cases.len(), want.len());
    let mut differences = vec![];
    for (c, w) in cases.iter().zip(&want) {
        let entries: Vec<MemoryEntry> = c["entries"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|e| entry(e["id"].as_str().unwrap(), e["text"].as_str().unwrap()))
                    .collect()
            })
            .unwrap_or_default();
        let got = match c["op"].as_str().unwrap() {
            "normalized" => {
                normalized(c["text"].as_str().unwrap()).map_or(Value::Null, Value::from)
            }
            "restored" => json!(
                restored(Some(&entries))
                    .iter()
                    .map(|e| e.id.to_uppercase())
                    .collect::<Vec<_>>()
            ),
            "valid" => json!(valid(&entries)),
            _ => json!(block(
                &entries,
                &c["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|i| i.as_str().unwrap().to_string())
                    .collect::<Vec<_>>()
            )),
        };
        if got != *w {
            differences.push(format!("{c}\n  swift {w}\n  rune  {got}"))
        }
    }
    eprintln!(
        "memory oracle: {} cases, {} differences",
        cases.len(),
        differences.len()
    );
    for d in differences.iter().take(10) {
        eprintln!("{d}")
    }
    assert!(cases.len() >= 4000 && differences.is_empty());
}

#[test]
fn memories_freeze_only_before_the_first_message() {
    let mut s = crate::State::default();
    s.ws.extra.insert(
        "memories".into(),
        serde_json::json!([{"id": A, "text": "likes tea", "createdAt": "2026-12-01T10:00:00Z"}]),
    );
    let fresh = crate::store::Conversation::new("new");
    let mut older = crate::store::Conversation::new("older");
    older
        .messages
        .push(crate::store::Message::new("user", "hi"));
    let (f, o) = (fresh.id.clone(), older.id.clone());
    s.ws.conversations = vec![fresh, older];
    s.freeze_memories(&f);
    s.freeze_memories(&o);
    assert_eq!(
        s.ws.conversations[0].extra["memoryIDs"],
        serde_json::json!([A])
    );
    assert!(
        !s.ws.conversations[1].extra.contains_key("memoryIDs"),
        "a conversation that began before memories keeps none"
    );
    s.ws.extra.insert("memories".into(), serde_json::json!([]));
    s.freeze_memories(&f);
    assert_eq!(
        s.ws.conversations[0].extra["memoryIDs"],
        serde_json::json!([A]),
        "frozen once"
    );
}
