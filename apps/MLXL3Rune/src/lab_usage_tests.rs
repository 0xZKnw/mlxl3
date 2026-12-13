//! The ledger against the app's own `LabUsage.swift` (oracle in `MLXL3_LAB_ORACLE`).

use serde_json::{Value, json};

use super::*;

fn sample(id: &str, day: i64, model: &str, prompt: i64, generated: i64, decode: f64) -> Sample {
    Sample {
        id: id.into(),
        day: Some(day),
        epoch: day as f64 * 86_400.0,
        model: model.into(),
        stats: Stats {
            ttft: 0.1,
            prefill_tps: 100.0,
            decode_tps: decode,
            prompt_tokens: prompt,
            generated_tokens: generated,
            cached: None,
            evaluated: None,
            end_to_end_ttft: None,
        },
    }
}

#[test]
fn a_turn_counts_once_per_day_and_model() {
    let mut l = Ledger::default();
    l.record(&sample("a", 10, "q", 100, 50, 40.0));
    l.record(&sample("b", 10, "q", 10, 1, 90.0));
    l.record(&sample("c", 12, "g", 0, 0, 10.0));
    l.record(&sample("d", 12, "", 5, 5, 10.0));
    assert_eq!(
        l.days.len(),
        1,
        "empty turns and nameless models are not counted"
    );
    let t = &l.days[&10]["q"];
    assert_eq!(
        (t.input, t.output, t.generations, t.cached),
        (110, 51, 2, None),
        "no cache split, no cache count"
    );
    assert_eq!(
        t.decode,
        Some(Decode {
            average: 40.0,
            maximum: 40.0,
            count: 1
        }),
        "a one-token reply has no speed"
    );
    let s = l.summary(Period::SevenDays, Some(12));
    assert_eq!(
        (s.active_days, s.busiest, s.previous),
        (1, Some((10, 161)), None)
    );
    assert_eq!(
        l.daily(Period::SevenDays, 12, 90)
            .iter()
            .map(|d| d.tokens)
            .collect::<Vec<_>>(),
        [0, 0, 0, 0, 161, 0, 0]
    );
    assert_eq!(Ledger::from_json(&l.to_json()), Some(l.clone()));
    assert_eq!(l.to_json()["days"]["10"]["q"]["generations"], json!(2));
    let mut legacy = Ledger::from_json(
        &json!({"days": {"10": {"q": {"inputTokens": 110, "outputTokens": 51, "generations": 2}}}}),
    )
    .unwrap();
    assert_eq!(legacy.includes_decode_rates, None);
    legacy.backfill_decode(&[
        sample("a", 10, "q", 100, 50, 40.0),
        sample("a", 10, "q", 100, 50, 80.0),
        sample("e", 10, "q", 1, 9, 60.0),
        sample("f", 10, "q", 1, 9, 70.0),
    ]);
    assert_eq!(
        legacy.days[&10]["q"].decode,
        Some(Decode {
            average: 50.0,
            maximum: 60.0,
            count: 2
        }),
        "one speed per sample id, at most one per generation"
    );
    assert_eq!(legacy.includes_decode_rates, Some(true));
    assert!(Ledger::from_json(&json!({"days": {"x": {}}})).is_none());
    assert_eq!(day(-1.0, 0), Some(-1));
    assert_eq!(day(86_399.0, 3600), Some(1));
}

fn case_samples(c: &Value) -> Vec<Sample> {
    c["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| Sample {
            id: s["id"].as_str().unwrap().into(),
            day: s["day"].as_i64(),
            epoch: s["epoch"].as_f64().unwrap(),
            model: s["model"].as_str().unwrap().into(),
            stats: Stats::from_json(&s["stats"]).unwrap(),
        })
        .collect()
}

fn totals(t: &Totals) -> Value {
    json!({"in": t.input, "out": t.output, "gen": t.generations, "cached": t.cached,
        "decode": t.decode.map(|d| json!([d.average, d.maximum, d.count]))})
}

/// The app adds speeds in its dictionaries' hash order, which changes from one launch to the
/// next (two runs of the oracle differ), so a combined mean agrees only to about 1e-12:
/// compare 10 significant digits.
fn rounded(v: Value) -> Value {
    match v {
        Value::Object(o) => Value::Object(
            o.into_iter()
                .map(|(k, v)| {
                    if k == "decode"
                        && let Value::Array(a) = &v
                        && a.len() == 3
                    {
                        return (
                            k,
                            json!([format!("{:.9e}", a[0].as_f64().unwrap()), a[1], a[2]]),
                        );
                    }
                    (k, rounded(v))
                })
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.into_iter().map(rounded).collect()),
        // JSONSerialization writes 3.0 as 3.
        Value::Number(n)
            if n.is_f64()
                && n.as_f64().unwrap().fract() == 0.0
                && n.as_f64().unwrap().abs() < 9.0e15 =>
        {
            json!(n.as_f64().unwrap() as i64)
        }
        v => v,
    }
}

#[test]
#[ignore]
fn swift_oracle() {
    let Some(dir) = std::env::var_os("MLXL3_LAB_ORACLE").map(std::path::PathBuf::from) else {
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
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(cases.len(), want.len());
    let names = [
        (Period::Today, "today"),
        (Period::SevenDays, "seven"),
        (Period::ThirtyDays, "thirty"),
        (Period::AllTime, "all"),
    ];
    let mut differences = vec![];
    for (c, w) in cases.iter().zip(&want) {
        let samples = case_samples(c);
        let l = Ledger::from_samples(&samples);
        let now = c["now"].as_f64().unwrap();
        let today = local_day(now);
        let mut got = serde_json::Map::new();
        got.insert("ledger".into(), l.to_json());
        got.insert("valid".into(), json!(l.valid()));
        got.insert("active".into(), json!(l.has_activity()));
        for (p, n) in names {
            let s = l.summary(p, today);
            got.insert(format!("summary-{n}"), json!({"totals": totals(&s.totals), "models": s.models.iter().map(|(m, t)| json!([m, totals(t)])).collect::<Vec<_>>(),
                "active": s.active_days, "busiest": s.busiest.map(|(d, t)| json!([d, t])), "previous": s.previous}));
            got.insert(
                format!("daily-{n}"),
                json!(
                    today
                        .map(|t| l.daily(p, t, c["limit"].as_i64().unwrap()))
                        .unwrap_or_default()
                        .iter()
                        .map(|d| json!([d.day, d.tokens, d.input, d.output]))
                        .collect::<Vec<_>>()
                ),
            );
            let (m, measured, retained) = median_first_text(&samples, p, today);
            got.insert(format!("median-{n}"), json!([m, measured, retained]));
        }
        let (got, w) = (rounded(Value::Object(got)), rounded(w.clone()));
        if got != w {
            let keys: Vec<String> = w
                .as_object()
                .unwrap()
                .iter()
                .filter(|(k, v)| got.get(k.as_str()) != Some(v))
                .map(|(k, _)| k.clone())
                .collect();
            differences.push(format!(
                "{keys:?}\n  swift {}\n  rune  {}",
                keys.first().map(|k| w[k].to_string()).unwrap_or_default(),
                keys.first().map(|k| got[k].to_string()).unwrap_or_default()
            ));
        }
    }
    eprintln!(
        "lab oracle: {} cases, {} differences",
        cases.len(),
        differences.len()
    );
    for d in differences.iter().take(8) {
        eprintln!("{}", d.chars().take(1200).collect::<String>())
    }
    assert!(cases.len() >= 1500 && differences.is_empty());
}
