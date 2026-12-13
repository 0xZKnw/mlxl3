use serde_json::json;

use super::*;

#[test]
fn foundation_dates_and_shares() {
    assert_eq!(parse_iso8601("1970-01-01T00:00:00Z"), Some(0.0));
    assert_eq!(parse_iso8601("2026-12-10T09:30:05Z"), Some(1_796_895_005.0));
    assert_eq!(
        parse_iso8601("2026-12-10T10:30:05+01:00"),
        Some(1_796_895_005.0)
    );
    assert_eq!(parse_iso8601("2026-12-10T09:30:05"), None);
    assert_eq!(parse_iso8601("2026-13-10T09:30:05Z"), None);
    crate::i18n::set_french(false);
    assert_eq!(share(0.125), "12.5%");
    assert_eq!(share(0.0004), "< 0.1%");
    assert_eq!(share(0.9995), "> 99.9%");
    assert_eq!(share(1.0), "100%");
    assert_eq!(change(150, Some(100)), Some(0.5));
    assert_eq!(change(150, Some(0)), None);
    assert_eq!(duration(0.0004), "< 1 ms");
    assert_eq!(duration(0.21), "210 ms");
    assert_eq!(duration(1.5), "1.5 s");
    crate::i18n::set_french(true);
    assert_eq!(share(0.125), "12,5\u{202F}%");
    assert_eq!(decimal(1234.56, 1, 1), "1\u{202F}234,6");
}

fn stats(decode: f64) -> serde_json::Value {
    json!({"ttft_seconds": 0.2, "prefill_tps": 900.0, "decode_tps": decode, "prompt_tokens": 100, "generated_tokens": 40, "cached_prompt_tokens": 60, "evaluated_prompt_tokens": 40})
}

#[test]
fn a_finished_turn_is_recorded_saved_and_restored() {
    let mut s = crate::State::default();
    s.ws.model = Some("Qwen3.6-35B".into());
    s.lab_record("A0000000-0000-0000-0000-000000000001", &stats(60.0), false);
    s.lab_record("A0000000-0000-0000-0000-000000000002", &stats(40.0), true);
    assert_eq!(
        s.lab.samples.len(),
        1,
        "a reply that filled the context is counted but not kept"
    );
    let saved = &s.ws.extra["labSamples"][0];
    assert_eq!(saved["model"], "Qwen3.6-35B");
    assert!(
        saved["date"].as_str().unwrap().ends_with('Z')
            && saved["localDay"].is_i64()
            && saved["hardware"].as_str().unwrap().ends_with(" B")
    );
    let today = s.lab_today();
    let summary = s.lab.ledger.summary(Period::Today, today);
    assert_eq!(
        (
            summary.totals.generations,
            summary.totals.input,
            summary.totals.cached
        ),
        (2, 200, Some(120))
    );
    assert_eq!(
        summary.totals.decode.map(|d| (d.average, d.count)),
        Some((50.0, 2))
    );
    let mut t = crate::State::default();
    t.ws.extra = s.ws.extra.clone();
    t.ws.extra["labSamples"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "bad"}));
    t.lab_restore();
    assert_eq!(t.lab.ledger, s.lab.ledger);
    assert_eq!(
        t.lab.samples, s.lab.samples,
        "an unreadable sample is dropped"
    );
    for i in 0..1005 {
        s.lab_record(
            &format!("B0000000-0000-0000-0000-{i:012}"),
            &stats(10.0),
            false,
        )
    }
    assert_eq!(s.lab.samples.len(), usage::MAX_SAMPLES);
    assert_eq!(
        s.lab.samples[0]["id"], "B0000000-0000-0000-0000-000000000005",
        "the oldest leave first"
    );
    let mut u = crate::State::default();
    let many: Vec<Value> = (0..1003)
        .map(|i| {
            let mut v = s.lab.samples[0].clone();
            v["id"] = json!(format!("C0000000-0000-0000-0000-{i:012}"));
            v
        })
        .collect();
    u.ws.extra.insert("labSamples".into(), json!(many));
    u.lab_restore();
    assert_eq!(
        u.lab.samples.len(),
        usage::MAX_SAMPLES,
        "a longer saved list is capped on restore"
    );
}
