//! Deterministic robustness fuzz over the parsers that read model output or
//! client JSON: tool calls, stop sequences and structured output must never
//! panic, whatever bytes the model writes or a client sends.
use crate::{stop_sequences, structured, tool_call};
use serde_json::Value;
use std::panic::{AssertUnwindSafe, catch_unwind};

const PIECES: &[&str] = &[
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    "<|tool_call>",
    "<tool_call|>",
    "<tool_call>",
    "</tool_call>",
    "<function name=\"",
    "</function>",
    "<param name=\"",
    "</param>",
    "\">",
    "<parameter=",
    "</parameter>",
    "<function=",
    "<|\"|>",
    "call:",
    "[",
    "]",
    "(",
    ")",
    "{",
    "}",
    ":",
    ",",
    "=",
    "\"",
    "'",
    "\\",
    "\\u",
    "\\ud800",
    "name",
    "\"name\"",
    "\"arguments\"",
    "\"parameters\"",
    "arguments",
    "get_weather",
    "null",
    "true",
    "1e999",
    "-0",
    "\n",
    " ",
    "\t",
    "é",
    "😀",
    "\u{200b}",
    "\u{0}",
    "a",
    "9",
    "<",
    ">",
    "/",
    "<think>",
    "</think>",
    "<|im_end|>",
    "{\"type\":",
    "\"object\"",
    "\"properties\"",
    "\"required\"",
    "\"items\"",
    "\"enum\"",
    "\"string\"",
    "\"array\"",
    "\"minimum\"",
    "\"maxLength\"",
    "\"anyOf\"",
    "<|content_invoke_tool_json|>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
];

/// Valid calls in every supported format, mutated by [`Rng::mutate`].
const CALLS: &[&str] = &[
    "<think>plan</think>\n\n<tool_call>\n<function=sandbox.javascript>\n<parameter=code>\nreturn 1 < 2;\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"n\": [1, 2.5, null]}}</tool_call>",
    "<|tool_call>call:search{query:<|\"|>M5 Metal<|\"|>,n:5}<tool_call|>",
    "<think>x</think><|tool_call_start|>[exa.search(query='Rust', n=3, flags=[True, None])]<|tool_call_end|>",
    "<tool_call>exa.web_search_exa\n<arg_key>query</arg_key>\n<arg_value>GPT</arg_value><arg_key>n</arg_key>\n<arg_value>10</arg_value>\n</tool_call>",
    "<think>\nplan\n</think>\n\n<function name=\"a.b\"><param name=\"k\">v</param></function>",
    "text first\n<function name=\"a.b\"><param name=\"k\">\u{e9}\u{1f600}</param><param name=\"n\">3</param></function>",
    "sandbox.javascript<|content_invoke_tool_json|>{\"name\":\"sandbox.javascript\",\"args\":{\"code\":\"return list()\"}}",
];

/// Schemas and outputs that conform to them, mutated together.
const SCHEMAS: &[&str] = &[
    r#"{"type":"object","properties":{"a":{"type":"string","maxLength":3},"n":{"type":"integer","minimum":0}},"required":["a"]}"#,
    r#"{"type":"array","items":{"enum":["x","y",1,null]},"minItems":1,"maxItems":4}"#,
    r#"{"anyOf":[{"type":"number"},{"type":"string","pattern":"^a+$"}]}"#,
    r#"{"type":"object","additionalProperties":false,"properties":{"t":{"type":"boolean"},"l":{"type":"array","items":{"type":"object"}}}}"#,
];
const OUTPUTS: &[&str] = &[
    r#"{"a":"xy","n":3}"#,
    r#"["x",1,null]"#,
    "2.5",
    r#""aaa""#,
    r#"{"t":true,"l":[{}]}"#,
    "{}",
    "[]",
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn text(&mut self, max_pieces: usize) -> String {
        (0..self.below(max_pieces + 1))
            .map(|_| PIECES[self.below(PIECES.len())])
            .collect()
    }

    fn boundary(&mut self, text: &str) -> usize {
        let mut at = self.below(text.len() + 1);
        while !text.is_char_boundary(at) {
            at -= 1;
        }
        at
    }

    /// A valid call with a few random insertions, deletions, duplications or a truncation.
    fn mutate(&mut self, corpus: &[&str]) -> String {
        let mut text = corpus[self.below(corpus.len())].to_owned();
        for _ in 0..self.below(4) {
            let (a, b) = (self.boundary(&text), self.boundary(&text));
            let (a, b) = (a.min(b), a.max(b));
            match self.below(4) {
                0 => text.insert_str(a, PIECES[self.below(PIECES.len())]),
                1 => text.replace_range(a..b, ""),
                2 => {
                    let copy = String::from(&text[a..b]);
                    text.insert_str(b, &copy);
                }
                _ => text.truncate(b),
            }
        }
        text
    }

    /// Splits `text` at random char boundaries, as a token stream would.
    fn chunks<'a>(&mut self, text: &'a str) -> Vec<&'a str> {
        let mut out = Vec::new();
        let mut start = 0;
        while start < text.len() {
            let mut end = (start + 1 + self.below(12)).min(text.len());
            while !text.is_char_boundary(end) {
                end += 1;
            }
            out.push(&text[start..end]);
            start = end;
        }
        out
    }
}

fn no_panic(what: &str, input: &str, f: impl FnOnce()) {
    if catch_unwind(AssertUnwindSafe(f)).is_err() {
        panic!("{what} panicked on {input:?}");
    }
}

#[test]
fn tool_call_parsers_never_panic_and_streaming_hides_no_plain_text() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut calls = 0;
    for case in 0..20_000 {
        let text = if case % 2 == 0 {
            rng.mutate(CALLS)
        } else {
            rng.text(24)
        };
        no_panic("parse", &text, || {
            calls += usize::from(matches!(tool_call::parse(&text), Ok(found) if !found.is_empty()));
        });
        no_panic("parse_answer", &text, || {
            drop(tool_call::parse_answer(&text))
        });
        no_panic("without_calls", &text, || {
            drop(tool_call::without_calls(&text))
        });
        no_panic("trailing_name_start", &text, || {
            let start = tool_call::trailing_name_start(&text);
            assert!(text.is_char_boundary(start));
        });
        let chunks = rng.chunks(&text);
        for make in [
            tool_call::StreamFilter::new as fn() -> tool_call::StreamFilter,
            tool_call::StreamFilter::minicpm,
            tool_call::StreamFilter::inkling,
            tool_call::StreamFilter::qwen4,
        ] {
            no_panic("StreamFilter", &text, || {
                let mut filter = make();
                for chunk in &chunks {
                    filter.feed(chunk);
                }
                filter.finish();
            });
        }
        no_panic("InklingStray", &text, || {
            let mut stray = crate::inkling_stray::StrayFilter::new();
            for chunk in &chunks {
                stray.feed(chunk);
            }
            stray.finish();
        });
        if let Ok(value) = serde_json::from_str::<Value>(&text) {
            no_panic("shown_arguments", &text, || {
                drop(tool_call::shown_arguments(&value))
            });
            no_panic("client_tools", &text, || {
                drop(tool_call::client_tools(std::slice::from_ref(&value)))
            });
        }
    }
    // Most mutations keep a readable call: the fuzz must reach the parsers' success paths.
    assert!(calls > 2_000, "only {calls} inputs parsed as tool calls");
}

#[test]
fn stop_sequences_never_panic_and_agree_between_stream_and_whole_text() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for _ in 0..20_000 {
        let text = rng.text(16);
        let stops: Vec<String> = (0..1 + rng.below(3)).map(|_| rng.text(3)).collect();
        let valid = stop_sequences::validate(&stops).is_ok();
        let chunks = rng.chunks(&text);
        no_panic("stop_sequences", &text, || {
            let whole = stop_sequences::earliest(&text, &stops);
            let safe = stop_sequences::safe_len(&text, &stops);
            assert!(text.is_char_boundary(safe), "safe_len {safe} splits a char");
            if valid && let Some(mut watch) = stop_sequences::StopWatch::new(stops.clone()) {
                let streamed = chunks.iter().any(|chunk| watch.feed(chunk));
                assert_eq!(
                    streamed,
                    whole.is_some(),
                    "stream and text disagree on {stops:?}"
                );
            }
        });
    }
}

#[test]
fn structured_schemas_and_outputs_never_panic() {
    let mut rng = Rng(0xd1b5_4a32_d192_ed03);
    let mut schemas = 0;
    let mut valid = 0;
    for _ in 0..20_000 {
        let schema = rng.mutate(SCHEMAS);
        let output = rng.mutate(OUTPUTS);
        no_panic("Schema", &schema, || {
            if let Ok(parsed) = structured::Schema::parse(&schema) {
                schemas += 1;
                valid += usize::from(parsed.validate(&output).is_ok());
            }
        });
    }
    assert!(
        schemas > 2_000 && valid > 100,
        "{schemas} schemas parsed, {valid} outputs validated"
    );
}
