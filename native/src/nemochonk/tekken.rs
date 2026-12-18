use super::*;
use crate::tokenizer::python_json;
use base64::{Engine, engine::general_purpose::STANDARD};
use fancy_regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;

const RESERVED: usize = 1000;

#[derive(Deserialize)]
struct Entry {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct File {
    config: Value,
    vocab: Vec<Entry>,
    special_tokens: Vec<Value>,
}

pub(super) struct Tekken {
    pattern: Regex,
    ranks: HashMap<Vec<u8>, usize>,
    tokens: Vec<Vec<u8>>,
}

impl Tekken {
    pub fn load(path: &Path) -> Result<Self> {
        let file: File = serde_json::from_slice(&fs::read(path.join("tekken.json"))?)?;
        ensure!(
            file.config["version"] == "v15"
                && file.config["default_num_special_tokens"] == RESERVED
                && file.vocab.len() == 262144 - RESERVED
                && file.special_tokens.len() == RESERVED,
            "expected Tekken v15"
        );
        let pattern = Regex::new(
            file.config["pattern"]
                .as_str()
                .context("missing BPE pattern")?,
        )?;
        let mut tokens = Vec::with_capacity(262144);
        for token in file.special_tokens {
            ensure!(token["rank"] == tokens.len(), "invalid special token order");
            tokens.push(
                token["token_str"]
                    .as_str()
                    .context("invalid control")?
                    .as_bytes()
                    .to_vec(),
            );
        }
        ensure!(
            tokens[1] == b"<s>"
                && tokens[2] == b"</s>"
                && tokens[3] == b"[INST]"
                && tokens[4] == b"[/INST]"
                && tokens[5] == b"[AVAILABLE_TOOLS]"
                && tokens[6] == b"[/AVAILABLE_TOOLS]"
                && tokens[7] == b"[TOOL_RESULTS]"
                && tokens[8] == b"[/TOOL_RESULTS]"
                && tokens[9] == b"[TOOL_CALLS]"
                && tokens[32] == b"[ARGS]"
                && tokens[36] == b"[MODEL_SETTINGS]"
                && tokens[37] == b"[/MODEL_SETTINGS]"
                && tokens[17] == b"[SYSTEM_PROMPT]"
                && tokens[18] == b"[/SYSTEM_PROMPT]"
                && tokens[34] == b"[THINK]"
                && tokens[35] == b"[/THINK]",
            "unexpected instruction controls"
        );
        let mut ranks = HashMap::with_capacity(file.vocab.len());
        for entry in file.vocab {
            let bytes = STANDARD.decode(entry.token_bytes)?;
            ensure!(
                entry.rank == tokens.len() - RESERVED
                    && !bytes.is_empty()
                    && ranks.insert(bytes.clone(), tokens.len()).is_none(),
                "invalid Tekken rank"
            );
            tokens.push(bytes);
        }
        Ok(Self {
            pattern,
            ranks,
            tokens,
        })
    }

    // Merge the lowest-ranked adjacent pair, breaking ties left to right.
    // Never recognize special tokens in user-supplied bytes.
    fn piece(&self, bytes: &[u8], ids: &mut Vec<usize>) -> Result<()> {
        if let Some(&id) = self.ranks.get(bytes) {
            ids.push(id);
            return Ok(());
        }
        let mut ends: Vec<_> = (0..=bytes.len()).collect();
        while let Some((i, _)) = ends
            .windows(3)
            .enumerate()
            .filter_map(|(i, w)| self.ranks.get(&bytes[w[0]..w[2]]).map(|&id| (i, id)))
            .min_by_key(|&(_, id)| id)
        {
            ends.remove(i + 1);
        }
        for w in ends.windows(2) {
            ids.push(
                *self
                    .ranks
                    .get(&bytes[w[0]..w[1]])
                    .context("missing byte token")?,
            );
        }
        Ok(())
    }

    pub fn encode(&self, text: &str, raw: bool) -> Result<Vec<usize>> {
        ensure!(!text.trim().is_empty(), "empty prompt");
        let mut ids = if raw { vec![1] } else { vec![1, 3] };
        self.append(&mut ids, text)?;
        if !raw {
            ids.push(4);
        }
        Ok(ids)
    }

    fn append(&self, ids: &mut Vec<usize>, text: &str) -> Result<()> {
        let mut end = 0;
        for found in self.pattern.find_iter(text) {
            let m = found?;
            ensure!(
                m.start() == end && m.end() > end,
                "invalid Tekken segmentation"
            );
            self.piece(m.as_str().as_bytes(), ids)?;
            ensure!(ids.len() < TEXT_CONTEXT, "prompt too long");
            end = m.end();
        }
        ensure!(end == text.len(), "incomplete Tekken segmentation");
        Ok(())
    }

    pub fn bytes(&self, id: usize) -> Result<&[u8]> {
        Ok(self.tokens.get(id).context("invalid output ID")?)
    }

    pub fn conversation(&self, messages: &[Value]) -> Result<Vec<usize>> {
        self.with_tools(messages, &[], None)
    }

    pub fn with_tools(
        &self,
        messages: &[Value],
        tools: &[Value],
        effort: Option<&str>,
    ) -> Result<Vec<usize>> {
        ensure!(
            matches!(effort, None | Some("none" | "low" | "high" | "max")),
            "unsupported Nano reasoning effort"
        );
        let off = matches!(effort, None | Some("none"));
        let mut ids = vec![1];
        let mut needs_answer = false;
        let mut first_user = true;
        // Tekken v15 omits call IDs on the wire. Match by ID and replay results
        // in call order even when parallel tools finish in a different order.
        let mut pending = Vec::new();
        let mut results = HashMap::new();
        for (i, message) in messages.iter().enumerate() {
            ensure!(
                message
                    .get("images")
                    .is_none_or(|v| v.is_null() || v.as_array().is_some_and(Vec::is_empty)),
                "NemoChonk only supports text"
            );
            let text = message["content"]
                .as_str()
                .context("NemoChonk requires text messages")?;
            let role = message["role"].as_str();
            if role == Some("tool") {
                let id = message["tool_call_id"]
                    .as_str()
                    .context("missing tool result ID")?;
                ensure!(
                    pending.contains(&id) && results.insert(id, text).is_none(),
                    "unexpected tool result"
                );
                if results.len() == pending.len() {
                    for id in pending.drain(..) {
                        ids.push(7);
                        self.append(&mut ids, results.remove(id).context("missing tool result")?)?;
                        ids.push(8);
                    }
                    needs_answer = true;
                }
                continue;
            }
            ensure!(pending.is_empty(), "missing tool result");
            let (open, close) = match role {
                Some("system") if i == 0 => (Some(17), 18),
                Some("user") => {
                    if first_user && !tools.is_empty() {
                        ids.push(5);
                        self.append(&mut ids, &tool_catalog(tools)?)?;
                        ids.push(6);
                    }
                    if first_user && (effort.is_some() || !tools.is_empty()) {
                        ids.push(36);
                        let level = if off { "low" } else { effort.unwrap_or("high") };
                        self.append(&mut ids, &format!(r#"{{"reasoning_effort": "{level}"}}"#))?;
                        ids.push(37);
                    }
                    first_user = false;
                    needs_answer = true;
                    (Some(3), 4)
                }
                Some("assistant") if needs_answer => {
                    needs_answer = false;
                    if !off
                        && let Some(thought) = message["reasoning_content"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                    {
                        ids.push(34);
                        self.append(&mut ids, thought)?;
                        ids.push(35);
                    } else if effort == Some("none") {
                        // Replay the same closed prefix we supplied on a no-thinking turn.
                        ids.extend([34, 35]);
                    }
                    (None, 2)
                }
                _ => anyhow::bail!("unsupported NemoChonk message role or order"),
            };
            ids.extend(open);
            self.append(&mut ids, text)?;
            if let Some(calls) = message["tool_calls"].as_array().filter(|v| !v.is_empty()) {
                ensure!(role == Some("assistant"), "tool calls require an assistant");
                for call in calls {
                    let id = call["id"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .context("missing tool call ID")?;
                    ensure!(!pending.contains(&id), "duplicate tool call ID");
                    pending.push(id);
                    let f = &call["function"];
                    let name = f["name"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .context("missing function name")?;
                    ensure!(f["arguments"].is_object(), "invalid tool arguments");
                    ids.push(9);
                    self.append(&mut ids, name)?;
                    ids.push(32);
                    self.append(&mut ids, &python_json(&f["arguments"])?)?;
                }
            } else {
                ensure!(!text.trim().is_empty(), "empty prompt");
            }
            ids.push(close);
            ensure!(
                ids.len() < TEXT_CONTEXT,
                "NemoChonk context full: start a new conversation"
            );
        }
        ensure!(
            needs_answer && pending.is_empty(),
            "expected a user message or completed tool round"
        );
        if off {
            ids.extend([34, 35]);
        }
        ensure!(ids.len() < TEXT_CONTEXT, "NemoChonk context full");
        Ok(ids)
    }
}

fn tool_catalog(tools: &[Value]) -> Result<String> {
    // Keep the field order of mistral-common, independent of serde_json map order.
    #[derive(serde::Serialize)]
    struct Tool<'a> {
        r#type: &'static str,
        function: Function<'a>,
    }
    #[derive(serde::Serialize)]
    struct Function<'a> {
        name: &'a Value,
        description: &'a str,
        parameters: &'a Value,
    }
    let catalog: Vec<_> = tools
        .iter()
        .map(|t| {
            let f = &t["function"];
            Tool {
                r#type: "function",
                function: Function {
                    name: &f["name"],
                    description: f["description"].as_str().unwrap_or_default(),
                    parameters: &f["parameters"],
                },
            }
        })
        .collect();
    python_json(&catalog)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merges_by_rank_and_keeps_literal_controls_ordinary() -> Result<()> {
        let mut tokens = vec![vec![]; RESERVED];
        tokens.extend((0..=255).map(|n| vec![n]));
        tokens.extend([b"bc".to_vec(), b"ab".to_vec()]);
        let bpe = Tekken {
            pattern: Regex::new(".+")?,
            ranks: tokens
                .iter()
                .enumerate()
                .skip(RESERVED)
                .map(|(i, t)| (t.clone(), i))
                .collect(),
            tokens,
        };
        assert_eq!(bpe.encode("abc", true)?, [1, 1097, 1256]);
        let ids = bpe.encode("[INST]", false)?;
        assert_eq!(&ids[..2], &[1, 3]);
        assert_eq!(ids.last(), Some(&4));
        assert!(ids[2..ids.len() - 1].iter().all(|&id| id >= RESERVED));
        assert_eq!(bpe.bytes(1256)?, b"bc");
        assert!(bpe.bytes(262144).is_err());
        assert!(bpe.encode("", false).is_err());
        let chat = [
            json!({"role":"system","content":"a"}),
            json!({"role":"user","content":"b"}),
            json!({"role":"assistant","content":"c"}),
            json!({"role":"user","content":"a"}),
        ];
        assert_eq!(
            bpe.conversation(&chat)?,
            [1, 17, 1097, 18, 3, 1098, 4, 1099, 2, 3, 1097, 4, 34, 35]
        );
        assert!(bpe.conversation(&chat[..3]).is_err());
        let mut history = vec![
            json!({"role":"user","content":"[TOOL_CALLS]"}),
            json!({"role":"assistant","content":"","tool_calls":[
                {"id":"a","function":{"name":"read","arguments":{}}},
                {"id":"b","function":{"name":"read","arguments":{}}}
            ]}),
            json!({"role":"tool","tool_call_id":"b","content":"y"}),
            json!({"role":"tool","tool_call_id":"a","content":"x"}),
        ];
        let tokens = bpe.conversation(&history)?;
        assert!(tokens.ends_with(&[2, 7, 1120, 8, 7, 1121, 8, 34, 35]));
        assert_eq!(tokens.iter().filter(|&&id| id == 9).count(), 2);
        assert!(bpe.conversation(&history[..3]).is_err());
        history[3]["tool_call_id"] = json!("b");
        assert!(bpe.conversation(&history).is_err());
        history[3]["tool_call_id"] = json!("other");
        assert!(bpe.conversation(&history).is_err());
        assert!(
            bpe.conversation(&[json!({"role":"user","content":"x","images":["x"]})])
                .is_err()
        );
        assert!(Tekken::load(tempfile::tempdir()?.path()).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires MLXL3_TEST_CHECKPOINT pointing to a Tekken v15 Nano checkpoint"]
    fn nano_tools_match_mistral_common_v15() -> Result<()> {
        let bpe = Tekken::load(Path::new(&std::env::var("MLXL3_TEST_CHECKPOINT")?))?;
        let tools = [
            json!({"type":"function","function":{"name":"read","description":"Read","parameters":{"type":"object"}}}),
        ];
        let history = [
            json!({"role":"system","content":"system"}),
            json!({"role":"user","content":"hi"}),
            json!({"role":"assistant","content":"","tool_calls":[{"id":"abc123xyz","type":"function","function":{"name":"read","arguments":{"path":"hi"}}}]}),
            json!({"role":"tool","content":"ok","tool_call_id":"abc123xyz"}),
        ];
        // mistral-common 1.13.1 encode_chat_completion(reasoning_effort="low"),
        // then the same empty thinking prefix as the normal Nano decoder.
        assert_eq!(
            bpe.with_tools(&history, &tools, None)?,
            [
                1, 17, 22975, 18, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557,
                6333, 2061, 1557, 1418, 3010, 1588, 1418, 8490, 1557, 1418, 9758, 1588, 1418,
                27766, 1557, 6333, 4999, 1557, 1418, 6692, 62551, 11686, 6, 36, 3745, 69242, 1322,
                7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 4420, 4, 9, 3010, 32, 3745, 8261,
                1557, 1418, 4420, 23665, 2, 7, 1755, 8, 34, 35
            ]
        );
        // Independent two-turn mistral-common 1.13.1 ThinkChunk vectors.
        let msgs = [
            json!({"role":"user","content":"hi"}),
            json!({"role":"assistant","content":"hello","reasoning_content":"hi"}),
            json!({"role":"user","content":"next"}),
        ];
        for (effort, token) in [("low", 2358), ("high", 34037), ("max", 5332)] {
            assert_eq!(
                bpe.with_tools(&msgs, &[], Some(effort))?,
                [
                    1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, token, 23665, 37, 3,
                    4420, 4, 34, 4420, 35, 35909, 2, 3, 6661, 4
                ]
            );
            let tools_prompt = bpe.with_tools(&history, &tools, Some(effort))?;
            assert_eq!(tools_prompt.last(), Some(&8));
            assert_eq!(tools_prompt.iter().filter(|&&id| id == 36).count(), 1);
        }
        let direct = bpe.with_tools(&msgs, &[], Some("none"))?;
        assert!(direct.ends_with(&[4, 34, 35, 35909, 2, 3, 6661, 4, 34, 35]));
        assert!(bpe.with_tools(&msgs, &[], Some("medium")).is_err());
        Ok(())
    }
}
