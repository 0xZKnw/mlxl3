use super::*;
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
        let mut end = 0;
        for found in self.pattern.find_iter(text) {
            let m = found?;
            ensure!(
                m.start() == end && m.end() > end,
                "invalid Tekken segmentation"
            );
            self.piece(m.as_str().as_bytes(), &mut ids)?;
            ensure!(ids.len() < TEXT_CONTEXT, "prompt too long");
            end = m.end();
        }
        ensure!(end == text.len(), "incomplete Tekken segmentation");
        if !raw {
            ids.push(4);
        }
        Ok(ids)
    }

    pub fn bytes(&self, id: usize) -> Result<&[u8]> {
        Ok(self.tokens.get(id).context("invalid output ID")?)
    }

    pub fn conversation(&self, messages: &[Value]) -> Result<Vec<usize>> {
        let mut ids = vec![1];
        let mut needs_answer = false;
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
            let (open, close) = match message["role"].as_str() {
                Some("system") if i == 0 => (Some(17), 18),
                Some("user") => {
                    needs_answer = true;
                    (Some(3), 4)
                }
                Some("assistant") if needs_answer => {
                    needs_answer = false;
                    (None, 2)
                }
                _ => anyhow::bail!("unsupported NemoChonk message role or order"),
            };
            ids.extend(open);
            ids.extend_from_slice(&self.encode(text, true)?[1..]);
            ids.push(close);
            ensure!(
                ids.len() < TEXT_CONTEXT,
                "NemoChonk context full: start a new conversation"
            );
        }
        ensure!(needs_answer, "expected a final user message");
        ids.extend([34, 35]);
        Ok(ids)
    }
}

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
    assert!(
        bpe.conversation(&[json!({"role":"user","content":"x","images":["x"]})])
            .is_err()
    );
    assert!(Tekken::load(tempfile::tempdir()?.path()).is_err());
    Ok(())
}
