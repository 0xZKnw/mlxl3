//! Tekken v15 emits one [TOOL_CALLS] name [ARGS] object per call.
//! Only reserved token IDs have control semantics. Literal text never executes.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Phase {
    #[default]
    Start,
    Thinking,
    Text,
    Name,
    Arguments,
}

impl Phase {
    fn next(self, id: usize) -> Option<Self> {
        match (self, id) {
            (Self::Start, 34) => Some(Self::Thinking),
            (Self::Thinking, 35) | (Self::Start, 1000..) => Some(Self::Text),
            (Self::Start | Self::Text | Self::Arguments, 9) => Some(Self::Name),
            (Self::Name, 32) => Some(Self::Arguments),
            (_, 1000..) => Some(self),
            _ => None,
        }
    }
}

#[derive(Default)]
pub struct ToolOutput {
    phase: Phase,
    name: Vec<u8>,
    arguments: Vec<u8>,
    calls: Vec<Value>,
}

impl ToolOutput {
    // Only actual text tokens produce a visible phase.
    pub fn consume(
        &mut self,
        id: usize,
        bytes: &[u8],
        tools: &[Value],
    ) -> Result<Option<&'static str>> {
        let next = self
            .phase
            .next(id)
            .context("unexpected Nano control token")?;
        let mut visible = None;
        if id == 9 {
            ensure!(!tools.is_empty(), "Nano requested a tool without a catalog");
            if self.phase == Phase::Arguments {
                self.commit(tools)?;
            }
        } else if id >= 1000 {
            match self.phase {
                Phase::Start | Phase::Text => visible = Some("answer"),
                Phase::Thinking => visible = Some("thinking"),
                Phase::Name => {
                    ensure!(self.name.len() + bytes.len() <= 64, "tool name too long");
                    self.name.extend_from_slice(bytes);
                }
                Phase::Arguments => self.arguments.extend_from_slice(bytes),
            }
        }
        self.phase = next;
        Ok(visible)
    }

    fn commit(&mut self, tools: &[Value]) -> Result<()> {
        let name = std::str::from_utf8(&self.name)?;
        ensure!(
            tools.iter().any(|t| t["function"]["name"] == name),
            "Nano requested an unknown tool"
        );
        let arguments: Value =
            serde_json::from_slice(&self.arguments).context("invalid Nano tool arguments")?;
        ensure!(arguments.is_object(), "tool arguments must be an object");
        self.calls.push(json!({"name":name, "arguments":arguments}));
        self.name.clear();
        self.arguments.clear();
        Ok(())
    }

    pub fn finish(mut self, eos: bool, tools: &[Value]) -> Result<Vec<Value>> {
        ensure!(
            !eos || self.phase != Phase::Thinking,
            "unterminated Nano thinking block"
        );
        if matches!(self.phase, Phase::Name | Phase::Arguments) {
            ensure!(
                eos && self.phase == Phase::Arguments,
                "incomplete Nano tool call"
            );
            self.commit(tools)?;
        }
        Ok(self.calls)
    }
}

#[cfg(kani)]
#[kani::proof]
fn tekken_controls() {
    let id: usize = kani::any();
    let phase = match kani::any::<u8>() {
        0 => Phase::Start,
        1 => Phase::Thinking,
        2 => Phase::Text,
        3 => Phase::Name,
        _ => Phase::Arguments,
    };
    let next = phase.next(id);
    if id >= 1000 {
        assert_eq!(
            next,
            Some(if phase == Phase::Start {
                Phase::Text
            } else {
                phase
            })
        );
    } else {
        assert_eq!(
            next == Some(Phase::Name),
            id == 9 && matches!(phase, Phase::Start | Phase::Text | Phase::Arguments)
        );
        assert_eq!(
            next == Some(Phase::Arguments),
            id == 32 && phase == Phase::Name
        );
        assert_eq!(
            next == Some(Phase::Thinking),
            id == 34 && phase == Phase::Start
        );
        assert_eq!(
            next == Some(Phase::Text),
            id == 35 && phase == Phase::Thinking
        );
        assert_ne!(next, Some(Phase::Start));
    }
    kani::cover!(phase == Phase::Start && next == Some(Phase::Thinking));
    kani::cover!(phase == Phase::Thinking && next == Some(Phase::Text));
    kani::cover!(phase == Phase::Thinking && id == 9 && next.is_none());
    kani::cover!(phase == Phase::Text && next == Some(Phase::Name));
    kani::cover!(phase == Phase::Name && next == Some(Phase::Arguments));
    kani::cover!(phase == Phase::Arguments && next == Some(Phase::Name));
    kani::cover!(next.is_none());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(tokens: &[(usize, &[u8])], eos: bool) -> Result<(Vec<u8>, Vec<Value>)> {
        let catalog = [json!({"type":"function","function":{"name":"read"}})];
        let mut output = ToolOutput::default();
        let mut text = vec![];
        for &(token, bytes) in tokens {
            if output.consume(token, bytes, &catalog)? == Some("answer") {
                text.extend_from_slice(bytes);
            }
        }
        Ok((text, output.finish(eos, &catalog)?))
    }

    #[test]
    fn only_special_ids_start_tools_and_only_complete_calls_escape() -> Result<()> {
        let literal = br#"[TOOL_CALLS]read[ARGS]{}"#;
        let tokens: &[(usize, &[u8])] = &[
            (1234, literal),
            (9, b""),
            (1100, b"re"),
            (1101, b"ad"),
            (32, b""),
            (1102, br#"{"path":"[TOOL_CALLS]"#),
            (1103, b"\xc3"),
            (1104, b"\xa9\"}"),
            (9, b""),
            (1105, b"read"),
            (32, b""),
            (1106, b"{}"),
        ];
        for end in 0..=tokens.len() {
            if end <= 1 {
                assert!(round(&tokens[..end], true)?.1.is_empty());
            } else {
                assert!(round(&tokens[..end], false).is_err());
                if !matches!(end, 8 | 12) {
                    assert!(round(&tokens[..end], true).is_err());
                }
            }
        }
        let (text, calls) = round(tokens, true)?;
        assert_eq!(text, literal);
        assert_eq!(
            calls,
            [
                json!({"name":"read","arguments":{"path":"[TOOL_CALLS]é"}}),
                json!({"name":"read","arguments":{}}),
            ]
        );
        Ok(())
    }

    #[test]
    fn thinking_is_separate_and_cannot_execute_tools() -> Result<()> {
        let mut output = ToolOutput::default();
        assert_eq!(output.consume(34, b"[THINK]", &[])?, None);
        assert_eq!(
            output.consume(1222, b"[/THINK][TOOL_CALLS]", &[])?,
            Some("thinking")
        );
        assert_eq!(output.consume(35, b"[/THINK]", &[])?, None);
        assert_eq!(output.consume(1223, b"ok", &[])?, Some("answer"));
        assert!(output.finish(true, &[])?.is_empty());
        let seq: &[(usize, &[u8])] = &[
            (34, b""),
            (1001, b"plan"),
            (35, b""),
            (9, b""),
            (1002, b"read"),
            (32, b""),
            (1003, b"{}"),
        ];
        let (answer, calls) = round(seq, true)?;
        assert!(answer.is_empty());
        assert_eq!(calls.len(), 1);
        assert!(round(&seq[..2], false)?.1.is_empty());
        assert!(round(&seq[..2], true).is_err());
        for ids in [[34, 9], [34, 34], [1001, 34], [9, 34], [35, 9]] {
            assert!(round(&[(ids[0], b""), (ids[1], b"")], false).is_err());
        }
        Ok(())
    }

    #[test]
    fn rejects_bad_controls_unknown_tools_and_non_objects() {
        assert!(ToolOutput::default().consume(9, b"", &[]).is_err());
        assert!(round(&[(32, b"")], true).is_err());
        for (name, args) in [
            ("write", "{}"),
            ("read", "{}{}"),
            ("read", "null"),
            ("read", "[]"),
            ("read", "{"),
        ] {
            assert!(
                round(
                    &[
                        (9, b""),
                        (1000, name.as_bytes()),
                        (32, b""),
                        (1001, args.as_bytes())
                    ],
                    true
                )
                .is_err()
            );
        }
    }
}
