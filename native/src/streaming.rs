//! Incremental reasoning separation, including Gemma channel markers.
use serde::Serialize;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    Answer,
    Thinking,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Fragment {
    pub channel: Channel,
    pub text: String,
}

pub struct ThinkingSplitter {
    mode: Channel,
    /// Marker that closes the thinking block in progress (meaningful in `Channel::Thinking`).
    close: &'static str,
    buffer: String,
    drop_newline: bool,
    channel_header: Option<String>,
    /// Inkling 2: answer text was written, then a new `<|message_model|>` began; the next
    /// answer text starts a paragraph (a tool call header must not stick to that text).
    answer_written: bool,
    separator_pending: bool,
}

impl ThinkingSplitter {
    pub fn new(prompt: &str) -> Self {
        let prompt = prompt.trim_end();
        Self {
            mode: if prompt.ends_with("<think>") || prompt.ends_with("<|channel>thought") {
                Channel::Thinking
            } else {
                Channel::Answer
            },
            close: if prompt.ends_with("<|channel>thought") {
                "<channel|>"
            } else {
                "</think>"
            },
            buffer: String::new(),
            drop_newline: false,
            channel_header: None,
            answer_written: false,
            separator_pending: false,
        }
    }

    fn fragment(&mut self, text: String, out: &mut Vec<Fragment>) {
        if text.is_empty() {
            return;
        }
        let text = if self.drop_newline {
            self.drop_newline = false;
            text.strip_prefix("\r\n")
                .or_else(|| text.strip_prefix('\n'))
                .unwrap_or(&text)
                .to_owned()
        } else {
            text
        };
        if !text.is_empty() {
            if self.mode == Channel::Answer {
                if std::mem::take(&mut self.separator_pending) {
                    out.push(Fragment {
                        channel: Channel::Answer,
                        text: "\n\n".into(),
                    });
                }
                self.answer_written = true;
            }
            out.push(Fragment {
                channel: self.mode,
                text,
            });
        }
    }

    /// LFM3 sometimes repeats the close token after the template has already
    /// closed an empty reasoning block. Only a declared token can end a round.
    pub fn ends_disabled_lfm3_answer(&self, control: Option<&str>) -> bool {
        self.answer_written && self.mode == Channel::Answer && control == Some("</think>")
    }

    /// The marker that would close the thinking block in progress; `None` in the answer.
    pub fn thinking_close(&self) -> Option<&'static str> {
        (self.mode == Channel::Thinking).then_some(self.close)
    }

    /// The prompt was extended past a forced end of thinking: what follows is the answer.
    pub fn resume_answer(&mut self) {
        self.mode = Channel::Answer;
        self.drop_newline = false;
        self.channel_header = None;
    }

    /// Production token-aware path. `control` must come from the tokenizer's
    /// declared delimiter-ID table, never from searching decoded text.
    pub fn feed_token(&mut self, text: &str, control: Option<&str>) -> Vec<Fragment> {
        let Some(control) = control.filter(|marker| text.ends_with(marker)) else {
            return self.feed_literal(text);
        };
        let mut out = self.feed_literal(&text[..text.len() - control.len()]);
        if let Some(header) = self.channel_header.take() {
            self.fragment(format!("<|channel>{header}"), &mut out);
        }
        match control {
            "<think>" | "<|channel>thought" => {
                self.mode = Channel::Thinking;
                self.close = if control == "<think>" {
                    "</think>"
                } else {
                    "<channel|>"
                };
                self.drop_newline = true;
            }
            "</think>" | "<channel|>" if self.mode == Channel::Thinking => {
                self.mode = Channel::Answer;
                self.drop_newline = true;
            }
            "<|channel>" => self.channel_header = Some(String::new()),
            // Inkling 2: <|message_model|><|content_thinking|>...<|end_message|>
            // <|message_model|><|content_text|>answer. The message and content headers are structure,
            // not text; <|end_message|> closes a thinking block.
            "<|content_thinking|>" => {
                self.mode = Channel::Thinking;
                self.close = "<|end_message|>";
                self.drop_newline = false;
            }
            "<|end_message|>" => {
                self.mode = Channel::Answer;
                self.drop_newline = false;
            }
            "<|message_model|>" => self.separator_pending |= self.answer_written,
            "<|content_text|>" => {}
            _ => self.fragment(control.to_owned(), &mut out),
        }
        out
    }

    pub fn feed_literal(&mut self, text: &str) -> Vec<Fragment> {
        let mut out = Vec::new();
        let combined;
        let text = if !self.buffer.is_empty() {
            combined = std::mem::take(&mut self.buffer) + text;
            combined.as_str()
        } else {
            text
        };
        if self.drop_newline && text == "\r" {
            self.buffer.push('\r');
            return out;
        }
        if let Some(mut header) = self.channel_header.take() {
            header.push_str(text);
            if header.len() < "thought".len() && "thought".starts_with(&header) {
                self.channel_header = Some(header);
                return out;
            }
            if let Some(tail) = header.strip_prefix("thought") {
                self.mode = Channel::Thinking;
                self.close = "<channel|>";
                self.drop_newline = true;
                self.fragment(tail.to_owned(), &mut out);
            } else {
                self.fragment(format!("<|channel>{header}"), &mut out);
            }
        } else {
            self.fragment(text.to_owned(), &mut out);
        }
        out
    }

    // Legacy text-only CLI splitter: lexical markers are its explicit input
    // protocol. Model generation uses feed_token instead.
    pub fn feed(&mut self, text: &str) -> Vec<Fragment> {
        self.buffer.push_str(text);
        let mut out = Vec::new();
        while !self.buffer.is_empty() {
            // Wait for a possible LF; finish() still preserves a lone CR.
            if self.drop_newline && self.buffer == "\r" {
                break;
            }
            let markers = match self.mode {
                Channel::Thinking => ["</think>", "<channel|>"],
                Channel::Answer => ["<think>", "<|channel>thought"],
            };
            if let Some((position, marker)) = markers
                .iter()
                .filter_map(|m| self.buffer.find(m).map(|p| (p, *m)))
                .min()
            {
                let prefix = self.buffer[..position].to_owned();
                self.fragment(prefix, &mut out);
                self.buffer.drain(..position + marker.len());
                self.mode = if self.mode == Channel::Answer {
                    self.close = if marker == "<think>" {
                        "</think>"
                    } else {
                        "<channel|>"
                    };
                    Channel::Thinking
                } else {
                    Channel::Answer
                };
                self.drop_newline = true;
            } else {
                let keep = markers
                    .iter()
                    .map(|marker| {
                        (1..marker.len())
                            .rev()
                            .find(|&n| self.buffer.ends_with(&marker[..n]))
                            .unwrap_or(0)
                    })
                    .max()
                    .unwrap_or(0);
                let end = self.buffer.len() - keep;
                let prefix: String = self.buffer.drain(..end).collect();
                self.fragment(prefix, &mut out);
                break;
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Fragment> {
        let mut out = Vec::new();
        if let Some(header) = self.channel_header.take() {
            self.fragment(format!("<|channel>{header}"), &mut out);
        }
        let tail = std::mem::take(&mut self.buffer);
        self.fragment(tail, &mut out);
        out
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(12)]
fn lfm3_close_requires_answer_and_control() {
    let written: bool = kani::any();
    let thinking: bool = kani::any();
    let marker: u8 = kani::any();
    let mut splitter = ThinkingSplitter::new("");
    splitter.answer_written = written;
    splitter.mode = if thinking {
        Channel::Thinking
    } else {
        Channel::Answer
    };
    let control = match marker {
        0 => Some("</think>"),
        1 => Some("<think>"),
        2 => Some("<channel|>"),
        _ => None,
    };
    let stop = splitter.ends_disabled_lfm3_answer(control);
    assert_eq!(stop, written && !thinking && marker == 0);
    kani::cover!(stop);
    kani::cover!(!stop && thinking && written && marker == 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disabled_lfm3_only_stops_on_a_second_orphan_control_after_text() {
        let mut s = ThinkingSplitter::new("assistant\n<think></think>");
        let close = Some("</think>");
        assert!(!s.ends_disabled_lfm3_answer(close));
        assert_eq!(s.feed_token("Paris", None)[0].text, "Paris");
        assert!(s.ends_disabled_lfm3_answer(close));
        assert!(!s.ends_disabled_lfm3_answer(None));
        assert_eq!(s.feed_token("</think>", None)[0].text, "</think>");
        assert!(!s.ends_disabled_lfm3_answer(Some("<think>")));
        s.feed_token("<think>", Some("<think>"));
        assert!(!s.ends_disabled_lfm3_answer(close));
        assert!(s.feed_token("</think>", close).is_empty());
    }

    #[test]
    fn literal_markers_preserve_every_chunk_boundary() {
        let input = "En XML, `</think>` est littéral. <think>code<channel|> </think>";
        for cut in input
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(input.len()))
        {
            let mut splitter = ThinkingSplitter::new("");
            let mut out = splitter.feed_token(&input[..cut], None);
            out.extend(splitter.feed_token(&input[cut..], None));
            out.extend(splitter.finish());
            assert!(out.iter().all(|f| f.channel == Channel::Answer));
            assert_eq!(out.into_iter().map(|f| f.text).collect::<String>(), input);
        }
        let mut splitter = ThinkingSplitter::new("");
        assert!(splitter.feed_token("<think>", Some("<think>")).is_empty());
        assert_eq!(
            splitter.feed_token("reason", None)[0].channel,
            Channel::Thinking
        );
        assert!(splitter.feed_token("</think>", Some("</think>")).is_empty());
        assert_eq!(
            splitter.feed_token("answer", None)[0].channel,
            Channel::Answer
        );
    }

    #[test]
    fn markers_split_at_every_character() {
        for (open, close) in [("<think>", "</think>"), ("<|channel>thought", "<channel|>")] {
            let input = format!("{open}\nréfléchis 🦀{close}\nbonjour");
            let mut parser = ThinkingSplitter::new("");
            let mut result = Vec::new();
            for c in input.chars() {
                result.extend(parser.feed(&c.to_string()));
            }
            result.extend(parser.finish());
            let text = |mode| {
                result
                    .iter()
                    .filter(|f| f.channel == mode)
                    .map(|f| f.text.as_str())
                    .collect::<String>()
            };
            assert_eq!(text(Channel::Thinking), "réfléchis 🦀");
            assert_eq!(text(Channel::Answer), "bonjour");
        }
    }
    #[test]
    fn prefilled_and_incomplete_markers() {
        let mut parser = ThinkingSplitter::new("assistant\n<think>\n");
        let result = parser.feed("thinking</think>\nanswer<thi");
        assert_eq!(result[0].channel, Channel::Thinking);
        assert_eq!(result[1].text, "answer");
        assert_eq!(parser.finish()[0].text, "<thi");
    }

    #[test]
    fn crlf_is_independent_of_chunk_boundaries() {
        fn contents(parts: &[&str]) -> (String, String) {
            let mut parser = ThinkingSplitter::new("");
            let mut fragments = Vec::new();
            for part in parts {
                fragments.extend(parser.feed(part));
            }
            fragments.extend(parser.finish());
            let text = |mode| {
                fragments
                    .iter()
                    .filter(|f| f.channel == mode)
                    .map(|f| f.text.as_str())
                    .collect::<String>()
            };
            (text(Channel::Thinking), text(Channel::Answer))
        }
        for (open, close) in [("<think>", "</think>"), ("<|channel>thought", "<channel|>")] {
            let input = format!("{open}\r\nréfléchis 🦀{close}\r\nbonjour");
            let expected = ("réfléchis 🦀".into(), "bonjour".into());
            assert_eq!(contents(&[&input]), expected);
            for index in input.char_indices().map(|(i, _)| i).chain([input.len()]) {
                assert_eq!(contents(&[&input[..index], &input[index..]]), expected);
            }
            let characters: Vec<String> = input.chars().map(|c| c.to_string()).collect();
            assert_eq!(
                contents(&characters.iter().map(String::as_str).collect::<Vec<_>>()),
                expected
            );
        }
    }

    #[test]
    fn inkling_messages_after_answer_text_start_a_paragraph() {
        let stream: [(&str, Option<&str>); 8] = [
            ("<|message_model|>", Some("<|message_model|>")),
            ("<|content_thinking|>", Some("<|content_thinking|>")),
            ("Plan.", None),
            ("<|end_message|>", Some("<|end_message|>")),
            ("<|message_model|>", Some("<|message_model|>")),
            ("<|content_text|>", Some("<|content_text|>")),
            ("Je liste.", None),
            ("<|end_message|>", Some("<|end_message|>")),
        ];
        let tail: [(&str, Option<&str>); 3] = [
            ("<|message_model|>", Some("<|message_model|>")),
            ("sandbox.javascript", None),
            ("<|content_invoke_tool_json|>{}", None),
        ];
        let mut parser = ThinkingSplitter::new("");
        let mut answer = String::new();
        let mut thinking = String::new();
        for (text, control) in stream.into_iter().chain(tail) {
            for fragment in parser.feed_token(text, control) {
                match fragment.channel {
                    Channel::Thinking => thinking.push_str(&fragment.text),
                    Channel::Answer => answer.push_str(&fragment.text),
                }
            }
        }
        assert_eq!(thinking, "Plan.");
        assert_eq!(
            answer,
            "Je liste.\n\nsandbox.javascript<|content_invoke_tool_json|>{}"
        );
    }

    #[test]
    fn inkling_message_markers_split_thinking_and_answer() {
        // token-by-token stream as the bridge feeds it: text pieces plus the declared control tokens
        let stream: [(&str, Option<&str>); 9] = [
            ("<|message_model|>", Some("<|message_model|>")),
            ("<|content_thinking|>", Some("<|content_thinking|>")),
            ("The user asks", None),
            (" in French.", None),
            ("<|end_message|>", Some("<|end_message|>")),
            ("<|message_model|>", Some("<|message_model|>")),
            ("<|content_text|>", Some("<|content_text|>")),
            ("Le ciel", None),
            (" est bleu.", None),
        ];
        let mut parser =
            ThinkingSplitter::new("<|message_system|><|content_text|>x<|end_message|>");
        let mut thinking = String::new();
        let mut answer = String::new();
        for (text, control) in stream {
            for fragment in parser.feed_token(text, control) {
                match fragment.channel {
                    Channel::Thinking => thinking.push_str(&fragment.text),
                    Channel::Answer => answer.push_str(&fragment.text),
                }
            }
        }
        for fragment in parser.finish() {
            answer.push_str(&fragment.text);
        }
        assert_eq!(thinking, "The user asks in French.");
        assert_eq!(answer, "Le ciel est bleu.");
        // without thinking (reasoning effort 0) the answer keeps every character
        let mut parser = ThinkingSplitter::new("");
        let mut answer = String::new();
        for (text, control) in [
            ("<|message_model|>", Some("<|message_model|>")),
            ("<|content_text|>", Some("<|content_text|>")),
            ("\nBonjour", None),
        ] {
            for fragment in parser.feed_token(text, control) {
                assert_eq!(fragment.channel, Channel::Answer);
                answer.push_str(&fragment.text);
            }
        }
        assert_eq!(answer, "\nBonjour");
        // a marker text without the control id is ordinary text (never searched in decoded text)
        let mut parser = ThinkingSplitter::new("");
        let out = parser.feed_token("<|content_thinking|>", None);
        assert_eq!(
            out,
            [Fragment {
                channel: Channel::Answer,
                text: "<|content_thinking|>".into()
            }]
        );
    }

    #[test]
    fn unfinished_cr_is_preserved() {
        let mut parser = ThinkingSplitter::new("");
        assert!(parser.feed("<think>\r").is_empty());
        assert!(parser.feed("").is_empty());
        assert_eq!(
            parser.finish(),
            [Fragment {
                channel: Channel::Thinking,
                text: "\r".into()
            }]
        );
        assert!(parser.finish().is_empty());

        let mut parser = ThinkingSplitter::new("");
        assert!(parser.feed("<think>\r").is_empty());
        assert_eq!(
            parser.feed("x"),
            [Fragment {
                channel: Channel::Thinking,
                text: "\rx".into()
            }]
        );
    }

    #[test]
    fn thinking_close_names_the_marker_of_the_open_block() {
        assert_eq!(ThinkingSplitter::new("").thinking_close(), None);
        assert_eq!(
            ThinkingSplitter::new("<|im_start|>assistant\n<think>\n").thinking_close(),
            Some("</think>")
        );
        assert_eq!(
            ThinkingSplitter::new("<start_of_turn>model\n<|channel>thought").thinking_close(),
            Some("<channel|>")
        );
        let mut qwen = ThinkingSplitter::new("");
        qwen.feed_token("<think>", Some("<think>"));
        assert_eq!(qwen.thinking_close(), Some("</think>"));
        qwen.feed_token("plan", None);
        assert_eq!(qwen.thinking_close(), Some("</think>"));
        qwen.feed_token("</think>", Some("</think>"));
        assert_eq!(qwen.thinking_close(), None);
        let mut gemma = ThinkingSplitter::new("");
        gemma.feed_token("<|channel>thought", Some("<|channel>thought"));
        assert_eq!(gemma.thinking_close(), Some("<channel|>"));
        let mut header = ThinkingSplitter::new("");
        header.feed_token("<|channel>", Some("<|channel>"));
        assert_eq!(header.thinking_close(), None);
        header.feed_token("thought", None);
        assert_eq!(header.thinking_close(), Some("<channel|>"));
        let mut inkling = ThinkingSplitter::new("");
        inkling.feed_token("<|message_model|>", Some("<|message_model|>"));
        inkling.feed_token("<|content_thinking|>", Some("<|content_thinking|>"));
        assert_eq!(inkling.thinking_close(), Some("<|end_message|>"));
        inkling.feed_token("<|end_message|>", Some("<|end_message|>"));
        assert_eq!(inkling.thinking_close(), None);
        // a Gemma block after a Qwen one closes with its own marker
        qwen.feed_token("<|channel>thought", Some("<|channel>thought"));
        assert_eq!(qwen.thinking_close(), Some("<channel|>"));
        let mut legacy = ThinkingSplitter::new("");
        legacy.feed("<think>x");
        assert_eq!(legacy.thinking_close(), Some("</think>"));
        legacy.feed("</think><|channel>thoughty");
        assert_eq!(legacy.thinking_close(), Some("<channel|>"));
    }

    #[test]
    fn resumed_answer_streams_in_the_answer_channel() {
        let mut splitter = ThinkingSplitter::new("<think>\n");
        assert_eq!(
            splitter.feed_token("deep", None)[0].channel,
            Channel::Thinking
        );
        splitter.resume_answer();
        assert_eq!(splitter.thinking_close(), None);
        assert_eq!(
            splitter.feed_token("\nact", None),
            vec![Fragment {
                channel: Channel::Answer,
                text: "\nact".into()
            }]
        );
    }
}
