//! Stop sequences: text that ends a generation when the model writes it.
//!
//! The engine watches the visible answer text and ends the round like an end token (no reset,
//! the prompt cache stays valid); the HTTP server holds back any tail that could still become
//! a stop sequence and cuts the answer before the first match, so clients never see one.

/// Most stop sequences one request may carry.
pub const MAX_STOP_SEQUENCES: usize = 16;
/// Longest stop sequence, in bytes.
pub const MAX_STOP_BYTES: usize = 256;

/// Checks the stop sequences of one request: at most [`MAX_STOP_SEQUENCES`], each non-empty and
/// at most [`MAX_STOP_BYTES`] bytes.
pub fn validate(stops: &[String]) -> Result<(), String> {
    if stops.len() > MAX_STOP_SEQUENCES {
        return Err(format!(
            "at most {MAX_STOP_SEQUENCES} stop sequences are supported"
        ));
    }
    if stops.iter().any(|stop| stop.is_empty()) {
        return Err("stop sequences must not be empty".into());
    }
    if stops.iter().any(|stop| stop.len() > MAX_STOP_BYTES) {
        return Err(format!(
            "stop sequences must be at most {MAX_STOP_BYTES} bytes"
        ));
    }
    Ok(())
}

/// The first stop sequence in `text`: its byte offset and its index in `stops`. When several
/// start at the same offset the longest wins, so the cut never leaves part of a match.
pub fn earliest(text: &str, stops: &[String]) -> Option<(usize, usize)> {
    stops
        .iter()
        .enumerate()
        .filter_map(|(index, stop)| text.find(stop.as_str()).map(|at| (at, index)))
        .min_by(|a, b| a.0.cmp(&b.0).then(stops[b.1].len().cmp(&stops[a.1].len())))
}

/// How much of `text` can be shown without ever showing part of a stop sequence: all of it,
/// less its longest suffix that is a proper prefix of some stop sequence. Always a char
/// boundary of `text`. A text that already contains a stop sequence is cut with [`earliest`].
pub fn safe_len(text: &str, stops: &[String]) -> usize {
    let held = stops
        .iter()
        .flat_map(|stop| {
            (1..stop.len())
                .rev()
                .filter(|&k| stop.is_char_boundary(k) && text.ends_with(&stop[..k]))
                .take(1)
        })
        .max()
        .unwrap_or(0);
    text.len() - held
}

/// Watches a text stream for stop sequences, keeping only the tail a match could still span.
#[derive(Debug)]
pub struct StopWatch {
    stops: Vec<String>,
    tail: String,
    longest: usize,
}

impl StopWatch {
    /// None when there is nothing to watch.
    pub fn new(stops: Vec<String>) -> Option<Self> {
        let longest = stops.iter().map(String::len).max()?;
        Some(Self {
            stops,
            tail: String::new(),
            longest,
        })
    }

    /// Adds `text`; true once a stop sequence has appeared in the stream.
    pub fn feed(&mut self, text: &str) -> bool {
        self.tail.push_str(text);
        if self
            .stops
            .iter()
            .any(|stop| self.tail.contains(stop.as_str()))
        {
            return true;
        }
        // A later match can only start in the last `longest - 1` bytes.
        let keep = self.longest - 1;
        if self.tail.len() > keep {
            let mut start = self.tail.len() - keep;
            while !self.tail.is_char_boundary(start) {
                start += 1;
            }
            self.tail.drain(..start);
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stops(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn validation_bounds_count_emptiness_and_length() {
        assert!(validate(&[]).is_ok());
        assert!(validate(&stops(&["\n\n", "END"])).is_ok());
        assert!(validate(&stops(&[""])).is_err());
        assert!(validate(&vec!["x".to_string(); MAX_STOP_SEQUENCES]).is_ok());
        assert!(validate(&vec!["x".to_string(); MAX_STOP_SEQUENCES + 1]).is_err());
        assert!(validate(&["y".repeat(MAX_STOP_BYTES)]).is_ok());
        assert!(validate(&["y".repeat(MAX_STOP_BYTES + 1)]).is_err());
    }

    #[test]
    fn earliest_prefers_the_first_then_the_longest_match() {
        let list = stops(&["b", "ab", "abc", "zz"]);
        assert_eq!(earliest("xxabcz", &list), Some((2, 2)));
        assert_eq!(earliest("xxbab", &list), Some((2, 0)));
        assert_eq!(earliest("nothing", &list), None);
        assert_eq!(earliest("é→END", &stops(&["END"])), Some((5, 0)));
    }

    #[test]
    fn safe_len_holds_only_a_possible_stop_prefix() {
        let list = stops(&["</answer>", "\n\n"]);
        assert_eq!(safe_len("hello", &list), 5);
        assert_eq!(safe_len("hello</ans", &list), 5);
        assert_eq!(safe_len("hello\n", &list), 5);
        assert_eq!(safe_len("hello</answer", &list), 5);
        // a complete match is not a proper prefix: `earliest` cuts it
        assert_eq!(safe_len("a<", &stops(&["<"])), 2);
        // multi-byte stop: only whole characters are compared
        let arrows = stops(&["→→"]);
        assert_eq!(safe_len("a→", &arrows), 1);
        assert!("a→".is_char_boundary(safe_len("a→", &arrows)));
    }

    /// Exhaustive check over short streams: showing `safe_len` of every prefix never shows part
    /// of a stop sequence that the full text goes on to complete, and the watch fires exactly
    /// when the text contains one, whatever the chunking.
    #[test]
    fn watch_and_holdback_agree_with_a_direct_search_on_all_short_streams() {
        let alphabet = ['a', 'b', 'é'];
        let list = stops(&["ab", "bé", "aaa"]);
        let mut texts = vec![String::new()];
        let mut layer = vec![String::new()];
        for _ in 0..6 {
            layer = layer
                .iter()
                .flat_map(|text| alphabet.iter().map(move |c| format!("{text}{c}")))
                .collect();
            texts.extend(layer.iter().cloned());
        }
        for text in &texts {
            let found = earliest(text, &list);
            for split in 0..=text.chars().count() {
                let cut = text
                    .char_indices()
                    .nth(split)
                    .map_or(text.len(), |(i, _)| i);
                let (first, second) = text.split_at(cut);
                let mut watch = StopWatch::new(list.clone()).unwrap();
                let fired = watch.feed(first) || watch.feed(second);
                assert_eq!(fired, found.is_some(), "{text:?} split at {cut}");
                if earliest(first, &list).is_none() {
                    let shown = safe_len(first, &list);
                    assert!(first.is_char_boundary(shown));
                    if let Some((at, _)) = found {
                        assert!(
                            shown <= at,
                            "{text:?}: showed {shown} past the stop at {at}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn watch_spans_chunks_and_keeps_a_bounded_tail() {
        let mut watch = StopWatch::new(stops(&["STOP"])).unwrap();
        assert!(!watch.feed("xxxxxxxxxxxxST"));
        assert!(watch.tail.len() <= 3);
        assert!(!watch.feed("O"));
        assert!(watch.feed("P and more"));
        assert!(StopWatch::new(Vec::new()).is_none());
    }

    #[test]
    fn a_tail_cut_inside_a_character_moves_forward_and_stays_within_the_bound() {
        // `longest - 1` = 3 bytes kept; the 3-byte window of "aébc" starts inside "é", so the
        // tail starts at the next boundary rather than the previous one (which would hold 4).
        let mut watch = StopWatch::new(stops(&["STOP"])).unwrap();
        assert!(!watch.feed("aébc"));
        assert_eq!(watch.tail, "bc");
        assert!(!watch.feed("ST"));
        assert!(watch.feed("OP"));
    }
}
