//! Catalog sampling settings, including a labeled neutral fallback for base models.

use crate::i18n::l;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preset {
    pub id: &'static str,
    pub french: &'static str,
    pub english: &'static str,
    pub temperature: f64,
    pub top_k: i64,
    pub top_p: f64,
    pub repetition_penalty: f64,
    pub presence_penalty: f64,
}

impl Preset {
    pub fn title(&self) -> &'static str {
        l(self.french, self.english)
    }

    pub fn valid(&self) -> bool {
        self.temperature.is_finite()
            && (0.0..=2.0).contains(&self.temperature)
            && (0..=10000).contains(&self.top_k)
            && self.top_p.is_finite()
            && self.top_p > 0.0
            && self.top_p <= 1.0
            && self.repetition_penalty.is_finite()
            && (0.1..=4.0).contains(&self.repetition_penalty)
            && self.presence_penalty.is_finite()
            && (-2.0..=2.0).contains(&self.presence_penalty)
    }
}

const fn p(
    id: &'static str,
    (french, english): (&'static str, &'static str),
    temperature: f64,
    top_k: i64,
    top_p: f64,
    repetition_penalty: f64,
    presence_penalty: f64,
) -> Preset {
    Preset {
        id,
        french,
        english,
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        presence_penalty,
    }
}

// Mistral 5 Nano model card. The Agent provider adds min_p while this profile is active.
pub const NANO: Preset = p("nano", ("Mistral", "Mistral"), 1.0, 0, 1.0, 1.0, 0.0);
pub const NANO_MIN_P: f64 = 0.005;

// Qwen3.6 model card: thinking general / precise coding / instruct.
const QWEN36: &[Preset] = &[
    p(
        "thinking",
        ("Réflexion · général", "Thinking · general"),
        1.0,
        20,
        0.95,
        1.0,
        1.5,
    ),
    p(
        "thinking-coding",
        ("Réflexion · code précis", "Thinking · precise coding"),
        0.6,
        20,
        0.95,
        1.0,
        0.0,
    ),
    p(
        "instruct",
        ("Instruct · sans réflexion", "Instruct · non-thinking"),
        0.7,
        20,
        0.8,
        1.0,
        1.5,
    ),
];
// Qwen3.8 cards (27B and Flash Next); the Qwen4-35B-A3B card publishes the same settings.
const QWEN38: &[Preset] = &[
    p(
        "thinking",
        ("Réflexion", "Thinking"),
        1.0,
        20,
        0.95,
        1.0,
        0.0,
    ),
    p(
        "instruct",
        ("Instruct · sans réflexion", "Instruct · non-thinking"),
        0.7,
        20,
        0.8,
        1.0,
        1.5,
    ),
];
const LFM3: &[Preset] = &[
    p("general", ("Général", "General"), 0.1, 50, 1.0, 1.1, 0.0),
    p(
        "math",
        ("Maths et sciences", "Math & STEM"),
        1.0,
        20,
        0.95,
        1.0,
        0.0,
    ),
];
const LFM3_RECOMMENDED: &[Preset] = &[p(
    "general",
    ("Recommandé", "Recommended"),
    0.1,
    50,
    1.0,
    1.1,
    0.0,
)];
const LFM25: &[Preset] = &[p(
    "general",
    ("Recommandé", "Recommended"),
    0.1,
    50,
    1.0,
    1.05,
    0.0,
)];
// Inkling 2 Mini generation_config.json: temperature 1 over the whole vocabulary.
const INKLING2: &[Preset] = &[p(
    "general",
    ("Recommandé", "Recommended"),
    1.0,
    0,
    1.0,
    1.0,
    0.0,
)];
// MiniCPM5 card: general thinking, non-thinking, creative writing with thinking.
const MINICPM5: &[Preset] = &[
    p(
        "thinking",
        ("Réflexion · général", "Thinking · general"),
        1.0,
        0,
        0.95,
        1.0,
        0.0,
    ),
    p(
        "instruct",
        ("Instruct · sans réflexion", "Instruct · non-thinking"),
        0.7,
        20,
        0.8,
        1.0,
        1.5,
    ),
    p(
        "creative",
        (
            "Réflexion · écriture créative",
            "Thinking · creative writing",
        ),
        0.7,
        0,
        0.95,
        1.05,
        0.0,
    ),
];

const NEUTRAL: &[Preset] = &[p("neutral", ("Neutre", "Neutral"), 1., 0, 1., 1., 0.)];
/// Every catalog repository, alternative quantizations included.
const BY_REPOSITORY: &[(&str, &[Preset])] = &[
    ("0xzknw/LFM3-1.7B-Heretic-NX-EXL3-8bpw", LFM3_RECOMMENDED),
    ("0xzknw/LFM3-1.7B-EXL3-8bpw", LFM3),
    ("0xzknw/LFM3-1.7B-EXL3-4.49bpw", LFM3),
    ("0xzknw/LFM3-1.7B-EXL3-4bpw", LFM3),
    ("0xzknw/LFM3-VL-2B-EXL3-8bpw", LFM3_RECOMMENDED),
    ("0xzknw/LFM3-VL-2B-EXL3-4.49bpw", LFM3_RECOMMENDED),
    ("0xzknw/LFM3-VL-2B-EXL3-4bpw", LFM3_RECOMMENDED),
    ("0xzknw/LFM2.5-24B-A2B-EXL3-4bpw", LFM25),
    ("UnstableLlama/Qwen3.6-35B-A3B-exl3-2.49bpw", QWEN36),
    ("kindlingai/qwen3.8-27b-exlr8-bit235", QWEN38),
    ("needmorevramog/LFM3-1.7B-FITQ-4.0bpw", LFM3),
    ("relaxml/Llama-2-7b-QTIP-2Bit", NEUTRAL),
    (
        "xv0y5ncu/SmolLM2-360M-Instruct-GLQ-trellis-3inst-6bpw",
        NEUTRAL,
    ),
    ("turboderp/Qwen3.8-27B-exl3", QWEN38),
    ("turboderp/Qwen3.8-Flash-Next-exl3", QWEN38),
    ("turboderp/Qwen4-35B-A3B-exl3", QWEN38),
    ("0xzknw/Qwen4-35B-A3B-EXL3-2.46bpw", QWEN38),
    ("Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw", QWEN38),
    ("Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB", QWEN38),
    ("Mia-AiLab/Qwen4-35B-A3B-EXL3-2.5bpw", QWEN38),
    ("Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB", QWEN38),
    ("Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw", QWEN38),
    ("Mia-AiLab/Qwen4-35B-A3B-EXL3-3.5bpw", QWEN38),
    ("Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB", QWEN38),
    ("Mia-AiLab/Cyber-Frost-35B-EXL3-2.0bpw", QWEN38),
    ("Mia-AiLab/Cyber-Frost-35B-EXL3-v2-12GB", QWEN38),
    ("Mia-AiLab/Cyber-Frost-35B-EXL3-2.5bpw", QWEN38),
    ("Mia-AiLab/Cyber-Frost-35B-EXL3-16GB", QWEN38),
    ("Mia-AiLab/Cyber-Frost-35B-EXL3-3.0bpw", QWEN38),
    ("Mia-AiLab/Cyber-Frost-35B-EXL3-3.5bpw", QWEN38),
    ("Mia-AiLab/Cyber-Frost-35B-EXL3-24GB", QWEN38),
    ("0xzknw/Inkling-2-Mini-EXL3-3.33bpw", INKLING2),
    ("0xzknw/MiniCPM5-15B-A2.5B-EXL3-4.55bpw", MINICPM5),
];

fn normalized(v: &str) -> String {
    let mut out = String::new();
    for c in v.to_lowercase().chars() {
        if !(c == '-' && out.ends_with('-')) {
            out.push(c)
        }
    }
    out
}

/// The catalog repository a local model came from: the engine names downloads
/// `<repo name>-<8-char id>` or `<repo name>--<variant>`, so after collapsing dash runs the
/// repository name equals, or is followed by `-` in, the local name or folder. Longest first.
pub fn repository(name: &str, path: &str) -> Option<&'static str> {
    let folder = std::path::Path::new(path)
        .file_name()
        .map_or(String::new(), |f| f.to_string_lossy().into_owned());
    let candidates = [normalized(name), normalized(&folder)];
    let mut repos: Vec<&'static str> = BY_REPOSITORY.iter().map(|(r, _)| *r).collect();
    repos.sort_by_key(|r| std::cmp::Reverse(r.chars().count()));
    repos.into_iter().find(|repo| {
        let stem = normalized(repo.rsplit('/').next().unwrap_or(repo));
        candidates
            .iter()
            .any(|c| *c == stem || c.starts_with(&format!("{stem}-")))
    })
}

pub fn presets(name: &str, path: &str) -> &'static [Preset] {
    repository(name, path)
        .and_then(|r| BY_REPOSITORY.iter().find(|(k, _)| *k == r))
        .map_or(&[], |(_, v)| v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downloads_resolve_to_their_repository_and_never_a_shorter_sibling() {
        assert_eq!(
            repository("Qwen3.6-35B-A3B-exl3-2.49bpw-1a2b3c4d", "/x"),
            Some("UnstableLlama/Qwen3.6-35B-A3B-exl3-2.49bpw")
        );
        assert_eq!(
            repository("anything", "/m/LFM3-1.7B-Heretic-NX-EXL3-8bpw--main"),
            Some("0xzknw/LFM3-1.7B-Heretic-NX-EXL3-8bpw")
        );
        assert_eq!(
            presets("LFM3-1.7B-Heretic-NX-EXL3-8bpw", "/x")[0].french,
            "Recommandé"
        );
        assert_eq!(presets("LFM3-1.7B-EXL3-8bpw", "/x").len(), 2);
        assert!(presets("Qwen3.6-35B-A3B-EXL3-4bpw", "/m").is_empty());
        assert!(
            BY_REPOSITORY
                .iter()
                .flat_map(|(_, v)| v.iter())
                .all(Preset::valid)
        );
    }
}
