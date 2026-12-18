//! Reasoning levels, as `ReasoningEffort.swift`: the chat template says which levels exist and
//! which is the default; the engine says which names it understands.

use std::collections::HashMap;

use regex::Regex;

use crate::i18n::l;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Effort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

pub const ALL: [Effort; 7] = [
    Effort::None,
    Effort::Minimal,
    Effort::Low,
    Effort::Medium,
    Effort::High,
    Effort::XHigh,
    Effort::Max,
];

impl Effort {
    pub fn raw(self) -> &'static str {
        match self {
            Effort::None => "none",
            Effort::Minimal => "minimal",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
            Effort::Max => "max",
        }
    }

    pub fn parse(raw: &str) -> Option<Effort> {
        ALL.into_iter().find(|e| e.raw() == raw)
    }

    /// The previous engine protocol had no advertised list and no minimal effort.
    pub fn legacy() -> Vec<Effort> {
        vec![
            Effort::None,
            Effort::Low,
            Effort::Medium,
            Effort::High,
            Effort::XHigh,
            Effort::Max,
        ]
    }

    /// `symbol`: the SF Symbol the native menu shows beside the level.
    pub fn symbol(self) -> &'static str {
        match self {
            Effort::None => "gauge.with.dots.needle.0percent",
            Effort::Minimal | Effort::Low => "gauge.with.dots.needle.33percent",
            Effort::Medium => "gauge.with.dots.needle.50percent",
            Effort::High => "gauge.with.dots.needle.67percent",
            Effort::XHigh | Effort::Max => "gauge.with.dots.needle.100percent",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Effort::None => l("Sans réflexion", "No thinking"),
            Effort::Minimal => l("Minimal", "Minimal"),
            Effort::Low => l("Faible", "Low"),
            Effort::Medium => l("Moyen", "Medium"),
            Effort::High => l("Élevé", "High"),
            Effort::XHigh => l("Très élevé", "Extra high"),
            Effort::Max => "Max",
        }
    }

    /// The composer's label: the level reads as a kind of thinking.
    pub fn label(self) -> &'static str {
        match self {
            Effort::None => l("Sans réflexion", "No thinking"),
            Effort::Minimal => l("Réflexion minimale", "Minimal thinking"),
            Effort::Low => l("Réflexion faible", "Low thinking"),
            Effort::Medium => l("Réflexion moyenne", "Medium thinking"),
            Effort::High => l("Réflexion élevée", "High thinking"),
            Effort::XHigh => l("Réflexion très élevée", "Extra high thinking"),
            Effort::Max => l("Réflexion max", "Max thinking"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Support {
    pub levels: Vec<Effort>,
    pub default_level: Effort,
    pub toggle_only: bool,
    pub none_is_zero_effort: bool,
    /// Some templates give two names to the same native effort.
    pub aliases: HashMap<Effort, Effort>,
}

fn re(p: &str) -> Regex {
    Regex::new(p).expect("valid pattern")
}

impl Support {
    // Tekken v15 has no Jinja template. Its model_settings_builder uses high by default.
    pub fn nano() -> Support {
        Support {
            levels: vec![Effort::None, Effort::Low, Effort::High, Effort::Max],
            default_level: Effort::High,
            toggle_only: false,
            none_is_zero_effort: false,
            aliases: HashMap::new(),
        }
    }

    pub fn choices(&self, accepted: &[Effort]) -> Vec<Effort> {
        self.levels
            .iter()
            .copied()
            .filter(|l| {
                accepted.contains(l) && self.aliases.get(l).is_none_or(|a| !accepted.contains(a))
            })
            .collect()
    }

    pub fn title(&self, level: Effort, composer: bool) -> &'static str {
        if self.none_is_zero_effort && level == Effort::None {
            return l("Effort nul", "Zero effort");
        }
        if self.toggle_only && level == Effort::Max {
            return l("Réflexion activée", "Thinking on");
        }
        if composer {
            level.label()
        } else {
            level.title()
        }
    }

    pub fn detect(template: &str) -> Option<Support> {
        if !template.contains("reasoning_effort") {
            // The Qwen switch emits an already closed thinking block when disabled.
            if !(template.contains("<think>")
                && template.contains("</think>")
                && re(r"enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+false")
                    .is_match(template))
            {
                return None;
            }
            return Some(Support {
                levels: vec![Effort::None, Effort::Max],
                default_level: Effort::Max,
                toggle_only: true,
                none_is_zero_effort: false,
                aliases: HashMap::new(),
            });
        }
        // Names in the effort control, not unrelated strings (a tool schema's "high" priority).
        let accepted = re(r"\b\w*reasoning_effort\s+not\s+in\s*[\[(]([^\])]+)[\])]")
            .captures(template)
            .map(|c| c[1].to_string());
        let effort_map = re(r"\bset\s+\w*effort\w*\s*=\s*\{([^}]+)\}")
            .captures(template)
            .map(|c| c[1].to_string());
        let mut numeric: Vec<(f64, Vec<Effort>)> = Vec::new();
        for c in re(r#"['"](\w+)['"]\s*:\s*([0-9]+(?:\.[0-9]+)?)"#)
            .captures_iter(effort_map.as_deref().unwrap_or(""))
        {
            if let (Some(level), Ok(value)) = (Effort::parse(&c[1]), c[2].parse::<f64>()) {
                match numeric.iter_mut().find(|(v, _)| *v == value) {
                    Some((_, g)) => g.push(level),
                    None => numeric.push((value, vec![level])),
                }
            }
        }
        let compared: Vec<Effort> = re(r#"\b\w*reasoning_effort\s*==\s*['"](\w+)['"]"#)
            .captures_iter(template)
            .filter_map(|c| Effort::parse(&c[1]))
            .collect();
        let fallback_name = re(r#"reasoning_effort\s*\|\s*default\(\s*['"](\w+)['"]"#)
            .captures(template)
            .and_then(|c| Effort::parse(&c[1]));
        let declares_switch = template.contains("enable_thinking");
        let levels: Vec<Effort> = ALL
            .into_iter()
            .filter(|&level| {
                if level == Effort::None && declares_switch {
                    return true;
                }
                if let Some(a) = &accepted {
                    return a.contains(&format!("'{}'", level.raw()))
                        || a.contains(&format!("\"{}\"", level.raw()));
                }
                numeric.iter().any(|(_, g)| g.contains(&level))
                    || compared.contains(&level)
                    || fallback_name == Some(level)
            })
            .collect();
        if levels.len() < 2 {
            return None;
        }
        let fallback = default_level(fallback_name, template, &levels, &numeric);
        let mut aliases = HashMap::new();
        for (_, group) in numeric.iter().filter(|(_, g)| g.len() > 1) {
            // Prefer the default name, then the highest supported name.
            let Some(rep) = (if group.contains(&fallback) {
                Some(fallback)
            } else {
                levels.iter().rev().copied().find(|l| group.contains(l))
            }) else {
                continue;
            };
            for &alias in group {
                if alias != rep {
                    aliases.insert(alias, rep);
                }
            }
        }
        let zero = numeric
            .iter()
            .any(|(v, g)| *v == 0.0 && g.contains(&Effort::None));
        Some(Support {
            levels,
            default_level: fallback,
            toggle_only: false,
            none_is_zero_effort: zero,
            aliases,
        })
    }

    /// A model folder's template: `chat_template.jinja`, else `tokenizer_config.json`'s.
    pub fn detect_model(path: &str) -> Option<Support> {
        let folder = std::path::Path::new(path);
        let jinja = folder.join("chat_template.jinja");
        if jinja.exists() {
            if std::fs::metadata(&jinja).ok()?.len() > 2_000_000 {
                return None;
            }
            return Support::detect(&String::from_utf8_lossy(&std::fs::read(&jinja).ok()?));
        }
        let config = folder.join("tokenizer_config.json");
        if std::fs::metadata(&config).ok()?.len() > 8_000_000 {
            return None;
        }
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&config).ok()?).ok()?;
        Support::detect(v.get("chat_template")?.as_str()?)
    }
}

/// `reasoning_effort|default('xhigh')`, a named `else` fallback, or a numeric fallback mapped
/// through the template's own table; else the highest level that is not "none".
fn default_level(
    named: Option<Effort>,
    template: &str,
    levels: &[Effort],
    numeric: &[(f64, Vec<Effort>)],
) -> Effort {
    if let Some(n) = named
        && levels.contains(&n)
    {
        return n;
    }
    if let Some(c) =
        re(r#"reasoning_effort\s+is\s+not\s+none\s+else\s+['"](\w+)['"]"#).captures(template)
        && let Some(level) = Effort::parse(&c[1])
        && levels.contains(&level)
    {
        return level;
    }
    if let Some(c) = re(r"reasoning_effort[^\n]*?else\s+([0-9]+(?:\.[0-9]+)?)").captures(template)
        && let Ok(n) = c[1].parse::<f64>()
        && let Some((_, group)) = numeric.iter().find(|(v, _)| *v == n)
        && let Some(level) = levels.iter().rev().copied().find(|l| group.contains(l))
    {
        return level;
    }
    levels
        .iter()
        .rev()
        .copied()
        .find(|l| *l != Effort::None)
        .unwrap_or(levels[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Differential check against the app's `ReasoningSupport.detect(modelPath:)`: prints one
    /// line per folder listed in `MLXL3_REASONING_DIRS`, in the Swift oracle's format.
    #[test]
    #[ignore = "needs MLXL3_REASONING_DIRS and the Swift oracle's output to compare"]
    fn print_detection_for_the_listed_folders() {
        let list = std::fs::read_to_string(std::env::var("MLXL3_REASONING_DIRS").unwrap()).unwrap();
        for path in list.lines().filter(|l| !l.is_empty()) {
            let Some(s) = Support::detect_model(path) else {
                println!("ORACLE {path} | none");
                continue;
            };
            let mut aliases: Vec<String> = s
                .aliases
                .iter()
                .map(|(a, r)| format!("{}>{}", a.raw(), r.raw()))
                .collect();
            aliases.sort();
            println!(
                "ORACLE {path} | {} | {} | {} | {} | {}",
                s.levels
                    .iter()
                    .map(|l| l.raw())
                    .collect::<Vec<_>>()
                    .join(","),
                s.default_level.raw(),
                s.toggle_only,
                s.none_is_zero_effort,
                aliases.join(",")
            );
        }
    }

    #[test]
    fn the_qwen_switch_is_a_toggle() {
        let t = "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>{% endif %}";
        let s = Support::detect(t).unwrap();
        assert_eq!(s.levels, vec![Effort::None, Effort::Max]);
        assert!(s.toggle_only);
        assert_eq!(
            s.title(Effort::Max, true),
            l("Réflexion activée", "Thinking on")
        );
        assert!(Support::detect("<think></think> plain").is_none());
    }

    #[test]
    fn an_accept_list_and_default_filter_give_levels_and_default() {
        let t = "{% if reasoning_effort not in ['low', 'medium', 'high', 'xhigh'] %}{{ raise('x') }}{% endif %}{% set e = reasoning_effort|default('xhigh') %}";
        let s = Support::detect(t).unwrap();
        assert_eq!(
            s.levels,
            vec![Effort::Low, Effort::Medium, Effort::High, Effort::XHigh]
        );
        assert_eq!(s.default_level, Effort::XHigh);
        // The engine's names filter the choices.
        assert_eq!(
            s.choices(&[Effort::Low, Effort::High]),
            vec![Effort::Low, Effort::High]
        );
    }

    #[test]
    fn a_numeric_table_maps_aliases_and_the_numeric_fallback() {
        // Two names for 0.9: the default wins as the representative; 0 for none is zero effort.
        let t = "{% set effort_map = {'none': 0, 'low': 0.3, 'high': 0.9, 'max': 0.9} %}{% set e = effort_map[reasoning_effort] if reasoning_effort else 0.9 %}";
        let s = Support::detect(t).unwrap();
        assert_eq!(
            s.levels,
            vec![Effort::None, Effort::Low, Effort::High, Effort::Max]
        );
        assert_eq!(s.default_level, Effort::Max);
        assert_eq!(s.aliases.get(&Effort::High), Some(&Effort::Max));
        assert!(s.none_is_zero_effort);
        assert_eq!(
            s.choices(&ALL),
            vec![Effort::None, Effort::Low, Effort::Max]
        );
        // An engine without "max" keeps "high" for it.
        assert_eq!(
            s.choices(&[Effort::None, Effort::Low, Effort::High]),
            vec![Effort::None, Effort::Low, Effort::High]
        );
    }

    #[test]
    fn comparisons_and_a_named_else_fallback() {
        let t = "{% if reasoning_effort == 'low' %}a{% elif reasoning_effort == 'high' %}b{% endif %}{% set r = reasoning_effort if reasoning_effort is not none else 'low' %}";
        let s = Support::detect(t).unwrap();
        assert_eq!(s.levels, vec![Effort::Low, Effort::High]);
        assert_eq!(s.default_level, Effort::Low);
        // One level only, or none: no control.
        assert!(Support::detect("{% if reasoning_effort == 'high' %}{% endif %}").is_none());
    }
}
