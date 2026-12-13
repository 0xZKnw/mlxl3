//! Lab's usage ledger (`LabUsage.swift`, `LabUsagePeriod.swift`, `LabResponseMeasurements.swift`):
//! tokens and decode speeds per civil day and model, kept in the workspace file as the app
//! encodes them (`labUsage`), and the recent detailed samples (`labSamples`, at most 1000).

use std::collections::{BTreeMap, HashSet};

use serde_json::{Map, Value, json};

pub const MAX_SAMPLES: usize = 1000;

fn sum(a: i64, b: i64) -> i64 {
    a.checked_add(b).unwrap_or(i64::MAX)
}

/// The fields of `GenerationStats` the ledger reads (snake case, as the engine sends them).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub ttft: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub prompt_tokens: i64,
    pub generated_tokens: i64,
    pub cached: Option<i64>,
    pub evaluated: Option<i64>,
    pub end_to_end_ttft: Option<f64>,
}

impl Stats {
    /// `GenerationStats` decodes only with its required fields.
    pub fn from_json(v: &Value) -> Option<Stats> {
        let f = |k: &str| v.get(k).and_then(Value::as_f64);
        let i = |k: &str| {
            v.get(k).and_then(|n| {
                n.as_i64().or_else(|| {
                    n.as_f64()
                        .filter(|x| x.fract() == 0.0 && x.abs() < 9.0e15)
                        .map(|x| x as i64)
                })
            })
        };
        Some(Stats {
            ttft: f("ttft_seconds")?,
            prefill_tps: f("prefill_tps")?,
            decode_tps: f("decode_tps")?,
            prompt_tokens: i("prompt_tokens")?,
            generated_tokens: i("generated_tokens")?,
            cached: i("cached_prompt_tokens"),
            evaluated: i("evaluated_prompt_tokens"),
            end_to_end_ttft: f("end_to_end_ttft_seconds"),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decode {
    pub average: f64,
    pub maximum: f64,
    pub count: i64,
}

impl Decode {
    /// One reply's speed: none for a one-token reply, which has no decode interval.
    pub fn measurement(s: &Stats) -> Option<Decode> {
        (s.generated_tokens > 1 && s.decode_tps.is_finite() && s.decode_tps > 0.0).then_some(
            Decode {
                average: s.decode_tps,
                maximum: s.decode_tps,
                count: 1,
            },
        )
    }
    fn valid(&self) -> bool {
        self.count > 0
            && self.average.is_finite()
            && self.maximum.is_finite()
            && self.average > 0.0
            && self.average <= self.maximum
    }
    /// Means combined by generation count, interpolated so a sum of speeds never overflows.
    fn combined(&self, other: &Decode) -> Decode {
        let (low, high) = if self.average <= other.average {
            (self, other)
        } else {
            (other, self)
        };
        let weight = high.count as f64 / (low.count as f64 + high.count as f64);
        let mean = (high.average - low.average).mul_add(weight, low.average);
        Decode {
            average: mean.min(high.average),
            maximum: self.maximum.max(other.maximum),
            count: sum(self.count, other.count),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Totals {
    pub input: i64,
    pub output: i64,
    pub generations: i64,
    pub cached: Option<i64>,
    pub decode: Option<Decode>,
}

impl Default for Totals {
    fn default() -> Self {
        Totals {
            input: 0,
            output: 0,
            generations: 0,
            cached: Some(0),
            decode: None,
        }
    }
}

impl Totals {
    pub fn total(&self) -> i64 {
        sum(self.input, self.output)
    }
    fn valid(&self) -> bool {
        self.input >= 0
            && self.output >= 0
            && (self.input > 0 || self.output > 0)
            && self.generations > 0
            && self.cached.is_none_or(|c| c >= 0 && c <= self.input)
            && self
                .decode
                .is_none_or(|d| d.valid() && d.count <= self.generations)
    }
    fn add_decode(&mut self, rate: Decode) {
        self.decode = Some(self.decode.map_or(rate, |d| d.combined(&rate)))
    }
    fn add(&mut self, other: &Totals) {
        if let Some(r) = other.decode {
            self.add_decode(r)
        }
        self.input = sum(self.input, other.input);
        self.output = sum(self.output, other.output);
        self.generations = sum(self.generations, other.generations);
        // A cache count only when every generation supplied the split.
        self.cached = self.cached.and_then(|l| other.cached.map(|r| sum(l, r)));
    }
    fn to_json(&self) -> Value {
        let mut o = Map::new();
        o.insert("inputTokens".into(), json!(self.input));
        o.insert("outputTokens".into(), json!(self.output));
        o.insert("generations".into(), json!(self.generations));
        if let Some(c) = self.cached {
            o.insert("cachedInputTokens".into(), json!(c));
        }
        if let Some(d) = self.decode {
            o.insert(
                "decode".into(),
                json!({"average": d.average, "maximum": d.maximum, "count": d.count}),
            );
        }
        Value::Object(o)
    }
    fn from_json(v: &Value) -> Option<Totals> {
        let i = |k: &str| v.get(k).and_then(Value::as_i64);
        let decode = match v.get("decode") {
            None | Some(Value::Null) => None,
            Some(d) => Some(Decode {
                average: d.get("average")?.as_f64()?,
                maximum: d.get("maximum")?.as_f64()?,
                count: d.get("count")?.as_i64()?,
            }),
        };
        let cached = match v.get("cachedInputTokens") {
            None | Some(Value::Null) => None,
            Some(c) => Some(c.as_i64()?),
        };
        Some(Totals {
            input: i("inputTokens")?,
            output: i("outputTokens")?,
            generations: i("generations")?,
            cached,
            decode,
        })
    }
}

/// `LabUsagePeriod`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Period {
    Today,
    SevenDays,
    ThirtyDays,
    AllTime,
}

impl Period {
    pub const ALL: [Period; 4] = [
        Period::Today,
        Period::SevenDays,
        Period::ThirtyDays,
        Period::AllTime,
    ];
    /// The civil days of the period ending on `last`.
    pub fn days_ending(self, last: i64) -> (i64, i64) {
        let back = match self {
            Period::AllTime => return (i64::MIN, i64::MAX),
            Period::Today => 0,
            Period::SevenDays => 6,
            Period::ThirtyDays => 29,
        };
        (last.checked_sub(back).unwrap_or(i64::MIN), last)
    }
}

/// A local civil day: the time plus the zone's offset at that time, in whole days.
pub fn day(epoch_seconds: f64, offset_seconds: i64) -> Option<i64> {
    if !epoch_seconds.is_finite() {
        return None;
    }
    let d = ((epoch_seconds + offset_seconds as f64) / 86_400.0).floor();
    (d >= i64::MIN as f64 && d < i64::MAX as f64).then_some(d as i64)
}

/// This Mac's offset from UTC at `epoch_seconds` (`TimeZone.secondsFromGMT(for:)`).
pub fn local_offset(epoch_seconds: f64) -> i64 {
    let t = epoch_seconds as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&t, &mut tm) }.is_null() {
        return 0;
    }
    tm.tm_gmtoff
}

pub fn local_day(epoch_seconds: f64) -> Option<i64> {
    day(epoch_seconds, local_offset(epoch_seconds))
}

/// What one finished turn adds (`LabSample`).
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub id: String,
    pub day: Option<i64>,
    pub epoch: f64,
    pub model: String,
    pub stats: Stats,
}

impl Sample {
    pub fn valid(&self) -> bool {
        !self.model.is_empty()
            && self.stats.prompt_tokens >= 0
            && self.stats.generated_tokens > 0
            && [
                self.stats.ttft,
                self.stats.prefill_tps,
                self.stats.decode_tps,
            ]
            .iter()
            .all(|x| x.is_finite() && *x >= 0.0)
    }
    fn civil_day(&self) -> Option<i64> {
        self.day.or_else(|| local_day(self.epoch))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Day {
    pub day: i64,
    pub tokens: i64,
    pub input: i64,
    pub output: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub totals: Totals,
    pub models: Vec<(String, Totals)>,
    pub active_days: i64,
    pub busiest: Option<(i64, i64)>,
    pub previous: Option<i64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ledger {
    pub days: BTreeMap<i64, BTreeMap<String, Totals>>,
    pub includes_decode_rates: Option<bool>,
}

impl Default for Ledger {
    fn default() -> Self {
        Ledger {
            days: BTreeMap::new(),
            includes_decode_rates: Some(true),
        }
    }
}

impl Ledger {
    pub fn from_samples(samples: &[Sample]) -> Ledger {
        let mut l = Ledger::default();
        let mut seen = HashSet::new();
        for s in samples {
            if seen.insert(s.id.to_uppercase()) {
                l.record(s)
            }
        }
        l
    }

    pub fn has_activity(&self) -> bool {
        self.days.values().any(|m| !m.is_empty())
    }
    pub fn valid(&self) -> bool {
        self.days
            .values()
            .all(|m| m.iter().all(|(k, v)| !k.is_empty() && v.valid()))
    }

    /// The first ledger counted tokens only: its retained samples supply speeds once.
    pub fn backfill_decode(&mut self, samples: &[Sample]) {
        if self.includes_decode_rates == Some(true) {
            return;
        }
        let mut seen = HashSet::new();
        for s in samples {
            if !seen.insert(s.id.to_uppercase()) {
                continue;
            }
            let (Some(rate), Some(day)) = (Decode::measurement(&s.stats), s.civil_day()) else {
                continue;
            };
            if s.stats.prompt_tokens < 0 {
                continue;
            }
            let Some(counts) = self.days.get_mut(&day).and_then(|m| m.get_mut(&s.model)) else {
                continue;
            };
            if counts.decode.map_or(0, |d| d.count) < counts.generations {
                counts.add_decode(rate)
            }
        }
        self.includes_decode_rates = Some(true);
    }

    pub fn record(&mut self, s: &Sample) {
        let (input, output) = (s.stats.prompt_tokens, s.stats.generated_tokens);
        if s.model.is_empty() || input < 0 || output < 0 || (input == 0 && output == 0) {
            return;
        }
        let Some(day) = s.civil_day() else { return };
        // prompt_tokens includes the cached prefix; either counter gives the split when they agree.
        let (cached, evaluated) = (s.stats.cached, s.stats.evaluated);
        let within = |x: Option<i64>| x.is_none_or(|v| (0..=input).contains(&v));
        let mut cache = None;
        if within(cached) && within(evaluated) {
            let from_evaluated = evaluated.map(|e| input - e);
            if cached.is_none() || from_evaluated.is_none() || cached == from_evaluated {
                cache = cached.or(from_evaluated)
            }
        }
        let t = Totals {
            input,
            output,
            generations: 1,
            cached: cache,
            decode: Decode::measurement(&s.stats),
        };
        self.days
            .entry(day)
            .or_default()
            .entry(s.model.clone())
            .or_default()
            .add(&t);
    }

    /// One entry per civil day, oldest first, empty days included, at most `limit` days.
    pub fn daily(&self, period: Period, today: i64, limit: i64) -> Vec<Day> {
        if limit <= 0 {
            return vec![];
        }
        let Some(earliest) = self
            .days
            .iter()
            .filter(|(d, m)| !m.is_empty() && **d <= today)
            .map(|(d, _)| *d)
            .min()
        else {
            return vec![];
        };
        let oldest = today.checked_sub(limit - 1).unwrap_or(i64::MIN);
        let first = if period == Period::AllTime {
            earliest.max(oldest)
        } else {
            period.days_ending(today).0.max(oldest)
        };
        if first > today {
            return vec![];
        }
        (first..=today)
            .map(|d| {
                let (mut i, mut o) = (0, 0);
                for c in self
                    .days
                    .get(&d)
                    .map(|m| m.values().collect::<Vec<_>>())
                    .unwrap_or_default()
                {
                    i = sum(i, c.input);
                    o = sum(o, c.output)
                }
                Day {
                    day: d,
                    tokens: sum(i, o),
                    input: i,
                    output: o,
                }
            })
            .collect()
    }

    pub fn summary(&self, period: Period, today: Option<i64>) -> Summary {
        let mut total = Totals::default();
        let mut models: BTreeMap<String, Totals> = BTreeMap::new();
        let (mut active, mut busiest, mut previous): (i64, Option<(i64, i64)>, Option<i64>) =
            (0, None, None);
        let range = if period == Period::AllTime {
            Some((i64::MIN, i64::MAX))
        } else {
            today.map(|t| period.days_ending(t))
        };
        if let Some((lo, hi)) = range {
            let before =
                (period != Period::AllTime && lo > i64::MIN).then(|| period.days_ending(lo - 1));
            for (day, buckets) in &self.days {
                if buckets.is_empty() {
                    continue;
                }
                if (lo..=hi).contains(day) {
                    let mut tokens = 0;
                    for (model, counts) in buckets {
                        models.entry(model.clone()).or_default().add(counts);
                        total.add(counts);
                        tokens = sum(tokens, counts.total());
                    }
                    active += 1;
                    // The same usage on two days: the more recent one.
                    if busiest.is_none_or(|b| (tokens, *day) > b) {
                        busiest = Some((tokens, *day))
                    }
                } else if before.is_some_and(|(a, b)| (a..=b).contains(day)) {
                    for c in buckets.values() {
                        previous = Some(sum(previous.unwrap_or(0), c.total()))
                    }
                }
            }
        }
        let mut rows: Vec<(String, Totals)> = models.into_iter().collect();
        rows.sort_by(|a, b| b.1.total().cmp(&a.1.total()).then_with(|| a.0.cmp(&b.0)));
        Summary {
            totals: total,
            models: rows,
            active_days: active,
            busiest: busiest.map(|(t, d)| (d, t)),
            previous,
        }
    }

    /// `{"days": {"<day>": {model: totals}}, "includesDecodeRates": true}`: an `Int`-keyed
    /// dictionary encodes with string keys (`CodingKeyRepresentable`).
    pub fn to_json(&self) -> Value {
        let days: Map<String, Value> = self
            .days
            .iter()
            .map(|(d, m)| {
                (
                    d.to_string(),
                    Value::Object(m.iter().map(|(k, v)| (k.clone(), v.to_json())).collect()),
                )
            })
            .collect();
        let mut o = Map::new();
        o.insert("days".into(), Value::Object(days));
        if let Some(b) = self.includes_decode_rates {
            o.insert("includesDecodeRates".into(), json!(b));
        }
        Value::Object(o)
    }

    /// The saved ledger; `None` when the app would fail to decode it.
    pub fn from_json(v: &Value) -> Option<Ledger> {
        let mut days = BTreeMap::new();
        for (d, models) in v.get("days")?.as_object()? {
            let mut m = BTreeMap::new();
            for (k, t) in models.as_object()? {
                m.insert(k.clone(), Totals::from_json(t)?);
            }
            days.insert(d.parse::<i64>().ok()?, m);
        }
        let includes = match v.get("includesDecodeRates") {
            None | Some(Value::Null) => None,
            Some(b) => Some(b.as_bool()?),
        };
        Some(Ledger {
            days,
            includes_decode_rates: includes,
        })
    }
}

/// `LabResponseMeasurements`: the median first-text delay of the period's valid samples.
pub fn median_first_text(
    samples: &[Sample],
    period: Period,
    today: Option<i64>,
) -> (Option<f64>, usize, usize) {
    let mut seen = HashSet::new();
    let (mut values, mut retained) = (vec![], 0);
    let range = if period == Period::AllTime {
        Some((i64::MIN, i64::MAX))
    } else {
        today.map(|t| period.days_ending(t))
    };
    for s in samples {
        if !s.valid() || !seen.insert(s.id.to_uppercase()) {
            continue;
        }
        let Some(d) = s.civil_day() else { continue };
        if !range.is_some_and(|(a, b)| (a..=b).contains(&d)) {
            continue;
        }
        retained += 1;
        if let Some(t) = s.stats.end_to_end_ttft
            && t.is_finite()
            && t > 0.0
        {
            values.push(t)
        }
    }
    let n = values.len();
    if n == 0 {
        return (None, 0, retained);
    }
    values.sort_by(f64::total_cmp);
    let m = n / 2;
    let median = if n % 2 == 0 {
        let (lo, hi) = (values[m - 1], values[m]);
        let s = lo + hi;
        if s.is_finite() {
            s / 2.0
        } else {
            lo / 2.0 + hi / 2.0
        }
    } else {
        values[m]
    };
    (Some(median), n, retained)
}

#[cfg(test)]
#[path = "lab_usage_tests.rs"]
mod tests;
