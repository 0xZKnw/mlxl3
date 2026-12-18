//! Per-request scheduling policy. Only confirmed router IDs affect retention.
use super::{EXPERTS, TOP};

pub(super) const MAX_SLOTS: usize = 96;
pub(super) const AHEAD: usize = 2;

// Only the automatic M5/24 GiB path selects 32 without an override.
pub(super) fn m5_defaults(grouped_32: bool, packed: usize, manual: bool) -> bool {
    grouped_32 && packed == 28 && !manual
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
#[cfg_attr(kani, derive(kani::Arbitrary))]
pub(super) enum Pipeline {
    #[default]
    Off,
    Adaptive,
    Scheduled,
    // Scheduled submissions, but retain by the existing byte budget.
    ScheduledBudget,
    Concurrent,
    Ahead,
    Overlap,
    All,
}

impl Pipeline {
    pub(super) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "off" => Self::Off,
            "adaptive" => Self::Adaptive,
            "scheduled" => Self::Scheduled,
            "concurrent" => Self::Concurrent,
            "ahead" => Self::Ahead,
            "overlap" => Self::Overlap,
            "all" => Self::All,
            _ => return None,
        })
    }
    pub(super) fn adaptive(self) -> bool {
        matches!(
            self,
            Self::Adaptive | Self::Scheduled | Self::Concurrent | Self::All
        )
    }
    pub(super) fn for_budget(self) -> Option<Self> {
        match self {
            Self::Off => Some(Self::Off),
            Self::Scheduled => Some(Self::ScheduledBudget),
            _ => None,
        }
    }
    pub(super) fn submit_early(self, grouped: bool) -> bool {
        grouped
            && matches!(
                self,
                Self::Scheduled | Self::ScheduledBudget | Self::Concurrent
            )
    }
    pub(super) fn ahead(self) -> bool {
        matches!(self, Self::Ahead | Self::All)
    }
    pub(super) fn overlap(self) -> bool {
        matches!(self, Self::Overlap | Self::Concurrent | Self::All)
    }
}

pub(super) fn capacity(reused: usize) -> usize {
    reused.saturating_mul(2).clamp(24, MAX_SLOTS)
}

pub(super) fn can_overlap(hot: usize, cold: usize) -> bool {
    hot >= 2 && cold >= 2 && hot.checked_add(cold) == Some(TOP)
}

// A hit in either set must not start a second read. If first-row admission
// evicts a second-row hit, demand will pick it up after admission.
pub(super) fn second_read(first: &[u32; TOP], id: u32, resident: bool) -> bool {
    !resident && id < EXPERTS as u32 && !first.contains(&id)
}

// Keep recent frequency, with the most recent use breaking ties. Decay
// prevents a topic at the beginning of a long prompt from pinning the cache.
pub(super) struct Reuse {
    tick: u32,
    last: [u32; EXPERTS],
    counts: [u8; EXPERTS],
    pub(super) slots: usize,
}

impl Default for Reuse {
    fn default() -> Self {
        Self {
            tick: 0,
            last: [0; EXPERTS],
            counts: [0; EXPERTS],
            slots: 32,
        }
    }
}

impl Reuse {
    // Called after reserve has validated the IDs and put this token's
    // selected entries first. No speculative candidate can gain frequency.
    pub(super) fn update<T>(&mut self, entries: &mut Vec<(u32, T)>) {
        self.tick += 1; // one update per layer and position, context <= 2048
        for &(id, _) in &entries[..TOP] {
            let i = id as usize;
            self.counts[i] = self.counts[i].saturating_add(1);
            self.last[i] = self.tick;
        }
        if self.tick.is_multiple_of(8) {
            let reused = self
                .counts
                .iter()
                .zip(&self.last)
                .filter(|&(n, t)| *n >= 2 && self.tick - *t < 16)
                .count();
            self.slots = capacity(reused);
            if self.tick.is_multiple_of(16) {
                for n in &mut self.counts {
                    *n /= 2;
                }
            }
        }
        if entries.len() >= self.slots {
            entries[TOP..].sort_unstable_by_key(|(id, _)| {
                let i = *id as usize;
                let age = self.tick - self.last[i];
                // Give recent one-off hits a chance before a stale high count.
                (
                    std::cmp::Reverse(self.counts[i].saturating_sub((age / 4).min(255) as u8)),
                    age,
                    *id,
                )
            });
            entries.truncate(self.slots);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_missing_experts_exclusive_to_the_second_row() {
        let first = [511, 2, 4, 6, 8, 10, 12, 14, 16, 0];
        for id in 0..=512 {
            assert!(!second_read(&first, id, true));
            assert_eq!(
                second_read(&first, id, false),
                id < 511 && (id > 16 || id % 2 == 1)
            );
        }
    }

    #[test]
    fn plan_options_and_bounds() {
        assert!(m5_defaults(true, 28, false));
        assert!(!m5_defaults(false, 28, false));
        assert!(!m5_defaults(true, 27, false));
        assert!(!m5_defaults(true, 28, true));
        for s in ["", "on", "adaptive,all", "ALL"] {
            assert!(Pipeline::parse(s).is_none());
        }
        let large = Pipeline::parse("scheduled").unwrap().for_budget().unwrap();
        assert!(large.submit_early(true) && !large.adaptive() && !large.overlap());
        assert_eq!(Pipeline::Off.for_budget(), Some(Pipeline::Off));
        assert!(Pipeline::Concurrent.for_budget().is_none());
        for (i, s) in [
            "off",
            "adaptive",
            "ahead",
            "overlap",
            "all",
            "scheduled",
            "concurrent",
        ]
        .iter()
        .enumerate()
        {
            let p = Pipeline::parse(s).unwrap();
            assert_eq!(p.adaptive(), matches!(i, 1 | 4 | 5 | 6));
            assert_eq!(p.submit_early(true), i >= 5);
            assert!(!p.submit_early(false));
            assert_eq!(p.ahead(), i == 2 || i == 4);
            assert_eq!(p.overlap(), matches!(i, 3 | 4 | 6));
        }
        for h in 0..=11 {
            for c in 0..=11 {
                assert_eq!(can_overlap(h, c), (2..=8).contains(&h) && h + c == 10);
            }
        }
        assert!(!can_overlap(usize::MAX, 11));
        assert_eq!(capacity(usize::MAX), 96);
        assert_eq!(AHEAD, 2);
    }

    #[test]
    fn reuse_tracks_topic_changes_without_reordering_the_route() {
        let mut policy = Reuse::default();
        let mut entries = Vec::new();
        for t in 0..128 {
            let start = if t < 32 { 10 * (t % 6) } else { 300 };
            let ids: Vec<u32> = (start..start + 10).rev().collect();
            entries.retain(|(id, _)| !ids.contains(id));
            entries.splice(..0, ids.iter().map(|&id| (id, id * 7)));
            policy.update(&mut entries);
            assert_eq!(entries[..10].iter().map(|e| e.0).collect::<Vec<_>>(), ids);
            assert!(entries.len() <= policy.slots && entries.iter().all(|&(i, v)| v == i * 7));
            if t == 31 {
                assert_eq!(policy.slots, 96);
            }
        }
        assert_eq!(policy.slots, 24);
    }
}
