//! Explicit presets. No background change of model, quantization or active turn.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Goal {
    Battery,
    Balanced,
    Performance,
}

/// Never silently shrink the current conversation. Defaults are conservative
/// targets, not a claim that a checkpoint fits or reaches a given speed.
pub fn plan(
    goal: Goal,
    gib: u64,
    pressure: bool,
    ceiling: u64,
    used: u64,
    builtin: bool,
) -> Option<(u64, bool)> {
    if gib == 0 {
        return None;
    }
    let target = match goal {
        Goal::Battery => 4096,
        Goal::Balanced => 8192,
        Goal::Performance => 32768,
    };
    let cap = if pressure || gib < 12 {
        4096
    } else if gib < 24 {
        8192
    } else {
        32768
    };
    let limit = target.min(cap).min(ceiling);
    if limit < 512 || used >= limit {
        return None;
    }
    Some((limit, builtin && !pressure && goal != Goal::Battery))
}

/// The rail divider meets the bottom of the toolbar, below the native window controls.
pub fn toolbar_padding(woodcut_home: bool) -> u32 {
    if woodcut_home { 6 } else { 12 }
}

pub fn rail_divider_top(home: bool) -> u32 {
    30 + 2 * toolbar_padding(home)
}

/// Compact Agent toolbars keep acceleration in the generation inspector.
/// The inline inspector occupies 340 points plus two 8-point margins.
pub fn compact_toolbar(width: u32, sidebar: u32, inline: bool) -> bool {
    width
        .saturating_sub(sidebar)
        .saturating_sub(if inline { 356 } else { 0 })
        < 640
}

pub fn can_reduce(blocked: bool, current: i64, target: u64) -> bool {
    !blocked && current > 0 && target >= 512 && target < current as u64
}

pub fn progress(done: u64, total: u64) -> Option<(u32, u32)> {
    if total == 0 || total > i32::MAX as u64 || done > total {
        return None;
    }
    Some((done as u32, total as u32))
}

/// Index in the pinned Fast / Balanced / Powerful (or Vision) list.
/// Under pressure prefer the smallest variant, regardless of installed RAM.
pub fn starter(gib: u64, pressure: bool) -> usize {
    if pressure || gib < 12 {
        0
    } else if gib >= 24 {
        2
    } else {
        1
    }
}

pub fn selection(current: usize, count: usize, down: bool) -> usize {
    let last = count.saturating_sub(1);
    let at = current.min(last);
    if down {
        at.saturating_add(1).min(last)
    } else {
        at.saturating_sub(1)
    }
}

/// Keep the unsent home draft and conversation drafts within the same v2 budget.
pub fn draft_fits(count: usize, used: usize, size: usize) -> bool {
    count < 128
        && used
            .checked_add(size)
            .is_some_and(|sum| sum <= 16 * 1024 * 1024)
}

/// End of a selected UTF-8 byte range. Text layout also checks character boundaries.
pub fn highlight_end(start: usize, length: usize, total: usize) -> Option<usize> {
    start
        .checked_add(length)
        .filter(|end| length > 0 && *end <= total)
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(4)]
fn workspace_limits() {
    let (a, b, c): (usize, usize, usize) = (kani::any(), kani::any(), kani::any());
    let fits = draft_fits(a, b, c);
    let sum = b as u128 + c as u128;
    assert_eq!(fits, a < 128 && sum <= 16777216);
    kani::cover!(fits && a == 127 && sum == 16777216);
    kani::cover!(!fits && sum > usize::MAX as u128);
    let end = highlight_end(b, c, a);
    assert_eq!(end.is_some(), c > 0 && sum <= a as u128);
    if let Some(e) = end {
        assert!(e > b && e <= a && e - b == c);
    }
    kani::cover!(end == Some(a));
    kani::cover!(c == 0 && end.is_none());
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(4)]
fn desktop_limits() {
    let (blocked, current, target): (bool, i64, u64) = (kani::any(), kani::any(), kani::any());
    let reduce = can_reduce(blocked, current, target);
    assert_eq!(
        reduce,
        !blocked && target >= 512 && (target as i128) < current as i128
    );
    kani::cover!(reduce && target == 4096);
    kani::cover!(!reduce && blocked && current == 8192 && target == 4096);
    let home: bool = kani::any();
    let top = rail_divider_top(home);
    assert!(top >= 32);
    kani::cover!(home && top == 42);
    kani::cover!(!home && top == 54);
    let (width, sidebar, inline): (u32, u32, bool) = (kani::any(), kani::any(), kani::any());
    let compact = compact_toolbar(width, sidebar, inline);
    let required = 640u64 + sidebar as u64 + if inline { 356 } else { 0 };
    assert_eq!(compact, (width as u64) < required);
    kani::cover!(!compact && inline && width == 1280 && sidebar == 280);
    kani::cover!(compact && !inline && width == 820 && sidebar == 280);
    kani::cover!(!compact && width as u64 == required);
    let (goal, gib, pressure, max, used, builtin): (Goal, u64, bool, u64, u64, bool) = (
        if kani::any() {
            Goal::Performance
        } else if kani::any() {
            Goal::Balanced
        } else {
            Goal::Battery
        },
        kani::any(),
        kani::any(),
        kani::any(),
        kani::any(),
        kani::any(),
    );
    let pick = starter(gib, pressure);
    assert!(pick < 3);
    assert!(pick == 0 || (!pressure && gib >= 12));
    assert!(pick != 2 || gib >= 24);
    kani::cover!(pick == 2);
    kani::cover!(pick == 1);
    let (at, count, down): (usize, usize, bool) = (kani::any(), kani::any(), kani::any());
    let selected = selection(at, count, down);
    assert!(if count == 0 {
        selected == 0
    } else {
        selected < count
    });
    if at < count && down {
        assert!(selected >= at && selected - at <= 1);
    }
    if at < count && !down {
        assert!(selected <= at && at - selected <= 1);
    }
    kani::cover!(selected == 1 && !down && at == 2);
    let result = plan(goal, gib, pressure, max, used, builtin);
    if let Some((limit, mtp)) = result {
        assert!(limit >= 512 && limit <= max && limit <= 32768 && limit > used && gib != 0);
        assert!(!mtp || (builtin && !pressure && goal != Goal::Battery));
        assert!(!pressure || limit <= 4096);
    }
    kani::cover!(result == Some((32768, true)));
    kani::cover!(pressure && result == Some((4096, false)));
    kani::cover!(result.is_none() && used > max);
    let ok = progress(used, max);
    assert_eq!(ok.is_some(), max > 0 && max <= 2147483647 && used <= max);
    if let Some((n, t)) = ok {
        assert!(n <= t && t > 0 && n as u64 == used && t as u64 == max);
    }
    kani::cover!(ok.is_some() && used == max);
}

/// Match pi's reserved response budget, with advance warning at 75% even on long contexts.
pub fn summary_due(used: i64, limit: u64) -> bool {
    if used <= 0 || limit == 0 {
        return false;
    }
    let reserve = (limit / 4).clamp(2048, 16384).min(limit / 2);
    used as u64 >= (limit - limit / 4).min(limit - reserve)
}

pub fn insufficient_space(size: i64, retained: i64, free: u64) -> bool {
    size > 0 && (size - retained.clamp(0, size)) as u64 > free
}

#[cfg(kani)]
#[kani::proof]
fn preflight_bounds() {
    let (size, kept, free, limit): (i64, i64, u64, u64) = kani::any();
    let remaining = (size as i128 - (kept as i128).max(0)).max(0);
    assert_eq!(
        insufficient_space(size, kept, free),
        remaining > free as i128
    );
    let due = summary_due(size, limit);
    if size <= 0 || limit == 0 {
        assert!(!due)
    } else if size as u64 >= limit {
        assert!(due)
    } else if (size as u128) * 2 < limit as u128 {
        assert!(!due)
    }
    kani::cover!(due && limit == 8192 && size == 6144);
    kani::cover!(remaining == free as i128 && kept > 0 && size > kept);
    kani::cover!(insufficient_space(size, kept, free));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_profiles() {
        assert_eq!(
            plan(Goal::Performance, 24, false, 16384, 100, true),
            Some((16384, true))
        );
        assert_eq!(
            plan(Goal::Performance, 24, true, 16384, 100, true),
            Some((4096, false))
        );
        assert_eq!(plan(Goal::Battery, 32, false, 5000, 4096, true), None);
        assert_eq!(
            plan(Goal::Balanced, 16, false, 65536, 0, false),
            Some((8192, false))
        );
        assert_eq!(plan(Goal::Balanced, 0, false, 65536, 0, false), None);
    }
}
