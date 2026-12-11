//! Presentation timing only. The bridge and pi batch text within one ambient frame.
use std::time::Duration;

pub const FRAME: Duration = Duration::from_millis(33);
pub const WORD_FADE: f32 = 0.12;

#[derive(Debug, PartialEq)]
pub enum Step {
    Idle,
    Publish,
    Wait(f64),
}

/// Keep the deadline tied to the last publication. Incoming tokens must never
/// extend it and a pause must not cost a frame on the next burst.
pub fn step(pending: bool, now: f64, last: Option<f64>) -> Step {
    if !pending {
        return Step::Idle;
    }
    if let Some(last) = last.filter(|t| t.is_finite() && now.is_finite()) {
        let elapsed = now - last;
        let frame = FRAME.as_secs_f64();
        if (0.0..frame).contains(&elapsed) {
            return Step::Wait(frame - elapsed);
        }
    }
    Step::Publish
}

#[cfg(kani)]
#[kani::proof]
fn cadence() {
    let pending = kani::any();
    let now: f64 = kani::any();
    let last: Option<f64> = kani::any();
    let result = step(pending, now, last);
    assert_eq!(result == Step::Idle, !pending);
    if !now.is_finite() || last.is_some_and(|t| !t.is_finite()) {
        assert!(!pending || result == Step::Publish);
        kani::cover!(pending && !now.is_finite());
        return;
    }
    let elapsed = now - last.unwrap_or(now);
    if pending && (last.is_none() || !(elapsed >= 0.0 && elapsed < 0.033)) {
        assert_eq!(result, Step::Publish);
    }
    if let Step::Wait(delay) = result {
        assert!(pending && last.is_some());
        assert!(delay > 0.0 && delay <= 0.033);
        assert_eq!(elapsed + delay, 0.033);
    }
    if pending && last.is_some() && elapsed >= 0.0 && elapsed < 0.033 {
        assert!(matches!(result, Step::Wait(_)));
    }
    kani::cover!(pending && last.is_none());
    kani::cover!(pending && elapsed == 0.033);
    kani::cover!(matches!(result, Step::Wait(_)));
    kani::cover!(!pending);
}
