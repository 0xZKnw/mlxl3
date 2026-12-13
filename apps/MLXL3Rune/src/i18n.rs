//! French and English strings, French by default, as `Localization.swift`: every visible string
//! goes through `l(french, english)` with the app's own wording.

#[cfg(not(test))]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(not(test))]
static FRENCH: AtomicBool = AtomicBool::new(true);

// Tests run in parallel threads: each keeps its own language, so one switching to English
// never changes what another reads.
#[cfg(test)]
thread_local! { static FRENCH: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }

/// `MLXL3_LANGUAGE=en` (or `fr`) at launch; the Settings choice later on.
pub fn init_from_env() {
    if let Ok(v) = std::env::var("MLXL3_LANGUAGE") {
        set_french(v != "en")
    }
}

#[cfg(not(test))]
pub fn set_french(on: bool) {
    FRENCH.store(on, Ordering::Relaxed)
}
#[cfg(not(test))]
pub fn french() -> bool {
    FRENCH.load(Ordering::Relaxed)
}

#[cfg(test)]
pub fn set_french(on: bool) {
    FRENCH.with(|f| f.set(on))
}
#[cfg(test)]
pub fn french() -> bool {
    FRENCH.with(std::cell::Cell::get)
}

pub fn l(fr: &'static str, en: &'static str) -> &'static str {
    if french() { fr } else { en }
}

/// For strings built at run time (`format!` on each side).
pub fn ls(fr: String, en: String) -> String {
    if french() { fr } else { en }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn french_is_the_default_and_english_switches() {
        set_french(true);
        assert_eq!(l("Tâches", "Tasks"), "Tâches");
        set_french(false);
        assert_eq!(l("Tâches", "Tasks"), "Tasks");
        assert_eq!(ls(format!("{} f", 1), format!("{} e", 1)), "1 e");
        set_french(true);
    }
}
