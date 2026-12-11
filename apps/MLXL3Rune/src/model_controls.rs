/// The Agent server selects its head at startup. Older servers omit the built-in flag.
pub fn builtin_mtp(model_type: &str, reported: bool, agent: bool, supported: Option<bool>) -> bool {
    reported
        || model_type == "qwen4_exp"
        || (model_type == "qwen4_moe" && (agent || supported.is_none()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unload {
    Hidden,
    Busy,
    Ready,
}

impl Unload {
    pub fn control(
        resident_or_loading: bool,
        composer_busy: bool,
        server_holds_model: bool,
    ) -> Self {
        if !resident_or_loading {
            Self::Hidden
        } else if composer_busy || server_holds_model {
            Self::Busy
        } else {
            Self::Ready
        }
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(12)]
fn agent_model_controls() {
    let (loaded, busy, server) = (kani::any(), kani::any(), kani::any());
    let unload = Unload::control(loaded, busy, server);
    assert_eq!(unload == Unload::Hidden, !loaded);
    assert_eq!(unload == Unload::Ready, loaded && !busy && !server);
    kani::cover!(unload == Unload::Busy);
    kani::cover!(unload == Unload::Ready);
    let (reported, agent, supported) = (kani::any(), kani::any(), kani::any::<Option<bool>>());
    assert!(builtin_mtp("qwen4_exp", reported, agent, supported));
    assert_eq!(
        builtin_mtp("qwen4_moe", reported, agent, supported),
        reported || agent || supported.is_none()
    );
    assert_eq!(builtin_mtp("qwen3_5", reported, agent, supported), reported);
    kani::cover!(agent && supported == Some(true) && !reported);
    kani::cover!(!agent && supported == Some(false) && !reported);
}
