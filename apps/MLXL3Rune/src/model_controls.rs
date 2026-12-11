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

/// Return submits only a ready draft. Clicking Stop is an explicit action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComposerAction {
    Stop,
    Disabled,
    ChooseModel,
    Send,
}

impl ComposerAction {
    pub fn for_draft(
        busy: bool,
        server: bool,
        has_content: bool,
        attachments_blocked: bool,
        has_model: bool,
    ) -> Self {
        if busy {
            Self::Stop
        } else if server || !has_content || attachments_blocked {
            Self::Disabled
        } else if has_model {
            Self::Send
        } else {
            Self::ChooseModel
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
    let (content, blocked, model) = (kani::any(), kani::any(), kani::any());
    let action = ComposerAction::for_draft(busy, server, content, blocked, model);
    let can_submit = content && !blocked && !busy && !server;
    assert_eq!(action == ComposerAction::Stop, busy);
    assert_eq!(action == ComposerAction::Send, can_submit && model);
    assert_eq!(action == ComposerAction::ChooseModel, can_submit && !model);
    assert_eq!(action == ComposerAction::Disabled, !busy && !can_submit);
    kani::cover!(action == ComposerAction::Stop && !content);
    kani::cover!(action == ComposerAction::Disabled && blocked && content);
    kani::cover!(action == ComposerAction::ChooseModel);
    kani::cover!(action == ComposerAction::Send);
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
