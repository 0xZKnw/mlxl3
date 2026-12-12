use crate::{
    State,
    guidance::{Goal, plan},
    i18n::l,
    models,
    prefs::{self, IdleUnload},
};
use rune::TextEdit;

pub const GOALS: [(&str, Goal); 3] = [
    ("battery", Goal::Battery),
    ("balanced", Goal::Balanced),
    ("performance", Goal::Performance),
];

pub fn title(goal: Goal) -> &'static str {
    match goal {
        Goal::Battery => l("Batterie", "Battery"),
        Goal::Balanced => l("Équilibré", "Balanced"),
        Goal::Performance => l("Performances", "Performance"),
    }
}

pub(crate) fn under_pressure() -> bool {
    let mut level = 0i32;
    let mut len = std::mem::size_of_val(&level);
    // SAFETY: the Darwin pressure level is a 32-bit integer, read only.
    let ok = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&mut level as *mut i32).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    } == 0;
    ok && level > 1
}

impl State {
    pub fn profile_plan(&self, goal: Goal) -> Option<(u64, bool)> {
        let info = self.ready_info()?;
        let max = info.model_context_limit?;
        let ceiling = if info.context_memory.is_some() {
            self.recommended_context_length()?.try_into().ok()?
        } else {
            max
        };
        let used = u64::try_from(self.context_used().unwrap_or_default()).ok()?;
        plan(
            goal,
            models::physical_memory() >> 30,
            under_pressure(),
            max.min(ceiling),
            used,
            self.mtp_builtin()
                && self.mtp_available()
                && !self.accel.dflash_enabled
                && !self.dspark_requested(),
        )
    }

    /// Apply both settings before reloading so pi starts the server only once.
    pub fn apply_profile_goal(&mut self, goal: Goal) {
        if self.generating() || self.server_holds_model() || self.accel.mtp_downloading {
            return;
        }
        let (Some((limit, mtp)), Some(name)) = (self.profile_plan(goal), self.ws.model.clone())
        else {
            return;
        };
        let changed =
            limit as i64 != self.saved_context_length() || mtp != self.accel.mtp_remembered;
        self.prefs.idle_unload = match goal {
            Goal::Battery => IdleUnload::OneMinute,
            Goal::Balanced => IdleUnload::FiveMinutes,
            Goal::Performance => IdleUnload::FifteenMinutes,
        };
        self.prefs.memory_saver = goal == Goal::Battery;
        self.context_draft = TextEdit::new(limit.to_string());
        self.context_lengths.insert(name.clone(), limit as i64);
        if let Some(d) = &self.defaults {
            prefs::save_context_length(d, &name, limit as i64)
        }
        self.remember_mtp(mtp);
        if changed {
            self.load_model();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preset_updates_the_selected_model_and_leaves_other_limits_alone() {
        let mut s = State::default();
        crate::scene_chat(&mut s);
        s.context_lengths.insert("other".into(), 999);
        if let crate::EngineState::Ready { info, .. } = &mut s.engine {
            info.context_memory = None;
        }
        s.apply_profile_goal(Goal::Battery);
        assert_eq!(s.saved_context_length(), 4096);
        assert_eq!(s.context_lengths["other"], 999);
        assert!(s.prefs.memory_saver && !s.accel.mtp_remembered);
        assert_eq!(s.prefs.idle_unload, IdleUnload::OneMinute);
    }
}
