//! The context's memory, as `ContextMemoryProfile.swift`: what a context length costs in KV
//! cache, and the longest context that fits a conservative share of the Mac's RAM.

use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Layer {
    pub bytes_per_token: i64,
    #[serde(default)]
    pub max_tokens: Option<i64>,
    pub step: i64,
}

/// The engine's `context_memory` (or `context_memory_profile`) on `ready`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ContextMemory {
    pub layers: Vec<Layer>,
    pub fixed_bytes: i64,
    #[serde(default)]
    pub draft_bytes_per_token: Option<i64>,
}

impl ContextMemory {
    /// `bytes(tokens:)`: each layer allocates whole steps, up to its own maximum; a negative
    /// size makes the estimate infinite.
    pub fn bytes(&self, tokens: i64) -> f64 {
        if tokens <= 0 {
            return 0.0;
        }
        if self.fixed_bytes < 0 {
            return f64::INFINITY;
        }
        self.layers
            .iter()
            .fold(self.fixed_bytes as f64, |total, layer| {
                if layer.bytes_per_token < 0 || layer.max_tokens.is_some_and(|m| m < 0) {
                    return f64::INFINITY;
                }
                let step = layer.step.max(1);
                let blocks = tokens / step + i64::from(tokens % step != 0);
                let allocated = blocks as f64 * step as f64;
                total
                    + allocated.min(layer.max_tokens.map_or(allocated, |m| m as f64))
                        * layer.bytes_per_token as f64
            })
    }

    /// `recommendedTokens`: the longest context whose cache (and draft cache) fits what is left
    /// of the physical RAM after a reserve (4 GiB or a quarter, whichever is larger), the
    /// resident model and 512 MiB; none when nothing fits.
    pub fn recommended_tokens(&self, maximum: i64, physical: f64, resident: f64) -> Option<i64> {
        if maximum <= 0
            || !physical.is_finite()
            || physical <= 0.0
            || !resident.is_finite()
            || resident < 0.0
            || self.draft_bytes_per_token.is_some_and(|d| d < 0)
        {
            return None;
        }
        let reserve = (4.0 * 1_073_741_824.0f64).max(physical * 0.25);
        let budget = physical - reserve - resident - 512.0 * 1_048_576.0;
        if budget < 0.0 || !self.bytes(1).is_finite() {
            return None;
        }
        let (mut low, mut high) = (0i64, maximum);
        while low < high {
            let delta = high - low;
            let mid = low + delta / 2 + delta % 2;
            let required =
                self.bytes(mid) + mid as f64 * self.draft_bytes_per_token.unwrap_or(0) as f64;
            if required <= budget {
                low = mid
            } else {
                high = mid - 1
            }
        }
        (low > 0).then_some(low)
    }
}

/// The Mac's physical memory (`hw.memsize`).
pub fn physical_memory() -> f64 {
    let mut size: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `hw.memsize` is a u64; `len` holds its size.
    let ok = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut size).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    } == 0;
    if ok { size as f64 } else { 0.0 }
}

/// The kernel's footprint ledger for a process (`ri_phys_footprint`): RSS misses most Metal
/// allocations.
pub fn footprint(pid: u32) -> Option<u64> {
    let mut info: libc::rusage_info_v0 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a rusage_info_v0, the flavour requested.
    let r =
        unsafe { libc::proc_pid_rusage(pid as i32, libc::RUSAGE_INFO_V0, (&raw mut info).cast()) };
    (r == 0).then_some(info.ri_phys_footprint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> ContextMemory {
        ContextMemory {
            layers: vec![
                Layer {
                    bytes_per_token: 1000,
                    max_tokens: None,
                    step: 256,
                },
                Layer {
                    bytes_per_token: 500,
                    max_tokens: Some(1024),
                    step: 1,
                },
            ],
            fixed_bytes: 10_000,
            draft_bytes_per_token: None,
        }
    }

    /// Differential check against `ContextMemoryProfile.swift`: one line per case of the JSON
    /// lines file in `MLXL3_PROFILE_CASES`, compared with the Swift oracle's output.
    #[test]
    #[ignore = "needs MLXL3_PROFILE_CASES and the Swift oracle's output to compare"]
    fn print_profile_cases() {
        #[derive(Deserialize)]
        struct Case {
            profile: ContextMemory,
            tokens: Vec<i64>,
            maximum: i64,
            physical: f64,
            resident: f64,
        }
        for line in std::fs::read_to_string(std::env::var("MLXL3_PROFILE_CASES").unwrap())
            .unwrap()
            .lines()
        {
            let c: Case = serde_json::from_str(line).unwrap();
            let b: Vec<String> = c
                .tokens
                .iter()
                .map(|t| format!("{:?}", c.profile.bytes(*t)))
                .collect();
            let r = c
                .profile
                .recommended_tokens(c.maximum, c.physical, c.resident)
                .map_or("nil".into(), |v| v.to_string());
            println!("PROFILE {} | {r}", b.join(","));
        }
    }

    #[test]
    fn bytes_round_up_to_steps_and_respect_layer_caps() {
        let p = profile();
        assert_eq!(p.bytes(0), 0.0);
        // 1 token: one 256-token block of the first layer, one token of the second.
        assert_eq!(p.bytes(1), 10_000.0 + 256.0 * 1000.0 + 500.0);
        assert_eq!(p.bytes(257), 10_000.0 + 512.0 * 1000.0 + 257.0 * 500.0);
        // The capped layer stops at 1024 tokens.
        assert_eq!(p.bytes(4096), 10_000.0 + 4096.0 * 1000.0 + 1024.0 * 500.0);
        let mut bad = profile();
        bad.layers[0].bytes_per_token = -1;
        assert!(bad.bytes(1).is_infinite());
    }

    #[test]
    fn the_recommendation_is_the_largest_length_within_the_budget() {
        let p = profile();
        let physical = 64.0 * 1_073_741_824.0;
        let resident = 20e9;
        let n = p.recommended_tokens(1 << 20, physical, resident).unwrap();
        let budget = physical
            - (4.0 * 1_073_741_824.0f64).max(physical * 0.25)
            - resident
            - 512.0 * 1_048_576.0;
        assert!(p.bytes(n) <= budget);
        assert!(n == 1 << 20 || p.bytes(n + 1) > budget);
        // The model's maximum caps it; no room or bad inputs give none.
        assert_eq!(p.recommended_tokens(300, physical, resident), Some(300));
        assert_eq!(p.recommended_tokens(1 << 20, physical, physical), None);
        assert_eq!(p.recommended_tokens(0, physical, resident), None);
        assert_eq!(p.recommended_tokens(100, f64::NAN, resident), None);
    }

    #[test]
    fn the_engine_profile_parses_with_its_keys() {
        let p: ContextMemory = serde_json::from_str(r#"{"layers":[{"bytes_per_token":8,"step":256}],"fixed_bytes":0,"draft_bytes_per_token":2}"#).unwrap();
        assert_eq!(p.layers[0].max_tokens, None);
        assert_eq!(p.draft_bytes_per_token, Some(2));
        assert!(physical_memory() > 0.0);
        assert!(footprint(std::process::id()).is_some_and(|b| b > 0));
    }
}
