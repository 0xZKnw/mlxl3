//! GPU discovery output parsing and backend recommendation.

use crate::Backend;
use serde::Serialize;

/// Minimum Windows driver for CUDA 12.8 without minor-version compatibility.
pub const CUDA_128_MIN_DRIVER: (u32, u32) = (570, 65);

/// Oldest CUDA compute capability the pinned ExLlamaV3 1.6.7 cu128 wheel has kernels for
/// (`7.5 8.0 … 12.0+PTX` upstream); `MIN_CUDA_CAPABILITY` in `engines/exl3/mlxl3_exl3/probe.py`.
pub const MIN_CUDA_CAPABILITY: (u32, u32) = (7, 5);

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NvidiaGpu {
    pub name: String,
    pub memory_mib: u64,
    pub driver: String,
    pub driver_ok: bool,
    /// `major.minor` from `nvidia-smi --query-gpu=compute_cap`, absent on drivers without it.
    pub compute_cap: Option<String>,
    /// Whether ExLlamaV3 has kernels for this GPU; `None` when the capability is unknown.
    pub arch_ok: Option<bool>,
}

/// Parse `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi(output: &str) -> Vec<NvidiaGpu> {
    output
        .lines()
        .filter_map(|line| {
            let mut fields = line.rsplitn(3, ',').map(str::trim);
            let driver = fields.next()?.to_owned();
            let memory_mib = fields.next()?.parse().ok()?;
            let name = fields.next()?.to_owned();
            if name.is_empty() || driver.is_empty() {
                return None;
            }
            let driver_ok = driver_version(&driver).is_some_and(|v| v >= CUDA_128_MIN_DRIVER);
            Some(NvidiaGpu {
                name,
                memory_mib,
                driver,
                driver_ok,
                compute_cap: None,
                arch_ok: None,
            })
        })
        .collect()
}

/// Attach `nvidia-smi --query-gpu=compute_cap --format=csv,noheader` (one line per GPU, same
/// order as the first query). A separate query, because a driver that does not know the field
/// fails the whole command: the GPUs stay detected, with an unknown capability.
pub fn attach_compute_caps(gpus: &mut [NvidiaGpu], output: &str) {
    let lines: Vec<&str> = output
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() != gpus.len() {
        return;
    }
    for (gpu, line) in gpus.iter_mut().zip(lines) {
        if let Some(capability) = driver_version(line).filter(|_| line.contains('.')) {
            gpu.compute_cap = Some(line.to_owned());
            gpu.arch_ok = Some(capability >= MIN_CUDA_CAPABILITY);
        }
    }
}

fn driver_version(text: &str) -> Option<(u32, u32)> {
    let mut parts = text.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor))
}

/// AMD adapters among `Win32_VideoController` names (one per line).
pub fn amd_adapters(names: &str) -> Vec<String> {
    names
        .lines()
        .map(str::trim)
        .filter(|n| {
            let lower = n.to_ascii_lowercase();
            lower.contains("radeon") || lower.starts_with("amd ")
        })
        .map(str::to_owned)
        .collect()
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Recommendation {
    pub backend: Option<Backend>,
    pub reason: String,
}

pub fn recommend(nvidia: &[NvidiaGpu], amd: &[String], wsl_distros: &[String]) -> Recommendation {
    // CUDA orders devices fastest first, so one supported GPU is the one the engine loads on.
    let usable = nvidia.iter().find(|gpu| gpu.arch_ok != Some(false));
    if usable.is_none()
        && amd.is_empty()
        && let Some(gpu) = nvidia.first()
    {
        return Recommendation {
            backend: None,
            reason: format!(
                "{} has CUDA compute capability {}; ExLlamaV3 needs {}.{} or newer (GeForce RTX 20 series / Turing or later)",
                gpu.name,
                gpu.compute_cap.as_deref().unwrap_or("unknown"),
                MIN_CUDA_CAPABILITY.0,
                MIN_CUDA_CAPABILITY.1
            ),
        };
    }
    if let Some(gpu) = usable {
        let reason = if gpu.driver_ok {
            format!(
                "{} detected; ExLlamaV3 CUDA runs natively on Windows",
                gpu.name
            )
        } else {
            format!(
                "{} detected with driver {}; CUDA 12.8 wants R{}.{} or newer, update the NVIDIA driver if loading fails",
                gpu.name, gpu.driver, CUDA_128_MIN_DRIVER.0, CUDA_128_MIN_DRIVER.1
            )
        };
        return Recommendation {
            backend: Some(Backend::Cuda),
            reason,
        };
    }
    if let Some(name) = amd.first() {
        let reason = if wsl_distros.is_empty() {
            format!(
                "{name} detected; AMD support runs ExLlamaV3 ROCm inside WSL2: install Ubuntu with `wsl --install -d Ubuntu-24.04` first"
            )
        } else {
            format!(
                "{name} detected; ExLlamaV3 ROCm runs inside WSL2 ({})",
                wsl_distros[0]
            )
        };
        return Recommendation {
            backend: Some(Backend::RocmWsl),
            reason,
        };
    }
    Recommendation {
        backend: None,
        reason: "no NVIDIA or AMD GPU detected; ExLlamaV3 needs a CUDA or ROCm GPU".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_smi_lines() {
        let gpus = parse_nvidia_smi(
            "NVIDIA GeForce RTX 4090, 24564, 576.02\nNVIDIA RTX A6000, Ada, 49140, 552.12\nbad line\n,1,2\n",
        );
        assert_eq!(gpus.len(), 2);
        assert_eq!(
            (gpus[0].name.as_str(), gpus[0].memory_mib, gpus[0].driver_ok),
            ("NVIDIA GeForce RTX 4090", 24564, true)
        );
        assert_eq!(
            (gpus[1].name.as_str(), gpus[1].driver_ok),
            ("NVIDIA RTX A6000, Ada", false)
        );
        assert!(parse_nvidia_smi("X, 1, 570.65").first().unwrap().driver_ok);
        assert!(!parse_nvidia_smi("X, 1, 570.64").first().unwrap().driver_ok);
        assert!(!parse_nvidia_smi("X, 1, weird").first().unwrap().driver_ok);
    }

    #[test]
    fn compute_capability_gates_the_cuda_recommendation() {
        let pair = "NVIDIA GeForce GTX 1080, 8192, 580.1\nNVIDIA GeForce RTX 2060, 6144, 580.1";
        let mut gpus = parse_nvidia_smi(pair);
        attach_compute_caps(&mut gpus, "6.1\n7.5\n");
        assert_eq!(
            gpus.iter()
                .map(|g| (g.compute_cap.as_deref(), g.arch_ok))
                .collect::<Vec<_>>(),
            [(Some("6.1"), Some(false)), (Some("7.5"), Some(true))]
        );
        // A supported GPU anywhere: CUDA, naming that GPU.
        let rec = recommend(&gpus, &[], &[]);
        assert_eq!(rec.backend, Some(Backend::Cuda));
        assert!(rec.reason.contains("RTX 2060"), "{}", rec.reason);
        // Only old GPUs: no backend, and the reason says why.
        let mut old = parse_nvidia_smi("NVIDIA GeForce GTX 1080, 8192, 580.1");
        attach_compute_caps(&mut old, "6.1");
        let rec = recommend(&old, &[], &[]);
        assert_eq!(rec.backend, None);
        assert!(rec.reason.contains("6.1") && rec.reason.contains("7.5"));
        // An old NVIDIA GPU next to a Radeon: the AMD path.
        assert_eq!(
            recommend(&old, &["AMD Radeon RX 7900 XTX".into()], &[]).backend,
            Some(Backend::RocmWsl)
        );
        // Boundaries of the capability itself.
        for (cap, ok) in [
            ("7.0", false),
            ("7.2", false),
            ("7.5", true),
            ("8.0", true),
            ("12.0", true),
        ] {
            let mut one = parse_nvidia_smi("X, 1, 580.1");
            attach_compute_caps(&mut one, cap);
            assert_eq!(one[0].arch_ok, Some(ok), "{cap}");
        }
        // Unknown capability (old driver, failed query, mismatched lines): unchanged behavior.
        for output in [
            "",
            "[N/A]",
            "8.6\n8.6",
            "Field \"compute_cap\" is not a valid field",
        ] {
            let mut one = parse_nvidia_smi("X, 1, 580.1");
            attach_compute_caps(&mut one, output);
            assert_eq!(
                (one[0].arch_ok, one[0].compute_cap.as_deref()),
                (None, None),
                "{output}"
            );
            assert_eq!(recommend(&one, &[], &[]).backend, Some(Backend::Cuda));
        }
    }

    #[test]
    fn recommendation_order() {
        let nvidia = parse_nvidia_smi("RTX, 8192, 580.1");
        let amd = amd_adapters(
            "AMD Radeon RX 7900 XTX\nMicrosoft Basic Display Adapter\nAMD Radeon(TM) Graphics",
        );
        assert_eq!(amd.len(), 2);
        assert_eq!(recommend(&nvidia, &amd, &[]).backend, Some(Backend::Cuda));
        let rec = recommend(&[], &amd, &[]);
        assert_eq!(rec.backend, Some(Backend::RocmWsl));
        assert!(rec.reason.contains("wsl --install"));
        assert!(
            recommend(&[], &amd, &["Ubuntu".into()])
                .reason
                .contains("Ubuntu")
        );
        assert_eq!(
            recommend(&[], &amd_adapters("Intel(R) Arc(TM)"), &[]).backend,
            None
        );
    }
}
