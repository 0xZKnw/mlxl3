#!/usr/bin/env bash
# CPU-only lint and self-checks of the Python tooling that the full pytest suite
# (scripts/check-e2e.sh) does not cover: Ruff over the reviewed tool list,
# archived measurement scripts (stored as .py or .txt) and their self-checks,
# supervisor guards, the Linux-only Kani orchestration tests and the bundled
# Image21 worker copy. Every test under tests/ already runs in check-e2e.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
python="${MLXL3_TEST_PYTHON:-python3}"
ruff=("$python" -m ruff)

# Files formatted and linted with the repository Ruff settings.
formatted=(
    scripts/copy-test-runtime.py
    tests/test_copy_test_runtime.py
    tests/test_desktop_swift_toolchain.py
    apps/MLXL3Studio/Resources/Image21/edit_vision.py
    apps/MLXL3Studio/Resources/Image21/render.py
    benchmarks/analyze_smallm_profile.py
    benchmarks/benchmark_decode_tiles.py
    benchmarks/benchmark_flash_memory.py
    benchmarks/benchmark_gdn_norm_gate.py
    benchmarks/benchmark_idle_memory.py
    benchmarks/benchmark_smallm.py
    benchmarks/benchmark_smallm_bridge.py
    benchmarks/benchmark_smallm_gdn.py
    benchmarks/benchmark_smallm_inventory.py
    benchmarks/benchmark_smallm_reuse.py
    benchmarks/benchmark_smallm_tensor.py
    benchmarks/compare_native.py
    benchmarks/eval_lfm25_quality.py
    benchmarks/qwen4_mtp_policies.py
    benchmarks/v2_snapshot.py
    docs/measurements/adaptive-memory-20261009/bridge-boundaries-capture.py
    docs/measurements/decode-profile-20261031/capture.py
    docs/measurements/decode-profile-20261031/natural-r2/attribution-partial/analyze-partial.py
    docs/measurements/decode-profile-20261031/natural-r2/attribution-partial/async-analysis.py
    docs/measurements/decode-profile-20261031/natural-r2/attribution-partial/test_analysis_contracts.py
    docs/measurements/decode-profile-20261031/natural-r3/attribution-partial/analyze-partial.py
    docs/measurements/decode-profile-20261031/natural-r3/attribution-partial/async-analysis.py
    docs/measurements/decode-profile-20261031/natural-r3/attribution-partial/test_analysis_contracts.py
    docs/measurements/flash-next-ssd-impl/opt-54-qmv/qualify-micro.py
    docs/measurements/flash-next-ssd-impl/opt-56-hybrid-hot/bench.py
    docs/measurements/flash-next-ssd-impl/opt-60-splash-dflash/qualify.py
    docs/measurements/flash-next-ssd-impl/opt-65-grouped-exl3/qualify.py
    docs/measurements/issue58-20261029/pool-speed-driver.py
    docs/measurements/memory-saver/check-transitions.py
    docs/measurements/post-p08-cold-ready-20261101/analyze-diagnostic.py
    docs/measurements/post-p08-cold-ready-20261101/benchmark-inspection.py
    docs/measurements/post-p08-cold-ready-20261101/gpu-diagnostic-runner.py
    docs/measurements/post-p08-cold-ready-20261101/gpu-runner.py
    docs/measurements/post-p08-cold-ready-20261101/gpu_runner_selftest.py
    docs/measurements/post-p08-cold-ready-20261101/inspection_selftest.py
    docs/measurements/post-p08-cold-ready-20261101/p2/ablation/compose-inspection.py
    docs/measurements/post-p08-cold-ready-20261101/p2/ablation/gpu-runner.py
    docs/measurements/post-p08-cold-ready-20261101/p2/ablation/inspection.py
    docs/measurements/post-p08-cold-ready-20261101/p2/ablation/inspection_selftest.py
    docs/measurements/post-p08-cold-ready-20261101/p2/finalist/inspection.py
    docs/measurements/post-p08-cold-ready-20261101/p2/finalist/inspection_selftest.py
    docs/measurements/post-p08-cold-ready-20261101/p2/inspection.py
    docs/measurements/post-p08-cold-ready-20261101/p2/inspection_selftest.py
    docs/measurements/post-p08-cold-ready-20261101/p2/integration/inspection.py
    docs/measurements/post-p08-cold-ready-20261101/p2/integration/inspection_selftest.py
    docs/measurements/post-p08-cold-ready-20261101/readiness.py
    docs/measurements/post-p08-compose-20261101/benchmark-inspection.py
    docs/measurements/post-p08-compose-20261101/inspection_selftest.py
    docs/measurements/post-p08-dense-epilogue-20261031/benchmark-inspection.py
    docs/measurements/post-p08-dense-epilogue-20261031/bounded-gpu-runner.py
    docs/measurements/post-p08-dense-epilogue-20261031/bounded_guard_selftest.py
    docs/measurements/post-p08-dense-epilogue-20261031/inspection_selftest.py
    docs/measurements/post-sushi-20261028/gpu-runner.py
    docs/measurements/slotstream-20261026/supervisor.py
    docs/measurements/tune-feedback-20261010/diagnose-tune.py
    docs/measurements/ultra-profile-20261027/attribution/analyze.py
    native/check_qmm_tiles.py
    scripts/analyze_flash_cache_width.py
    scripts/analyze_flash_cycle_cache.py
    scripts/analyze_flash_process_memory.py
    scripts/analyze_native_ar_profile.py
    scripts/analyze_native_metal_trace.py
    scripts/benchmark-flash-bridge.py
    scripts/benchmark_flash_modes.py
    scripts/build_manifest.py
    scripts/calibrate_flash_draft.py
    scripts/check-mtp-model-switch.py
    scripts/check-mtp-reference.py
    scripts/check_dflash2.py
    scripts/check_flash_drafts.py
    scripts/check_flash_fixed_width.py
    scripts/copy-test-runtime.py
    scripts/discord_release.py
    scripts/experimental-draft-head.py
    scripts/kani_ci.py
    scripts/qwen4_mtp_vocab.py
    scripts/mlxl3_publish.py
    scripts/native_json_process.py
    scripts/package_engine.py
    scripts/profile_flash.py
    scripts/profile_native_ar.py
    scripts/replay_flash_cache53.py
    scripts/summarize_flash_profile.py
    scripts/telegram_release.py
    src/mlxl3_quantizer/capture.py
    src/mlxl3_quantizer/transforms.py
    tests/cold_legacy_contracts.py
    tests/image21-metal.py
    tests/physical_flash_ar_bridge.py
    tests/physical_flash_nt2.py
    tests/physical_model_ops.py
    tests/physical_qwen_bridge.py
    tests/physical_qwen35_quality.py
    tests/test_build_manifest.py
    tests/test_cold_schedule_diagnostic.py
    tests/test_compare_native.py
    tests/test_copy_test_runtime.py
    tests/test_decode_capture.py
    tests/test_decode_microbenchmarks.py
    tests/test_dflash2_check.py
    tests/test_discord_release.py
    tests/test_telegram_release.py
    tests/test_mlxl3_publish.py
    tests/test_engine_builder.py
    tests/test_experimental_draft_head.py
    tests/test_flash_benchmark.py
    tests/test_flash_cache53.py
    tests/test_flash_cache_profile.py
    tests/test_flash_cache_width.py
    tests/test_flash_calibration.py
    tests/test_flash_cycle_cache.py
    tests/test_flash_draft_supervisor.py
    tests/test_flash_drafts.py
    tests/test_flash_fixed_width.py
    tests/test_flash_gpu_hot.py
    tests/test_flash_grouped65.py
    tests/test_flash_hybrid56.py
    tests/test_flash_larger_cache.py
    tests/test_flash_memory.py
    tests/test_flash_memory_admission.py
    tests/test_flash_modes.py
    tests/test_flash_monitor_timeout.py
    tests/test_flash_pair_kernel.py
    tests/test_flash_pool_driver.py
    tests/test_flash_process_memory.py
    tests/test_flash_profile.py
    tests/test_flash_profile_export.py
    tests/test_flash_qmv54.py
    tests/test_flash_quality_run.py
    tests/test_flash_request_memory.py
    tests/test_flash_resident_gate.py
    tests/test_flash_shared_pool.py
    tests/test_flash_slot_benchmark.py
    tests/test_flash_slotstream_supervisor.py
    tests/test_flash_splash60.py
    tests/test_flash_variance_diagnostic.py
    tests/test_idle_memory_benchmark.py
    tests/test_image21_edit_vision.py
    tests/test_image21_worker.py
    tests/test_kani_ci.py
    scripts/check_test_counts.py
    tests/test_check_test_counts.py
    tests/test_workflows.py
    tests/test_kani_manifest.py
    tests/test_lfm25_quality.py
    tests/test_mtp_model_switch.py
    tests/test_qwen4_mtp_policies.py
    tests/test_qwen4_mtp_vocab.py
    tests/test_native_ar_profile.py
    tests/test_native_ar_profile_analysis.py
    tests/test_native_capture.py
    tests/test_native_json_process.py
    tests/test_native_trace_analyzer.py
    tests/test_native_transforms.py
    tests/test_package_engine.py
    tests/test_physical_flash_ar_bridge.py
    tests/test_physical_flash_nt2.py
    tests/test_physical_model_ops.py
    tests/test_physical_qwen_bridge.py
    tests/test_qmm_tiles.py
    tests/test_smallm_benchmark.py
    tests/test_smallm_profile.py
    tests/test_smallm_reuse.py
    tests/test_v2_snapshot.py
)
# Linted only (kept unformatted on purpose).
lint_only=(
    docs/measurements/decode-profile-p09-20261101/analyze.py
    docs/measurements/decode-profile-p09-20261101/run-mtp-head.py
    docs/measurements/decode-profile-p09-20261101/run.py
    tests/test_decode_p09_attribution.py
    tests/test_decode_profile_p09.py
)
"${ruff[@]}" format --check "${formatted[@]}"
"${ruff[@]}" check "${formatted[@]}" "${lint_only[@]}"
"${ruff[@]}" check --select F,E9 tests/fake-desktop-engine.py

# Archived measurement drivers saved as .txt: format and syntax/undefined names.
lint_stdin() {
    local name=$1 source
    shift
    for source in "$@"; do
        "${ruff[@]}" format --check --stdin-filename "$name" < "$source"
        "${ruff[@]}" check --select F,E9 --stdin-filename "$name" < "$source"
    done
}
measurements=docs/measurements/flash-next-ssd-impl
lint_stdin extract-current.py docs/measurements/issue58-20261029/extract-current.txt
lint_stdin flash-les-verification.py \
    "$measurements"/opt-30-les/*supervisor.txt "$measurements"/opt-32-les-async/*supervisor.txt \
    "$measurements"/opt-33-les-admission/*supervisor.txt "$measurements"/opt-34-les-ready/*supervisor.txt \
    "$measurements"/opt-38-les-gpu/*supervisor.txt "$measurements"/opt-39a-les-lru/*supervisor.txt \
    "$measurements"/opt-41-les-critical-path/*supervisor.txt "$measurements"/opt-41-les-critical-path/*/*supervisor.txt \
    "$measurements"/opt-43-mtp-route-head/*/*supervisor.txt
lint_stdin flash-draft-verification.py \
    "$measurements"/opt-44-draft-scheduler/quality1/*supervisor.txt \
    "$measurements"/opt-44-draft-scheduler/calibration-off/*supervisor.txt \
    "$measurements"/opt-44-draft-scheduler/mutations/*supervisor.txt \
    "$measurements"/opt-44-draft-scheduler/speed-*/*supervisor.txt
lint_stdin flash-audit45.py "$measurements"/opt-45-audit-prerequisites/run-supervisor.txt
lint_stdin flash-slot46.py "$measurements"/opt-46-slot-nt2/speed-final/speed-supervisor.txt
lint_stdin flash-bridge46.py "$measurements"/opt-46-slot-nt2/speed-final/bridge-driver.txt
lint_stdin flash-calibration47.py "$measurements"/opt-47-layer-cache/calibration-bridge.txt
lint_stdin flash-cache47.py "$measurements"/opt-47-layer-cache/runtime/speed-supervisor.txt
lint_stdin flash-pair48.py "$measurements"/opt-48-paired-experts/qualify-micro.txt
lint_stdin flash-gate49.py "$measurements"/opt-49-resident-gates/qualify-micro.txt
lint_stdin flash-variance49.py "$measurements"/opt-49-variance-diagnostic/sample-system.txt
lint_stdin flash-cache50.py "$measurements"/opt-50-larger-cache/bench.txt

# Modules imported by the physical GPU tests (not in the Ruff list).
"$python" -m py_compile tests/physical_flash_projection.py tests/physical_qwen_gdn.py \
    tests/physical_mapped_expert.py tests/physical_projection_group.py tests/physical_flash_nt2.py

# Supervisor guards of the archived Flash campaigns. They write their verdicts
# next to the archived evidence (repository-relative paths), so they run in a
# disposable copy of what they read and never rewrite the committed results.
# They mostly wait on child timeouts, so four run at a time (each bounds its own
# children at 15 s); xargs fails if any guard exits non-zero.
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
guards=(
    "$measurements"/opt-34-les-ready "$measurements"/opt-38-les-gpu "$measurements"/opt-39a-les-lru
    "$measurements"/opt-41-les-critical-path
    "$measurements"/opt-43-mtp-route-head/{profile,components,gates,speed,speed-mtp,heads,heads-les,speed-heads,drafts4-quality,drafts-speed}
    "$measurements"/opt-44-draft-scheduler/{quality1,calibration-off,speed-off,speed-on}
)
copy_tree=(cp -R)
[[ "$(uname)" == Darwin ]] && copy_tree=(cp -cR) # APFS clones: no data copied
mkdir -p "$scratch/guards/$(dirname "$measurements")"
"${copy_tree[@]}" benchmarks scripts tests src "$scratch/guards/"
"${copy_tree[@]}" "$measurements" "$scratch/guards/$measurements"
(
    cd "$scratch/guards"
    printf '%s\0' "${guards[@]}" |
        xargs -0 -n 1 -P "${MLXL3_GUARD_JOBS:-4}" sh -c '"$0" < "$1/guards-supervisor.txt"' "$python"
)

# Self-checks of archived analysis and runner scripts.
cold=docs/measurements/post-p08-cold-ready-20261101
"$python" docs/measurements/decode-profile-p09-20261101/analyze.py --self-check
"$python" docs/measurements/post-p08-dense-epilogue-20261031/inspection_selftest.py
"$python" docs/measurements/post-p08-compose-20261101/inspection_selftest.py
"$python" "$cold"/readiness.py --self-check
"$python" "$cold"/gpu-diagnostic-runner.py --self-check
"$python" "$cold"/analyze-diagnostic.py --self-check
"$python" "$cold"/inspection_selftest.py
"$python" "$cold"/p2/inspection_selftest.py
"$python" "$cold"/p2/ablation/inspection_selftest.py
"$python" "$cold"/p2/ablation/gpu-runner.py --self-check
"$python" "$cold"/p2/finalist/inspection_selftest.py
"$python" "$cold"/p2/integration/inspection_selftest.py
"$python" docs/measurements/ultra-profile-20261027/attribution/analyze.py --self-check
for phase in natural-r2 natural-r3; do
    "$python" "docs/measurements/decode-profile-20261031/$phase/attribution-partial/analyze-partial.py" --self-check
done
"$python" docs/measurements/tune-feedback-20261010/diagnose-tune.py --self-test
"$python" -B docs/measurements/flashnext-agent-cache-2026-11-26/test_flash_agent_trial.py
"$python" -B -m unittest discover -s docs/measurements/flashnext-dflash2-agent-cache-2026-11-27 -p 'test_*.py'
"$python" -m pytest -q -p no:cacheprovider --import-mode=importlib tests/test_kani_ci.py \
    tests/test_check_test_counts.py tests/test_workflows.py \
    docs/measurements/post-p08-dense-epilogue-20261031/bounded_guard_selftest.py \
    "$cold"/gpu_runner_selftest.py \
    docs/measurements/decode-profile-20261031/natural-r2/attribution-partial/test_analysis_contracts.py \
    docs/measurements/decode-profile-20261031/natural-r3/attribution-partial/test_analysis_contracts.py

# Reviewed MLX dependency inventory and the Image21 worker bundled into the app.
"$python" scripts/check_native_coverage.py
bundle="$scratch/Studio Resources/Image21"
sh scripts/copy-image21-resources.sh "$bundle"
for name in image-models.json render.py edit_vision.py; do
    cmp "apps/MLXL3Studio/Resources/Image21/$name" "$bundle/$name"
done
cmp docs/images/studio-image21-m5.png "$bundle/studio-image21-m5.png"
for shader in _qmm_tensor_kernel.metal _qmm_tensor_window_kernel.metal; do
    cmp "native/shaders/$shader" "$bundle/$shader"
done
echo "Python tool checks passed"
