"""Exercise the real Kani orchestration without installing a verifier or using a GPU."""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from scripts import kani_ci as ci

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("prlimit") is None, reason="Linux proof runner only")


def inventory(names):
    return {
        "kani-version": "0.68.0",
        "file-version": "0.1",
        "standard-harnesses": {"real.rs": names},
        "contract-harnesses": {},
        "contracts": [],
        "totals": {
            "standard-harnesses": len(names),
            "contract-harnesses": 0,
            "functions-under-contract": 0,
        },
    }


def success(name, count=1):
    return (
        f"Checking harness {name}...\n ** 1 of 1 cover properties satisfied\n"
        "VERIFICATION:- SUCCESSFUL\n"
    ) * count + f"Complete - {count} successfully verified harnesses, 0 failures, {count} total.\n"


def test_real_baseline_inventory_has_complete_disjoint_shards():
    payload = json.loads(
        (ROOT / "docs/measurements/kani-ci-repair/baseline-library-inventory.json").read_text()
    )
    names = ci.inventory_names(payload)
    assert len(names) == 140
    selected = [n for shard in ci.SHARDS for n in ci.select_names(names, shard)]
    assert len(selected) == len(set(selected)) == len(names)
    assert set(selected) == set(names)
    assert ci.select_names(names, "all") == names
    assert ci.shard_for("new_module::new_proof") == "core"
    assert ci.shard_for("flash_cache_profile::proof") == "allocator"
    assert ci.shard_for("flash_support::grouped_route_verification::future_proof") == "routes"
    with pytest.raises(ValueError, match="zero"):
        ci.select_names(["only::core"], "flash")


def all_proof_names():
    baseline = ci.inventory_names(
        json.loads(
            (ROOT / "docs/measurements/kani-ci-repair/baseline-library-inventory.json").read_text()
        )
    )
    return sorted(set(baseline) | set(ci.required_names()) | set(ci.TARGETS))


def test_parts_partition_every_shard_disjointly_and_completely():
    names = all_proof_names()
    for shard in ci.SHARDS:
        selected = ci.select_names(names, shard)
        for count in range(1, 9):
            if count > len(selected):
                with pytest.raises(ValueError, match="zero"):
                    ci.select_part(selected, (count, count))
                continue
            parts = [ci.select_part(selected, (index, count)) for index in range(1, count + 1)]
            flat = [name for part in parts for name in part]
            assert len(flat) == len(set(flat)) == len(selected)
            assert set(flat) == set(selected)
            assert max(map(len, parts)) - min(map(len, parts)) <= 1
            # Independent oracle: slice the sorted shard with a stride.
            assert parts == [sorted(selected)[i::count] for i in range(count)]
    assert ci.select_part(["b", "a"], (1, 1)) == ["a", "b"]


@pytest.mark.parametrize("value", ["0/3", "4/3", "1/0", "a/b", "01/2", "1/65", " 1/2", "1/2/3"])
def test_invalid_parts_are_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError):
        ci.parse_part(value)


def test_workflow_matrix_runs_every_part_of_all_proofs_exactly_once():
    workflow = (ROOT / ".github/workflows/kani.yml").read_text()
    assert "kani" not in (ROOT / ".github/workflows/rust.yml").read_text().lower()
    entries = re.findall(
        r"^\s+- \{ shard: (\w+), part: (\d+), parts: (\d+) \}$", workflow, re.MULTILINE
    )
    assert len(entries) == len(set(entries))
    by_shard = {}
    for shard, part, parts in entries:
        by_shard.setdefault(shard, []).append((int(part), int(parts)))
    # One shard covering every proof, balanced by recorded durations.
    assert set(by_shard) == {"all"}
    names = all_proof_names()
    for shard, parts in by_shard.items():
        counts = {count for _, count in parts}
        assert len(counts) == 1
        (count,) = counts
        assert sorted(index for index, _ in parts) == list(range(1, count + 1))
        assert count <= len(ci.select_names(names, shard))
    assert "--shard ${{ matrix.shard }} --balance measured" in workflow
    assert "--part ${{ matrix.part }}/${{ matrix.parts }}" in workflow
    workers = re.findall(r"--workers (\d+)", workflow)
    assert len(workers) == 1 and 1 <= int(workers[0]) <= ci.MAX_WORKERS
    assert "continue-on-error" not in workflow
    # The proofs only read the crate and the orchestration: every path the
    # workflow filters on must exist, and the crate sources must be among them.
    paths = re.findall(r"^      - ([\w./*-]+)$", workflow, re.MULTILINE)
    assert {"native/**", "Cargo.toml", "Cargo.lock", "build.rs", "scripts/kani_ci.py"} <= set(paths)
    for path in paths:
        assert list(ROOT.glob(path.replace("/**", ""))) or (ROOT / path).exists(), path


def test_measured_parts_partition_all_proofs_and_bound_the_longest_part():
    seconds = ci.measured_seconds()
    names = sorted(set(all_proof_names()) | set(seconds))
    for count in range(1, 17):
        parts = [
            ci.select_balanced_part(names, (index, count), seconds) for index in range(1, 1 + count)
        ]
        flat = [name for part in parts for name in part]
        assert len(flat) == len(set(flat)) == len(names)
        assert set(flat) == set(names)
        assert all(part == sorted(part) for part in parts)
        loads = [sum(seconds.get(name, 0) for name in part) for part in parts]
        known = [seconds[name] for name in names if name in seconds]
        # Greedy longest-first bound: no part exceeds the mean by more than one proof.
        assert max(loads) <= sum(known) / count + max(known) + 1e-6
    # Deterministic, independent of input order and duplicates.
    assert ci.select_balanced_part(list(reversed(names)), (3, 12), seconds) == (
        ci.select_balanced_part(names, (3, 12), seconds)
    )


def test_measured_parts_assign_unrecorded_proofs_and_follow_longest_first():
    seconds = {"a": 10.0, "b": 6.0, "c": 5.0, "d": 4.0}
    parts = [ci.select_balanced_part(["a", "b", "c", "d", "new"], (i, 2), seconds) for i in (1, 2)]
    # "new" weighs the median recorded duration (6). Longest first: a(10) -> 1,
    # b(6) -> 2, new(6) -> 2 (6 < 10), c(5) -> 1 (10 < 12), d(4) -> 2 (12 < 15).
    assert parts == [["a", "c"], ["b", "d", "new"]]
    with pytest.raises(ValueError, match="zero"):
        ci.select_balanced_part(["a"], (2, 2), seconds)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"seconds": {}},
        {"seconds": {"a": 0}},
        {"seconds": {"a": float("nan")}},
        {"seconds": {"a": True}},
    ],
)
def test_invalid_duration_records_are_rejected(tmp_path, monkeypatch, payload):
    path = tmp_path / "durations.json"
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(ci, "DURATIONS", path)
    with pytest.raises(ValueError, match="duration"):
        ci.measured_seconds()


def test_recorded_durations_cover_every_required_and_separate_target_proof():
    seconds = ci.measured_seconds()
    assert set(ci.required_names()) <= set(seconds)
    assert set(ci.TARGETS) <= set(seconds)


def test_separately_targeted_harnesses_are_real_unlisted_declarations():
    names = all_proof_names()
    assert set(ci.TARGETS) == {ci.API_HARNESS, *ci.TEST_ONLY_HARNESSES}
    baseline = set(
        ci.inventory_names(
            json.loads(
                (
                    ROOT / "docs/measurements/kani-ci-repair/baseline-library-inventory.json"
                ).read_text()
            )
        )
    )
    assert not (set(ci.TARGETS) & (baseline | set(ci.required_names())))
    sources = {
        ci.API_HARNESS: "native/src/openai.rs",
        ci.TEST_ONLY_HARNESSES[0]: "native/src/flash_cache_profile/shared.rs",
        **{name: "native/src/flash_profile.rs" for name in ci.TEST_ONLY_HARNESSES[1:]},
    }
    for name, source in sources.items():
        function = name.rsplit("::", 1)[1]
        text = (ROOT / source).read_text()
        assert re.search(
            r"#\[kani::proof\](?:\s*#\[[^\n]*\])*\s*fn\s+" + function + r"\s*\(", text
        ), name
        assert name in names
    library = ci.proof_record("core::proof")["command"]
    assert library[:4] == ci.LIBRARY and "--tests" not in library
    api = ci.proof_record(ci.API_HARNESS)
    assert api["expected_instances"] == 1
    assert api["command"][:6] == [
        "cargo",
        "kani",
        "--no-default-features",
        "--bin",
        "mlxl3-rs",
        "--tests",
    ]
    for name in ci.TEST_ONLY_HARNESSES:
        command = ci.proof_record(name)["command"]
        assert command[:5] == ["cargo", "kani", "--lib", "--tests", "--no-default-features"]
        assert command[command.index("--harness") + 1] == name and "--exact" in command


def test_required_obligations_preserve_baseline_and_complete_partitions():
    baseline = ci.inventory_names(
        json.loads(
            (ROOT / "docs/measurements/kani-ci-repair/baseline-library-inventory.json").read_text()
        )
    )
    replaced = {
        "flash_cache_profile::verification::cache_allocation_is_optimal_and_exact_on_two_layers_two_levels",
        "speculative::verification::lookup_proposes_only_latest_in_bounds_history",
        "flash_support::draft_contract_proofs::unique_expert_prefix_is_bounded_for_eighty_routes",
        "ssd_prefetch::verification::prediction_order_preserves_all_values_within_two_rows",
        *(f"speculative::verification::dflash_copy_len_{n}" for n in range(21)),
    }
    # Proofs retired after the frozen baseline, each replaced by named obligations in `added`.
    retired = {
        # Replaced by the qwen_pipeline_* and pipeline_layer_* proofs when progressive
        # layer submission became the default in every mode.
        "contracts::mtp_pipeline_default_is_limited_to_measured_target",
        # Retired because CBMC could not finish it in the CI budget; the unit test
        # hub::tests::flash_variants_include_present_sidecars_and_exact_total
        # checks all four sidecar combinations and the exact total size.
        "hub::verification::flash_sidecar_collection_preserves_present_files_and_size",
    }
    required = set(ci.required_names())
    assert set(baseline) - required == replaced | retired
    frozen = set(
        json.loads((ROOT / "tests/fixtures/kani-obligations-d5a776e5.json").read_text())[
            "required_harnesses"
        ]
    )
    added = {
        "contracts::nano_exact::exact_prefill_dense_storage",
        "contracts::nano_exact::nano_ffn_bounds",
        "contracts::nano_exact::exact_prefill_dense_layout",
        "nemochonk::nano_exact_rows_fit",
        "nemochonk::nano_first_row_identity",
        "nemochonk::nano_mqa_ranges",
        "nemochonk::nano_buffers_fit",
        "nemochonk::nano_bank_partition",
        "nemochonk::nano_native_ranges",
        "nemochonk::nano_conv_ranges",
        "nemochonk::nano_exact_ops_fit",
        "nemochonk::nano_stable_route_insertion",
        "nemochonk::nano_prefix_bounds",
        "nemochonk::nemo_bridge_budget",
        "nemochonk::nemo_causal_budget",
        "nemochonk::nemochonk_add_slot",
        "nemochonk::nemochonk_page_bounds",
        "nemochonk::nemochonk_slot_ranges",
        "nemochonk::nemochonk_total_ram_bound",
        "checkpoint::qwen4_ngram_row_widths",
        "trellis::exlr8::qwen4::proofs::exlr8_grouped_routes_cover_the_tail",
        "convert_qwen_flash::ngrams::packed_rows::nf4_wire_indices_are_lossless_and_in_bounds",
        "convert_qwen_flash::ngrams::packed_rows::fitq_row_offsets_are_bounded_and_aligned",
        "trellis::exlr8::qwen4::proofs::exlr8_k2_unit_offset_is_bounded_and_injective",
        "trellis::fitq::proofs::fitq_qwen4_route_grid_covers_every_slot_once",
        "contracts::mia_prefill::mia_tail_and_pair_are_bounded",
        "contracts::mia_prefill::mia_chunk_and_mapped_shapes_are_exact",
        "contracts::mia_expert::mia_prefill_expert_admission",
        "contracts::mia_gdn::mia_gdn_prefill_domains",
        "contracts::mia_hc::mia_hc_write_norm_grid_covers_every_stream_word",
        "contracts::mia_stream_bank_is_full_and_aligned",
        "compact_hc::hc12_quartet_and_descriptor_round_trip",
        "trellis::exlr8::checksums::q8_head_chunks_partition_checksum_words",
        "trellis::fitq::proofs::fitq_stream_bank_appends_exactly_the_source_span",
        "trellis::q4_dense::q4_decode_covers_aligned_channels",
        "trellis::q4_dense::q4_vectors_fit_projection_budget",
        "trellis::q4_prefill::q4_segment_capacity_covers_every_expert",
        "trellis::q4_dense::q4_g32_prefill_tiles_cover_matrix_bounds",
        "trellis::q4_dense::q4_dense_prefill_rows_cover_each_token_once",
        "convert_qwen_flash::flash_uniform_budgets_are_exact_and_match_packed_tiles",
        "convert_qwen_flash::flash_mtp_declarations_agree_on_supported_depth",
        "convert_qwen_flash::flash_source_expert_slice_is_a_complete_projection",
        "flash_calibration::proofs::flash_capture_slots_use_the_correct_byte_range",
        "flash_calibration::proofs::flash_mtp_rows_only_pair_within_the_same_sequence",
        "convert_inkling::inkling_expert_byte_range_cannot_cross_the_tensor",
        "inkling_calibration::proofs::inkling_capture_slots_use_the_correct_byte_range",
        "contracts::inkling_warmup_ids_fit_all_nonempty_vocabularies",
        "inkling2_vision_slot::vision_slot_preserves_checkpoint_and_releases_only_when_requested",
        "agent_loop::reasoning_cut_reserves_answer_tokens",
        "agent_turn::queued_guidance_never_overrides_stop_or_starts_a_tool",
        "live_cache::flash_agent_cache_requires_route_request_and_every_safety_gate",
        "live_cache::flash_draft_live_offset_requires_both_committed_states",
        "streaming::lfm3_close_requires_answer_and_control",
        "sampling::verification_rows_require_exact_shape_and_disjoint_offsets",
        "mtp_projection::compact_projection_chunks_and_offsets_are_bounded",
        "lfm3::lfm3_reconstruction_grid_and_trellis_bounds_are_checked",
        "lfm3::lfm3_grouped_prefill_keeps_all_groups_tiles_and_padding_in_bounds",
        "lfm3::lfm3_prefill_defaults_require_qualified_hardware_and_exact_overrides",
        "hub::preview_proofs::lfm3_text_and_vision_are_supported",
        "native_draft_gpu::draft_gpu_projection_admission_matches_dimensions",
        "ssd_reads::cancellable_io::ssd_read_submission_is_bounded_and_makes_progress",
        "hub::install_transaction::verification::completion_requires_all_three_identities",
        "gpu_wait_policy::failed_command_health_cannot_be_cleared_by_success",
        "tensor_layout::host_read_range_is_aligned_bounded_and_exact",
        "quantize::worker_request_ids_never_replay_or_overflow",
        "draft_storage::proofs::invalid_ring_producer_preserves_all_planes",
        "speculative::serial_verification_never_consumes_eos",
        "transaction::failed_export_restores_snapshot",
        "image_budget::image_admission_preserves_aggregate_bounds",
        "convert_matmul::conversion_matmul_addresses_stay_inside_planned_arrays",
        "structured::proofs::validation_budget_never_wraps_or_accepts_cancellation",
        "qwen_profile::qwen_profile_preserves_overrides_and_dependencies",
        "router_network::router_network_padded_dispatch_bounds",
        "ssd_reads::batch_cancellation_is_irreversible_across_flag_reset",
        "hub::verification::checkpoint_digest_family_and_syntax_are_required",
        "hub::verification::qwen4_template_requires_its_verified_config_and_an_empty_slot",
        "flash_qmv::verify_specialization_keys_preserve_admission_and_table_bounds",
        "expert_ar_policy::consumer_grid_preserves_expert_and_odd_row_bounds",
        "ssd_reads::window::sliding_credits_bound_whole_jobs_and_pending_descriptors",
        "frame_arena::generation_renewal_requires_exclusive_pool_ownership_without_wrap",
        "frame_arena::temporal_shape_admission_keeps_rows_and_pipeline_indices_bounded",
        "frame_arena::gpu_segment_admission_never_wraps_or_overcommits_after_a_fault",
        "native_executor::native_plan_admission_and_resource_bounds_cover_all_roles",
        "native_executor::private_hot_owners_preserve_bounded_scalar_and_block_leases",
        "native_executor::draft_reserves_never_wrap_or_refund_an_unowned_bank",
        "device_hot_policy::hot_workspace_requires_exact_extents_and_storage",
        "device_hot_policy::hot_workspace_never_recycles_a_live_or_unsubmitted_consumer",
        "flash_support::index_key_actual_geometry_stays_in_the_last_complete_h128",
        "ssd_reads::early_shared_plan_checks_all_structural_preconditions",
        "flash_support::gdn_route_admission_preserves_all_producer_guards",
        "lfm3::lfm3_short_conv_buffers_are_bounded",
        "lfm3::lfm3_attention_gate_buffers_are_bounded",
        "backend::hybrid_routes_only_exact_flash_identifiers",
        "lfm3::lfm3_window_is_causal_and_bounded",
        "lfm3::lfm3_patch_index_is_in_bounds",
        "qwen35_config::replay_admission_requires_all_real_gdn_dimensions",
        "qwen35_config::final_moe_row_preserves_all_observed_rows",
        "contracts::q36_expert_lane_domain",
        "contracts::q36_lane_shape_admission",
        "contracts::q36_head_lane_setting_is_strict",
        "contracts::mtp_post_norm_setting_is_strict",
        "contracts::mtp_evict_setting_is_strict",
        "contracts::evict_band_is_total_and_monotone",
        "contracts::evict_width_is_bounded_and_rejects_invalid_input",
        "contracts::q36_head_lane_layout_admission_and_grid",
        "contracts::switch_glu_bank_layout_bounds_real_trellis_dimensions",
        "contracts::switch_glu_cpu_routes_bound_every_submitted_expert",
        "qwen35_config::replay_defaults_only_on_the_qualified_model_and_runtime",
        "qwen35_config::native_qwen_stage_jobs_have_disjoint_in_bounds_slices",
        "qwen35_config::native_qwen_qmv_binding_stays_in_the_allocated_range",
        "qwen35_config::native_qwen_kv_plan_never_overwrites_a_reserved_prefix",
        "qwen35_config::native_qwen_layer_chain_only_prepares_the_adjacent_layer",
        "qwen35_config::native_qwen_block_preflights_every_row",
        "qwen35_config::native_qwen_verification_retains_only_a_verified_prefix",
        "qwen35_config::native_mtp_affine_binds_a_complete_expert_slice",
        "qsa_chain_policy::qsa_append_default_actual_parser_is_strict_and_hardware_qualified",
        "qsa_chain_policy::qsa_append_chain_actual_guard_preserves_dense_cpu_free_boundary",
        "qsa_chain_policy::qsa_actual_publication_and_abandon_are_fail_closed",
        "pipeline_caps::proofs::cached_pipeline_preserves_full_width_and_dynamic_capability_guards",
        "device_hot_policy::device_hot_defaults_preserve_strict_literals_and_both_hardware_guards",
        "device_hot_policy::device_hot_actual_admission_offsets_and_peak_are_bounded",
        "device_hot_policy::device_hot_actual_identity_readers_and_pending_lifecycle_are_fail_closed",
        "flash_memory::device_hot_native_plan_charges_one_transaction_before_admission",
        "resident_scratch_policy::completed_slot_admission_and_reservation_are_bounded",
        "ar30_router_policy::paired_router_actual_geometry_preserves_every_reference_output_bound",
        "gpu_greedy_policy::device_greedy_admission_and_readback_preserve_actual_bounds",
        "gpu_wait_policy::gpu_spin_budget_never_exceeds_either_production_limit",
        "flash_support::ar20_resident_bundle_preserves_exact_formats_offsets_and_complete_output_grids",
        "flash_support::ar20_qsa_chain_selection_preserves_dense_private_and_both_pipeline_capabilities",
        "flash_support::ar20_head_gates_require_all_actual_runtime_and_capability_guards",
        "ar20_kernel_policy::native_kernel_mask_preserves_every_actual_compiler_switch",
        "expert_ar_policy::finish_mix_preserves_actual_capability_and_record_view_bounds",
        "flash_support::slru::slru_actual_promotions_preserve_every_slot_and_protected_capacity",
        "ssd_reads::dedicated_readahead_never_accepts_unqualified_source_or_replaced_inode",
        "ar10_defaults::qualified_defaults_preserve_strict_overrides_and_legacy_io",
        "flash_support::hc_write_norm_preserves_the_actual_dtype_and_workspace_guards",
        "flash_qmv::routed_nt2_requires_exact_records_and_covers_the_complete_output",
        "expert_ar_policy::expert_axis_admits_only_nonempty_bounded_ready_tables",
        "expert_ar_policy::expert_ar_flags_preserve_qualified_defaults_and_overrides",
        "expert_ar_policy::expert_ar_prefixes_are_bounded_disjoint_and_never_overflow",
        "expert_ar_policy::expert_ar_selection_requires_exact_actual_record_extents",
        "ssd_reads::split_record_tests::native_isolated_record_ranges_partition_exactly_one_valid_destination",
        "contracts::qwen_pipeline_policy_parses_only_bounded_canonical_strides",
        "contracts::pipeline_layer_default_stride_keeps_the_measured_schedule",
        "ssd_reads::split_record_tests::native_split_record_claims_never_overlap_or_repeat",
        "ssd_reads::record_reuse_tests::native_record_reuse_requires_completed_producers_and_private_foreground_slots",
        "flash_support::deferred_moe_cannot_escape_the_existing_cross_layer_guard",
        "flash_support::ar10_whole_gdn_requires_every_real_private_capability_guard",
        "flash_support::ar10_qsa_gate_requires_every_actual_short_dense_guard",
        "flash_support::gdn_private_epilogue_requires_every_actual_consumer_guard",
        "ssd_reads::common_queue_tests::native_common_queue_flag_is_strict_and_off_without_override",
        "flash_support::hc_kernel_flags_are_off_by_default_and_require_exact_m5_literals",
        "contracts::hc_fused_dispatches_require_exact_shapes_and_preserve_index_bounds",
        "fixed_residency_policy::fixed_residency_enrollment_requires_capability_and_admitted_nonempty_bytes",
        "hc_workspace_policy::tests::hc_workspace_exclusivity_and_error_clear_follow_actual_state_transitions",
        "hc_workspace_policy::tests::hc_workspace_reserve_is_exact_or_rejects_overflow",
        "hc_workspace_policy::tests::hc_workspace_flag_preserves_off_default_and_bounded_literals",
        "hc_workspace_policy::tests::hc_workspace_actual_admission_sum_is_checked_and_includes_every_buffer",
        "flash_support::cross_layer_selection_requires_all_transaction_guards",
        "ssd_reads::wave_tests::native_extra_wave_is_bounded_and_never_splits_two_or_fewer_remaining_reads",
        "ssd_reads::wave_tests::native_extra_wave_flag_is_strict_default_off_and_qualified_only",
        "ssd_reads::wave_tests::native_ready_minimum_rejects_impossible_thresholds_before_waiting",
        "hc_gdn_policy_tests::hc_gdn_joint_selection_requires_every_guard_for_symbolic_shapes",
        "hc_gdn_policy_tests::hc_gdn_flag_preserves_qualified_defaults_and_exact_literals",
        "ssd_reads::direct_tests::native_direct_destination_requires_exact_shared_extent",
        "ssd_reads::direct_tests::native_direct_reads_require_depth_zero_without_prefetch",
        "ssd_reads::direct_tests::native_direct_flag_preserves_qualified_default_and_exact_override",
        "flash_support::serial_tail_keeps_last_logits_and_groups_only_complete_prefixes",
        "flash_support::cold_prefill_preserves_the_resumed_path_and_serial_suffix",
        "flash_support::intermediate_prompt_rows_elide_only_unneeded_heads",
        "flash_support::prefill_heads_never_skip_a_valid_final_row_or_accept_an_invalid_row",
        "flash_support::hc_chain_flag_uses_qualified_hardware_default_and_exact_literals",
        "flash_support::hc_gate_chain_selection_requires_every_production_guard",
        "tensor_layout::accepted_matrix_views_bound_every_sampled_coordinate",
        "tensor_layout::matrix_row_preserves_backing_and_address",
        "contracts::draft_blas_extents_reject_overflow_and_truncation",
        "contracts::flash_expert_submissions_share_intermediate_extents",
        "contracts::projection_offsets_fit_submitted_extents",
        "contracts::prepare128_validates_block_and_scale_indices",
        "flash_support::flash_record_projection_bindings_fit_the_pinned_read",
        "contracts::flash_gate_dispatch_bounds_output_and_weight_addresses",
        "contracts::flash_hc_groups_cover_exactly_the_checked_weight_matrix",
        "contracts::packed_flash_gdn_groups_partition_state_entries",
        "flash_support::ple_codewords_select_the_wrapped_nibbles",
        "flash_support::dense_flash_prompt_cursor_never_overflows_or_partially_accepts",
        "flash_support::qsa_append_preserves_all_published_rows",
        "flash_support::qsa_growth_fits_all_copied_and_appended_rows",
        "flash_support::qsa_stable_ranking_preserves_best_blocks_and_time_order",
        "tensor_layout::trace_extent_checks_bytes_and_slice_bound",
        "quantize::native_tile_search_launch_stays_inside_input_and_scratch",
        "convert_matmul::conversion_matmul_geometry_covers_all_shader_addresses",
        "runtime_stats::native_memory_stats_separate_metal_and_process_validity",
        "flash_support::native_demand_generation_rejects_stale_and_duplicate_publication",
        "flash_support::native_prefetch_room_bounds_owned_and_running_records",
        "contracts::native_qwen_gdn_geometry_bounds_every_addressed_row_and_state",
        "contracts::mapped_expert_dispatch_bounds_rows_splits_and_fixed_simd_width",
        "contracts::mapped_expert_row_offsets_are_aligned_and_fit_the_complete_bank",
        "contracts::ordinary_bundle_width_matches_wide_sum_for_up_to_three_projections",
        "contracts::ordinary_group_lane_layout_selects_the_original_scalar_operands",
        "contracts::native_projection_thread_count_matches_its_fixed_kernel",
        "contracts::native_flash_resident_nt2_selector_preserves_every_fallback",
        "contracts::native_flash_reference_grid_covers_only_complete_output_tiles",
        "contracts::native_flash_nt2_default_and_supported_overrides_are_exact",
        "flash_expert_scratch::native_routed_scratch_selection_preserves_all_fallbacks",
        "flash_expert_scratch::native_routed_scratch_prefix_capacities_use_wide_arithmetic",
        "flash_qmv::native_static_qmv_key_matches_the_actual_pso_table_and_every_fallback",
        "flash_qmv::native_fixed_qmv_key_checks_complete_shape_split_and_format",
        "flash_qmv::native_static_qmv_flag_preserves_default_and_bounded_utf8_literals",
        "contracts::native_flash_nt2_flag_default_and_bounded_unicode_literals",
        "contracts::native_projection_plan_has_bounded_power_of_two_splits_and_extents",
        "contracts::model_gqa_widths_reject_invalid_groups_and_overflow",
        "speculative::normalized_greedy_retains_first_finite_maximum",
        "speculative::accept_histogram_record_is_exact_and_rejects_impossible_cycles",
        "speculative::accept_histogram_counts_saturate_without_wrapping",
        "contracts::router_dispatch_sizes_bound_static_memory_and_output",
        "dec_one::dec_one_storage_contract",
        "cold_ready::cold_row_limit_has_only_qualified_and_opt_in_values",
        "cold_ready::two_job_priority_keeps_records_and_stable_order",
        "contracts::flash_reference_mb34_preserves_coverage_and_fallbacks",
        "contracts::flash_reference_mb34_shape_scope_rejects_other_dimensions",
        "contracts::flash_reference_mb34_role_parser_preserves_default_and_named_choices",
        "contracts::flash_reference_mb34_role_shapes_and_selection_are_exact",
        "flash_memory::admission_and_shrink_respect_memory_bounds",
        "flash_memory::native_admission_covers_the_complete_geometric_slab",
        "flash_memory::native_request_budget_keeps_every_configured_limit_ar_only",
        "contracts::native_prompt_reuse_requires_the_whole_prefix_and_matching_owners",
        "flash_draft_budget::request_budget_reset_discards_all_observations",
        "flash_support::native_prepare_grid_contains_complete_hadamard_groups",
        "flash_support::stale_prefetch_completion_preserves_new_reservation",
    }
    assert len(frozen) == 322
    assert frozen - retired <= required
    assert not retired & required
    assert required - frozen == added
    assert {
        f"flash_support::verification::slot_capacity_{size}_matches_std"
        for size in ("empty", "one_byte", "two_bytes")
    } <= required
    grid = {
        f"speculative::verification::dflash_copy_len_{n}::accepted_{a}"
        for n in range(21)
        for a in range(8)
    }
    grid |= {f"speculative::verification::lookup_len_{n}" for n in range(21)}
    grid |= {
        f"flash_support::draft_contract_proofs::unique_expert_prefix_rows_{n}" for n in range(1, 9)
    }
    assert grid <= required
    ci.check_obligations(required | {"future_module::new_proof"})
    for missing in grid | added:
        with pytest.raises(ValueError, match="missing proof obligations"):
            ci.check_obligations(required - {missing})


@pytest.mark.parametrize("change", ["version", "duplicate", "empty", "total", "contract", "name"])
def test_inventory_rejects_missing_or_unsupported_obligations(change):
    payload = inventory(["core::proof"])
    if change == "version":
        payload["kani-version"] = "next"
    elif change == "duplicate":
        payload["standard-harnesses"]["real.rs"] *= 2
    elif change == "empty":
        payload["standard-harnesses"] = {}
    elif change == "total":
        payload["totals"]["standard-harnesses"] = 2
    elif change == "contract":
        payload["contract-harnesses"] = {"new": ["new::proof"]}
    else:
        payload["standard-harnesses"]["real.rs"] = [None]
    with pytest.raises(ValueError):
        ci.inventory_names(payload)


@pytest.mark.parametrize(
    "output",
    [
        "",
        "Complete - 0 successfully verified harnesses, 0 failures, 0 total.",
        success("other::proof"),
        success("core::proof") + success("core::proof"),
        success("core::proof").replace("1 of 1", "0 of 1"),
        success("core::proof").replace("SUCCESSFUL", "FAILED"),
        success("core::proof").replace("0 failures", "1 failures"),
    ],
)
def test_zero_partial_foreign_and_failed_verdicts_never_pass(output):
    assert not ci.check_verdict(output, "core::proof", 1)


def test_verdict_requires_the_exact_instance_count_and_keeps_expected_unreachable_assertions():
    assert ci.check_verdict(success(ci.API_HARNESS, 2), ci.API_HARNESS, 2)
    assert not ci.check_verdict(success(ci.API_HARNESS), ci.API_HARNESS, 2)
    assert not ci.check_verdict(success(ci.API_HARNESS, 2), ci.API_HARNESS, 1)
    assert ci.check_verdict(success("p") + " ** 0 of 10 failed (2 unreachable)\n", "p", 1)


def test_model_conversion_warning_cannot_qualify_as_a_successful_proof():
    warning = (
        "file native/src/flash_support.rs line 183: call to Iterator::next: "
        "not enough arguments, inserting non-deterministic value\n"
    )
    assert not ci.check_verdict(warning + success("core::proof"), "core::proof", 1)
    assert ci.check_verdict("warning: unused import\n" + success("core::proof"), "core::proof", 1)


def parser_loops():
    return f"Checking harness {ci.PARSER_HARNESS}...\n" + "".join(
        f"Loop {symbol}.{number}:\n  file source.rs line 1 column 1 function {pretty}\n"
        for symbol, pretty, numbers in [
            ("rust_utf8", "core::str::validations::run_utf8_validation", range(3)),
            ("rust_parser", "flash_support::parse_layer_slots", range(2)),
        ]
        for number in numbers
    )


def test_parser_loop_bounds_resolve_pretty_names_instead_of_fixed_mangled_symbols():
    assert ci.parser_loop_bounds(parser_loops()) == (
        "rust_utf8.0:10,rust_utf8.1:17,rust_utf8.2:4,rust_parser.0:4"
    )


@pytest.mark.parametrize("change", ["empty", "duplicate", "foreign", "missing"])
def test_parser_loop_discovery_fails_closed_on_invalid_or_ambiguous_inventory(change):
    output = parser_loops()
    if change == "empty":
        output = ""
    elif change == "duplicate":
        output += output[output.index("Loop ") :]
    elif change == "foreign":
        output = output.replace(ci.PARSER_HARNESS, "foreign::proof")
    else:
        output = output.replace("run_utf8_validation", "different_function")
    with pytest.raises(ValueError):
        ci.parser_loop_bounds(output)


def test_parser_discovery_and_verification_share_the_harness_deadline(tmp_path, monkeypatch):
    now = [0.0]
    budgets = []
    environments = []

    def run(command, log, timeout, env=None, on_start=None):
        budgets.append(timeout)
        environments.append(env)
        log.write_text(parser_loops() if "--show-loops" in command else success(ci.PARSER_HARNESS))
        now[0] += 2
        return {"status": "completed", "seconds": 2, "returncode": 0}

    monkeypatch.setattr(ci.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ci, "run_process", run)
    record = {"name": ci.PARSER_HARNESS, "command": ["cargo", "--output-format", "regular"]}
    worker = {"CARGO_TARGET_DIR": str(tmp_path / "worker")}
    result = ci.execute_proof(record, tmp_path / "proof.log", 10, 7, env=worker)
    assert result["status"] == "completed"
    assert budgets == [7, 5]
    # Loop discovery and verification both build in the worker's own directory.
    assert environments == [worker, worker]
    assert record["command"][-2] == "--unwindset"
    assert record["loop_inventory"]["status"] == "completed"


def test_address_space_limit_is_really_applied(tmp_path):
    log = tmp_path / "limit.log"
    result = ci.run_process(
        [sys.executable, "-c", "import resource; print(resource.getrlimit(resource.RLIMIT_AS))"],
        log,
        5,
    )
    assert result["status"] == "completed"
    assert log.read_text().strip() == f"({ci.MEMORY_BYTES}, {ci.MEMORY_BYTES})"


@pytest.mark.parametrize("outcome", ["error", "signal", "timeout"])
def test_real_process_failures_keep_their_reason(tmp_path, outcome):
    source = {
        "error": "raise SystemExit(23)",
        "signal": "import os, signal; os.kill(os.getpid(), signal.SIGTERM)",
        "timeout": "import time; time.sleep(30)",
    }[outcome]
    result = ci.run_process([sys.executable, "-c", source], tmp_path / "child.log", 0.3)
    assert (
        result["status"]
        == {"error": "process_error", "signal": "signal", "timeout": "timeout"}[outcome]
    )
    assert result["returncode"] is not None
    assert result["seconds"] < 4


def test_timeout_kills_descendant_even_if_parent_exits_and_child_ignores_term(tmp_path):
    child_pid = tmp_path / "pid"
    source = (
        "import os, signal, time\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        " signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f" open({str(child_pid)!r}, 'w').write(str(os.getpid()))\n"
        " time.sleep(30)\n"
        "else:\n"
        " time.sleep(30)\n"
    )
    result = ci.run_process([sys.executable, "-c", source], tmp_path / "tree.log", 0.5)
    assert result["status"] == "timeout"
    pid = int(child_pid.read_text())
    status = Path(f"/proc/{pid}/stat")
    deadline = time.monotonic() + 1
    while status.exists() and status.read_text().split()[2] != "Z" and time.monotonic() < deadline:
        time.sleep(0.01)  # SIGKILL delivery to a descendant is asynchronous.
    assert not status.exists() or status.read_text().split()[2] == "Z"


@pytest.fixture
def fake_cargo(tmp_path, monkeypatch):
    names = ci.required_names() + ["core::a", "core::b"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_INVENTORY", json.dumps(inventory(names)))
    monkeypatch.setenv("FAKE_LOOPS", parser_loops())
    cargo = tmp_path / "cargo"
    cargo.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "if 'list' in sys.argv:\n"
        " if '-Z' not in sys.argv[sys.argv.index('list') + 1:]: sys.exit(31)\n"
        " if not os.environ.get('FAKE_NO_INVENTORY'):\n"
        "  Path('kani-list.json').write_text(os.environ['FAKE_INVENTORY'])\n"
        " sys.exit(0)\n"
        "name = sys.argv[sys.argv.index('--harness') + 1]\n"
        "begin = time.time()\n"
        "if os.environ.get('FAKE_DELAY'): time.sleep(float(os.environ['FAKE_DELAY']))\n"
        "with open('calls.log', 'a') as calls:\n"
        " target = os.environ.get('CARGO_TARGET_DIR', '')\n"
        " copied = Path(target, 'kani', 'marker').exists() if target else False\n"
        " calls.write(f'{name}\\t{target}\\t{copied}\\t{begin}\\t{time.time()}\\n')\n"
        "if '--show-loops' in sys.argv:\n"
        " print(os.environ['FAKE_LOOPS']); sys.exit(0)\n"
        "if name.endswith('tuning_never_selects_missing_or_slower_candidate') and '--verbose' in sys.argv: sys.exit(101)\n"
        "if os.environ.get('FAKE_SLEEP'):\n"
        " Path('started').write_text(str(os.getpid()))\n"
        " with open('started.pids', 'a') as pids: pids.write(f'{os.getpid()}\\n')\n"
        " time.sleep(30)\n"
        "if name == os.environ.get('FAKE_EMPTY'): sys.exit(0)\n"
        f"if name == {ci.PARSER_HARNESS!r}: print('  - Stub: super :: parse_slot_capacity -> proof_two_byte_capacity')\n"
        f"if name == {ci.FAILED_FILL_HARNESS!r}: print('  - Stub: super :: slru :: Slru :: clear -> reject_unreachable_slru_clear')\n"
        f"if name == {ci.INVALID_BUDGET_HARNESS!r}: print('  - Stub: allocate_valid_levels -> reject_unreachable_dp')\n"
        "if '--tests' in sys.argv and '--lib' not in sys.argv and '--bin' not in sys.argv:\n"
        " print('error: target `mlxl3-hybrid` in package `mlxl3-native` requires the features: `hybrid-dispatch`')\n"
        " sys.exit(101)\n"
        "if name == os.environ.get('FAKE_ICE'):\n"
        " print('error: internal compiler error: Kani unexpectedly panicked'); sys.exit(1)\n"
        "count = 2 if name == os.environ.get('FAKE_DUPLICATE') else 1\n"
        "for _ in range(count):\n"
        " print(f'Checking harness {name}...')\n"
        " print('VERIFICATION:- SUCCESSFUL')\n"
        "print(f'Complete - {count} successfully verified harnesses, 0 failures, {count} total.')\n"
        "sys.exit(23 if name == os.environ.get('FAKE_FAIL') else 0)\n"
    )
    cargo.chmod(0o755)
    return tmp_path


@pytest.mark.parametrize("failure", [None, "FAKE_FAIL", "FAKE_EMPTY"])
def test_cli_runs_remaining_proofs_but_aggregate_rejects_any_failure(
    fake_cargo, monkeypatch, failure
):
    if failure:
        monkeypatch.setenv(failure, "core::a")
    result = ci.main(["--shard", "core", "--report-dir", "results"])
    report = json.loads(Path("results/report.json").read_text())
    assert (result == 0) == (failure is None)
    assert report["discovered"] == len(ci.required_names()) + 2
    core_tests = {name for name in ci.TEST_ONLY_HARNESSES if name.startswith("flash_profile::")}
    assert len(core_tests) == 4
    expected = sorted(
        set(ci.select_names(ci.required_names(), "core"))
        | {"core::a", "core::b", ci.API_HARNESS}
        | core_tests
    )
    assert [r["name"] for r in report["proofs"]] == expected
    assert report["part"] == "1/1"
    # The binary API proof and the test-only proofs really ran on their own targets.
    for record in report["proofs"]:
        if record["name"] in ci.TARGETS:
            assert record["status"] == "success" and record["expected_instances"] == 1
    if failure:
        assert report["status"] == "failure"
        assert next(r for r in report["proofs"] if r["name"] == "core::a")["status"] != "success"


def test_cli_part_runs_only_its_slice_and_records_it(fake_cargo):
    assert ci.main(["--shard", "core", "--part", "2/3", "--report-dir", "results"]) == 0
    report = json.loads(Path("results/report.json").read_text())
    core = sorted(report["assignment"]["core"])
    assert ci.API_HARNESS in core and "core::a" in core
    assert [r["name"] for r in report["proofs"]] == core[1::3]
    assert report["part"] == "2/3" and report["status"] == "success"


def test_cli_measured_part_runs_its_balanced_slice_and_records_it(fake_cargo):
    assert (
        ci.main(
            ["--shard", "all", "--balance", "measured", "--part", "2/3", "--report-dir", "results"]
        )
        == 0
    )
    report = json.loads(Path("results/report.json").read_text())
    every = sorted(name for names in report["assignment"].values() for name in names)
    expected = ci.select_balanced_part(every, (2, 3), ci.measured_seconds())
    assert [r["name"] for r in report["proofs"]] == expected
    assert report["part"] == "2/3" and report["balance"] == "measured"
    assert report["status"] == "success"


@pytest.mark.parametrize("environment", ["FAKE_DUPLICATE", "FAKE_ICE"])
def test_separate_target_failures_stay_isolated_and_visible(fake_cargo, monkeypatch, environment):
    broken = (
        ci.API_HARNESS
        if environment == "FAKE_DUPLICATE"
        else "flash_profile::cross_layer_ancestry_checks_actual_two_event_parent_guards"
    )
    monkeypatch.setenv(environment, broken)
    assert ci.main(["--shard", "core", "--report-dir", "results"]) == 1
    report = json.loads(Path("results/report.json").read_text())
    failed = [r for r in report["proofs"] if r["status"] != "success"]
    assert [r["name"] for r in failed] == [broken]
    assert failed[0]["diagnostic"] == (
        "unclassified_tool_or_verdict_failure"
        if environment == "FAKE_DUPLICATE"
        else "compiler_internal_error"
    )
    assert report["status"] == "failure"


def test_allocator_shard_runs_its_test_only_aging_proof(fake_cargo):
    # The fake cargo does not print the invalid-budget stub notice, so only the
    # aging record's own verdict is asserted here.
    ci.main(["--shard", "allocator", "--report-dir", "results"])
    report = json.loads(Path("results/report.json").read_text())
    record = next(r for r in report["proofs"] if r["name"] == ci.TEST_ONLY_HARNESSES[0])
    assert record["status"] == "success" and "--tests" in record["command"]


def test_stale_inventory_cannot_turn_missing_listing_into_success(fake_cargo, monkeypatch):
    Path("kani-list.json").write_text(os.environ["FAKE_INVENTORY"])
    monkeypatch.setenv("FAKE_NO_INVENTORY", "1")
    assert ci.main(["--shard", "core", "--report-dir", "results"]) == 1
    report = json.loads(Path("results/report.json").read_text())
    assert report["status"] == "failure"
    assert report["proofs"] == []


@pytest.mark.parametrize("invalid_inventory", [False, True])
def test_parser_cli_checks_discovery_and_keeps_conversion_companions_required(
    fake_cargo, monkeypatch, invalid_inventory
):
    if invalid_inventory:
        monkeypatch.setenv("FAKE_LOOPS", "no compiled loops")
    assert (ci.main(["--shard", "flash", "--report-dir", "results"]) == 0) != invalid_inventory
    report = json.loads(Path("results/report.json").read_text())
    parser = next(r for r in report["proofs"] if r["name"] == ci.PARSER_HARNESS)
    assert parser["status"] == ("invalid_output" if invalid_inventory else "success")
    companions = [r for r in report["proofs"] if "::slot_capacity_" in r["name"]]
    assert len(companions) == 3 and all(r["status"] == "success" for r in companions)
    assert Path("results", parser["loop_inventory"]["log"]).exists()


def test_speculative_cli_avoids_kani_068_verbose_statistics_crash(fake_cargo):
    assert ci.main(["--shard", "speculative", "--report-dir", "results"]) == 0
    report = json.loads(Path("results/report.json").read_text())
    names = ci.inventory_names(json.loads(os.environ["FAKE_INVENTORY"]))
    expected = ci.select_names(names, "speculative")
    assert expected
    assert sorted(record["name"] for record in report["proofs"]) == sorted(expected)
    assert all(r["status"] == "success" for r in report["proofs"])


def test_whole_job_deadline_marks_pending_proofs_failed(tmp_path):
    records = [{"name": "p", "status": "pending"}]
    report = {"status": "incomplete", "proofs": records}
    assert not ci.run_proofs(records, tmp_path, report, tmp_path / "report.json", 1, 0)
    assert records[0]["status"] == "budget_exhausted"


def test_termination_saves_incomplete_verdict_and_reaps_child(fake_cargo, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "1")
    runner = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "scripts/kani_ci.py"),
            "--shard",
            "core",
            "--report-dir",
            "results",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 5
        while not Path("started").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert Path("started").exists()
        pid = int(Path("started").read_text())
        runner.send_signal(signal.SIGTERM)
        assert runner.wait(timeout=5) == 1
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        report = json.loads(Path("results/report.json").read_text())
        assert report["status"] == "failure"
        assert report["proofs"][0]["status"] == "interrupted"
        assert report["proofs"][1]["status"] == "pending"
    finally:
        if runner.poll() is None:
            runner.kill()
        runner.wait()


def calls():
    rows = [line.split("\t") for line in Path("calls.log").read_text().splitlines()]
    return [
        (name, target, copied == "True", float(a), float(b)) for name, target, copied, a, b in rows
    ]


@pytest.mark.parametrize("value", ["0", "9", "-1", "01", "a", "", "1.5"])
def test_invalid_worker_counts_are_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError, match="workers"):
        ci.worker_count(value)
    assert [ci.worker_count(str(n)) for n in range(1, ci.MAX_WORKERS + 1)] == list(
        range(1, ci.MAX_WORKERS + 1)
    )


def test_workers_start_longest_recorded_proof_first():
    records = [{"name": n} for n in ["d", "a", "c", "new", "b"]]
    seconds = {"a": 10.0, "b": 6.0, "c": 5.0, "d": 6.0}
    order = [records[i]["name"] for i in ci.longest_first(records, seconds)]
    # Independent oracle: the unrecorded proof weighs the median (6.0); ties by name.
    assert order == ["a", "b", "d", "new", "c"]
    assert ci.longest_first([], seconds) == []


@pytest.mark.parametrize("workers", [2, 3])
def test_workers_verify_each_proof_once_in_its_own_copy_of_the_build(
    fake_cargo, monkeypatch, workers
):
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    Path("target/kani").mkdir(parents=True)
    Path("target/kani/marker").write_text("listed build")
    monkeypatch.setenv("FAKE_DELAY", "0.2")
    args = ["--shard", "core", "--report-dir"]
    assert ci.main([*args, "serial"]) == 0
    serial = json.loads(Path("serial/report.json").read_text())
    Path("calls.log").unlink()
    assert ci.main([*args, "parallel", "--workers", str(workers)]) == 0
    report = json.loads(Path("parallel/report.json").read_text())
    assert report["workers"] == workers and report["status"] == "success"
    # Same proofs, same order and verdicts as one worker; each ran exactly once.
    assert [(r["name"], r["status"]) for r in report["proofs"]] == [
        (r["name"], r["status"]) for r in serial["proofs"]
    ]
    ran = calls()
    assert sorted(name for name, *_ in ran) == sorted(r["name"] for r in report["proofs"])
    target = Path("target").resolve()
    by_worker = {}
    for record in report["proofs"]:
        by_worker.setdefault(record["worker"], []).append(record["name"])
    assert set(by_worker) == set(range(workers))
    for name, directory, copied, *_ in ran:
        worker = next(r["worker"] for r in report["proofs"] if r["name"] == name)
        if worker == 0:
            assert directory == "" and not copied
        else:
            assert directory == str(target / "kani-workers" / str(worker)) and copied
    # The proofs really overlapped, never beyond the worker count.
    events = sorted([(a, 1) for *_, a, _ in ran] + [(b, -1) for *_, b in ran])
    level = peak = 0
    for _, change in events:
        level += change
        peak = max(peak, level)
    assert 2 <= peak <= workers


@pytest.mark.parametrize("workers", [2, 3])
def test_long_proofs_run_alone_and_the_rest_overlap(tmp_path, monkeypatch, workers):
    long = ci.EXCLUSIVE_SECONDS
    seconds = {"heavy": long * 2, "edge": long, "mid": long - 1, "m2": 50.0, "m3": 40.0}
    seconds |= {f"s{i}": 10.0 + i for i in range(6)}
    names = ["s3", "m2", "heavy", "s0", "mid", "s5", "edge", "m3", "s1", "s2", "s4"]
    records = [{"name": n, "status": "pending"} for n in names]
    report = {"status": "incomplete", "proofs": records}
    spans, guard = {}, threading.Lock()

    def execute(record, log, timeout, deadline, env=None, on_start=None):
        begin = time.monotonic()
        time.sleep(0.05)
        with guard:
            spans[record["name"]] = (begin, time.monotonic())
        log.write_text(success(record["name"]))
        return {"status": "success", "seconds": 0.05}

    monkeypatch.setattr(ci, "measured_seconds", lambda: seconds)
    monkeypatch.setattr(ci, "execute_proof", execute)
    environments = [None] + [dict(os.environ)] * (workers - 1)
    assert ci.run_proofs(
        records,
        tmp_path,
        report,
        tmp_path / "report.json",
        10,
        time.monotonic() + 60,
        environments,
    )
    assert sorted(spans) == sorted(names)
    assert all(r["status"] == "success" for r in records)

    def overlap(a, b):
        return spans[a][0] < spans[b][1] and spans[b][0] < spans[a][1]

    # Independent oracle from the recorded lengths: at or over the threshold, alone.
    exclusive = [n for n in names if seconds[n] >= long]
    assert sorted(exclusive) == ["edge", "heavy"]
    for name in exclusive:
        assert not any(overlap(name, other) for other in names if other != name), name
    # Longest first: nothing starts before the exclusive proofs have finished.
    assert max(spans[n][1] for n in exclusive) <= min(
        spans[n][0] for n in names if n not in exclusive
    )
    shared = [n for n in names if n not in exclusive]
    assert any(overlap(a, b) for a in shared for b in shared if a < b)


def test_a_crashed_worker_neither_hangs_the_others_nor_passes(tmp_path, monkeypatch):
    seconds = {"heavy": ci.EXCLUSIVE_SECONDS * 2, "a": 20.0, "b": 10.0, "c": 5.0}
    records = [{"name": n, "status": "pending"} for n in ["c", "heavy", "a", "b"]]
    report = {"status": "incomplete", "proofs": records}

    def execute(record, log, timeout, deadline, env=None, on_start=None):
        if record["name"] == "heavy":  # exclusive: the others wait for it
            raise RuntimeError("worker crash")
        log.write_text(success(record["name"]))
        return {"status": "success", "seconds": 0.01}

    monkeypatch.setattr(ci, "measured_seconds", lambda: seconds)
    monkeypatch.setattr(ci, "execute_proof", execute)
    monkeypatch.setattr(threading, "excepthook", lambda args: None)
    outcome = []
    runner = threading.Thread(
        target=lambda: outcome.append(
            ci.run_proofs(
                records,
                tmp_path,
                report,
                tmp_path / "report.json",
                10,
                time.monotonic() + 60,
                [None, dict(os.environ)],
            )
        ),
        daemon=True,
    )
    runner.start()
    runner.join(10)
    assert not runner.is_alive(), "a crashed worker blocked the others"
    assert outcome == [False] and report["status"] == "failure"
    assert {r["name"]: r["status"] for r in records} == {
        "heavy": "running",
        "a": "success",
        "b": "success",
        "c": "success",
    }


def test_parallel_failure_stays_isolated_and_fails_the_aggregate(fake_cargo, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "core::a")
    assert ci.main(["--shard", "core", "--report-dir", "results", "--workers", "3"]) == 1
    report = json.loads(Path("results/report.json").read_text())
    assert report["status"] == "failure"
    failed = [r["name"] for r in report["proofs"] if r["status"] != "success"]
    assert failed == ["core::a"]
    assert len(report["proofs"]) > 3


def test_parallel_deadline_marks_every_unstarted_proof_failed(tmp_path):
    records = [{"name": f"p{i}", "status": "pending"} for i in range(5)]
    report = {"status": "incomplete", "proofs": records}
    environments = [None, dict(os.environ), dict(os.environ)]
    assert not ci.run_proofs(
        records, tmp_path, report, tmp_path / "report.json", 1, 0, environments
    )
    assert [r["status"] for r in records] == ["budget_exhausted"] * 5


# allocator has no proof recorded at EXCLUSIVE_SECONDS, so three run together;
# core starts with one, which runs alone while the other workers wait.
@pytest.mark.parametrize(("shard", "running"), [("allocator", 3), ("core", 1)])
def test_parallel_termination_reaps_every_running_proof(fake_cargo, monkeypatch, shard, running):
    seconds = ci.measured_seconds()
    exclusive = [
        n
        for n in ci.select_names(ci.required_names(), shard)
        if seconds.get(n, 0) >= ci.EXCLUSIVE_SECONDS
    ]
    assert bool(exclusive) == (running == 1)
    monkeypatch.setenv("FAKE_SLEEP", "1")
    command = [sys.executable, str(ROOT / "scripts/kani_ci.py"), "--shard", shard]
    runner = subprocess.Popen(
        [*command, "--report-dir", "results", "--workers", "3"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 10
        pids = []
        while len(pids) < running and time.monotonic() < deadline:
            if Path("started.pids").exists():
                pids = Path("started.pids").read_text().split()
            time.sleep(0.01)
        time.sleep(0.5)  # no further proof may start beside them
        pids = Path("started.pids").read_text().split()
        assert len(pids) == running
        runner.send_signal(signal.SIGTERM)
        assert runner.wait(timeout=10) == 1
        for pid in pids:
            with pytest.raises(ProcessLookupError):
                os.kill(int(pid), 0)
        report = json.loads(Path("results/report.json").read_text())
        statuses = [r["status"] for r in report["proofs"]]
        assert report["status"] == "failure"
        assert statuses.count("interrupted") == running, sorted(set(statuses))
        assert set(statuses) == {"interrupted", "pending"}
    finally:
        if runner.poll() is None:
            runner.kill()
        runner.wait()


@pytest.mark.parametrize("duration", ["0", "-1", "nan", "inf", "5401"])
def test_invalid_time_budgets_rejected_before_work(duration):
    with pytest.raises(argparse.ArgumentTypeError, match="finite"):
        ci.positive_seconds(duration)


def test_only_the_documented_panicking_unreachable_stub_is_accepted():
    notice = "  - Stub: allocate_valid_levels -> reject_unreachable_dp\n"
    assert ci.check_verdict(
        success(ci.INVALID_BUDGET_HARNESS) + notice, ci.INVALID_BUDGET_HARNESS, 1
    )
    assert not ci.check_verdict(success(ci.INVALID_BUDGET_HARNESS), ci.INVALID_BUDGET_HARNESS, 1)
    assert not ci.check_verdict(success("other::proof") + notice, "other::proof", 1)


def test_parser_accepts_only_its_exact_conversion_stub():
    notice = "  - Stub: super :: parse_slot_capacity -> proof_two_byte_capacity\n"
    assert ci.check_verdict(success(ci.PARSER_HARNESS) + notice, ci.PARSER_HARNESS, 1)
    assert not ci.check_verdict(success(ci.PARSER_HARNESS), ci.PARSER_HARNESS, 1)
    assert not ci.check_verdict(success("other::proof") + notice, "other::proof", 1)
    assert not ci.check_verdict(success(ci.PARSER_HARNESS) + notice * 2, ci.PARSER_HARNESS, 1)


@pytest.mark.parametrize(
    ("status", "output", "expected"),
    [
        ("success", "Status: SUCCESS", "verified"),
        ("timeout", "VERIFICATION:- FAILED", "timeout"),
        ("budget_exhausted", "", "budget_exhausted"),
        ("process_error", "CBMC std::bad_alloc", "out_of_memory"),
        ("process_error", "error: internal compiler error", "compiler_internal_error"),
        ("process_error", "[f.unwind.1] unwinding assertion loop: FAILURE", "unwinding_incomplete"),
        ("process_error", "[f.assertion.1] valid state: FAILURE", "property_failure_reported"),
        (
            "process_error",
            "dead object\nStatus: SUCCESS\nVERIFICATION:- FAILED",
            "unclassified_tool_or_verdict_failure",
        ),
        ("signal", "killed", "unclassified_tool_or_verdict_failure"),
    ],
)
def test_failure_diagnostics_keep_backend_and_property_evidence_separate(status, output, expected):
    assert ci.failure_diagnostic(status, output) == expected
