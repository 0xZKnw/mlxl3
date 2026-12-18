//! Checked arithmetic shared by checkpoint and GPU-facing production paths.

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) mod mia_expert;
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) mod mia_gdn;
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) mod mia_hc;
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) mod mia_prefill;
#[cfg(any(
    feature = "mlx",
    all(target_os = "macos", feature = "direct-metal"),
    test,
    kani
))]
pub fn switch_glu_layout(
    experts: i32,
    top_k: i32,
    input: i32,
    hidden: i32,
    k: usize,
) -> Option<[i32; 3]> {
    if experts <= 0
        || top_k <= 0
        || top_k > experts
        || input <= 0
        || hidden <= 0
        || input % 128 != 0
        || hidden % 128 != 0
        || !(1..=8).contains(&k)
    {
        return None;
    }
    Some([
        experts.checked_mul(hidden)? / 8,
        experts.checked_mul(input)? / 16,
        (16 * k) as i32,
    ])
}

/// Validate CPU-origin routes before constructing a device array.
#[cfg(any(feature = "mlx", test, kani))]
pub fn switch_glu_route_rows(ids: &[u32], experts: i32, top_k: usize) -> Option<i32> {
    if experts <= 0
        || top_k == 0
        || top_k > experts as usize
        || ids.is_empty()
        || ids.len() > i32::MAX as usize / 2
        || !ids.len().is_multiple_of(top_k)
        || ids.iter().any(|&id| id >= experts as u32)
    {
        return None;
    }
    i32::try_from(ids.len() / top_k).ok()
}

#[test]
fn switch_glu_layout_rejects_invalid_and_overflowing_banks() {
    for k in 0..=9 {
        assert_eq!(
            switch_glu_layout(256, 8, 2048, 512, k),
            (1..=8)
                .contains(&k)
                .then_some([16384, 32768, (16 * k) as i32])
        );
    }
    for bad in [i32::MIN, -128, 0, 1, 127, i32::MAX] {
        assert!(switch_glu_layout(256, 8, bad, 512, 2).is_none());
        assert!(switch_glu_layout(256, 8, 2048, bad, 3).is_none());
    }
    assert!(switch_glu_layout(i32::MAX, 8, 2048, 512, 2).is_none());
    assert!(switch_glu_layout(2, 3, 128, 128, 2).is_none());
    assert!(switch_glu_layout(2, 0, 128, 128, 2).is_none());
}

#[test]
fn switch_glu_cpu_routes_reject_empty_ragged_and_out_of_bank_ids() {
    assert_eq!(
        switch_glu_route_rows(&[0, 255, 0, 1, 2, 3, 4, 5], 256, 8),
        Some(1)
    );
    assert_eq!(switch_glu_route_rows(&[1; 16], 256, 8), Some(2));
    assert!(switch_glu_route_rows(&[], 256, 1).is_none());
    assert!(switch_glu_route_rows(&[256], 256, 1).is_none());
    assert!(switch_glu_route_rows(&[u32::MAX], 256, 1).is_none());
    assert!(switch_glu_route_rows(&[0; 7], 256, 8).is_none());
    assert!(switch_glu_route_rows(&[0], 0, 1).is_none());
    assert!(switch_glu_route_rows(&[0], -1, 1).is_none());
    assert!(switch_glu_route_rows(&[0], 256, 0).is_none());
    assert!(switch_glu_route_rows(&[0], 256, usize::MAX).is_none());
}

#[cfg(kani)]
#[kani::proof]
fn switch_glu_bank_layout_bounds_real_trellis_dimensions() {
    let (e, t, i, h): (i32, i32, i32, i32) = kani::any();
    let k: usize = kani::any();
    let result = switch_glu_layout(e, t, i, h, k);
    if let Some([gu, down, packed]) = result {
        assert!(e > 0 && t > 0 && t <= e && i > 0 && h > 0);
        assert!(i % 128 == 0 && h % 128 == 0 && (1..=8).contains(&k));
        assert_eq!(i64::from(gu) * 8, i64::from(e) * i64::from(h));
        assert_eq!(i64::from(down) * 16, i64::from(e) * i64::from(i));
        assert_eq!(packed as usize, k * 16);
        assert!(gu > 0 && down > 0);
    }
    kani::cover!(result.is_some() && e == 256 && k == 2);
    kani::cover!(result.is_some() && e == 256 && k == 3);
    kani::cover!(result.is_some() && k == 7);
    kani::cover!(result.is_none() && e == i32::MAX && i == 2048 && h == 512);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(12)]
fn switch_glu_cpu_routes_bound_every_submitted_expert() {
    let ids: [u32; 8] = kani::any();
    let length: usize = kani::any();
    kani::assume(length <= ids.len());
    let e: i32 = kani::any();
    let top_k: usize = kani::any();
    let rows = switch_glu_route_rows(&ids[..length], e, top_k);
    if let Some(rows) = rows {
        assert!(rows > 0 && e > 0 && top_k > 0 && top_k <= e as usize);
        assert_eq!(rows as usize * top_k, length);
        for &id in &ids[..length] {
            assert!(id < e as u32);
        }
    }
    kani::cover!(rows == Some(1) && length == 8 && top_k == 8 && e == 256);
    kani::cover!(rows.is_none() && length == 0);
    kani::cover!(rows.is_none() && length == 8 && e == 256 && top_k == 8 && ids[7] == 256);
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn flash_nt2_flag(value: Option<&str>) -> Option<bool> {
    match value {
        Some("0") => Some(false),
        None | Some("1") => Some(true),
        Some(_) => None,
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(10)]
fn native_flash_nt2_default_and_supported_overrides_are_exact() {
    let present: bool = kani::any();
    let enabled: bool = kani::any();
    let literal = if enabled { "1" } else { "0" };
    let actual = flash_nt2_flag(present.then_some(literal));
    assert_eq!(actual, Some(!present || enabled));
    kani::cover!(!present);
    kani::cover!(present && !enabled);
    kani::cover!(present && enabled);
}

/// All valid UTF-8 strings of zero through four bytes, plus an absent setting.
#[cfg(kani)]
#[kani::proof]
#[kani::unwind(10)]
fn native_flash_nt2_flag_default_and_bounded_unicode_literals() {
    let bytes: [u8; 4] = kani::any();
    let length = usize::from(kani::any::<u8>() % 5);
    let present: bool = kani::any();
    if !present {
        assert_eq!(flash_nt2_flag(None), Some(true));
        kani::cover!(!present);
    } else if let Ok(value) = std::str::from_utf8(&bytes[..length]) {
        let expected = if length == 1 && bytes[0] == 0x30 {
            Some(false)
        } else if length == 1 && bytes[0] == 0x31 {
            Some(true)
        } else {
            None
        };
        assert_eq!(flash_nt2_flag(Some(value)), expected);
        kani::cover!(value == "0");
        kani::cover!(value == "1");
        kani::cover!(value.is_empty());
        kani::cover!(value == " 1");
        kani::cover!(value == "é");
    }
}

/// The resident experiment excludes MTP hidden, routed records and generic families.
#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn flash_resident_nt(
    output: u32,
    k: u32,
    cb: u32,
    eligible: bool,
    enabled: bool,
) -> u32 {
    if eligible
        && enabled
        && matches!(k, 3 | 4)
        && cb == 2
        && output >= 2560
        && output.is_multiple_of(128)
    {
        2
    } else {
        1
    }
}

/// Complete 128-wide finish blocks ensure NT1/NT2 have no partial output tiles.
#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn flash_reference_groups(output: u32, nt: u32) -> Option<u32> {
    if output == 0 || !output.is_multiple_of(128) || !matches!(nt, 1 | 2) {
        return None;
    }
    Some(output / (16 * nt))
}

#[test]
fn native_flash_resident_nt2_keeps_defaults_scope_and_tail_boundaries() {
    for (value, expected) in [
        (None, Some(true)),
        (Some("0"), Some(false)),
        (Some("1"), Some(true)),
        (Some(""), None),
        (Some("true"), None),
        (Some(" 1"), None),
        (Some("01"), None),
        (Some("2"), None),
        (Some("1\n"), None),
    ] {
        assert_eq!(flash_nt2_flag(value), expected);
    }
    for output in [
        0,
        128,
        2432,
        2559,
        2560,
        2576,
        2688,
        248320,
        u32::MAX - 127,
        u32::MAX,
    ] {
        for k in 0..=9 {
            for cb in 0..=3 {
                for eligible in [false, true] {
                    for enabled in [false, true] {
                        let expected = u32::from(
                            eligible
                                && enabled
                                && [3, 4].contains(&k)
                                && cb == 2
                                && output / 16 >= 160
                                && output % 128 == 0,
                        ) + 1;
                        assert_eq!(
                            flash_resident_nt(output, k, cb, eligible, enabled),
                            expected
                        );
                    }
                }
            }
        }
        for nt in 0..=4 {
            let expected = (output != 0 && output % 128 == 0 && [1, 2].contains(&nt))
                .then(|| output / 16 / nt);
            assert_eq!(flash_reference_groups(output, nt), expected);
        }
    }
}

#[cfg(kani)]
#[kani::proof]
fn native_flash_resident_nt2_selector_preserves_every_fallback() {
    let (output, k, cb): (u32, u32, u32) = kani::any();
    let (eligible, enabled): (bool, bool) = kani::any();
    let nt = flash_resident_nt(output, k, cb, eligible, enabled);
    let selected = eligible
        && enabled
        && (k == 3 || k == 4)
        && cb == 2
        && output / 16 >= 160
        && output % 128 == 0;
    assert_eq!(nt, if selected { 2 } else { 1 });
    kani::cover!(selected && k == 3 && output == 2560);
    kani::cover!(selected && k == 4 && output == 248320);
    kani::cover!(!selected && eligible && enabled && k == 2 && output == 2560);
    kani::cover!(!selected && eligible && enabled && k == 4 && cb == 2 && output == 2432);
}

#[cfg(kani)]
#[kani::proof]
fn native_flash_reference_grid_covers_only_complete_output_tiles() {
    let (output, nt, group, tile, column): (u32, u32, u32, u32, u32) = kani::any();
    let groups = flash_reference_groups(output, nt);
    assert_eq!(
        groups.is_some(),
        output > 0 && output % 128 == 0 && (nt == 1 || nt == 2)
    );
    if let Some(groups) = groups {
        assert_eq!(u64::from(groups) * u64::from(nt) * 16, u64::from(output));
        if group < groups && tile < nt && column < 16 {
            let index = (group * nt + tile) * 16 + column;
            assert!(index < output);
            assert_eq!(
                u64::from(index),
                (u64::from(group) * u64::from(nt) + u64::from(tile)) * 16 + u64::from(column)
            );
            kani::cover!(nt == 2 && group == groups - 1 && tile == 1 && column == 15);
        }
        kani::cover!(nt == 1 && output == 128);
        kani::cover!(nt == 2 && output == 248320);
    } else {
        kani::cover!(output == 2576 && nt == 2);
    }
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn biased_router_domain(rows: i32, experts: i32, top_k: usize) -> bool {
    rows > 0
        && (1..=64).contains(&experts)
        && top_k > 0
        && top_k <= experts as usize
        && rows.checked_mul(experts).is_some()
}

#[test]
fn biased_router_domain_covers_both_simd_halves() {
    for rows in [
        i32::MIN,
        -1,
        0,
        1,
        2,
        3,
        7,
        8,
        23,
        24,
        25,
        63,
        64,
        65,
        128,
        266,
        i32::MAX,
    ] {
        for experts in -1..=65 {
            for top_k in 0..=65 {
                assert_eq!(
                    biased_router_domain(rows, experts, top_k),
                    rows > 0
                        && experts > 0
                        && experts <= 64
                        && top_k > 0
                        && top_k <= experts as usize
                        && i64::from(rows) * i64::from(experts) <= i64::from(i32::MAX)
                );
            }
        }
    }
    assert!(!biased_router_domain(1, i32::MAX, usize::MAX));
    assert!(!biased_router_domain(i32::MIN, i32::MIN, 1));
    assert!(biased_router_domain(i32::MAX, 1, 1));
    assert!(biased_router_domain(i32::MAX / 64, 64, 64));
    assert!(!biased_router_domain(i32::MAX / 64 + 1, 64, 64));
}

#[cfg(kani)]
#[kani::proof]
fn biased_router_domain_bounds_dispatch() {
    let rows: i32 = kani::any();
    let experts: i32 = kani::any();
    let top_k: usize = kani::any();
    let valid = biased_router_domain(rows, experts, top_k);
    assert_eq!(
        valid,
        rows > 0
            && experts >= 1
            && experts <= 64
            && top_k >= 1
            && top_k <= experts as usize
            && i64::from(rows) * i64::from(experts) <= i64::from(i32::MAX)
    );
    if valid {
        assert!((1..=64).contains(&(top_k as i32)));
        assert!(rows.checked_mul(top_k as i32).is_some());
    }
    kani::cover!(valid && rows == 266 && experts == 64 && top_k == 4);
    kani::cover!(valid && rows == 2 && experts == 33 && top_k == 33);
    kani::cover!(valid && rows == i32::MAX && experts == 1 && top_k == 1);
    kani::cover!(!valid && rows == 0);
    kani::cover!(!valid && rows == i32::MAX && experts == 64);
    kani::cover!(!valid && top_k == usize::MAX);
}

#[test]
fn biased_router_offsets_cover_registered_rows_and_all_expert_widths() {
    for experts in 1..=64 {
        for rows in [
            1,
            2,
            3,
            7,
            8,
            23,
            24,
            25,
            63,
            64,
            65,
            128,
            266,
            i32::MAX / experts,
        ] {
            for top_k in [1, 4.min(experts as usize), experts as usize] {
                assert!(biased_router_domain(rows, experts, top_k));
                for row in [0, rows / 2, rows - 1] {
                    let input = row.checked_mul(experts).unwrap();
                    let output = row.checked_mul(top_k as i32).unwrap();
                    assert!(
                        i64::from(input) + i64::from(experts) - 1
                            < i64::from(rows) * i64::from(experts)
                    );
                    assert!(i64::from(output) + top_k as i64 - 1 < i64::from(rows) * top_k as i64);
                    assert!(input.checked_add(experts - 1).is_some());
                    assert!(output.checked_add(top_k as i32 - 1).is_some());
                }
            }
        }
    }
}

/// Only an explicit opt-in selects the numerically qualified microblocks.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn lfm_moe_prefill_enabled(qualified: bool, flag: Option<&[u8]>) -> bool {
    qualified && matches!(flag, Some([b'1']))
}

#[test]
fn lfm_moe_prefill_selection_preserves_default_and_explicit_fallback() {
    for qualified in [false, true] {
        assert!(!lfm_moe_prefill_enabled(qualified, None));
        for byte in 0..=u8::MAX {
            assert_eq!(
                lfm_moe_prefill_enabled(qualified, Some(&[byte])),
                qualified && byte == b'1'
            );
        }
        for invalid in [vec![], vec![b'1'; 2], vec![b'1'; 1024], vec![0xff; 1024]] {
            assert!(!lfm_moe_prefill_enabled(qualified, Some(&invalid)));
        }
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(6)]
fn lfm_moe_prefill_selection_respects_qualification_and_override() {
    let qualified: bool = kani::any();
    let present: bool = kani::any();
    let bytes: [u8; 4] = kani::any();
    // Finite string domain 0..4, constructed without a caller precondition.
    let length = usize::from(kani::any::<u8>()) % 5;
    let flag = present.then_some(&bytes[..length]);
    let enabled = lfm_moe_prefill_enabled(qualified, flag);
    assert_eq!(
        enabled,
        qualified && present && length == 1 && bytes[0] == b'1'
    );
    kani::cover!(qualified && !present && !enabled);
    kani::cover!(qualified && present && length == 1 && bytes[0] == b'1' && enabled);
    kani::cover!(qualified && present && length == 1 && bytes[0] == b'0' && !enabled);
    kani::cover!(!qualified && !present && !enabled);
    kani::cover!(qualified && present && length == 2 && !enabled);
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn lfm_moe_exact_prefill_geometry(
    hidden: i32,
    expert_hidden: i32,
    experts: i32,
    top_k: usize,
    mapped_k4_mcg: bool,
) -> bool {
    hidden == 2048 && expert_hidden == 1536 && experts == 64 && top_k == 4 && mapped_k4_mcg
}

#[test]
fn lfm_moe_exact_prefill_geometry_requires_the_qualified_projection_layout() {
    assert!(lfm_moe_exact_prefill_geometry(2048, 1536, 64, 4, true));
    for invalid in [i32::MIN, -1, 0, 1, 2047, 2049, i32::MAX] {
        assert!(!lfm_moe_exact_prefill_geometry(invalid, 1536, 64, 4, true));
    }
    for invalid in [i32::MIN, -1, 0, 1535, 1537, i32::MAX] {
        assert!(!lfm_moe_exact_prefill_geometry(2048, invalid, 64, 4, true));
    }
    for invalid in [i32::MIN, -1, 0, 32, 63, 65, i32::MAX] {
        assert!(!lfm_moe_exact_prefill_geometry(
            2048, 1536, invalid, 4, true
        ));
    }
    for invalid in [0, 1, 3, 5, 64, usize::MAX] {
        assert!(!lfm_moe_exact_prefill_geometry(
            2048, 1536, 64, invalid, true
        ));
    }
    assert!(!lfm_moe_exact_prefill_geometry(2048, 1536, 64, 4, false));
}

#[cfg(kani)]
#[kani::proof]
fn lfm_moe_exact_prefill_accepts_only_the_qualified_geometry() {
    let hidden: i32 = kani::any();
    let expert_hidden: i32 = kani::any();
    let experts: i32 = kani::any();
    let top_k: usize = kani::any();
    let mapped: bool = kani::any();
    let eligible = lfm_moe_exact_prefill_geometry(hidden, expert_hidden, experts, top_k, mapped);
    if eligible {
        assert_eq!(hidden, 2048);
        assert_eq!(expert_hidden, 1536);
        assert_eq!(experts, 64);
        assert_eq!(top_k, 4);
        assert!(mapped);
    }
    if hidden == 2048 && expert_hidden == 1536 && experts == 64 && top_k == 4 && mapped {
        assert!(eligible);
    }
    kani::cover!(eligible);
    kani::cover!(!eligible && !mapped);
    kani::cover!(!eligible && top_k == usize::MAX);
}

/// Validate a complete experimental prefill before mutating any recurrent state.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn lfm_prefill_end(tokens: usize, offset: i32, limit: i32) -> Option<i32> {
    if tokens == 0 || offset < 0 || limit <= 0 {
        return None;
    }
    let end = offset.checked_add(i32::try_from(tokens).ok()?)?;
    (end <= limit).then_some(end)
}

#[test]
fn lfm_prefill_end_rejects_empty_invalid_and_overflowing_ranges() {
    for (tokens, offset, limit, expected) in [
        (0, 0, 4096, None),
        (1, -1, 4096, None),
        (1, 0, 0, None),
        (1, 0, 1, Some(1)),
        (8, 4090, 4098, Some(4098)),
        (8, 4090, 4097, None),
        (1, i32::MAX - 1, i32::MAX, Some(i32::MAX)),
        (1, i32::MAX, i32::MAX, None),
        (usize::MAX, 0, i32::MAX, None),
    ] {
        assert_eq!(lfm_prefill_end(tokens, offset, limit), expected);
    }
}

#[cfg(kani)]
#[kani::proof]
fn lfm_prefill_end_preserves_context_and_all_block_positions() {
    let tokens: usize = kani::any();
    let offset: i32 = kani::any();
    let limit: i32 = kani::any();
    let expected = if tokens > 0
        && offset >= 0
        && limit > 0
        && tokens as u128 + offset as u128 <= limit as u128
    {
        Some((tokens as u128 + offset as u128) as i32)
    } else {
        None
    };
    let end = lfm_prefill_end(tokens, offset, limit);
    assert_eq!(end, expected);
    if let Some(end) = end {
        let row: usize = kani::any();
        kani::assume(row < tokens); // A row produced by iteration over these tokens.
        assert!(offset.checked_add(row as i32).is_some());
        assert!(offset + (row as i32) < end);
        kani::cover!(tokens == 266 && offset == 17 && row == 265);
        kani::cover!(end == i32::MAX);
    }
    kani::cover!(tokens == 0 && end.is_none());
    kani::cover!(tokens == usize::MAX && end.is_none());
}

/// Distinguishes every opt-in kernel combination in persisted MTP calibrations.
pub fn smallm_kernel_key(dense_batch: bool, grouped_mb3: bool) -> u8 {
    u8::from(dense_batch) | (u8::from(grouped_mb3) << 1)
}

#[test]
fn smallm_kernel_key_distinguishes_all_options() {
    for (dense, mb3, expected) in [
        (false, false, 0),
        (true, false, 1),
        (false, true, 2),
        (true, true, 3),
    ] {
        assert_eq!(smallm_kernel_key(dense, mb3), expected);
    }
}

#[cfg(kani)]
#[kani::proof]
fn smallm_kernel_key_is_injective() {
    let dense: bool = kani::any();
    let mb3: bool = kani::any();
    let other_dense: bool = kani::any();
    let other_mb3: bool = kani::any();
    let key = smallm_kernel_key(dense, mb3);
    assert!(key <= 3);
    assert_eq!(
        key == smallm_kernel_key(other_dense, other_mb3),
        dense == other_dense && mb3 == other_mb3
    );
    kani::cover!(key == 0);
    kani::cover!(key == 1);
    kani::cover!(key == 2);
    kani::cover!(key == 3);
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn dense_mlp_batch(
    rows: usize,
    hidden: i32,
    grouped_exl3: bool,
    down_exl3: bool,
    m5: bool,
    enabled: bool,
) -> bool {
    // M3 batching regressed alone; only M2/M4 passed the physical cost screen.
    enabled && m5 && hidden == 5120 && matches!(rows, 2 | 4) && grouped_exl3 && down_exl3
}

#[test]
fn dense_mlp_batch_requires_supported_weights_and_rows() {
    for rows in 0..=9 {
        assert_eq!(
            dense_mlp_batch(rows, 5120, true, true, true, true),
            matches!(rows, 2 | 4)
        );
    }
    for (hidden, grouped, down, m5, enabled) in [
        (2048, true, true, true, true),
        (5120, false, true, true, true),
        (5120, true, false, true, true),
        (5120, true, true, false, true),
        (5120, true, true, true, false),
    ] {
        for rows in [2, 4] {
            assert!(!dense_mlp_batch(rows, hidden, grouped, down, m5, enabled));
        }
    }
    assert!(!dense_mlp_batch(
        usize::MAX,
        i32::MAX,
        true,
        true,
        true,
        true
    ));
}

#[cfg(kani)]
#[kani::proof]
fn dense_mlp_batch_stays_within_supported_domain() {
    let rows: usize = kani::any();
    let hidden: i32 = kani::any();
    let grouped: bool = kani::any();
    let down: bool = kani::any();
    let m5: bool = kani::any();
    let enabled: bool = kani::any();
    let selected = dense_mlp_batch(rows, hidden, grouped, down, m5, enabled);
    assert_eq!(
        selected,
        enabled && m5 && hidden == 5120 && (rows == 2 || rows == 4) && grouped && down
    );
    if selected {
        assert!(rows <= i32::MAX as usize);
        assert!(rows * hidden as usize <= i32::MAX as usize);
        let row: usize = kani::any();
        if row < rows {
            assert!((row as i32) + 1 <= rows as i32);
        }
    }
    kani::cover!(selected && rows == 2);
    kani::cover!(!selected && rows == 3 && enabled && m5 && grouped && down && hidden == 5120);
    kani::cover!(selected && rows == 4);
    kani::cover!(!selected && !grouped);
    kani::cover!(!selected && rows == 8);
    kani::cover!(!selected && rows == 2 && !enabled && m5 && grouped && down && hidden == 5120);
}

/// Qwen progressive layer submission (`async_eval` while the CPU builds the rest of the graph).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QwenPipeline {
    pub enabled: bool,
    pub stride: usize,
}

/// Submission after layers 0, 3, 7, 11, … (Q36-AR-PIPELINE-P5, engine v1.4.2).
pub const QWEN_PIPELINE_DEFAULT_STRIDE: usize = 4;
const QWEN_PIPELINE_MAX_STRIDE: usize = 64;

/// `MLXL3_QWEN_PIPELINE`: `0` disables; absent or any other value enables (every Qwen loop,
/// every geometry). `MLXL3_QWEN_PIPELINE_STRIDE`: absent is 4, otherwise a canonical decimal
/// in 1..=64; `None` rejects the stride.
pub fn qwen_pipeline(enabled: Option<&str>, stride: Option<&str>) -> Option<QwenPipeline> {
    qwen_pipeline_bytes(enabled.map(str::as_bytes), stride.map(str::as_bytes))
}

fn qwen_pipeline_bytes(enabled: Option<&[u8]>, stride: Option<&[u8]>) -> Option<QwenPipeline> {
    let stride = match stride {
        None => QWEN_PIPELINE_DEFAULT_STRIDE,
        Some(digits) => {
            if digits.is_empty()
                || digits.len() > 2
                || digits[0] == b'0'
                || !digits.iter().all(u8::is_ascii_digit)
            {
                return None;
            }
            let value = digits
                .iter()
                .fold(0, |value, &digit| value * 10 + usize::from(digit - b'0'));
            if value > QWEN_PIPELINE_MAX_STRIDE {
                return None;
            }
            value
        }
    };
    Some(QwenPipeline {
        enabled: enabled != Some(b"0"),
        stride,
    })
}

/// Persisted-calibration key: distinct whenever the submission schedule can differ.
pub fn qwen_pipeline_key(policy: QwenPipeline) -> String {
    match (policy.enabled, policy.stride) {
        (false, _) => "off".to_owned(),
        (true, QWEN_PIPELINE_DEFAULT_STRIDE) => "all".to_owned(),
        (true, stride) => format!("all-s{stride}"),
    }
}

#[test]
fn qwen_pipeline_defaults_on_everywhere() {
    let default = QwenPipeline {
        enabled: true,
        stride: 4,
    };
    for value in [
        None,
        Some("1"),
        Some(""),
        Some("true"),
        Some("00"),
        Some(" 0"),
    ] {
        assert_eq!(qwen_pipeline(value, None), Some(default));
    }
    assert_eq!(
        qwen_pipeline(Some("0"), None),
        Some(QwenPipeline {
            enabled: false,
            stride: 4
        })
    );
    assert_eq!(qwen_pipeline_key(default), "all");
    assert_eq!(
        qwen_pipeline_key(qwen_pipeline(Some("0"), Some("8")).unwrap()),
        "off"
    );
}

#[test]
fn qwen_pipeline_stride_is_strict() {
    for (value, stride) in [
        ("1", 1),
        ("2", 2),
        ("4", 4),
        ("8", 8),
        ("16", 16),
        ("64", 64),
    ] {
        let policy = qwen_pipeline(None, Some(value)).unwrap();
        assert_eq!(policy.stride, stride);
        let key = qwen_pipeline_key(policy);
        assert_eq!(key == "all", stride == 4, "{key}");
    }
    for value in [
        "", "0", "04", "65", "99", "100", "-1", "+4", " 4", "4 ", "x", "1e1",
    ] {
        assert!(qwen_pipeline(None, Some(value)).is_none(), "{value:?}");
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(4)]
fn qwen_pipeline_policy_parses_only_bounded_canonical_strides() {
    let enabled_bytes: [u8; 2] = kani::any();
    let enabled_len: usize = kani::any();
    let stride_bytes: [u8; 3] = kani::any();
    let stride_len: usize = kani::any();
    let enabled_present: bool = kani::any();
    let stride_present: bool = kani::any();
    if enabled_len > enabled_bytes.len() || stride_len > stride_bytes.len() {
        return;
    }
    let enabled = enabled_present.then_some(&enabled_bytes[..enabled_len]);
    let stride = stride_present.then_some(&stride_bytes[..stride_len]);
    let policy = qwen_pipeline_bytes(enabled, stride);
    if let Some(policy) = policy {
        assert!((1..=QWEN_PIPELINE_MAX_STRIDE).contains(&policy.stride));
        assert_eq!(
            policy.enabled,
            !(enabled_present && enabled_len == 1 && enabled_bytes[0] == b'0')
        );
        if !stride_present {
            assert_eq!(policy.stride, QWEN_PIPELINE_DEFAULT_STRIDE);
        } else {
            let digits = &stride_bytes[..stride_len];
            assert!(stride_len >= 1 && stride_len <= 2 && digits[0] != b'0');
            assert!(digits.iter().all(u8::is_ascii_digit));
            let expected = if stride_len == 1 {
                usize::from(digits[0] - b'0')
            } else {
                usize::from(digits[0] - b'0') * 10 + usize::from(digits[1] - b'0')
            };
            assert_eq!(policy.stride, expected);
        }
    } else {
        assert!(stride_present);
    }
    kani::cover!(policy.is_some_and(|p| !p.enabled));
    kani::cover!(policy.is_some_and(|p| p.stride == 64));
    kani::cover!(policy.is_none() && stride_len == 2);
    kani::cover!(policy.is_some_and(|p| p.enabled && p.stride == 4 && stride_present));
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn pipeline_layer(index: usize, layers: usize, enabled: bool, stride: usize) -> bool {
    enabled
        && stride > 0
        && index < layers.saturating_sub(1)
        && (index == 0 || index % stride == stride - 1)
}

#[test]
fn pipeline_layer_stays_inside_model() {
    for layers in 0..=12 {
        let expected = [0, 3, 7, 11]
            .into_iter()
            .filter(|&index| index + 1 < layers)
            .collect::<Vec<_>>();
        let actual = (0..=13)
            .filter(|&index| pipeline_layer(index, layers, true, 4))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        assert!((0..=13).all(|index| !pipeline_layer(index, layers, false, 4)));
    }
    assert!(!pipeline_layer(usize::MAX, usize::MAX, true, 4));
    assert!(!pipeline_layer(usize::MAX - 1, usize::MAX, true, 4));
    assert!(pipeline_layer(usize::MAX - 4, usize::MAX, true, 4));
}

#[test]
fn pipeline_layer_strides_on_forty_layers() {
    let points = |stride| {
        (0..40)
            .filter(|&index| pipeline_layer(index, 40, true, stride))
            .collect::<Vec<_>>()
    };
    assert_eq!(points(4), [0, 3, 7, 11, 15, 19, 23, 27, 31, 35]);
    assert_eq!(points(8), [0, 7, 15, 23, 31]);
    assert_eq!(points(16), [0, 15, 31]);
    assert_eq!(points(64), [0]);
    assert_eq!(points(1), (0..39).collect::<Vec<_>>());
    assert_eq!(points(2).len(), 20);
    assert!(points(0).is_empty());
}

#[cfg(kani)]
#[kani::proof]
fn pipeline_layer_has_no_final_or_outside_submission() {
    // Every input is symbolic and unrestricted: the bound holds for any stride, not only the
    // parser's 1..=64. The schedule arithmetic itself is checked below for the default stride and
    // by `pipeline_layer_strides_on_forty_layers` for the other strides (tests, not a proof).
    let index: usize = kani::any();
    let layers: usize = kani::any();
    let enabled: bool = kani::any();
    let stride: usize = kani::any();
    let submit = pipeline_layer(index, layers, enabled, stride);
    if submit {
        assert!(enabled && stride > 0 && layers > 1 && index < layers - 1);
    }
    kani::cover!(submit && index == 0);
    kani::cover!(submit && index > 0);
    kani::cover!(!submit && layers > 0 && index == layers - 1);
    kani::cover!(!submit && !enabled);
    kani::cover!(!submit && stride == 0 && enabled);
}

#[cfg(kani)]
#[kani::proof]
fn pipeline_layer_default_stride_keeps_the_measured_schedule() {
    let index: usize = kani::any();
    let layers: usize = kani::any();
    let enabled: bool = kani::any();
    let submit = pipeline_layer(index, layers, enabled, QWEN_PIPELINE_DEFAULT_STRIDE);
    assert_eq!(
        submit,
        enabled && layers > 1 && index < layers - 1 && (index == 0 || index % 4 == 3)
    );
    if submit {
        assert!(index == 0 || (index + 1) % 4 == 0);
    }
    kani::cover!(submit && index == 0);
    kani::cover!(submit && index > 0);
    kani::cover!(!submit && layers > 0 && index == layers - 1);
}

#[cfg(any(feature = "mlx", kani))]
pub(crate) fn mtp_add_norm_launch(rows: i32, width: i32) -> Option<(i32, i32)> {
    if !(1..=4).contains(&rows) || !matches!(width, 2048 | 5120) {
        return None;
    }
    let threads = (width / 4).min(1024);
    Some((threads, rows * threads))
}

#[cfg(kani)]
#[kani::proof]
fn mtp_add_norm_launch_bounds() {
    let rows: i32 = kani::any();
    let width: i32 = kani::any();
    let launch = mtp_add_norm_launch(rows, width);
    if let Some((threads, grid)) = launch {
        assert!((1..=4).contains(&rows) && matches!(width, 2048 | 5120));
        assert!(threads > 0 && threads <= 1024 && threads % 32 == 0);
        assert!(grid == rows * threads && grid <= 4096);
        assert!(rows * width <= 20_480);
    }
    kani::cover!(rows == 4 && width == 5120 && launch == Some((1024, 4096)));
    kani::cover!(rows == 1 && width == 2048 && launch == Some((512, 512)));
    kani::cover!(launch.is_none());
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn use_tensor_ops(rows: i32, capable: bool) -> bool {
    capable && rows >= 24
}

/// Shapes measured on the M5 dense checkpoint, with unchanged per-output sums.
#[cfg(any(
    feature = "mlx",
    all(target_os = "macos", feature = "direct-metal"),
    test,
    kani
))]
pub(crate) fn dense_decode_nt4(input: i32, output: i32, k: usize, mul1: bool, m5: bool) -> bool {
    m5 && mul1
        && input == 5120
        && ((k == 2 && matches!(output, 16384 | 34816)) || (k == 3 && output == 248320))
}

#[cfg(kani)]
#[kani::proof]
fn dense_decode_tile_never_crosses_unmeasured_shapes_or_output_boundaries() {
    let input: i32 = kani::any();
    let output: i32 = kani::any();
    let k: usize = kani::any();
    let mul1: bool = kani::any();
    let m5: bool = kani::any();
    let enabled = dense_decode_nt4(input, output, k, mul1, m5);
    if enabled {
        assert!(input == 5120 && m5 && mul1);
        assert!(output > 0 && output % 128 == 0);
        assert!((k == 2 && (output == 16384 || output == 34816)) || (k == 3 && output == 248320));
    }
    kani::cover!(enabled && k == 2);
    kani::cover!(enabled && k == 3);
    kani::cover!(!enabled && input == 5120 && k == 2);
}

#[test]
fn dense_decode_nt4_keeps_other_shapes_on_existing_tiles() {
    for (input, output, k, mul1, m5, expected) in [
        (5120, 16384, 2, true, true, true),
        (5120, 34816, 2, true, true, true),
        (5120, 248320, 3, true, true, true),
        (5120, 248320, 2, true, true, false),
        (2048, 16384, 2, true, true, false),
        (5120, 34816, 4, true, true, false),
        (5120, 34816, 2, false, true, false),
        (5120, 34816, 2, true, false, false),
        (5120, 34815, 2, true, true, false),
        (17408, 5120, 2, true, true, false),
    ] {
        assert_eq!(dense_decode_nt4(input, output, k, mul1, m5), expected);
        if expected {
            assert_eq!((output / 16) % 4, 0);
        }
    }
}

/// Conservative M5 dense tile: no padding or changed depth/reduction order.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn dense_qmm_block_rows(rows: i32, input: i32, output: i32, mul1: bool) -> i32 {
    if mul1 && input >= 4096 && (1..65536).contains(&output) && rows >= 128 && rows % 64 == 0 {
        64
    } else {
        32
    }
}

#[test]
fn dense_qmm_large_tile_preserves_ragged_and_small_fallbacks() {
    for (rows, input, output, mul1, expected) in [
        (128, 4096, 5120, true, 64),
        (256, 5120, 17408, true, 64),
        (192, 17408, 5120, true, 64),
        (128, 4096, 65535, true, 64),
        (128, 4096, 65536, true, 32),
        (128, 4096, 248320, true, 32),
        (127, 4096, 5120, true, 32),
        (129, 4096, 5120, true, 32),
        (64, 4096, 5120, true, 32),
        (128, 2048, 5120, true, 32),
        (128, 4096, 5120, false, 32),
        (i32::MIN, 4096, 5120, true, 32),
    ] {
        assert_eq!(dense_qmm_block_rows(rows, input, output, mul1), expected);
    }
}

#[cfg(kani)]
#[kani::proof]
fn dense_qmm_large_tile_never_pads_or_changes_ineligible_shapes() {
    let rows: i32 = kani::any();
    let input: i32 = kani::any();
    let output: i32 = kani::any();
    let mul1: bool = kani::any();
    let block = dense_qmm_block_rows(rows, input, output, mul1);
    assert!(block == 32 || block == 64);
    if block == 64 {
        assert!(rows >= 128 && rows % block == 0);
        assert!(input >= 4096 && output > 0 && output < 65536 && mul1);
    }
    kani::cover!(block == 64);
    kani::cover!(rows == 129 && block == 32);
}

/// Exact QMV batches reuse decoded weights. Odd pairs reserve one padded row;
/// kernels must zero its loads and never write it. Preserve existing large-M
/// choices while enabling the small speculative verify shapes.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn qmv_batch_layout(rows: i32, grouped: bool, wide: bool) -> Option<(i32, i32)> {
    if !(2..24).contains(&rows) {
        return None;
    }
    let paired = matches!(rows, 2 | 4)
        || if grouped {
            matches!(rows, 6 | 8)
        } else {
            (5..=8).contains(&rows)
        };
    let mb = if rows == 3 && !grouped && wide {
        3
    } else if paired {
        2
    } else {
        1
    };
    Some((mb, (rows + mb - 1) / mb))
}

/// Reference EXL3 reduction with two independent rows sharing each decoded tile.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn flash_reference_batch_layout(rows: i32) -> Option<(i32, i32)> {
    if !(2..=8).contains(&rows) {
        return None;
    }
    Some((2, (rows + 1) / 2))
}

/// Opt-in reference geometry: each decoded tile serves all three/four verified rows.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn flash_reference_mb34_layout(rows: i32, enabled: bool) -> Option<(i32, i32)> {
    if enabled && matches!(rows, 3 | 4) {
        Some((rows, 1))
    } else {
        flash_reference_batch_layout(rows)
    }
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn flash_reference_mb34_scope(prefix: &str, input: i32, output: i32) -> bool {
    flash_reference_mb34_role_scope(prefix, input, output, FlashReferenceMb34Roles::Qkv)
}

#[cfg(any(feature = "mlx", test, kani))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlashReferenceMb34Roles {
    Qkv,
    Z,
    Out,
    All,
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn flash_reference_mb34_roles(value: Option<&str>) -> Option<FlashReferenceMb34Roles> {
    match value {
        None | Some("qkv") => Some(FlashReferenceMb34Roles::Qkv),
        Some("z") => Some(FlashReferenceMb34Roles::Z),
        Some("out") => Some(FlashReferenceMb34Roles::Out),
        Some("all") => Some(FlashReferenceMb34Roles::All),
        _ => None,
    }
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn flash_reference_mb34_shape(input: i32, output: i32) -> bool {
    matches!((input, output), (2560, 10240) | (2560, 6144) | (6144, 2560))
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn flash_reference_mb34_role_scope(
    prefix: &str,
    input: i32,
    output: i32,
    roles: FlashReferenceMb34Roles,
) -> bool {
    use FlashReferenceMb34Roles::{All, Out, Qkv, Z};
    let suffix = match (roles, input, output) {
        (Qkv | All, 2560, 10240) => ".linear_attn.in_proj_qkv",
        (Z | All, 2560, 6144) => ".linear_attn.in_proj_z",
        (Out | All, 6144, 2560) => ".linear_attn.out_proj",
        _ => return false,
    };
    let Some(layer) = prefix
        .strip_prefix("model.language_model.layers.")
        .and_then(|name| name.strip_suffix(suffix))
    else {
        return false;
    };
    matches!(
        layer.as_bytes(),
        [b'0'..=b'9'] | [b'1'..=b'3', b'0'..=b'9'] | [b'4', b'0'..=b'7']
    )
}

#[test]
fn flash_reference_mb34_keeps_untargeted_layouts() {
    for rows in 2..=8 {
        assert_eq!(
            flash_reference_mb34_layout(rows, false),
            Some((2, (rows + 1) / 2))
        );
        assert_eq!(
            flash_reference_mb34_layout(rows, true),
            if matches!(rows, 3 | 4) {
                Some((rows, 1))
            } else {
                Some((2, (rows + 1) / 2))
            }
        );
    }
    for rows in [i32::MIN, -1, 0, 1, 9, 24, i32::MAX] {
        for enabled in [false, true] {
            assert_eq!(flash_reference_mb34_layout(rows, enabled), None);
        }
    }
}

#[test]
fn flash_reference_mb34_scope_is_only_target_gdn_qkv() {
    for layer in 0..48 {
        let prefix = format!("model.language_model.layers.{layer}.linear_attn.in_proj_qkv");
        assert!(flash_reference_mb34_scope(&prefix, 2560, 10240));
        for (input, output) in [(2560, 6144), (6144, 2560), (2561, 10240), (2560, 10239)] {
            assert!(!flash_reference_mb34_scope(&prefix, input, output));
        }
    }
    for prefix in [
        "mtp.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.00.linear_attn.in_proj_qkv",
        "model.language_model.layers.-1.linear_attn.in_proj_qkv",
        "model.language_model.layers.48.linear_attn.in_proj_qkv",
        "model.language_model.layers.999999999999999999999.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.extra",
        "lm_head",
        "",
    ] {
        assert!(!flash_reference_mb34_scope(prefix, 2560, 10240));
    }
}

#[test]
fn flash_reference_mb34_role_parser_and_scopes_are_strict() {
    use FlashReferenceMb34Roles::{All, Out, Qkv, Z};
    assert_eq!(flash_reference_mb34_roles(None), Some(Qkv));
    for (value, role) in [("qkv", Qkv), ("z", Z), ("out", Out), ("all", All)] {
        assert_eq!(flash_reference_mb34_roles(Some(value)), Some(role));
    }
    for value in ["", "0", "1", "QKV", " qkv", "qkv ", "qkv,z", "out\0", "é"] {
        assert_eq!(flash_reference_mb34_roles(Some(value)), None);
    }
    let cases = [
        (Qkv, "in_proj_qkv", 2560, 10240),
        (Z, "in_proj_z", 2560, 6144),
        (Out, "out_proj", 6144, 2560),
    ];
    for layer in 0..48 {
        for (role, suffix, input, output) in cases {
            let prefix = format!("model.language_model.layers.{layer}.linear_attn.{suffix}");
            assert!(flash_reference_mb34_shape(input, output));
            for selected in [Qkv, Z, Out, All] {
                assert_eq!(
                    flash_reference_mb34_role_scope(&prefix, input, output, selected),
                    selected == role || selected == All,
                );
            }
            assert!(!flash_reference_mb34_role_scope(
                &prefix, output, input, role
            ));
            assert!(!flash_reference_mb34_role_scope(
                &format!("{prefix}.extra"),
                input,
                output,
                All
            ));
        }
    }
    for prefix in [
        "mtp.layers.0.linear_attn.in_proj_z",
        "mtp.layers.0.self_attn.o_proj",
        "model.language_model.layers.0.self_attn.o_proj",
        "model.language_model.layers.00.linear_attn.out_proj",
        "model.language_model.layers.48.linear_attn.in_proj_z",
        "model.language_model.layers.-1.linear_attn.in_proj_qkv",
    ] {
        for (_, _, input, output) in cases {
            assert!(!flash_reference_mb34_role_scope(prefix, input, output, All));
        }
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(128)]
fn flash_reference_mb34_role_shapes_and_selection_are_exact() {
    use FlashReferenceMb34Roles::{All, Out, Qkv, Z};
    let input: i32 = kani::any();
    let output: i32 = kani::any();
    let choice: u8 = kani::any();
    let roles = match choice % 4 {
        0 => Qkv,
        1 => Z,
        2 => Out,
        _ => All,
    };
    let qkv = flash_reference_mb34_role_scope(
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        input,
        output,
        roles,
    );
    let z = flash_reference_mb34_role_scope(
        "model.language_model.layers.47.linear_attn.in_proj_z",
        input,
        output,
        roles,
    );
    let out = flash_reference_mb34_role_scope(
        "model.language_model.layers.1.linear_attn.out_proj",
        input,
        output,
        roles,
    );
    assert_eq!(
        qkv,
        matches!(roles, Qkv | All) && input == 2560 && output == 10240
    );
    assert_eq!(
        z,
        matches!(roles, Z | All) && input == 2560 && output == 6144
    );
    assert_eq!(
        out,
        matches!(roles, Out | All) && input == 6144 && output == 2560
    );
    assert_eq!(
        flash_reference_mb34_shape(input, output),
        (input == 2560 && matches!(output, 10240 | 6144)) || (input == 6144 && output == 2560)
    );
    assert!(!flash_reference_mb34_role_scope(
        "mtp.layers.0.self_attn.o_proj",
        input,
        output,
        roles
    ));
    assert!(!flash_reference_mb34_role_scope(
        "model.language_model.layers.3.self_attn.o_proj",
        input,
        output,
        roles
    ));
    kani::cover!(qkv);
    kani::cover!(z);
    kani::cover!(out);
    kani::cover!(roles == All && out);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(8)]
fn flash_reference_mb34_role_parser_preserves_default_and_named_choices() {
    use FlashReferenceMb34Roles::{All, Out, Qkv, Z};
    let choice: u8 = kani::any();
    let value = match choice % 8 {
        0 => None,
        1 => Some("qkv"),
        2 => Some("z"),
        3 => Some("out"),
        4 => Some("all"),
        5 => Some("qkv,z"),
        6 => Some("ALL"),
        _ => Some(""),
    };
    let expected = match choice % 8 {
        0 | 1 => Some(Qkv),
        2 => Some(Z),
        3 => Some(Out),
        4 => Some(All),
        _ => None,
    };
    assert_eq!(flash_reference_mb34_roles(value), expected);
    kani::cover!(choice % 8 == 0);
    kani::cover!(choice % 8 == 2);
    kani::cover!(choice % 8 == 3);
    kani::cover!(choice % 8 == 4);
    kani::cover!(choice % 8 == 5);
}

#[cfg(kani)]
#[kani::proof]
fn flash_reference_mb34_preserves_coverage_and_fallbacks() {
    let rows: i32 = kani::any();
    let enabled: bool = kani::any();
    let layout = flash_reference_mb34_layout(rows, enabled);
    if let Some((mb, groups)) = layout {
        assert!((2..=8).contains(&rows));
        assert!(groups * mb >= rows && groups * mb < rows + mb);
        if enabled && matches!(rows, 3 | 4) {
            assert_eq!((mb, groups), (rows, 1));
            assert!(mb * 4 * 256 * 4 <= 16 * 1024);
        } else {
            assert_eq!(layout, flash_reference_batch_layout(rows));
        }
    } else {
        assert!(!(2..=8).contains(&rows));
    }
    kani::cover!(enabled && rows == 3);
    kani::cover!(enabled && rows == 4);
    kani::cover!(!enabled && rows == 3);
    kani::cover!(enabled && rows == 8);
}

#[cfg(kani)]
#[kani::proof]
fn flash_reference_mb34_shape_scope_rejects_other_dimensions() {
    let input: i32 = kani::any();
    let output: i32 = kani::any();
    let accepted = flash_reference_mb34_scope(
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        input,
        output,
    );
    assert_eq!(accepted, input == 2560 && output == 10240);
    assert!(!flash_reference_mb34_scope(
        "mtp.layers.0.linear_attn.in_proj_qkv",
        input,
        output
    ));
    kani::cover!(accepted);
    kani::cover!(!accepted);
}

#[test]
fn flash_reference_batch_covers_odd_rows_without_extra_outputs() {
    for rows in 2..=8 {
        let (mb, groups) = flash_reference_batch_layout(rows).unwrap();
        assert_eq!(mb, 2);
        assert!(groups * mb >= rows && groups * mb < rows + mb);
    }
    for rows in [i32::MIN, -1, 0, 1, 9, 24, i32::MAX] {
        assert_eq!(flash_reference_batch_layout(rows), None);
    }
}

#[cfg(kani)]
#[kani::proof]
fn flash_reference_batch_has_exact_bounded_coverage() {
    let rows: i32 = kani::any();
    match flash_reference_batch_layout(rows) {
        Some((mb, groups)) => {
            assert!((2..=8).contains(&rows));
            assert_eq!(mb, 2);
            assert!(groups * mb >= rows && groups * mb < rows + mb);
            assert!((1..=4).contains(&groups));
            kani::cover!(rows == 3);
            kani::cover!(rows == 8);
        }
        None => assert!(!(2..=8).contains(&rows)),
    }
}

/// Experimental M3 geometry, restricted to the checkpoint shapes measured on M5.
#[cfg(any(feature = "mlx", test, kani))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn qmv_grouped_batch_layout(
    rows: i32,
    input: i32,
    output: i32,
    k: usize,
    mul1: bool,
    m5: bool,
    enabled: bool,
) -> Option<(i32, i32)> {
    if enabled
        && m5
        && mul1
        && rows == 3
        && input == 5120
        && ((output == 16384 && k == 2) || (output == 34816 && (1..=3).contains(&k)))
    {
        Some((3, 1))
    } else {
        qmv_batch_layout(rows, true, output / 16 >= 1024)
    }
}

#[test]
fn grouped_mb3_requires_opt_in_and_measured_shape() {
    for (output, k) in [(16384, 2), (34816, 1), (34816, 2), (34816, 3)] {
        assert_eq!(
            qmv_grouped_batch_layout(3, 5120, output, k, true, true, true),
            Some((3, 1))
        );
        for (input, mul1, m5, enabled) in [
            (5120, true, true, false),
            (5120, true, false, true),
            (5120, false, true, true),
            (4096, true, true, true),
        ] {
            assert_eq!(
                qmv_grouped_batch_layout(3, input, output, k, mul1, m5, enabled),
                Some((1, 3))
            );
        }
    }
    for rows in [i32::MIN, 1, 2, 4, 8, 23, 24, i32::MAX] {
        assert_eq!(
            qmv_grouped_batch_layout(rows, 5120, 34816, 2, true, true, true),
            qmv_batch_layout(rows, true, true)
        );
    }
    assert_eq!(
        qmv_grouped_batch_layout(3, 5120, 34816, 4, true, true, true),
        Some((1, 3))
    );
    assert_eq!(
        qmv_grouped_batch_layout(3, 5120, 10240, 2, true, true, true),
        Some((1, 3))
    );
}

#[cfg(kani)]
#[kani::proof]
fn grouped_mb3_preserves_rows_and_all_fallbacks() {
    let rows: i32 = kani::any();
    let input: i32 = kani::any();
    let output: i32 = kani::any();
    let k: usize = kani::any();
    let mul1: bool = kani::any();
    let m5: bool = kani::any();
    let enabled: bool = kani::any();
    let actual = qmv_grouped_batch_layout(rows, input, output, k, mul1, m5, enabled);
    let selected = actual == Some((3, 1));
    assert_eq!(
        selected,
        enabled
            && m5
            && mul1
            && rows == 3
            && input == 5120
            && ((output == 16384 && k == 2) || (output == 34816 && (1..=3).contains(&k)))
    );
    if selected {
        assert_eq!(rows, 3);
        assert_eq!(actual.unwrap().0 * actual.unwrap().1, rows);
    } else {
        assert_eq!(actual, qmv_batch_layout(rows, true, output / 16 >= 1024));
    }
    kani::cover!(selected && output == 16384);
    kani::cover!(selected && output == 34816 && k == 1);
    kani::cover!(selected && output == 34816 && k == 2);
    kani::cover!(selected && output == 34816 && k == 3);
    kani::cover!(!enabled && rows == 3 && actual == Some((1, 3)));
    kani::cover!(enabled && rows == 4 && actual == Some((2, 2)));
}

#[test]
fn qmv_pair_layout_covers_rows_and_bounds_padding() {
    for grouped in [false, true] {
        for wide in [false, true] {
            for rows in [i32::MIN, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 23, 24, i32::MAX] {
                match qmv_batch_layout(rows, grouped, wide) {
                    Some((mb, groups)) => {
                        assert!((2..24).contains(&rows));
                        assert!((groups - 1) * mb < rows && groups * mb >= rows);
                        assert!(groups * mb - rows < mb);
                        for row in 0..rows {
                            assert!(row / mb < groups);
                        }
                        if matches!(rows, 2 | 4) {
                            assert_eq!(mb, 2);
                        }
                        if rows == 3 {
                            assert_eq!(
                                (mb, groups),
                                if !grouped && wide { (3, 1) } else { (1, 3) }
                            );
                        }
                    }
                    None => assert!(!(2..24).contains(&rows)),
                }
            }
        }
    }
}

#[cfg(kani)]
#[kani::proof]
fn qmv_pairs_cover_every_valid_row_with_at_most_one_padding_row() {
    let rows: i32 = kani::any();
    let grouped: bool = kani::any();
    let wide: bool = kani::any();
    match qmv_batch_layout(rows, grouped, wide) {
        Some((mb, groups)) => {
            assert!((2..24).contains(&rows));
            assert!((1..=3).contains(&mb));
            assert!((groups - 1) * mb < rows && groups * mb >= rows);
            assert!(groups * mb - rows < mb);
            assert!(groups * mb - rows <= 1);
            assert_eq!(mb == 3, rows == 3 && !grouped && wide);
            if mb == 3 {
                assert!(rows == 3 && !grouped && wide && groups == 1);
            }
            let row: i32 = kani::any();
            kani::assume(0 <= row && row < rows);
            assert!(row / mb < groups);
            kani::cover!(rows == 3 && grouped && row == 2);
            kani::cover!(mb == 3 && row == 2);
            kani::cover!(rows == 4 && !grouped && row == 3);
        }
        None => assert!(!(2..24).contains(&rows)),
    }
}

#[test]
fn older_gpus_never_select_tensor_ops() {
    for rows in [i32::MIN, 0, 1, 23, 24, 25, 256, i32::MAX] {
        assert!(!use_tensor_ops(rows, false));
        assert_eq!(use_tensor_ops(rows, true), rows >= 24);
    }
}

/// Only partial commits need history; keep the existing nonempty T=1 output.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn gdn_history_rows(time: i32) -> Option<i32> {
    match time {
        1 => Some(1),
        2..=8 => Some(time - 1),
        _ => None,
    }
}

#[test]
fn gdn_history_capacity_covers_partial_commits() {
    for time in [i32::MIN, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, i32::MAX] {
        match gdn_history_rows(time) {
            Some(rows) => {
                assert!((1..=8).contains(&time));
                assert_eq!(rows, if time == 1 { 1 } else { time - 1 });
                for retained in 1..time {
                    assert!((0..rows).contains(&(retained - 1)));
                }
            }
            None => assert!(!(1..=8).contains(&time)),
        }
    }
}

/// Reuse only a whole saved prefill boundary, never a partial recurrent state.
/// The caller separately checks resident model, draft and conversation identity.
pub fn reusable_prefix_len(saved: &[u32], next: &[u32], chunk_size: usize) -> usize {
    if chunk_size != 0
        && !saved.is_empty()
        && saved.len().is_multiple_of(chunk_size)
        && next.starts_with(saved)
    {
        saved.len()
    } else {
        0
    }
}

/// Prefill slice width whose shapes define the Qwen numeric contract.
pub const QWEN_PREFILL_SLICE: usize = 256;
/// Default number of full slices whose MoE rows are batched together
/// (bit-identical to per-slice prefill; `MLXL3_Q36_MOE_GROUP=1` restores it).
pub const Q36_MOE_GROUP_DEFAULT: usize = 8;
/// Largest accepted MoE group, in slices.
pub const Q36_MOE_GROUP_MAX: usize = 8;

/// Strict `MLXL3_Q36_MOE_GROUP` parser: `1` keeps one MoE call per slice.
pub fn q36_moe_group_setting(value: Option<&str>) -> Option<usize> {
    match value {
        None => Some(Q36_MOE_GROUP_DEFAULT),
        Some(text) => match text.as_bytes() {
            [digit @ b'1'..=b'9'] if usize::from(digit - b'0') <= Q36_MOE_GROUP_MAX => {
                Some(usize::from(digit - b'0'))
            }
            _ => None,
        },
    }
}

/// Keep the published warm-up sequence whenever its IDs fit the checkpoint.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn inkling_warmup_token(index: u8, vocab: std::num::NonZeroU32) -> u32 {
    (1000 + 37 * u32::from(index)) % vocab
}

#[test]
fn inkling_warmup_stays_in_the_unpadded_vocabulary() {
    for size in [1, 2, 96, 128, 1000, 3627, 3628, 200_058, u32::MAX] {
        let vocab = std::num::NonZeroU32::new(size).unwrap();
        for index in 0..72 {
            let id = inkling_warmup_token(index, vocab);
            let original = 1000 + 37 * u32::from(index);
            assert!(id < size);
            if original < size {
                assert_eq!(id, original);
            }
        }
    }
}

#[cfg(kani)]
#[kani::proof]
fn inkling_warmup_ids_fit_all_nonempty_vocabularies() {
    let index = kani::any::<u8>();
    let size = kani::any::<u32>();
    if let Some(vocab) = std::num::NonZeroU32::new(size) {
        let id = inkling_warmup_token(index, vocab);
        let original = 1000 + 37 * u32::from(index);
        assert!(id < size);
        assert!(original >= size || id == original);
        kani::cover!(size == 1 && id == 0);
        kani::cover!(size == 96 && index == 71 && id < original);
        kani::cover!(size == 200_058 && index == 71 && id == original);
    }
}

/// Prefill chunk width whose shapes define the Inkling 2 numeric contract.
pub const INKLING_PREFILL_SLICE: usize = 128;
/// Default number of whole Inkling prefill chunks whose expert rows are batched
/// together (SPEED-2026-11-25-INK2M-PREFILL-G: bit-identical to the per-chunk
/// prefill; `MLXL3_INKLING_MOE_GROUP=1` restores one expert call per chunk).
pub const INKLING_MOE_GROUP_DEFAULT: usize = 8;
/// Largest accepted Inkling expert group, in chunks.
pub const INKLING_MOE_GROUP_MAX: usize = 8;

/// Strict `MLXL3_INKLING_MOE_GROUP` parser: one digit from 1 to
/// [`INKLING_MOE_GROUP_MAX`]; `1` keeps one expert call per chunk.
pub fn inkling_moe_group_setting(value: Option<&str>) -> Option<usize> {
    match value {
        None => Some(INKLING_MOE_GROUP_DEFAULT),
        Some(text) => match text.as_bytes() {
            [digit @ b'1'..=b'9'] if usize::from(digit - b'0') <= INKLING_MOE_GROUP_MAX => {
                Some(usize::from(digit - b'0'))
            }
            _ => None,
        },
    }
}

#[cfg(test)]
#[test]
fn inkling_moe_group_setting_and_spans() {
    assert_eq!(
        inkling_moe_group_setting(None),
        Some(INKLING_MOE_GROUP_DEFAULT)
    );
    for group in 1..=INKLING_MOE_GROUP_MAX {
        assert_eq!(
            inkling_moe_group_setting(Some(&group.to_string())),
            Some(group)
        );
    }
    for text in ["", "0", "9", "01", " 2", "2 ", "true", "-1", "10"] {
        assert_eq!(inkling_moe_group_setting(Some(text)), None, "{text:?}");
    }
    // The Inkling prefill never joins a tail to a group: every span is either
    // 1..=group whole chunks or the final partial chunk alone, so the prompt
    // cache boundary `len / 128 * 128` always ends a span and group 1 is the
    // per-chunk prefill.
    const SLICE: usize = INKLING_PREFILL_SLICE;
    for len in 0..(SLICE * (INKLING_MOE_GROUP_MAX + 3)) {
        for group in 1..=INKLING_MOE_GROUP_MAX {
            let mut spans = Vec::new();
            let mut start = 0;
            while let Some(end) = prefill_span_end_merged(start, len, SLICE, group, 0) {
                spans.push((start, end));
                start = end;
            }
            assert_eq!(start, len, "spans must cover the prompt");
            let checkpoint = len / SLICE * SLICE;
            for &(start, end) in &spans {
                let width = end - start;
                assert!(start.is_multiple_of(SLICE) && width > 0);
                if width.is_multiple_of(SLICE) {
                    assert!(width / SLICE <= group && end <= checkpoint);
                } else {
                    assert!(width < SLICE && start == checkpoint && end == len);
                }
            }
            if checkpoint > 0 {
                assert!(spans.iter().any(|&(_, end)| end == checkpoint));
            }
            if group == 1 {
                let chunks = (0..len)
                    .step_by(SLICE)
                    .map(|start| (start, (start + SLICE).min(len)))
                    .collect::<Vec<_>>();
                assert_eq!(spans, chunks, "group 1 must equal chunks(128)");
            }
        }
    }
}

/// Smallest tail whose MoE may join the preceding group: shorter tails use
/// the small-batch expert kernels on their own.
pub const Q36_MOE_TAIL_MIN: usize = 64;

/// [`prefill_span_end`] whose last group also takes a tail of at least
/// `min_tail` tokens; `group == 1` keeps every per-slice boundary.
pub fn prefill_span_end_merged(
    start: usize,
    len: usize,
    slice: usize,
    group: usize,
    min_tail: usize,
) -> Option<usize> {
    let end = prefill_span_end(start, len, slice, group)?;
    let tail = len - end;
    if group > 1 && min_tail > 0 && end - start >= slice && tail >= min_tail && tail < slice {
        Some(len)
    } else {
        Some(end)
    }
}

/// End of the next prefill span starting at `start`.
///
/// A span is either up to `group` complete slices or the final partial
/// slice alone, so every span boundary of `group == 1` is kept and the
/// whole-slice checkpoint `len / slice * slice` is always a span end.
pub fn prefill_span_end(start: usize, len: usize, slice: usize, group: usize) -> Option<usize> {
    if slice == 0 || group == 0 || start >= len {
        return None;
    }
    let remaining = len - start;
    let full = remaining / slice;
    if full == 0 {
        return Some(len);
    }
    start.checked_add(full.min(group).checked_mul(slice)?)
}

#[cfg(test)]
#[test]
fn prefill_spans_group_full_slices_and_keep_tail_and_checkpoint() {
    let spans = |len: usize, group: usize| {
        let mut out = Vec::new();
        let mut start = 0;
        while let Some(end) = prefill_span_end(start, len, 256, group) {
            out.push((start, end));
            start = end;
        }
        out
    };
    assert_eq!(spans(0, 4), []);
    assert_eq!(spans(73, 4), [(0, 73)]);
    assert_eq!(spans(1097, 4), [(0, 1024), (1024, 1097)]);
    assert_eq!(spans(1280, 4), [(0, 1024), (1024, 1280)]);
    assert_eq!(spans(2121, 4), [(0, 1024), (1024, 2048), (2048, 2121)]);
    assert_eq!(spans(1097, 3), [(0, 768), (768, 1024), (1024, 1097)]);
    for len in 0..3000 {
        let chunks = (0..len)
            .step_by(256)
            .map(|start| (start, (start + 256).min(len)))
            .collect::<Vec<_>>();
        assert_eq!(spans(len, 1), chunks, "group 1 must equal chunks(256)");
        for group in 1..=Q36_MOE_GROUP_MAX {
            let ends = spans(len, group)
                .into_iter()
                .map(|(_, end)| end)
                .collect::<Vec<_>>();
            if len >= 256 {
                assert!(
                    ends.contains(&(len / 256 * 256)),
                    "checkpoint missing at {len}/{group}"
                );
            }
        }
    }
    let merged = |len: usize, group: usize| {
        let mut out = Vec::new();
        let mut start = 0;
        while let Some(end) = prefill_span_end_merged(start, len, 256, group, Q36_MOE_TAIL_MIN) {
            out.push((start, end));
            start = end;
        }
        out
    };
    assert_eq!(merged(1097, 4), [(0, 1097)]);
    assert_eq!(merged(1087, 4), [(0, 1024), (1024, 1087)]);
    assert_eq!(merged(2121, 4), [(0, 1024), (1024, 2121)]);
    assert_eq!(merged(320, 2), [(0, 320)]);
    assert_eq!(merged(73, 4), [(0, 73)]);
    for len in 0..3000 {
        assert_eq!(merged(len, 1), spans(len, 1), "group 1 keeps chunks");
        for group in 2..=Q36_MOE_GROUP_MAX {
            let spans = merged(len, group);
            assert_eq!(spans.last().map(|s| s.1), (len > 0).then_some(len));
            for (start, end) in spans {
                let (full, tail) = ((end - start) / 256, (end - start) % 256);
                assert!(start % 256 == 0 && full <= group);
                assert!(full == 0 || tail == 0 || (tail >= Q36_MOE_TAIL_MIN && end == len));
            }
        }
    }
    assert_eq!(prefill_span_end(0, 10, 0, 1), None);
    assert_eq!(prefill_span_end(0, 10, 256, 0), None);
    assert_eq!(
        prefill_span_end(usize::MAX - 1, usize::MAX, 1, 4),
        Some(usize::MAX)
    );
    assert_eq!(q36_moe_group_setting(None), Some(Q36_MOE_GROUP_DEFAULT));
    for (text, value) in [
        ("1", Some(1)),
        ("2", Some(2)),
        ("4", Some(4)),
        ("8", Some(8)),
    ] {
        assert_eq!(q36_moe_group_setting(Some(text)), value);
    }
    for text in ["", "0", "9", "01", " 2", "2 ", "true", "-1", "10"] {
        assert_eq!(q36_moe_group_setting(Some(text)), None, "{text:?}");
    }
}

#[cfg(kani)]
#[kani::proof]
fn prefill_span_end_bounds_alignment_and_checkpoint() {
    // Bounded so that CBMC finishes: positions are 16-bit, the slice comes from
    // a fixed set (zero, degenerate, odd and the production 256) and the group
    // is at most 16 (production uses 1..=8). Overflow of the checked arithmetic
    // is covered by the unit test with `usize::MAX`.
    let start = usize::from(kani::any::<u16>());
    let len = usize::from(kani::any::<u16>());
    let slice = [0, 1, 3, 256][kani::any_where(|choice: &usize| *choice < 4)];
    let group = kani::any_where(|group: &usize| *group <= 16);
    match prefill_span_end(start, len, slice, group) {
        // The span never exceeds `len`, so checked arithmetic cannot fail.
        None => assert!(slice == 0 || group == 0 || start >= len),
        Some(end) => {
            assert!(slice > 0 && group > 0 && start < end && end <= len);
            let width = end - start;
            let checkpoint = len / slice * slice;
            if len - start < slice {
                kani::cover!(true, "tail span");
                assert!(end == len);
            } else {
                assert!(width % slice == 0 && width / slice <= group && width / slice >= 1);
            }
            if group == 1 {
                assert!(end == start + slice.min(len - start));
            }
            if start % slice == 0 {
                assert!(end <= checkpoint || (start == checkpoint && end == len));
                assert!(end % slice == 0 || end == len);
            }
            kani::cover!(width == group * slice && group == 4, "full group");
        }
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(3)]
fn q36_moe_group_setting_accepts_only_one_to_eight() {
    let bytes: [u8; 2] = kani::any();
    let len: usize = kani::any();
    kani::assume(len <= 2);
    let Ok(text) = std::str::from_utf8(&bytes[..len]) else {
        return;
    };
    let parsed = q36_moe_group_setting(Some(text));
    match parsed {
        Some(value) => {
            assert!((1..=Q36_MOE_GROUP_MAX).contains(&value));
            assert!(text.len() == 1 && text.as_bytes()[0] == b'0' + value as u8);
        }
        None => assert!(!(text.len() == 1 && (b'1'..=b'8').contains(&text.as_bytes()[0]))),
    }
    kani::cover!(parsed == Some(8));
    kani::cover!(parsed.is_none() && len == 1);
}

pub(crate) fn tensor_bytes(shape: &[usize], item_size: u64) -> Option<u64> {
    shape
        .iter()
        .try_fold(item_size, |bytes, &dim| bytes.checked_mul(dim as u64))
}

#[cfg(any(feature = "mlx", kani))]
pub(crate) fn array_bytes(shape: &[i32], item_size: usize) -> Option<usize> {
    shape.iter().try_fold(item_size, |bytes, &dim| {
        bytes.checked_mul(usize::try_from(dim).ok()?)
    })
}

pub(crate) fn valid_data_range(start: u64, end: u64, payload: u64, bytes: u64) -> bool {
    end >= start && end <= payload && end - start == bytes
}

pub(crate) fn absolute_data_range(payload: u64, [start, end]: [u64; 2]) -> Option<[u64; 2]> {
    if start > end {
        return None;
    }
    Some([payload.checked_add(start)?, payload.checked_add(end)?])
}

#[cfg(kani)]
#[kani::proof]
fn tensor_source_interval_is_ordered_and_cannot_wrap() {
    let payload: u64 = kani::any();
    let start: u64 = kani::any();
    let end: u64 = kani::any();
    let result = absolute_data_range(payload, [start, end]);
    assert_eq!(
        result.is_some(),
        start <= end && u128::from(payload) + u128::from(end) <= u128::from(u64::MAX)
    );
    if let Some([first, last]) = result {
        assert!(first <= last && first >= payload);
        assert_eq!(u128::from(first), u128::from(payload) + u128::from(start));
        assert_eq!(u128::from(last), u128::from(payload) + u128::from(end));
        kani::cover!(first == u64::MAX && last == u64::MAX);
        kani::cover!(first == last && first == 0);
    }
    kani::cover!(start > end && result.is_none());
    kani::cover!(payload == u64::MAX && end == 1 && result.is_none());
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), kani))]
pub(crate) fn packed_words(states: usize, k: usize) -> Option<usize> {
    ((1..=8).contains(&k) && states.is_multiple_of(256))
        .then(|| states.checked_div(256)?.checked_mul(16)?.checked_mul(k))?
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), kani))]
pub(crate) fn decoded_states(words: usize, k: usize) -> Option<usize> {
    ((1..=8).contains(&k) && words.is_multiple_of(16 * k))
        .then(|| words.checked_div(16 * k)?.checked_mul(256))?
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), kani))]
pub(crate) fn qmv_words(rows: usize, cols: usize, k: usize) -> Option<usize> {
    (rows > 0
        && cols > 0
        && rows.is_multiple_of(16)
        && cols.is_multiple_of(16)
        && (1..=8).contains(&k))
    .then(|| {
        rows.checked_div(16)?
            .checked_mul(cols.checked_div(16)?)?
            .checked_mul(16)?
            .checked_mul(k)
    })?
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn compatible_flash_expert(gate: [u32; 2], up: [u32; 2], down: [u32; 2]) -> bool {
    gate == up && down == [gate[1], gate[0]]
}

#[test]
fn flash_expert_rejects_each_incompatible_weight_axis() {
    assert!(compatible_flash_expert(
        [2560, 640],
        [2560, 640],
        [640, 2560]
    ));
    for (up, down) in [
        ([640, 640], [640, 2560]),
        ([2560, 128], [640, 2560]),
        ([2560, 640], [128, 2560]),
        ([2560, 640], [640, 128]),
    ] {
        assert!(!compatible_flash_expert([2560, 640], up, down));
    }
}

#[cfg(kani)]
#[kani::proof]
fn flash_expert_submissions_share_intermediate_extents() {
    let gate: [u32; 2] = kani::any();
    let up: [u32; 2] = kani::any();
    let down: [u32; 2] = kani::any();
    let batch: u32 = kani::any();
    if compatible_flash_expert(gate, up, down) {
        let ge = projection_extents(batch, gate[0], gate[1], 1);
        let ue = projection_extents(batch, up[0], up[1], 1);
        let de = projection_extents(batch, down[0], down[1], 1);
        assert_eq!(ge, ue);
        if let (Some([inputs, _, g]), Some([d, _, outputs])) = (ge, de) {
            assert_eq!(g, d);
            assert_eq!(inputs, outputs);
            kani::cover!(batch == 3 && gate == [2560, 640]);
        }
    } else {
        kani::cover!(gate == up && down[0] != gate[1]);
    }
}

/// K=7 and the four-stream draft keep their dedicated kernel thread counts.
#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn projection_threads(k: u32, mtp: bool, groups: u32) -> Option<u32> {
    if !(1..=8).contains(&k) || !matches!(groups, 4 | 8) || (mtp && k == 7) {
        return None;
    }
    Some(if mtp {
        64
    } else if k == 7 {
        128
    } else {
        groups * 32
    })
}

#[test]
fn native_projection_keeps_k7_and_draft_threads_distinct() {
    for groups in [4, 8] {
        assert_eq!(projection_threads(7, false, groups), Some(128));
        assert_eq!(projection_threads(2, true, groups), Some(64));
        assert_eq!(projection_threads(2, false, groups), Some(groups * 32));
    }
    for args in [(0, false, 4), (9, false, 4), (2, false, 3), (7, true, 4)] {
        assert_eq!(projection_threads(args.0, args.1, args.2), None);
    }
}

#[cfg(kani)]
#[kani::proof]
fn native_projection_thread_count_matches_its_fixed_kernel() {
    let k: u32 = kani::any();
    let mtp: bool = kani::any();
    let groups: u32 = kani::any();
    let threads = projection_threads(k, mtp, groups);
    assert_eq!(
        threads.is_some(),
        (1..=8).contains(&k) && matches!(groups, 4 | 8) && !(mtp && k == 7)
    );
    if let Some(n) = threads {
        assert_eq!(
            n,
            if mtp {
                64
            } else if k == 7 {
                128
            } else {
                groups * 32
            }
        );
        kani::cover!(k == 7 && groups == 8);
        kani::cover!(mtp && k == 2);
        kani::cover!(!mtp && k == 2 && groups == 8);
    }
}

/// The existing dense/MoE decoder balances a power-of-two split against its output tile count.
#[cfg(any(
    feature = "mlx",
    all(target_os = "macos", feature = "direct-metal"),
    test,
    kani
))]
pub(crate) fn exl3_projection_splits(input: u32, output: u32) -> Option<u32> {
    if input == 0 || output == 0 || !input.is_multiple_of(128) || !output.is_multiple_of(128) {
        return None;
    }
    let input_tiles = input / 16;
    let output_tiles = output / 16;
    let target = if output_tiles <= 64 {
        (output_tiles / 2).max(32)
    } else {
        output_tiles.clamp(32, 256)
    };
    let mut splits = 1;
    while input_tiles / splits / 2 >= target {
        splits *= 2;
    }
    Some(splits)
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn exl3_projection_extents(
    batch: u32,
    input: u32,
    output: u32,
    splits: u32,
) -> Option<[u32; 3]> {
    exl3_projection_splits(input, output)?;
    if batch == 0 || splits == 0 || !splits.is_power_of_two() || splits > input / 128 {
        return None;
    }
    let count = batch.checked_mul(output)?;
    Some([batch.checked_mul(input)?, count.checked_mul(splits)?, count])
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(32)]
fn native_projection_plan_has_bounded_power_of_two_splits_and_extents() {
    let input: u32 = kani::any();
    let output: u32 = kani::any();
    let batch: u32 = kani::any();
    if let Some(splits) = exl3_projection_splits(input, output) {
        assert!(splits.is_power_of_two() && splits <= input / 128);
        let expected = u128::from(batch) * u128::from(output) * u128::from(splits);
        let extent = exl3_projection_extents(batch, input, output, splits);
        assert_eq!(
            extent.is_some(),
            batch > 0
                && u64::from(batch) * u64::from(input) <= u64::from(u32::MAX)
                && expected <= u128::from(u32::MAX)
        );
        if let Some([inputs, partials, outputs]) = extent {
            assert_eq!(u64::from(inputs), u64::from(batch) * u64::from(input));
            assert_eq!(u128::from(partials), expected);
            assert_eq!(u64::from(outputs), u64::from(batch) * u64::from(output));
        }
        kani::cover!(splits == 4 && batch == 1 && extent.is_some());
        kani::cover!(splits == 1 && batch == 3 && extent.is_some());
    }
}

#[test]
fn native_projection_plan_matches_wide_integer_balance() {
    for input in [128u32, 512, 2048, 5120, 17408, 32768] {
        for output in [128u32, 512, 2048, 8192, 248320] {
            let target = if output / 16 <= 64 {
                (output / 32).max(32)
            } else {
                (output / 16).clamp(32, 256)
            };
            let candidates: Vec<_> = (0..26)
                .map(|p| 1u32 << p)
                .filter(|s| u64::from(input) / (16 * u64::from(*s)) >= u64::from(target))
                .collect();
            assert_eq!(
                exl3_projection_splits(input, output),
                Some(candidates.last().copied().unwrap_or(1))
            );
        }
    }
    assert_eq!(exl3_projection_splits(2048, 512), Some(4));
    assert_eq!(exl3_projection_extents(u32::MAX, 2048, 512, 4), None);
    for dims in [(0, 128), (128, 0), (127, 128), (128, 129)] {
        assert_eq!(exl3_projection_splits(dims.0, dims.1), None);
    }
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn projection_extents(
    batch: u32,
    input: u32,
    output: u32,
    splits: u32,
) -> Option<[u32; 3]> {
    if batch == 0
        || !(1..=i32::MAX as u32).contains(&input)
        || !(1..=i32::MAX as u32).contains(&output)
        || !input.is_multiple_of(128)
        || !output.is_multiple_of(128)
        || !matches!(splits, 1 | 2)
    {
        return None;
    }
    let outputs = batch.checked_mul(output)?;
    Some([
        batch.checked_mul(input)?,
        outputs.checked_mul(splits)?,
        outputs,
    ])
}

#[test]
fn projection_refuses_partial_rows_unqualified_splits_and_overflow() {
    for (batch, input, output, splits) in [
        (0, 128, 128, 1),
        (1, 128, 0, 1),
        (1, 127, 128, 1),
        (1, 128, 129, 1),
        (1, 128, 128, 4),
        (u32::MAX, 128, 128, 1),
        (1, 1 << 31, 128, 1),
        (2, 128, 1 << 30, 2),
    ] {
        assert_eq!(projection_extents(batch, input, output, splits), None);
    }
    assert_eq!(
        projection_extents(3, 4096, 640, 2),
        Some([12288, 3840, 1920])
    );
}

#[cfg(kani)]
#[kani::proof]
fn projection_offsets_fit_submitted_extents() {
    let batch: u32 = kani::any();
    let input: u32 = kani::any();
    let output: u32 = kani::any();
    let splits: u32 = kani::any();
    if let Some([x, partial, y]) = projection_extents(batch, input, output, splits) {
        assert!(batch > 0 && input > 0 && output > 0 && matches!(splits, 1 | 2));
        assert_eq!(u64::from(x), u64::from(batch) * u64::from(input));
        assert_eq!(u64::from(y), u64::from(batch) * u64::from(output));
        assert_eq!(u64::from(partial), u64::from(y) * u64::from(splits));
        assert_eq!(x % 128, 0);
        assert_eq!(y % 128, 0);
        kani::cover!(batch == 3 && input == 4096 && output == 640 && splits == 2);
        kani::cover!(batch == 1 && input == 128 && output == 128 && splits == 1);
    }
}

/// Number of complete H128 blocks in a contiguous FP16 activation matrix.
#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn prepare128_blocks(elements: usize, width: usize, scales: usize) -> Option<u32> {
    let width = u32::try_from(width).ok()?;
    let elements = u32::try_from(elements).ok()?;
    let blocks = elements / 128;
    if width == 0
        || !width.is_multiple_of(128)
        || !elements.is_multiple_of(128)
        || !blocks.is_multiple_of(width / 128)
        || (scales != width as usize && scales != elements as usize)
    {
        return None;
    }
    Some(blocks)
}

#[test]
fn prepare128_checks_row_and_scale_extents_before_upload() {
    assert_eq!(prepare128_blocks(0, 128, 0), Some(0));
    assert_eq!(prepare128_blocks(1920, 640, 640), Some(15));
    assert_eq!(prepare128_blocks(1920, 640, 1920), Some(15));
    for width in [1, 127, 128, 256, 384, 640, 1280, 2560] {
        for elements in 0usize..=4096 {
            for scales in [0, width, elements, elements + 1] {
                let expected = (width % 128 == 0
                    && elements.is_multiple_of(width)
                    && (scales == width || scales == elements))
                    .then_some((elements / 128) as u32);
                assert_eq!(prepare128_blocks(elements, width, scales), expected);
            }
        }
    }
    let largest = u32::MAX as usize & !127;
    assert_eq!(
        prepare128_blocks(largest, 128, 128),
        Some((largest / 128) as u32)
    );
    for (elements, width, scales) in [
        (0, 0, 0),
        (128, 127, 127),
        (641, 640, 640),
        (640, 640, 639),
        (usize::MAX, 128, 128),
        (0, usize::MAX, 0),
    ] {
        assert_eq!(prepare128_blocks(elements, width, scales), None);
    }
}

#[cfg(kani)]
#[kani::proof]
fn prepare128_validates_block_and_scale_indices() {
    let n: usize = kani::any();
    let w: usize = kani::any();
    let s: usize = kani::any();
    let index: u32 = kani::any();
    let grid = prepare128_blocks(n, w, s);
    if let Some(groups) = grid {
        assert!(w > 0 && w <= u32::MAX as usize && w % 128 == 0);
        assert!(n <= u32::MAX as usize);
        assert_eq!(groups as usize * 128, n);
        if (index as usize) < n {
            assert!(index / 128 < groups);
            assert!(s == n || s == w);
            assert!(s > 0 && s <= u32::MAX as usize);
        }
    }
    kani::cover!(n == 0 && w == 128 && s == 0 && grid == Some(0));
    kani::cover!(w == 640 && n == 1920 && s == w && grid == Some(15));
    kani::cover!(w == 640 && n == 1920 && s == n && grid == Some(15));
    kani::cover!(grid.is_none());
}

#[cfg(kani)]
mod verification {
    use super::*;

    #[kani::proof]
    fn tensor_dispatch_requires_hardware_and_valid_batch() {
        let rows: i32 = kani::any();
        let capable: bool = kani::any();
        let selected = use_tensor_ops(rows, capable);
        assert!(!selected || (capable && rows >= 24));
        assert_eq!(selected, capable && rows >= 24);
        kani::cover!(rows == 24 && selected);
        kani::cover!(rows > 24 && !capable && !selected);
    }

    #[kani::proof]
    fn gdn_tape_prefix_covers_all_valid_commits() {
        let time: i32 = kani::any();
        let retained: i32 = kani::any();
        let result = gdn_tape_prefix(time, retained);
        assert_eq!(
            result.is_some(),
            time >= 1 && time <= 8 && retained >= 1 && retained <= time
        );
        if let Some(count) = result {
            assert_eq!(count, retained);
            assert!(count <= 8);
            kani::cover!(time == 8 && count == 7);
            kani::cover!(time == 8 && count == 8);
            kani::cover!(time == 1 && count == 1);
        } else {
            kani::cover!(time == i32::MAX);
            kani::cover!(retained == i32::MIN);
        }
    }

    #[kani::proof]
    fn mtp_cache_append_cannot_wrap_or_accept_empty_rows() {
        let offset: i32 = kani::any();
        let rows: i32 = kani::any();
        let end = mtp_cache_end(offset, rows);
        let wide = i64::from(offset) + i64::from(rows);
        assert_eq!(
            end.is_some(),
            offset >= 0 && rows > 0 && wide <= i64::from(i32::MAX)
        );
        if let Some(end) = end {
            assert_eq!(i64::from(end), wide);
            assert!(end > offset);
            kani::cover!(offset == 0 && rows == 1);
            kani::cover!(end == i32::MAX);
        } else {
            kani::cover!(rows == 0);
            kani::cover!(offset == i32::MAX && rows == 1);
        }
    }

    #[kani::proof]
    fn gdn_history_capacity_is_exact_and_covers_partial_commits() {
        let time: i32 = kani::any();
        let retained: i32 = kani::any();
        match gdn_history_rows(time) {
            Some(rows) => {
                assert!(time >= 1 && time <= 8);
                assert!(rows >= 1 && rows <= 7);
                assert_eq!(rows, if time == 1 { 1 } else { time - 1 });
                if retained > 0 && retained < time {
                    assert!(retained - 1 >= 0 && retained - 1 < rows);
                    kani::cover!(retained == 1);
                    kani::cover!(retained == time - 1 && time == 8);
                }
                kani::cover!(time == 1);
            }
            None => {
                assert!(time < 1 || time > 8);
                kani::cover!(time == i32::MIN);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(34)] // starts_with uses memcmp over up to 8 * 4 bytes.
    fn cached_prefix_requires_exact_ids_and_chunk_boundary() {
        let saved: [u32; 8] = kani::any();
        let next: [u32; 8] = kani::any();
        let saved_len: u8 = kani::any();
        let next_len: u8 = kani::any();
        let chunk: u8 = kani::any();
        kani::assume(saved_len <= 8 && next_len <= 8);
        let a = &saved[..usize::from(saved_len)];
        let b = &next[..usize::from(next_len)];
        let actual = reusable_prefix_len(a, b, usize::from(chunk));
        let mut matches = saved_len > 0 && saved_len <= next_len && chunk > 0;
        if chunk > 0 {
            matches &= saved_len % chunk == 0;
        }
        for index in 0..usize::from(saved_len.min(next_len)) {
            matches &= saved[index] == next[index];
        }
        assert_eq!(actual, if matches { usize::from(saved_len) } else { 0 });
        assert!(actual <= b.len());
        kani::cover!(actual > 0 && actual < b.len());
        kani::cover!(actual > 0 && actual == b.len());
        kani::cover!(actual == 0 && chunk == 0);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn tensor_bytes_matches_wide_arithmetic_for_four_dimensions() {
        let dims: [u8; 4] = kani::any();
        let selector: u8 = kani::any();
        kani::assume(selector < 4);
        let item_size = [1u64, 2, 4, 8][selector as usize];
        let shape = dims.map(usize::from);
        let wide = shape
            .iter()
            .fold(item_size as u128, |n, &dim| n * dim as u128);
        let actual = tensor_bytes(&shape, item_size);
        assert_eq!(actual.map(u128::from), Some(wide));
        assert!(tensor_bytes(&[usize::MAX, 2], 1).is_none());
        kani::cover!(actual.is_some());
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn array_bytes_rejects_negative_and_overflowing_dimensions() {
        let dims: [i8; 4] = kani::any();
        let selector: u8 = kani::any();
        kani::assume(selector < 4);
        let item_size = [1usize, 2, 4, 8][selector as usize];
        let shape = dims.map(i32::from);
        let actual = array_bytes(&shape, item_size);
        let nonnegative = dims.iter().all(|&dim| dim >= 0);
        let wide = dims.iter().fold(item_size as u128, |n, &dim| {
            n * u128::from(dim.max(0) as u8)
        });
        assert_eq!(actual.is_some(), nonnegative);
        if let Some(actual) = actual {
            assert_eq!(actual as u128, wide);
        }
        kani::cover!(actual.is_none());
    }

    #[kani::proof]
    fn accepted_data_ranges_are_exact_and_in_bounds() {
        let start: u64 = kani::any();
        let end: u64 = kani::any();
        let payload: u64 = kani::any();
        let bytes: u64 = kani::any();
        if valid_data_range(start, end, payload, bytes) {
            assert!(start <= end);
            assert!(end <= payload);
            assert_eq!(u128::from(end) - u128::from(start), u128::from(bytes));
        }
        kani::cover!(valid_data_range(0, 0, payload, 0));
        kani::cover!(!valid_data_range(start, end, payload, bytes));
    }

    #[kani::proof]
    fn exl3_pack_and_decode_shapes_are_inverse_for_u32_sized_tiles() {
        let tiles: u16 = kani::any();
        let k: u8 = kani::any();
        kani::assume((1..=8).contains(&k));
        let states = usize::from(tiles) * 256;
        let words = packed_words(states, usize::from(k)).unwrap();
        assert_eq!(words, usize::from(tiles) * 16 * usize::from(k));
        assert_eq!(decoded_states(words, usize::from(k)), Some(states));
        kani::cover!(k == 1);
        kani::cover!(k == 8);
    }

    #[kani::proof]
    fn qmv_shape_matches_wide_arithmetic() {
        let row_tiles: u8 = kani::any();
        let col_tiles: u8 = kani::any();
        let k: u8 = kani::any();
        kani::assume(row_tiles > 0 && col_tiles > 0 && (1..=8).contains(&k));
        let rows = usize::from(row_tiles) * 16;
        let cols = usize::from(col_tiles) * 16;
        let expected = u128::from(row_tiles) * u128::from(col_tiles) * 16 * u128::from(k);
        let actual = qmv_words(rows, cols, usize::from(k));
        assert_eq!(actual.map(|n| n as u128), Some(expected));
        kani::cover!(k == 1);
        kani::cover!(k == 8);
    }
}
/// Valid accepted prefix of a bounded GDN verification transaction.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn gdn_tape_prefix(time: i32, retained: i32) -> Option<i32> {
    ((1..=8).contains(&time) && retained > 0 && retained <= time).then_some(retained)
}

#[test]
fn gdn_tape_requires_a_valid_commit() {
    for time in 1..=8 {
        for retained in 1..=time {
            assert_eq!(gdn_tape_prefix(time, retained), Some(retained));
        }
    }
    for (time, retained) in [(0, 0), (9, 1), (2, 0), (3, 4), (8, -1), (i32::MAX, 1)] {
        assert_eq!(gdn_tape_prefix(time, retained), None);
    }
}

/// A positive append must fit the signed MLX/RoPE cache position.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn mtp_cache_end(offset: i32, rows: i32) -> Option<i32> {
    if offset < 0 || rows <= 0 {
        return None;
    }
    offset.checked_add(rows)
}

#[test]
fn mtp_cache_append_checks_empty_negative_and_overflowing_positions() {
    for (offset, rows, expected) in [
        (0, 1, Some(1)),
        (255, 1, Some(256)),
        (256, 255, Some(511)),
        (i32::MAX - 1, 1, Some(i32::MAX)),
        (i32::MAX, 1, None),
        (0, 0, None),
        (0, -1, None),
        (-1, 1, None),
        (i32::MIN, i32::MAX, None),
    ] {
        assert_eq!(mtp_cache_end(offset, rows), expected);
    }
}
/// Keep small allocator working sets warm; reclaim large unused buffers at idle.
#[cfg(any(feature = "mlx", kani, test))]
pub(crate) fn release_idle_cache(cache_bytes: u64, memory_saver: bool) -> bool {
    cache_bytes > if memory_saver { 0 } else { 512 * 1024 * 1024 }
}

#[cfg(kani)]
#[kani::proof]
fn idle_cache_release_preserves_small_working_sets() {
    let bytes: u64 = kani::any();
    let release = release_idle_cache(bytes, false);
    if release {
        assert!(bytes > 536_870_912);
    } else {
        assert!(bytes <= 536_870_912);
    }
    kani::cover!(release && bytes == u64::MAX);
    kani::cover!(!release && bytes == 536_870_912);
    kani::cover!(release && bytes == 536_870_913);
    kani::cover!(!release && bytes == 0);
}

#[cfg(test)]
#[test]
fn idle_cache_policy_boundaries() {
    for (bytes, normal, saver) in [
        (0, false, false),
        (1, false, true),
        (536_870_912, false, true),
        (536_870_913, true, true),
        (u64::MAX, true, true),
    ] {
        assert_eq!(release_idle_cache(bytes, false), normal);
        assert_eq!(release_idle_cache(bytes, true), saver);
    }
}

#[cfg(kani)]
#[kani::proof]
fn memory_saver_releases_every_unused_buffer() {
    let bytes: u64 = kani::any();
    let saver: bool = kani::any();
    let release = release_idle_cache(bytes, saver);
    assert_eq!(
        release,
        if saver {
            bytes != 0
        } else {
            bytes > 536_870_912
        }
    );
    kani::cover!(saver && bytes == 0 && !release);
    kani::cover!(saver && bytes == 1 && release);
    kani::cover!(!saver && bytes == 536_870_912 && !release);
    kani::cover!(saver && bytes == u64::MAX && release);
}

/// Logical F16 states retained by batch-one LFM2, excluding backing storage,
/// allocator caches and temporary activations. Signed totals match Swift Int.
#[cfg(any(feature = "mlx", test, kani))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LfmContextMemory {
    fixed_bytes: i64,
    bytes_per_token: i64,
}

#[cfg(any(feature = "mlx", test, kani))]
impl LfmContextMemory {
    pub(crate) fn attention(self, kv_heads: i32, head_dim: i32) -> Option<Self> {
        if kv_heads <= 0 || head_dim <= 0 {
            return None;
        }
        // Two F16 tensors, each [1, kv_heads, tokens, head_dim].
        let bytes = i64::from(kv_heads)
            .checked_mul(i64::from(head_dim))?
            .checked_mul(4)?;
        Some(Self {
            bytes_per_token: self.bytes_per_token.checked_add(bytes)?,
            ..self
        })
    }

    pub(crate) fn convolution(self, length: i32, dim: i32) -> Option<Self> {
        if length <= 0 || dim <= 0 {
            return None;
        }
        // A F16 history view [1, length - 1, dim].
        let bytes = i64::from(length - 1)
            .checked_mul(i64::from(dim))?
            .checked_mul(2)?;
        Some(Self {
            fixed_bytes: self.fixed_bytes.checked_add(bytes)?,
            ..self
        })
    }

    #[cfg(any(feature = "mlx", test))]
    pub(crate) fn into_json(self) -> serde_json::Value {
        serde_json::json!({
            "fixed_bytes": self.fixed_bytes,
            "draft_bytes_per_token": null,
            "layers": [{"bytes_per_token": self.bytes_per_token, "step": 1, "max_tokens": null}]
        })
    }
}

#[test]
fn lfm_context_memory_matches_independent_tensor_shapes() {
    // LFM2.5-24B-A2B: ten attention and thirty convolution layers.
    let mut profile = LfmContextMemory::default();
    for layer in 0..40 {
        profile = if layer % 4 == 3 {
            profile.attention(8, 64).unwrap()
        } else {
            profile.convolution(3, 2048).unwrap()
        };
    }
    assert_eq!(
        (profile.fixed_bytes, profile.bytes_per_token),
        (245_760, 20_480)
    );
    for tokens in [1, 2, 23, 24, 255, 256, 257, 32_768] {
        // Independent shapes include batch, both K/V tensors and F16 item size.
        let kv_shape = [10_i64, 2, 1, 8, tokens, 64, 2];
        let conv_shape = [30_i64, 1, 2, 2048, 2];
        let expected = kv_shape.iter().product::<i64>() + conv_shape.iter().product::<i64>();
        assert_eq!(
            profile.fixed_bytes + profile.bytes_per_token * tokens,
            expected
        );
    }
    let json = profile.into_json();
    assert_eq!(
        json,
        serde_json::json!({
            "fixed_bytes": 245760, "draft_bytes_per_token": null,
            "layers": [{"bytes_per_token": 20480, "step": 1, "max_tokens": null}]
        })
    );
    let wire =
        serde_json::to_vec(&serde_json::json!({"type":"ready", "context_memory":json})).unwrap();
    let decoded: serde_json::Value = serde_json::from_slice(&wire).unwrap();
    assert_eq!(
        decoded["context_memory"]["layers"][0]["bytes_per_token"],
        20480
    );
}

#[test]
fn lfm_context_memory_supports_empty_history_and_mixed_layer_geometry() {
    let empty = LfmContextMemory::default();
    assert_eq!(empty.convolution(1, 2048), Some(empty));
    let profile = empty
        .attention(1, 2)
        .unwrap()
        .attention(2, 4)
        .unwrap()
        .convolution(4, 16)
        .unwrap();
    assert_eq!((profile.fixed_bytes, profile.bytes_per_token), (96, 40));
    assert_eq!(empty.into_json()["fixed_bytes"], 0);
}

#[test]
fn lfm_context_memory_rejects_invalid_dimensions_without_changing_state() {
    let valid = LfmContextMemory::default()
        .attention(8, 64)
        .unwrap()
        .convolution(3, 2048)
        .unwrap();
    for invalid in [i32::MIN, -1, 0] {
        assert_eq!(valid.attention(invalid, 64), None);
        assert_eq!(valid.attention(8, invalid), None);
        assert_eq!(valid.convolution(invalid, 2048), None);
        assert_eq!(valid.convolution(3, invalid), None);
    }
    assert_eq!((valid.fixed_bytes, valid.bytes_per_token), (8192, 2048));
}

#[test]
fn lfm_context_memory_rejects_product_and_sum_overflow() {
    let empty = LfmContextMemory::default();
    assert_eq!(empty.attention(i32::MAX, i32::MAX), None);
    // The largest single convolution fits in i64; a second one must not wrap.
    let large = empty.convolution(i32::MAX, i32::MAX).unwrap();
    assert!(large.fixed_bytes > i64::MAX / 2);
    assert_eq!(large.convolution(i32::MAX, i32::MAX), None);
    let near_limit = LfmContextMemory {
        fixed_bytes: i64::MAX - 2,
        bytes_per_token: i64::MAX - 4,
    };
    assert_eq!(near_limit.convolution(2, 1).unwrap().fixed_bytes, i64::MAX);
    assert_eq!(near_limit.convolution(2, 2), None);
    assert_eq!(
        near_limit.attention(1, 1).unwrap().bytes_per_token,
        i64::MAX
    );
    assert_eq!(near_limit.attention(1, 2), None);
}

#[test]
fn lfm_context_memory_sampled_dimensions_match_wide_integer_oracle() {
    for first in [i32::MIN, -1, 0, 1, 2, 8, 64, 2048, i32::MAX] {
        for second in [i32::MIN, -1, 0, 1, 2, 8, 64, 2048, i32::MAX] {
            let empty = LfmContextMemory::default();
            let expected_attention = (first > 0 && second > 0)
                .then(|| i128::from(first) * i128::from(second) * 4)
                .and_then(|n| i64::try_from(n).ok());
            let expected_conv = (first > 0 && second > 0)
                .then(|| (i128::from(first) - 1) * i128::from(second) * 2)
                .and_then(|n| i64::try_from(n).ok());
            assert_eq!(
                empty.attention(first, second).map(|p| p.bytes_per_token),
                expected_attention
            );
            assert_eq!(
                empty.convolution(first, second).map(|p| p.fixed_bytes),
                expected_conv
            );
        }
    }
}

#[cfg(kani)]
#[kani::proof]
fn lfm_context_attention_matches_f16_shapes_and_rejects_overflow() {
    let total: i64 = kani::any();
    let heads: i32 = kani::any();
    kani::assume(total >= 0); // Every reachable accumulator starts at zero and only adds.
    let profile = LfmContextMemory {
        fixed_bytes: 0,
        bytes_per_token: total,
    };
    // Full i32 head count, actual LFM2.5 head dimension; no loops or stubs.
    let expected = (heads > 0).then(|| i128::from(total) + i128::from(heads) * 256);
    let expected = expected.and_then(|n| i64::try_from(n).ok());
    let actual = profile.attention(heads, 64);
    assert_eq!(actual.map(|p| p.bytes_per_token), expected);
    if let Some(result) = actual {
        assert_eq!(result.fixed_bytes, 0);
    }
    kani::cover!(heads == 8 && total == 0 && actual.is_some());
    kani::cover!(heads == 0 && actual.is_none());
    kani::cover!(heads == 1 && total == i64::MAX && actual.is_none());
}

#[cfg(kani)]
#[kani::proof]
fn lfm_context_conv_matches_f16_history_and_rejects_overflow() {
    let total: i64 = kani::any();
    let length: i32 = kani::any();
    kani::assume(total >= 0);
    let profile = LfmContextMemory {
        fixed_bytes: total,
        bytes_per_token: 0,
    };
    // Full i32 history length, actual LFM2.5 hidden dimension.
    let expected = (length > 0).then(|| i128::from(total) + (i128::from(length) - 1) * 4096);
    let expected = expected.and_then(|n| i64::try_from(n).ok());
    let actual = profile.convolution(length, 2048);
    assert_eq!(actual.map(|p| p.fixed_bytes), expected);
    if let Some(result) = actual {
        assert_eq!(result.bytes_per_token, 0);
    }
    kani::cover!(length == 3 && total == 0 && actual.is_some());
    kani::cover!(length == 1 && total == i64::MAX && actual.is_some());
    kani::cover!(length == 0 && actual.is_none());
    kani::cover!(length == 2 && total == i64::MAX && actual.is_none());
}

#[cfg(kani)]
#[kani::proof]
fn lfm_context_memory_small_dimensions_match_wide_oracle() {
    let total: i64 = kani::any();
    let first: i8 = kani::any();
    let second: i8 = kani::any();
    kani::assume(total >= 0);
    let profile = LfmContextMemory {
        fixed_bytes: total,
        bytes_per_token: total,
    };
    let positive = first > 0 && second > 0;
    let attention = positive
        .then(|| i128::from(total) + i128::from(first) * i128::from(second) * 4)
        .and_then(|n| i64::try_from(n).ok());
    let conv = positive
        .then(|| i128::from(total) + (i128::from(first) - 1) * i128::from(second) * 2)
        .and_then(|n| i64::try_from(n).ok());
    let actual_attention = profile.attention(i32::from(first), i32::from(second));
    let actual_conv = profile.convolution(i32::from(first), i32::from(second));
    assert_eq!(actual_attention.map(|p| p.bytes_per_token), attention);
    assert_eq!(actual_conv.map(|p| p.fixed_bytes), conv);
    if let Some(result) = actual_attention {
        assert_eq!(result.fixed_bytes, total);
    }
    if let Some(result) = actual_conv {
        assert_eq!(result.bytes_per_token, total);
    }
    kani::cover!(first == 1 && second == 1 && total == 0 && actual_attention.is_some());
    kani::cover!(first == 1 && second == 127 && total == i64::MAX && actual_conv.is_some());
    kani::cover!(first == 127 && second == 127 && total == i64::MAX && actual_conv.is_none());
    kani::cover!(first == i8::MIN && actual_attention.is_none() && actual_conv.is_none());
}

/// The observed terminal event, independent of token-count heuristics in clients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationStopReason {
    Eos,
    MaxTokens,
    ContextFull,
}

impl GenerationStopReason {
    pub fn from_round(eos_observed: bool, context_full: bool) -> Self {
        if eos_observed {
            Self::Eos
        } else if context_full {
            Self::ContextFull
        } else {
            Self::MaxTokens
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "eos" => Some(Self::Eos),
            "max_tokens" => Some(Self::MaxTokens),
            "context_full" => Some(Self::ContextFull),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eos => "eos",
            Self::MaxTokens => "max_tokens",
            Self::ContextFull => "context_full",
        }
    }

    pub fn openai_finish_reason(self) -> &'static str {
        match self {
            Self::Eos => "stop",
            Self::MaxTokens | Self::ContextFull => "length",
        }
    }
}

#[test]
fn generation_stop_reason_preserves_cause_and_openai_mapping() {
    use GenerationStopReason::{ContextFull, Eos, MaxTokens};
    for (eos, full, expected, finish) in [
        (true, false, Eos, "stop"),
        (true, true, Eos, "stop"),
        (false, false, MaxTokens, "length"),
        (false, true, ContextFull, "length"),
    ] {
        let reason = GenerationStopReason::from_round(eos, full);
        assert_eq!(reason, expected);
        assert_eq!(reason.openai_finish_reason(), finish);
        assert_eq!(GenerationStopReason::parse(reason.as_str()), Some(reason));
    }
    for invalid in [
        "",
        "stop",
        "length",
        "EOS",
        "max_tokens ",
        "context_full\n",
        "cancelled",
        "error",
    ] {
        assert_eq!(GenerationStopReason::parse(invalid), None);
    }
}

#[cfg(kani)]
#[kani::proof]
fn generation_stop_reason_matches_observed_terminal_event() {
    let eos: bool = kani::any();
    let full: bool = kani::any();
    let reason = GenerationStopReason::from_round(eos, full);
    assert_eq!(reason == GenerationStopReason::Eos, eos);
    assert_eq!(reason == GenerationStopReason::ContextFull, !eos && full);
    assert_eq!(reason == GenerationStopReason::MaxTokens, !eos && !full);
    kani::cover!(eos && !full);
    kani::cover!(!eos && full);
    kani::cover!(!eos && !full);
    kani::cover!(eos && full);
}

/// Enable the qualified layout by default; explicit malformed values stay off.
pub fn exl3_lane_order_enabled(value: Option<&str>) -> bool {
    value.is_none_or(|value| value == "1")
}

/// Keep persisted calibration profiles distinct for both activation layouts.
pub fn exl3_lane_order_key(enabled: bool) -> u8 {
    u8::from(enabled)
}

/// Exact inventory geometries screened in Q27-16, with stock large-M fallback.
#[cfg(any(feature = "mlx", test, kani))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn exl3_lane_order(
    rows: i32,
    input: i32,
    output: i32,
    k: usize,
    grouped: bool,
    mul1: bool,
    m5: bool,
    enabled: bool,
) -> bool {
    enabled
        && m5
        && mul1
        && matches!(rows, 1 | 2)
        && match (input, output, grouped) {
            (5120, 16384, true) => k == 2,
            (5120, 34816, true) => (1..=3).contains(&k),
            (5120, 248320, false) => k == 3,
            (5120, 1024, false) => matches!(k, 3 | 4),
            (5120, 12288, false) => matches!(k, 1 | 2),
            (5120, 10240, false) => k == 1,
            (5120, 6144, false) => k == 2,
            (6144, 5120, false) => matches!(k, 2 | 3),
            (17408, 5120, false) => (1..=3).contains(&k),
            _ => false,
        }
}

/// `MLXL3_DENSE_SHARED_VERIFY`: absent or `1` enables the shared-decode verify layouts;
/// any other value keeps the stock layouts (Q27D-2026-11-17-04).
#[cfg(any(feature = "mlx", test, kani))]
pub fn dense_shared_verify_enabled(value: Option<&str>) -> bool {
    value.is_none_or(|value| value == "1")
}

/// One decoded tile serves all three or four lane-ordered rows (MB = rows, NT = 1).
/// Per-row accumulators and their order are those of the single-row kernel.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn dense_shared_rows(rows: i32, lane: bool, enabled: bool) -> bool {
    enabled && lane && matches!(rows, 3 | 4)
}

/// Five to eight rows as two consecutive chunks of two to four rows, each decoded once.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn dense_shared_chunks(rows: i32, lane: bool, enabled: bool) -> Option<(i32, i32)> {
    (enabled && lane && (5..=8).contains(&rows)).then(|| ((rows + 1) / 2, rows / 2))
}

/// Dense MLP rows batched through the shared-decode layouts (three to eight rows).
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn dense_mlp_shared_batch(rows: usize, hidden: i32, ready: bool, enabled: bool) -> bool {
    enabled && ready && hidden == 5120 && (3..=8).contains(&rows)
}

#[test]
fn dense_shared_layouts_cover_three_to_eight_rows_only() {
    for (value, expected) in [
        (None, true),
        (Some("1"), true),
        (Some("0"), false),
        (Some(""), false),
        (Some("true"), false),
    ] {
        assert_eq!(dense_shared_verify_enabled(value), expected);
    }
    for rows in [i32::MIN, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 23, 24, i32::MAX] {
        assert_eq!(dense_shared_rows(rows, true, true), matches!(rows, 3 | 4));
        assert!(!dense_shared_rows(rows, false, true) && !dense_shared_rows(rows, true, false));
        let chunks = dense_shared_chunks(rows, true, true);
        assert_eq!(chunks.is_some(), (5..=8).contains(&rows));
        if let Some((first, second)) = chunks {
            assert_eq!(first + second, rows);
            assert!((2..=4).contains(&first) && (2..=4).contains(&second) && first >= second);
        }
        assert!(dense_shared_chunks(rows, false, true).is_none());
        assert!(dense_shared_chunks(rows, true, false).is_none());
    }
    assert_eq!(dense_shared_chunks(5, true, true), Some((3, 2)));
    assert_eq!(dense_shared_chunks(6, true, true), Some((3, 3)));
    assert_eq!(dense_shared_chunks(7, true, true), Some((4, 3)));
    assert_eq!(dense_shared_chunks(8, true, true), Some((4, 4)));
    for rows in 0..=10usize {
        assert_eq!(
            dense_mlp_shared_batch(rows, 5120, true, true),
            (3..=8).contains(&rows)
        );
        assert!(!dense_mlp_shared_batch(rows, 2048, true, true));
        assert!(!dense_mlp_shared_batch(rows, 5120, false, true));
        assert!(!dense_mlp_shared_batch(rows, 5120, true, false));
    }
    assert!(!dense_mlp_shared_batch(usize::MAX, 5120, true, true));
}

#[cfg(kani)]
#[kani::proof]
fn dense_shared_layouts_partition_every_row_once() {
    let rows: i32 = kani::any();
    let lane: bool = kani::any();
    let enabled: bool = kani::any();
    if dense_shared_rows(rows, lane, enabled) {
        assert!(enabled && lane && (rows == 3 || rows == 4));
    }
    match dense_shared_chunks(rows, lane, enabled) {
        Some((first, second)) => {
            assert!(enabled && lane && (5..=8).contains(&rows));
            assert!(first + second == rows && first >= second);
            assert!((2..=4).contains(&first) && (2..=4).contains(&second));
            let row: i32 = kani::any();
            kani::assume(0 <= row && row < rows);
            assert!((row < first) != (row >= first && row - first < second));
            kani::cover!(rows == 5);
            kani::cover!(rows == 8);
        }
        None => assert!(!enabled || !lane || !(5..=8).contains(&rows)),
    }
}

/// `MLXL3_DENSE_TENSOR_ROWS` (Q27D-16, not bit-exact): absent, `0` or `off` keeps the QMV
/// kernels; an integer 2..=16 sends verification products of at least that many rows to the
/// M5 TensorOps kernel. Anything else is rejected.
#[cfg(any(feature = "mlx", test, kani))]
pub fn dense_tensor_rows_setting(value: Option<&str>) -> Option<Option<i32>> {
    match value {
        None | Some("0") | Some("off") => Some(None),
        Some(text) => text
            .parse::<i32>()
            .ok()
            .filter(|rows| (2..=16).contains(rows))
            .map(Some),
    }
}

/// K splits for the lane TensorOps kernel: about 1024 simdgroups, at most 8, never empty.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn tensor_lane_splits(groups: i32, tiles_k: i32) -> i32 {
    // Q27D-17 lab 8: about 512 simdgroups beat 1024 with the 32x32 shape.
    tensor_lane_splits_for(groups, tiles_k, 512, 8)
}

/// Splits aiming at `target` simdgroups, at most `limit`, never more than the K tiles.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn tensor_lane_splits_for(groups: i32, tiles_k: i32, target: i32, limit: i32) -> i32 {
    if groups <= 0 || tiles_k <= 0 || target <= 0 || limit <= 0 {
        return 1;
    }
    let wanted = (target + groups - 1) / groups;
    wanted.clamp(1, limit).min(tiles_k)
}

#[test]
fn tensor_lane_splits_stay_bounded() {
    assert_eq!(tensor_lane_splits(1088, 320), 1);
    assert_eq!(tensor_lane_splits(160, 1088), 4);
    assert_eq!(tensor_lane_splits(7760, 320), 1);
    assert_eq!(tensor_lane_splits(1, 3), 3);
    assert_eq!(tensor_lane_splits_for(160, 1088, 1024, 8), 7);
    assert_eq!(tensor_lane_splits(0, 3), 1);
    for groups in 1..200 {
        let splits = tensor_lane_splits(groups, 320);
        assert!((1..=8).contains(&splits));
    }
}

/// Small-row TensorOps dispatch: eligible projection, threshold set, rows in `[threshold, 24)`.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn dense_tensor_rows(rows: i32, eligible: bool, threshold: Option<i32>) -> bool {
    eligible && threshold.is_some_and(|first| rows >= first && rows < 24)
}

#[test]
fn dense_tensor_rows_is_opt_in_and_bounded() {
    assert_eq!(dense_tensor_rows_setting(None), Some(None));
    assert_eq!(dense_tensor_rows_setting(Some("off")), Some(None));
    assert_eq!(dense_tensor_rows_setting(Some("0")), Some(None));
    assert_eq!(dense_tensor_rows_setting(Some("5")), Some(Some(5)));
    for bad in ["1", "17", "-3", "x", ""] {
        assert_eq!(dense_tensor_rows_setting(Some(bad)), None, "{bad}");
    }
    for rows in -1..=30 {
        assert_eq!(
            dense_tensor_rows(rows, true, Some(5)),
            (5..24).contains(&rows)
        );
        assert!(!dense_tensor_rows(rows, false, Some(5)));
        assert!(!dense_tensor_rows(rows, true, None));
    }
}

/// DFlash2 selector transition weight: absent keeps PERF-79's 0.25; values are finite in [0, 4].
#[cfg(any(feature = "mlx", test, kani))]
pub fn dflash_edge_scale(value: Option<&str>) -> Option<f32> {
    match value {
        None => Some(0.25),
        Some(text) => text
            .parse::<f32>()
            .ok()
            .filter(|scale| scale.is_finite() && (0.0..=4.0).contains(scale)),
    }
}

#[test]
fn dflash_edge_scale_is_bounded() {
    assert_eq!(dflash_edge_scale(None), Some(0.25));
    assert_eq!(dflash_edge_scale(Some("1")), Some(1.0));
    assert_eq!(dflash_edge_scale(Some("0.5")), Some(0.5));
    for bad in ["", "x", "nan", "inf", "-0.1", "4.5"] {
        assert_eq!(dflash_edge_scale(Some(bad)), None, "{bad}");
    }
}

/// `MLXL3_QWEN_KV_INPLACE`: absent or `1` keeps dense attention K/V in place (Q27D-11).
#[cfg(any(feature = "mlx", test, kani))]
pub fn qwen_kv_inplace_enabled(value: Option<&str>) -> bool {
    value.is_none_or(|value| value == "1")
}

/// Cached length after appending `time` rows; `None` on invalid input or i32 overflow.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn qwen_kv_end(len: i32, time: i32) -> Option<i32> {
    (len >= 0 && time > 0)
        .then(|| len.checked_add(time))
        .flatten()
}

/// Buffer capacity for `end` cached rows: the next multiple of 256.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn qwen_kv_capacity(end: i32) -> Option<i32> {
    (end > 0)
        .then(|| end.checked_add(255).map(|n| n / 256 * 256))
        .flatten()
}

#[test]
fn qwen_kv_inplace_bounds_are_exact() {
    for (value, expected) in [
        (None, true),
        (Some("1"), true),
        (Some("0"), false),
        (Some(""), false),
    ] {
        assert_eq!(qwen_kv_inplace_enabled(value), expected);
    }
    assert_eq!(qwen_kv_end(0, 1), Some(1));
    assert_eq!(qwen_kv_end(255, 3), Some(258));
    assert_eq!(qwen_kv_end(-1, 1), None);
    assert_eq!(qwen_kv_end(0, 0), None);
    assert_eq!(qwen_kv_end(i32::MAX, 1), None);
    for end in [1, 255, 256, 257, 4096, 16_384, 16_385] {
        let capacity = qwen_kv_capacity(end).unwrap();
        assert!(capacity >= end && capacity - end < 256 && capacity % 256 == 0);
    }
    assert_eq!(qwen_kv_capacity(0), None);
    assert_eq!(qwen_kv_capacity(i32::MAX), None);
}

#[cfg(kani)]
#[kani::proof]
fn qwen_kv_capacity_covers_end_with_bounded_slack() {
    let end: i32 = kani::any();
    if let Some(capacity) = qwen_kv_capacity(end) {
        assert!(end > 0 && capacity >= end && capacity - end < 256 && capacity % 256 == 0);
    }
}

/// Within each tile16, group four values used by the same SIMD lane.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn exl3_lane_source_index(index: u32) -> u32 {
    let within = index & 15;
    (index & !15) | ((within & 12) >> 1) | (within & 1) | ((within & 2) << 2)
}

#[test]
fn exl3_lane_order_default_is_on_and_explicit_values_are_strict() {
    for (option, expected) in [
        (None, true),
        (Some(""), false),
        (Some("0"), false),
        (Some("1"), true),
        (Some("01"), false),
        (Some("true"), false),
        (Some("1 "), false),
        (Some("１"), false),
        (Some("1\0"), false),
    ] {
        assert_eq!(exl3_lane_order_enabled(option), expected);
    }
    assert_eq!(exl3_lane_order_key(false), 0);
    assert_eq!(exl3_lane_order_key(true), 1);
}

#[test]
fn exl3_lane_order_matches_all_sixteen_inventory_shapes_and_fallbacks() {
    let inventory = [
        (5120, 16384, 2, true),
        (5120, 34816, 1, true),
        (5120, 34816, 2, true),
        (5120, 34816, 3, true),
        (5120, 248320, 3, false),
        (6144, 5120, 2, false),
        (17408, 5120, 1, false),
        (17408, 5120, 2, false),
        (5120, 1024, 3, false),
        (5120, 12288, 1, false),
        (5120, 12288, 2, false),
        (6144, 5120, 3, false),
        (17408, 5120, 3, false),
        (5120, 1024, 4, false),
        (5120, 10240, 1, false),
        (5120, 6144, 2, false),
    ];
    for (input, output, k, grouped) in inventory {
        for rows in [1, 2] {
            assert!(exl3_lane_order(
                rows, input, output, k, grouped, true, true, true
            ));
        }
        for rows in [i32::MIN, -1, 0, 3, 4, 8, 24, i32::MAX] {
            assert!(!exl3_lane_order(
                rows, input, output, k, grouped, true, true, true
            ));
        }
        for (mul1, m5, enabled) in [
            (false, true, true),
            (true, false, true),
            (true, true, false),
        ] {
            assert!(!exl3_lane_order(
                1, input, output, k, grouped, mul1, m5, enabled
            ));
        }
    }
    for (input, output, k, grouped) in [
        (2048, 5120, 2, false),
        (5120, 1025, 3, false),
        (5120, 16384, 2, false),
        (6144, 5120, 1, false),
        (5120, 248320, 2, false),
        (17408, 5120, 4, false),
        (5120, 34816, 7, true),
        (5120, 34816, usize::MAX, true),
        (i32::MAX, i32::MAX, 2, false),
    ] {
        assert!(!exl3_lane_order(
            1, input, output, k, grouped, true, true, true
        ));
    }
}

#[test]
fn exl3_lane_permutation_matches_independent_table_for_every_inventory_input() {
    let expected = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15];
    for input in [5120u32, 6144, 17408] {
        let mut seen = vec![false; input as usize];
        for index in 0..input {
            let mapped = exl3_lane_source_index(index);
            assert_eq!(mapped, (index / 16) * 16 + expected[(index % 16) as usize]);
            assert!(mapped < input && !seen[mapped as usize]);
            seen[mapped as usize] = true;
        }
        assert!(seen.into_iter().all(|value| value));
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(10)]
fn exl3_lane_order_default_and_bounded_explicit_values() {
    let bytes: [u8; 4] = kani::any();
    let length = usize::from(kani::any::<u8>() % 5);
    let present: bool = kani::any();
    let decoded = std::str::from_utf8(&bytes[..length]);
    let value = decoded.unwrap_or("");
    let enabled = exl3_lane_order_enabled(present.then_some(value));
    assert_eq!(enabled, !present || (length == 1 && bytes[0] == b'1'));
    assert_eq!(exl3_lane_order_key(enabled), u8::from(enabled));
    kani::cover!(!present && enabled);
    kani::cover!(present && length == 1 && bytes[0] == b'1' && enabled);
    kani::cover!(present && length == 1 && bytes[0] == b'0' && !enabled);
    kani::cover!(present && length == 0 && !enabled);
    kani::cover!(present && decoded.is_err() && !enabled);
    kani::cover!(present && length > 1 && !enabled);
}

#[cfg(kani)]
#[kani::proof]
fn exl3_lane_layout_key_distinguishes_options() {
    let enabled: bool = kani::any();
    let other: bool = kani::any();
    let key = exl3_lane_order_key(enabled);
    assert!(key <= 1);
    assert_eq!(key == exl3_lane_order_key(other), enabled == other);
    kani::cover!(key == 0);
    kani::cover!(key == 1);
}

#[cfg(kani)]
#[kani::proof]
fn exl3_lane_permutation_is_bijective_and_preserves_tile_bounds() {
    let index: u32 = kani::any();
    let other: u32 = kani::any();
    let mapped = exl3_lane_source_index(index);
    assert_eq!(mapped / 16, index / 16);
    assert_eq!(
        exl3_lane_source_index(exl3_lane_source_index(mapped)),
        index
    );
    assert_eq!(mapped == exl3_lane_source_index(other), index == other);
    kani::cover!(index == 2 && mapped == 8);
    kani::cover!(index == u32::MAX && mapped == u32::MAX);
    kani::cover!(index > 15 && mapped != index);
}

#[cfg(kani)]
#[kani::proof]
fn exl3_lane_order_preserves_shape_and_large_m_fallback() {
    let rows: i32 = kani::any();
    let input: i32 = kani::any();
    let output: i32 = kani::any();
    let k: usize = kani::any();
    let grouped: bool = kani::any();
    let mul1: bool = kani::any();
    let m5: bool = kani::any();
    let enabled: bool = kani::any();
    let selected = exl3_lane_order(rows, input, output, k, grouped, mul1, m5, enabled);
    if selected {
        assert!(enabled && m5 && mul1 && (rows == 1 || rows == 2));
        assert!(matches!(input, 5120 | 6144 | 17408));
        assert!(output > 0 && output <= 248320 && output % 128 == 0);
        assert!((1..=4).contains(&k));
        assert!(!grouped || (input == 5120 && matches!(output, 16384 | 34816)));
        let index: u32 = kani::any();
        if index < input as u32 {
            assert!(exl3_lane_source_index(index) < input as u32);
        }
    }
    if rows >= 3 || !enabled || !mul1 || !m5 {
        assert!(!selected);
    }
    kani::cover!(selected && rows == 1 && output == 248320);
    kani::cover!(selected && rows == 2 && grouped && k == 1);
    kani::cover!(selected && input == 6144);
    kani::cover!(selected && input == 17408);
    kani::cover!(rows == 3 && enabled && !selected);
    kani::cover!(!enabled && rows == 1 && !selected);
}

#[cfg(any(
    all(target_os = "macos", feature = "direct-metal"),
    feature = "mlx",
    test,
    kani
))]
pub(crate) fn router_output_len(rows: u32, experts: u32, k: u32) -> Option<u32> {
    if rows == 0 || !(1..=1024).contains(&experts) || k == 0 || k > experts {
        return None;
    }
    rows.checked_mul(experts)?;
    rows.checked_mul(k)
}

#[test]
fn router_extents_match_wide_products_and_device_bounds() {
    for rows in [0, 1, 2, 4, 17, u32::MAX / 512, u32::MAX / 512 + 1, u32::MAX] {
        for experts in [0, 1, 2, 31, 32, 256, 512, 1024, 1025, u32::MAX] {
            for k in [0, 1, 8, 10, experts, experts.saturating_add(1)] {
                let legal = rows != 0
                    && (1..=1024).contains(&experts)
                    && (1..=experts).contains(&k)
                    && u64::from(rows) * u64::from(experts) <= u64::from(u32::MAX);
                assert_eq!(router_output_len(rows, experts, k), legal.then(|| rows * k));
            }
        }
    }
}

#[cfg(kani)]
#[kani::proof]
fn router_dispatch_sizes_bound_static_memory_and_output() {
    let (rows, experts, k): (u32, u32, u32) = kani::any();
    if let Some(length) = router_output_len(rows, experts, k) {
        assert!(rows > 0 && k > 0 && k <= experts && experts <= 1024);
        assert_eq!(u64::from(length), u64::from(rows) * u64::from(k));
        assert!(rows.checked_mul(experts).is_some());
        assert!(length > 0);
        kani::cover!(rows > 1 && experts == 512 && k == 10);
        kani::cover!(rows > 1 && experts == 256 && k == 8);
        kani::cover!(experts == 1024 && k == experts);
    }
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn flash_gate_rows(rows: u32, width: u32) -> bool {
    width == 2560 && router_output_len(rows, 512, 10).is_some()
}

#[test]
fn flash_gate_accepts_only_complete_indexable_rows() {
    assert!(flash_gate_rows(1, 2560) && flash_gate_rows(u32::MAX / 512, 2560));
    for (rows, width) in [(0, 2560), (1, 2559), (1, 2561), (u32::MAX / 512 + 1, 2560)] {
        assert!(!flash_gate_rows(rows, width));
    }
}

#[cfg(kani)]
#[kani::proof]
fn flash_gate_dispatch_bounds_output_and_weight_addresses() {
    let (rows, width, row): (u32, u32, u32) = kani::any();
    let expert = u32::from(kani::any::<u16>()) % 512;
    let thread = u32::from(kani::any::<u8>()) % 128;
    let col = u32::from(kani::any::<u16>()) % 2560;
    if flash_gate_rows(rows, width) && row < rows {
        assert!(row * 512 + expert < rows * 512);
        assert!(row * 512 + 4 * thread + 3 < rows * 512);
        assert!(expert * 2560 + col < 512 * 2560);
        assert!(row * 10 + 9 < rows * 10);
        kani::cover!(row > 0 && expert == 511 && col == 2559 && thread == 127);
        kani::cover!(rows == u32::MAX / 512 && row + 1 == rows);
    }
}

/// Flash HC GEMV threadgroups and threads per group for the three checkpoint matrices.
#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn flash_hc_dispatch(input: u32, output: u32) -> Option<(u32, u32)> {
    match (input, output) {
        (10240, 320 | 4) => Some((output / 4, 256)),
        (320, 10240) => Some((output / 32, 256)),
        _ => None,
    }
}

#[test]
fn hc_dispatch_rejects_inexact_weights_and_covers_all_outputs() {
    for (k, n, g) in [(10240, 4, 1), (10240, 320, 80), (320, 10240, 320)] {
        assert_eq!(flash_hc_dispatch(k, n), Some((g, 256)));
        assert_eq!(flash_hc_dispatch(k - 1, n), None);
        assert_eq!(flash_hc_dispatch(k, n + 1), None);
    }
    assert_eq!(flash_hc_dispatch(0, 0), None);
    assert_eq!(flash_hc_dispatch(u32::MAX, u32::MAX), None);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(10)]
fn flash_hc_groups_cover_exactly_the_checked_weight_matrix() {
    let (input, output): (u32, u32) = kani::any();
    let group: u32 = kani::any();
    let inside: u32 = kani::any();
    let k: u32 = kani::any();
    let plan = flash_hc_dispatch(input, output);
    assert_eq!(
        plan.is_some(),
        [(10240, 320), (10240, 4), (320, 10240)].contains(&(input, output))
    );
    if let Some((groups, threads)) = plan {
        let per = if input == 320 { 32 } else { 4 };
        assert!(groups * per == output && threads == 256);
        if group < groups && inside < per && k < input {
            let index = (group * per + inside) * input + k;
            assert!(index < input * output);
            kani::cover!(index == input * output - 1);
        }
        kani::cover!(groups == 1);
    }
}

/// Two SIMD groups update sixteen value rows per group, each with 128 state columns.
#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn packed_gdn_grid(value_heads: u32, value_width: u32) -> Option<(u32, u32)> {
    if value_heads == 0 || value_width == 0 || !value_width.is_multiple_of(16) {
        return None;
    }
    Some((
        value_width / 16,
        value_heads.checked_mul(value_width)?.checked_mul(128)?,
    ))
}

#[test]
fn packed_grid_requires_complete_groups_and_addressable_state() {
    assert_eq!(packed_gdn_grid(48, 128), Some((8, 786432)));
    assert_eq!(packed_gdn_grid(1, 16), Some((1, 2048)));
    for dims in [
        (0, 128),
        (1, 0),
        (1, 8),
        (1, 127),
        (u32::MAX, 16),
        (1, 1 << 25),
    ] {
        assert_eq!(packed_gdn_grid(dims.0, dims.1), None);
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(24)]
fn packed_flash_gdn_groups_partition_state_entries() {
    let head: u32 = kani::any();
    let group: u32 = kani::any();
    let sg: u32 = kani::any();
    let lane: u32 = kani::any();
    let element: u32 = kani::any();
    let (groups, state) = packed_gdn_grid(48, 128).unwrap();
    if head < 48 && group < groups && sg < 2 && lane < 32 && element < 32 {
        let row = (group * 2 + sg) * 8 + lane / 4;
        let col = lane % 4 * 32 + element;
        let at = (head * 128 + row) * 128 + col;
        assert!(row < 128 && col < 128 && at < state);
        assert_eq!(
            (
                at / 16384,
                at / 2048 % 8,
                at / 1024 % 2,
                at / 128 % 8 * 4 + at / 32 % 4,
                at % 32
            ),
            (head, group, sg, lane, element)
        );
        kani::cover!(at == state - 1);
        kani::cover!(at == 0);
    }
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn native_qwen_gdn_extents(
    hidden: u32,
    key_heads: u32,
    value_heads: u32,
    conv_length: u32,
) -> Option<[u32; 5]> {
    if hidden == 0
        || !hidden.is_multiple_of(128)
        || key_heads == 0
        || value_heads == 0
        || !value_heads.is_multiple_of(key_heads)
        || !value_heads.is_multiple_of(4)
        || !(2..=16).contains(&conv_length)
    {
        return None;
    }
    let keys = key_heads.checked_mul(128)?;
    let values = value_heads.checked_mul(128)?;
    let channels = keys.checked_mul(2)?.checked_add(values)?;
    let history = channels.checked_mul(conv_length - 1)?;
    let state = values.checked_mul(128)?;
    hidden.checked_mul(value_heads)?;
    Some([keys, values, channels, history, state])
}

#[cfg(kani)]
#[kani::proof]
#[kani::solver(kissat)]
fn native_qwen_gdn_geometry_bounds_every_addressed_row_and_state() {
    let hidden: u32 = kani::any();
    let kh: u32 = kani::any();
    let vh: u32 = kani::any();
    let c: u32 = kani::any();
    let extent = native_qwen_gdn_extents(hidden, kh, vh, c);
    let max = u128::from(u32::MAX);
    let k = u128::from(kh) * 128;
    let v = u128::from(vh) * 128;
    let channels = k * 2 + v;
    let basic = hidden > 0
        && hidden.is_multiple_of(128)
        && kh > 0
        && vh > 0
        && vh.is_multiple_of(kh)
        && vh.is_multiple_of(4)
        && (2..=16).contains(&c);
    let bounded = k <= max
        && v <= max
        && channels <= max
        && channels * u128::from(c.saturating_sub(1)) <= max
        && v * 128 <= max
        && u128::from(hidden) * u128::from(vh) <= max;
    assert_eq!(extent.is_some(), basic && bounded);
    if let Some(e) = extent {
        assert_eq!(
            e.map(u128::from),
            [k, v, channels, channels * u128::from(c - 1), v * 128]
        );
        kani::cover!(hidden == 2048 && kh == 16 && vh == 32 && c == 4);
        kani::cover!(hidden == 5120 && kh == 16 && vh == 48 && c == 4);
    }
    kani::cover!(hidden == 0 && extent.is_none());
}

#[test]
fn native_qwen_gdn_shapes_cover_local_and_dense_geometries_and_reject_overflow() {
    assert_eq!(
        native_qwen_gdn_extents(2048, 16, 32, 4),
        Some([2048, 4096, 8192, 24576, 524288])
    );
    assert_eq!(
        native_qwen_gdn_extents(5120, 16, 48, 4),
        Some([2048, 6144, 10240, 30720, 786432])
    );
    for [h, k, v, c] in [
        [0, 16, 32, 4],
        [2047, 16, 32, 4],
        [2048, 0, 32, 4],
        [2048, 3, 32, 4],
        [2048, 16, 32, 1],
        [2048, 16, 32, 17],
        [2048, u32::MAX, 32, 4],
        [u32::MAX - 127, 16, 32, 4],
    ] {
        assert_eq!(native_qwen_gdn_extents(h, k, v, c), None);
    }
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn mapped_expert_plan(
    input: u32,
    output: u32,
    routes: u32,
    projections: u32,
    k: u32,
    m5: bool,
) -> Option<[u32; 3]> {
    if routes == 0
        || output == 0
        || !output.is_multiple_of(128)
        || !(1..=2).contains(&projections)
        || !(1..=8).contains(&k)
        || k == 7
    {
        return None;
    }
    let rows = routes.checked_mul(projections)?;
    let total_output = rows.checked_mul(output)?;
    let splits = exl3_projection_splits(input, total_output)?;
    splits.checked_mul(output)?;
    let tiles = total_output / 16;
    let nt = if (m5 && rows >= 64) || tiles < 1024 {
        4
    } else {
        2
    };
    let groups = if m5 && k != 2 { 8 } else { 4 };
    Some([splits, nt, groups])
}

#[test]
fn mapped_expert_plans_keep_route_dependent_reduction_and_k2_policy() {
    assert_eq!(
        mapped_expert_plan(2048, 512, 8, 2, 2, true),
        Some([1, 4, 4])
    );
    assert_eq!(
        mapped_expert_plan(512, 2048, 8, 1, 2, true),
        Some([1, 2, 4])
    );
    assert_eq!(
        mapped_expert_plan(8192, 128, 1, 2, 4, true),
        Some([16, 4, 8])
    );
    assert_eq!(
        mapped_expert_plan(2048, 2048, 32, 2, 4, true),
        Some([1, 4, 8])
    );
    assert_eq!(
        mapped_expert_plan(2048, 2048, 32, 2, 4, false),
        Some([1, 2, 4])
    );
    for args in [
        (0, 128, 1, 1, 2),
        (128, 0, 1, 1, 2),
        (128, 128, 0, 1, 2),
        (128, 128, 1, 0, 2),
        (128, 128, 1, 3, 2),
        (128, 128, 1, 1, 7),
        (128, 128, u32::MAX, 2, 2),
        (128, u32::MAX - 127, 2, 1, 2),
    ] {
        assert_eq!(
            mapped_expert_plan(args.0, args.1, args.2, args.3, args.4, true),
            None
        );
    }
}

#[cfg(kani)]
#[kani::proof]
fn mapped_expert_dispatch_bounds_rows_splits_and_fixed_simd_width() {
    let input: u32 = kani::any();
    let output: u32 = kani::any();
    let routes: u32 = kani::any();
    let projections: u32 = kani::any();
    let k: u32 = kani::any();
    let m5: bool = kani::any();
    let actual = mapped_expert_plan(input, output, routes, projections, k, m5);
    let rows = u128::from(routes) * u128::from(projections);
    let total = rows * u128::from(output);
    let accepted = input > 0
        && input.is_multiple_of(128)
        && output > 0
        && output.is_multiple_of(128)
        && routes > 0
        && (1..=2).contains(&projections)
        && (1..=8).contains(&k)
        && k != 7
        && rows <= u128::from(u32::MAX)
        && total <= u128::from(u32::MAX);
    assert!(actual.is_none() || accepted);
    if let Some([splits, nt, groups]) = actual {
        assert!(splits.is_power_of_two() && splits <= input / 128);
        assert_eq!(
            nt,
            if (m5 && rows >= 64) || total < 16384 {
                4
            } else {
                2
            }
        );
        assert_eq!(groups, if m5 && k != 2 { 8 } else { 4 });
        assert_eq!((output / 16) % nt, 0);
        assert!(u64::from(splits) * u64::from(output) <= u64::from(u32::MAX));
        kani::cover!(
            input == 2048 && output == 512 && routes == 8 && projections == 2 && k == 2 && m5
        );
        kani::cover!(
            input == 2048 && output == 2048 && routes == 4 && projections == 2 && k == 4 && m5
        );
    }
    kani::cover!(routes == 0 && actual.is_none());
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn mapped_expert_row_offset(row: u32, width: u32, bank_words: u32) -> Option<u32> {
    if width == 0 || !width.is_multiple_of(128) {
        return None;
    }
    let offset = row.checked_mul(width)?;
    let end = offset.checked_add(width)?;
    (end <= bank_words).then_some(offset)
}

#[test]
fn mapped_expert_rows_cover_the_bank_without_wrapping_or_unaligned_offsets() {
    assert_eq!(mapped_expert_row_offset(0, 2048, 16384), Some(0));
    assert_eq!(mapped_expert_row_offset(7, 2048, 16384), Some(14336));
    assert_eq!(mapped_expert_row_offset(0, 128, 129), Some(0));
    for (row, width, words) in [
        (8, 2048, 16384),
        (0, 2047, 16384),
        (0, 0, 16384),
        (0, 2048, 0),
        (u32::MAX, 128, u32::MAX),
        (u32::MAX / 128, 128, u32::MAX),
        (0, 128, 127),
    ] {
        assert_eq!(mapped_expert_row_offset(row, width, words), None);
    }
}

#[cfg(kani)]
#[kani::proof]
fn mapped_expert_row_offsets_are_aligned_and_fit_the_complete_bank() {
    let row: u32 = kani::any();
    let width: u32 = kani::any();
    let words: u32 = kani::any();
    let offset = mapped_expert_row_offset(row, width, words);
    let start = u64::from(row) * u64::from(width);
    let end = start + u64::from(width);
    let accepted = width > 0 && width.is_multiple_of(128) && end <= u64::from(words);
    assert_eq!(offset.is_some(), accepted);
    if let Some(offset) = offset {
        assert_eq!(u64::from(offset), start);
        assert!(offset.is_multiple_of(128));
        assert!(u64::from(offset) + u64::from(width) <= u64::from(words));
        kani::cover!(row == 0);
        kani::cover!(row == 7 && words == 16384 && width == 2048);
        kani::cover!(row == 0 && width == 128 && words == 129);
    }
    kani::cover!(width == 0 && offset.is_none());
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn projection_bundle_width(widths: &[u32]) -> Option<u32> {
    if widths.is_empty() {
        return None;
    }
    widths.iter().try_fold(0u32, |total, &width| {
        if width == 0 || !width.is_multiple_of(128) {
            None
        } else {
            total.checked_add(width)
        }
    })
}

#[test]
fn projection_bundle_width_covers_unequal_qkv_and_rejects_invalid_or_overflowing_lists() {
    assert_eq!(projection_bundle_width(&[8192, 512, 512]), Some(9216));
    assert_eq!(projection_bundle_width(&[2048, 512, 512]), Some(3072));
    assert_eq!(projection_bundle_width(&[17408, 17408]), Some(34816));
    assert_eq!(projection_bundle_width(&[128; 64]), Some(8192));
    for widths in [&[][..], &[0][..], &[127][..], &[u32::MAX - 127, 128][..]] {
        assert_eq!(projection_bundle_width(widths), None);
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(13)]
fn ordinary_bundle_width_matches_wide_sum_for_up_to_three_projections() {
    let values: [u32; 3] = kani::any();
    let len: u8 = kani::any();
    if len > 3 {
        return;
    }
    let widths = &values[..usize::from(len)];
    let actual = projection_bundle_width(widths);
    let mut expected = 0u64;
    let mut aligned = len > 0;
    for &width in widths {
        expected += u64::from(width);
        aligned &= width > 0 && width.is_multiple_of(128);
    }
    assert_eq!(actual.is_some(), aligned && expected <= u64::from(u32::MAX));
    if let Some(total) = actual {
        assert_eq!(u64::from(total), expected);
        assert!(total > 0 && total.is_multiple_of(128));
    }
    kani::cover!(values == [8192, 512, 512] && len == 3);
    kani::cover!(values == [2048, 512, 512] && len == 3);
    kani::cover!(values[0] == 17408 && values[1] == 17408 && len == 2);
    kani::cover!(len == 0 && actual.is_none());
}

#[cfg(kani)]
#[kani::proof]
fn ordinary_group_lane_layout_selects_the_original_scalar_operands() {
    let lane: u32 = kani::any();
    let item: u32 = kani::any();
    let lane = lane & 3;
    let item = item & 3;
    let original = lane * 2 + (item & 1) + (item / 2) * 8;
    assert_eq!(exl3_lane_source_index(lane * 4 + item), original);
    kani::cover!(lane == 0 && item == 0);
    kani::cover!(lane == 3 && item == 3);
}
/// Flattened widths for one-query grouped attention, before buffer allocation.
#[cfg(any(test, kani, all(target_os = "macos", feature = "direct-metal")))]
pub(crate) fn model_gqa_widths(query_heads: u32, kv_heads: u32, head_dim: u32) -> Option<[u32; 2]> {
    if query_heads == 0
        || kv_heads == 0
        || !query_heads.is_multiple_of(kv_heads)
        || ![64, 128, 256].contains(&head_dim)
    {
        return None;
    }
    Some([
        query_heads.checked_mul(head_dim)?,
        kv_heads.checked_mul(head_dim)?,
    ])
}

#[cfg(kani)]
#[kani::proof]
fn model_gqa_widths_reject_invalid_groups_and_overflow() {
    // Bound: q, k and d are drawn from u16 so the symbolic `q % k` stays
    // tractable for CBMC. Every rejected group or head size remains reachable;
    // width overflow needs q > 2^24 and is proved by the companion harness
    // `model_gqa_widths_reject_head_width_overflow` below.
    let q = u32::from(kani::any::<u16>());
    let k = u32::from(kani::any::<u16>());
    let d = u32::from(kani::any::<u16>());
    let result = model_gqa_widths(q, k, d);
    let q_width = u64::from(q) * u64::from(d);
    let k_width = u64::from(k) * u64::from(d);
    let valid = q > 0
        && k > 0
        && q % k == 0
        && (d == 64 || d == 128 || d == 256)
        && q_width <= u64::from(u32::MAX)
        && k_width <= u64::from(u32::MAX);
    assert_eq!(result.is_some(), valid);
    if let Some([a, b]) = result {
        assert_eq!(u64::from(a), q_width);
        assert_eq!(u64::from(b), k_width);
    }
    kani::cover!(result == Some([2048, 512]));
    kani::cover!(q > 0 && k > 0 && result.is_none());
}

#[cfg(kani)]
#[kani::proof]
fn model_gqa_widths_reject_head_width_overflow() {
    // Full u32 query heads with a single KV head: the group check is trivial,
    // so this proves the checked width products over the whole u32 range.
    let q: u32 = kani::any();
    let d: u32 = [64, 128, 256][kani::any_where(|choice: &usize| *choice < 3)];
    let result = model_gqa_widths(q, 1, d);
    let q_width = u64::from(q) * u64::from(d);
    assert_eq!(result.is_some(), q > 0 && q_width <= u64::from(u32::MAX));
    if let Some([a, b]) = result {
        assert_eq!(u64::from(a), q_width);
        assert_eq!(b, d);
    }
    kani::cover!(q > 0 && result.is_none());
    kani::cover!(result == Some([u32::MAX / 256 * 256, 256]));
}

#[test]
fn model_gqa_shapes_reject_invalid_heads_and_overflow() {
    assert_eq!(model_gqa_widths(32, 8, 64), Some([2048, 512]));
    for args in [
        (0, 1, 64),
        (1, 0, 64),
        (3, 2, 64),
        (4, 2, 63),
        (u32::MAX, u32::MAX, 256),
    ] {
        assert!(model_gqa_widths(args.0, args.1, args.2).is_none());
    }
}

#[cfg(any(
    test,
    kani,
    all(target_os = "macos", feature = "direct-metal", feature = "chat")
))]
pub(crate) fn draft_dense_extent(rows: usize, cols: usize) -> Option<usize> {
    if rows == 0 || cols == 0 || rows > i32::MAX as usize || cols > i32::MAX as usize {
        return None;
    }
    let size = rows.checked_mul(cols)?;
    (size <= isize::MAX as usize / std::mem::size_of::<f32>()).then_some(size)
}

#[cfg(kani)]
#[kani::proof]
fn draft_blas_extents_reject_overflow_and_truncation() {
    let rows: usize = kani::any();
    let cols: usize = kani::any();
    let result = draft_dense_extent(rows, cols);
    let product = (rows as u128) * (cols as u128);
    let valid = rows > 0
        && cols > 0
        && rows <= i32::MAX as usize
        && cols <= i32::MAX as usize
        && product <= isize::MAX as u128 / 4;
    assert_eq!(result.is_some(), valid);
    if let Some(words) = result {
        assert_eq!(words as u128, product);
    }
    kani::cover!(result.is_some() && rows == 8 && cols == 248320);
    kani::cover!(result.is_none() && rows == usize::MAX);
}

#[test]
fn draft_dense_extent_checks_blas_and_allocation_boundaries() {
    assert_eq!(draft_dense_extent(8, 248320), Some(1986560));
    for (rows, cols) in [(0, 1), (1, 0), (usize::MAX, 2), (1, i32::MAX as usize + 1)] {
        assert_eq!(draft_dense_extent(rows, cols), None);
    }
}

/// A whole native prefix has no batch-shape restriction because every target dispatch is one row.
pub fn native_prompt_reuse(
    saved: &[u32],
    next: &[u32],
    same_conversation: bool,
    same_mode: bool,
    enabled: bool,
) -> usize {
    if enabled && same_conversation && same_mode {
        reusable_prefix_len(saved, next, 1)
    } else {
        0
    }
}
#[cfg(kani)]
#[kani::proof]
#[kani::unwind(17)]
fn native_prompt_reuse_requires_the_whole_prefix_and_matching_owners() {
    let saved: [u32; 3] = kani::any();
    let next: [u32; 4] = kani::any();
    let n: usize = kani::any();
    let m: usize = kani::any();
    kani::assume(n <= 3 && m <= 4);
    let conversation: bool = kani::any();
    let mode: bool = kani::any();
    let enabled: bool = kani::any();
    let actual = native_prompt_reuse(&saved[..n], &next[..m], conversation, mode, enabled);
    let matching = n > 0 && n <= m && (0..n).all(|i| saved[i] == next[i]);
    assert_eq!(
        actual,
        if matching && conversation && mode && enabled {
            n
        } else {
            0
        }
    );
    kani::cover!(actual == 3 && m == 4);
    kani::cover!(n == m && actual == n && n > 0);
    kani::cover!(!mode && actual == 0);
    kani::cover!(!conversation && actual == 0);
    kani::cover!(n > 0 && !matching && actual == 0);
}

#[cfg(test)]
#[test]
fn native_prompt_reuse_rejects_partial_states_and_mismatched_requests() {
    assert_eq!(
        native_prompt_reuse(&[5, 7], &[5, 7, 11], true, true, true),
        2
    );
    assert_eq!(native_prompt_reuse(&[5, 7], &[5, 7], true, true, true), 2);
    for (saved, next, conversation, mode, enabled) in [
        (&[][..], &[5, 7][..], true, true, true),
        (&[5, 7][..], &[5][..], true, true, true),
        (&[5, 7][..], &[5, 9][..], true, true, true),
        (&[5, 7][..], &[5, 7][..], false, true, true),
        (&[5, 7][..], &[5, 7][..], true, false, true),
        (&[5, 7][..], &[5, 7][..], true, true, false),
    ] {
        assert_eq!(
            native_prompt_reuse(saved, next, conversation, mode, enabled),
            0
        );
    }
}

/// These F32-only variants retain legacy materialization for component tracing.
#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn flash_hc_kernel_eligible(enabled: bool, trace: bool, f32: bool) -> bool {
    enabled && !trace && f32
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn flash_hc_up_mix_dispatch(
    input: u32,
    normalized: u32,
    output: u32,
) -> Option<(u32, u32)> {
    ((input, normalized, output) == (320, 10240, 2560)).then_some((320, 256))
}

#[cfg(any(all(target_os = "macos", feature = "direct-metal"), test, kani))]
pub(crate) fn flash_hc_down_inject_dispatch(
    input: u32,
    down: u32,
    inject: u32,
) -> Option<(u32, u32)> {
    ((input, down, inject) == (10240, 320, 4)).then_some((81, 256))
}

#[test]
fn hc_fused_grids_preserve_two_outputs_and_exact_stream_coverage() {
    assert_eq!(
        flash_hc_down_inject_dispatch(10240, 320, 4),
        Some((81, 256))
    );
    assert_eq!(flash_hc_up_mix_dispatch(320, 10240, 2560), Some((320, 256)));
    for value in [0, 1, 319, 321, 324, 10239, u32::MAX] {
        assert_eq!(flash_hc_down_inject_dispatch(value, 320, 4), None);
        assert_eq!(flash_hc_up_mix_dispatch(value, 10240, 2560), None);
    }
    assert_eq!(flash_hc_down_inject_dispatch(10240, 324, 0), None);
    assert_eq!(flash_hc_up_mix_dispatch(320, 10240, 2559), None);
    assert_eq!(flash_hc_dispatch(10240, 324), None);
    let mut coverage = [0u8; 10240];
    for group in 0..320 {
        for sg in 0..8 {
            for m in 0..4 {
                let row = (sg / 2) * 2560 + group * 8 + (sg % 2) * 4 + m;
                coverage[row] += 1;
            }
        }
    }
    assert!(coverage.iter().all(|&count| count == 1));
    for enabled in [false, true] {
        for trace in [false, true] {
            for f32 in [false, true] {
                assert_eq!(
                    flash_hc_kernel_eligible(enabled, trace, f32),
                    enabled && !trace && f32
                );
            }
        }
    }
}

#[cfg(kani)]
#[kani::proof]
fn hc_fused_dispatches_require_exact_shapes_and_preserve_index_bounds() {
    let (a, b, c): (u32, u32, u32) = kani::any();
    assert_eq!(
        flash_hc_up_mix_dispatch(a, b, c).is_some(),
        (a, b, c) == (320, 10240, 2560)
    );
    assert_eq!(
        flash_hc_down_inject_dispatch(a, b, c).is_some(),
        (a, b, c) == (10240, 320, 4)
    );
    let (enabled, trace, f32): (bool, bool, bool) = kani::any();
    assert_eq!(
        flash_hc_kernel_eligible(enabled, trace, f32),
        enabled && !trace && f32
    );
    kani::cover!(enabled && !trace && f32);
    kani::cover!(enabled && trace && f32);
    kani::cover!(enabled && !trace && !f32);
    let group: u32 = kani::any();
    let sg: u32 = kani::any();
    let m: u32 = kani::any();
    let k: u32 = kani::any();
    if let Some((groups, threads)) = flash_hc_up_mix_dispatch(320, 10240, 2560) {
        assert_eq!((groups, threads), (320, 256));
        if group < groups && sg < 8 && m < 4 && k < 320 {
            let row = (sg / 2) * 2560 + group * 8 + (sg % 2) * 4 + m;
            assert!(row < 10240 && row * 320 + k < 10240 * 320);
            assert!(group * 8 + (sg % 2) * 4 + m < 2560);
            assert!((sg / 2) * 8 + (sg % 2) * 4 + m < 32);
            kani::cover!(row == 10239 && k == 319);
        }
    }
    if let Some((groups, threads)) = flash_hc_down_inject_dispatch(10240, 320, 4) {
        assert_eq!((groups, threads), (81, 256));
        if group < groups && m < 4 && k < 10240 {
            let injection = group == 80;
            let row = if injection { m } else { group * 4 + m };
            let rows = if injection { 4 } else { 320 };
            assert!(row < rows && row * 10240 + k < rows * 10240);
            kani::cover!(injection && row == 3 && k == 10239);
            kani::cover!(!injection && row == 319 && k == 10239);
        }
    }
}

/// Eight SIMD groups compute eight hidden columns across four streams.
#[cfg(any(feature = "mlx", kani, test))]
pub(crate) fn hc_pair_up_launch(
    rows: usize,
    hidden: i32,
    down: &[i32],
    up: &[i32],
    paired_f32_x_f16: bool,
    m5: bool,
) -> Option<[i32; 2]> {
    (m5 && paired_f32_x_f16
        && rows == 2
        && hidden == 2048
        && down == [256, 8192]
        && up == [8192, 256])
    .then_some([2048 / 8 * 256, 256])
}

#[cfg(test)]
#[test]
fn hc_pair_requires_the_two_dense_m5_verification_rows() {
    let check = |rows, h, down: &[i32], up: &[i32], dtype, m5| {
        hc_pair_up_launch(rows, h, down, up, dtype, m5)
    };
    let (down, up) = ([256, 8192], [8192, 256]);
    assert_eq!(check(2, 2048, &down, &up, true, true), Some([65536, 256]));
    for rows in [0, 1, 3, 4, usize::MAX] {
        assert!(check(rows, 2048, &down, &up, true, true).is_none());
    }
    assert!(check(2, 2048, &down, &up, false, true).is_none());
    assert!(check(2, 2048, &down, &up, true, false).is_none());
    assert!(check(2, 2048, &up, &down, true, true).is_none());
    assert!(check(2, 2048, &[], &up, true, true).is_none());
    assert!(check(2, 4096, &down, &up, true, true).is_none());
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(12)]
fn hc_pair_up_admission_and_offsets() {
    let rows: usize = kani::any();
    let hidden: i32 = kani::any();
    let down: [i32; 2] = kani::any();
    let up: [i32; 2] = kani::any();
    let paired_f32_x_f16 = kani::any();
    let m5 = kani::any();
    let launch = hc_pair_up_launch(rows, hidden, &down, &up, paired_f32_x_f16, m5);
    let eligible = (rows, hidden, down, up, paired_f32_x_f16, m5)
        == (2, 2048, [256, 8192], [8192, 256], true, true);
    assert_eq!(launch.is_some(), eligible);
    kani::cover!(launch.is_none());
    if let Some([grid, group]) = launch {
        let group_id = u32::from(kani::any::<u8>());
        let sg = u32::from(kani::any::<u8>()) % 8;
        let m = u32::from(kani::any::<u8>()) % 4;
        assert_eq!(grid / group, 256);
        let column = group_id * 8 + (sg % 2) * 4 + m;
        let output = (sg / 2) * 2048 + column;
        assert!(column < 2048 && output < 8192);
        assert_eq!((output / 2048, output % 2048), (sg / 2, column));
        kani::cover!(output == 0);
        kani::cover!(output == 8191);
    }
}

/// Only the integer K2 banks from the 8-of-256 Qwen4 trunk.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn mia_stream_bank(shape: [i32; 5], k: [usize; 2], mul1: bool, m5: bool) -> bool {
    matches!(shape, [1..=2, 2048, 512, 256, 8]) && k == [2, 2] && mul1 && m5
}

#[cfg(kani)]
#[kani::proof]
fn mia_stream_bank_is_full_and_aligned() {
    let shape: [i32; 5] = kani::any();
    let rates: [usize; 2] = kani::any();
    let mul1: bool = kani::any();
    let m5: bool = kani::any();
    let enabled = mia_stream_bank(shape, rates, mul1, m5);
    assert_eq!(
        enabled,
        m5 && mul1
            && rates[0] == 2
            && rates[1] == 2
            && shape[0] > 0
            && shape[0] < 3
            && shape[1] == 2048
            && shape[2] == 512
            && shape[3] == 256
            && shape[4] == 8
    );
    if enabled {
        let slots = shape[0] * shape[4];
        assert!(slots == 8 || slots == 16);
        assert!(slots * 2 * shape[2] / 16 % 4 == 0);
        assert!(slots * shape[1] / 16 % 4 == 0);
        kani::cover!(slots == 8);
        kani::cover!(slots == 16);
    }
    kani::cover!(!enabled);
}

#[cfg(test)]
#[test]
fn mia_stream_bank_excludes_other_routes_and_rates() {
    let ok = |s, k| mia_stream_bank(s, k, true, true);
    let mut shape = [2, 2048, 512, 256, 8];
    assert!(ok(shape, [2, 2]));
    assert!(!mia_stream_bank(shape, [2, 2], false, true));
    assert!(!mia_stream_bank(shape, [2, 2], true, false));
    assert!(!ok(shape, [3, 2]));
    assert!(!ok(shape, [2, 3]));
    for i in 0..5 {
        let mut bad = shape;
        bad[i] += 1;
        assert!(!ok(bad, [2, 2]));
    }
    shape[0] = 1;
    assert!(ok(shape, [2, 2]));
    shape[0] = 0;
    assert!(!ok(shape, [2, 2]));
}

#[cfg(any(feature = "mlx", kani))]
pub(crate) fn q36_expert_lane_shape(shape: [i32; 5], k: usize, mcg: bool) -> bool {
    matches!(shape, [1..=4, 2048, 512, 256, 8]) && matches!(k, 2 | 3) && mcg
}

#[cfg(kani)]
#[kani::proof]
fn q36_expert_lane_domain() {
    let shape: [i32; 5] = kani::any();
    let k: usize = kani::any();
    let mcg: bool = kani::any();
    let selected = q36_expert_lane_shape(shape, k, mcg);
    assert_eq!(
        selected,
        shape[0] > 0
            && shape[0] <= 4
            && shape[1] == 2048
            && shape[2] == 512
            && shape[3] == 256
            && shape[4] == 8
            && (2..=3).contains(&k)
            && mcg
    );
    kani::cover!(selected && k == 2);
    kani::cover!(selected && k == 3);
    kani::cover!(!selected);
}

/// Logical [K tiles, total output tiles, words] of a resident expert bank.
/// Four dimensions retain each checkpoint matrix as one contiguous slab.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn resident_bank_shape(shape: &[i32]) -> Option<[i32; 3]> {
    let logical = match *shape {
        [k, n, words] => [k, n, words],
        [banks, k, n, words] if banks > 0 => [k, banks.checked_mul(n)?, words],
        _ => return None,
    };
    logical.iter().all(|&x| x > 0).then_some(logical)
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn same_scale_rows(bytes: &[u8], row_bytes: usize) -> bool {
    let Some(first) = bytes.get(..row_bytes).filter(|row| !row.is_empty()) else {
        return false;
    };
    bytes.chunks(row_bytes).all(|row| row == first)
}

#[cfg(kani)]
#[kani::proof]
fn mia_bank_dimensions_do_not_alias_on_overflow() {
    let [banks, k, n, words]: [i32; 4] = kani::any();
    let total = i64::from(banks) * i64::from(n);
    let valid = banks > 0 && k > 0 && n > 0 && words > 0 && total <= i64::from(i32::MAX);
    let result = resident_bank_shape(&[banks, k, n, words]);
    assert_eq!(result.is_some(), valid);
    if let Some([depth, width, packed]) = result {
        assert_eq!((depth, i64::from(width), packed), (k, total, words));
    }
    kani::cover!(valid);
    kani::cover!(banks > 0 && n > 0 && total > i64::from(i32::MAX));
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(5)]
fn mia_scale_comparison_rejects_every_different_byte_in_three_rows() {
    let bytes: [u8; 6] = kani::any();
    let equal = same_scale_rows(&bytes, 2);
    assert_eq!(
        equal,
        bytes[0] == bytes[2]
            && bytes[0] == bytes[4]
            && bytes[1] == bytes[3]
            && bytes[1] == bytes[5]
    );
    kani::cover!(equal);
    kani::cover!(!equal && bytes[5] != bytes[1]);
}

#[test]
fn mia_resident_dimensions_and_scale_identity() {
    assert_eq!(
        resident_bank_shape(&[512, 128, 32, 32]),
        Some([128, 16384, 32])
    );
    assert_eq!(
        resident_bank_shape(&[128, 16384, 32]),
        Some([128, 16384, 32])
    );
    for shape in [&[i32::MAX, 1, 2, 1][..], &[1, 0, 2, 32], &[3, 4]] {
        assert_eq!(resident_bank_shape(shape), None);
    }
    assert!(same_scale_rows(&[0, 128, 0, 128], 2));
    assert!(!same_scale_rows(&[0, 128, 0, 0], 2)); // +0 and -0 differ
    assert!(!same_scale_rows(&[1, 2, 1], 2));
    assert!(!same_scale_rows(&[], 2));
    assert!(!same_scale_rows(&[1], 0));
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn q36_qkv_lane(rows: i32, input: i32, k: usize, mcg: bool, widths: &[i32]) -> bool {
    rows == 4 && input == 2048 && k == 4 && mcg && widths == [8192, 4096]
}

#[test]
fn q36_lane_restricts_bundles_and_widths() {
    for n in -1..=25 {
        assert_eq!(q36_qkv_lane(n, 2048, 4, true, &[8192, 4096]), n == 4);
        for widths in [&[][..], &[8192], &[4096, 8192], &[8192, 4096, 512]] {
            assert!(!q36_qkv_lane(n, 2048, 4, true, widths));
        }
    }
}
#[cfg(kani)]
#[kani::proof]
fn q36_lane_shape_admission() {
    let widths: [i32; 3] = kani::any();
    let len: u8 = kani::any();
    let n: i32 = kani::any();
    let input: i32 = kani::any();
    let k: usize = kani::any();
    let mcg: bool = kani::any();
    let len = usize::from(len % 4);
    let result = q36_qkv_lane(n, input, k, mcg, &widths[..len]);
    assert_eq!(
        result,
        (n == 4)
            && len == 2
            && input == 2048
            && k == 4
            && mcg
            && widths[0] == 8192
            && widths[1] == 4096
    );
    kani::cover!(result && n == 4);
    kani::cover!(!result);
}

/// Strict rollback switch for the qualified 35B lm_head lane layout (Q36-HEAD-LANE-P24).
/// Unset or `1` keeps the measured default, `0` restores the stock layout.
pub fn q36_head_lane_setting(value: Option<&str>) -> Option<bool> {
    match value {
        None | Some("1") => Some(true),
        Some("0") => Some(false),
        Some(_) => None,
    }
}

/// Strict `MLXL3_MTP_POST_NORM` switch (Q36-MTP-POSTNORM-T1B, default since
/// Q36-MTP-DEFAULT-T3C). Unset or `1` normalizes the MTP seed and recursion; `0` restores
/// the pre-norm wiring. Anything else is rejected.
pub fn mtp_post_norm_setting(value: Option<&str>) -> Option<bool> {
    match value {
        Some("0") => Some(false),
        None | Some("1") => Some(true),
        Some(_) => None,
    }
}

/// Strict `MLXL3_MTP_EVICT` switch (Q36-MTP-EVICT-T3B, default since Q36-MTP-DEFAULT-T3C).
/// Unset or `1` truncates the verify width by draft confidence; `0` verifies every drafted
/// level. Anything else is rejected.
pub fn mtp_evict_setting(value: Option<&str>) -> Option<bool> {
    match value {
        Some("0") => Some(false),
        None | Some("1") => Some(true),
        Some(_) => None,
    }
}

/// ENGINE-2026-12-04-QWEN4-MTP-BOOSTS: a strict `0`/`1` switch (`MLXL3_QWEN4_MTP_COMPACT`,
/// and `MLXL3_QWEN4_MTP_EVICT`, both on by default). Unset gives `default`; any
/// other text is refused.
pub fn binary_setting(value: Option<&str>, default: bool) -> Option<bool> {
    match value {
        None => Some(default),
        Some("0") => Some(false),
        Some("1") => Some(true),
        Some(_) => None,
    }
}

/// `ln` of the T3a calibration band edges 0.5, 0.8, 0.95 and 0.99, as f32.
pub const EVICT_LOG_EDGES: [f32; 4] = [
    -std::f32::consts::LN_2,
    -0.223_143_55,
    -0.051_293_294,
    -0.010_050_336,
];

/// Calibrated survival per drafted level and band, per mille (T3a post-norm traces,
/// Laplace-smoothed over four prompts). Specific to the 35B compact head on M5.
pub const EVICT_SURVIVAL: [[u64; 5]; 3] = [
    [368, 645, 905, 968, 998],
    [256, 631, 924, 958, 995],
    [172, 685, 864, 923, 986],
];

/// Cycle cost model in microseconds (T0b markers): draft by drafted width, verify by
/// verified rows (1-row cost not measured; 17 ms assumed), greedy plus commit tail.
pub const EVICT_DRAFT_US: [u64; 4] = [0, 1_310, 2_450, 3_600];
pub const EVICT_VERIFY_US: [u64; 4] = [17_000, 21_300, 29_000, 33_300];
pub const EVICT_TAIL_US: u64 = 750;

/// Calibration band of a draft level's top-1 log-probability; `None` if not finite.
pub fn evict_band(log_prob: f32) -> Option<usize> {
    if !log_prob.is_finite() {
        return None;
    }
    Some(
        EVICT_LOG_EDGES
            .iter()
            .filter(|&&edge| log_prob >= edge)
            .count(),
    )
}

/// ENGINE-2026-12-04-QWEN4-MTP-BOOSTS (Q4M-EVICT): the survival and cost tables of one
/// EVICT rule. Survival is per mille (at most 1 000); costs are microseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictTables {
    pub survival: [[u64; 5]; 3],
    pub draft_us: [u64; 4],
    pub verify_us: [u64; 4],
    pub tail_us: u64,
}

/// The Qwen3.6 35B rule (Q36-MTP-EVICT-T3B), unchanged.
pub const QWEN36_EVICT: EvictTables = EvictTables {
    survival: EVICT_SURVIVAL,
    draft_us: EVICT_DRAFT_US,
    verify_us: EVICT_VERIFY_US,
    tail_us: EVICT_TAIL_US,
};

/// Qwen4-35B-A3B rule (Mia 2.0 bpw `mcg`, M5): survival still borrowed from Qwen3.6; costs are
/// the `mtp_cycle_profile` medians of MEASURE-2026-12-06-QWEN4-MIA-DIAG (compact draft per
/// depth; AR step and verification of 2, 3 and 4 rows with their commit).
pub const QWEN4_EVICT: EvictTables = EvictTables {
    survival: EVICT_SURVIVAL,
    draft_us: [0, 3_020, 5_320, 7_990],
    verify_us: [30_050, 32_780, 40_670, 52_160],
    tail_us: 750,
};

/// Verified prefix length maximizing (1 + E[accepted]) / cost for one drafted cycle, with the
/// Qwen3.6 tables. Exact integer arithmetic; ties keep the shorter prefix. `None` for invalid
/// input.
pub fn evict_width(bands: &[usize], width: usize) -> Option<usize> {
    evict_width_for(&QWEN36_EVICT, bands, width)
}

/// [`evict_width`] with the tables of another rule. `None` for invalid input, survival above
/// 1 000 per mille or a zero cost.
pub fn evict_width_for(tables: &EvictTables, bands: &[usize], width: usize) -> Option<usize> {
    if width > 3
        || bands.len() != width
        || bands.iter().any(|&band| band > 4)
        || tables.survival.iter().flatten().any(|&value| value > 1_000)
    {
        return None;
    }
    const SCALE: u64 = 1_000_000_000;
    let total = |k: usize| {
        tables.draft_us[width]
            .checked_add(tables.verify_us[k])?
            .checked_add(tables.tail_us)
            .filter(|&cost| cost > 0)
    };
    let mut survive = SCALE;
    let mut expected = 0u64;
    let mut best = (0usize, SCALE, total(0)?);
    for k in 1..=width {
        survive = survive / 1_000 * tables.survival[k - 1][bands[k - 1]];
        expected += survive;
        let numerator = SCALE + expected;
        let cost = total(k)?;
        if u128::from(numerator) * u128::from(best.2) > u128::from(best.1) * u128::from(cost) {
            best = (k, numerator, cost);
        }
    }
    Some(best.0)
}

/// The 35B lm_head (K6 MCG, 2048 -> 248320) measured on M5 in Q36-HEAD3-P22/HEAD4-P23.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn q36_head_lane_shape(input: i32, output: i32, k: usize, mcg: bool, m5: bool) -> bool {
    m5 && mcg && input == 2048 && output == 248_320 && k == 6
}

/// One unpadded pass over a lane-ordered input: H2 at three rows, F3 at four.
/// Returns `(mb, groups, nt)`; other rows, splits or SIMD widths keep the stock layout.
#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn q36_head_lane_layout(
    rows: i32,
    prepared: bool,
    splits: i32,
    simdgroups: i32,
) -> Option<(i32, i32, i32)> {
    (prepared && splits == 1 && simdgroups == 8 && matches!(rows, 3 | 4)).then_some((rows, 1, 1))
}

#[test]
fn q36_head_lane_setting_shape_and_layout_are_exact() {
    for (value, expected) in [
        (None, Some(true)),
        (Some("1"), Some(true)),
        (Some("0"), Some(false)),
        (Some(""), None),
        (Some("2"), None),
        (Some("01"), None),
        (Some("10"), None),
        (Some("true"), None),
        (Some("1 "), None),
        (Some(" 0"), None),
        (Some("１"), None),
        (Some("1\0"), None),
    ] {
        assert_eq!(q36_head_lane_setting(value), expected, "{value:?}");
    }
    assert!(q36_head_lane_shape(2048, 248_320, 6, true, true));
    for (input, output, k, mcg, m5) in [
        (2048, 248_320, 6, true, false),
        (2048, 248_320, 6, false, true),
        (2048, 248_320, 5, true, true),
        (2048, 248_320, 4, true, true),
        (2048, 248_320, 7, true, true),
        (2048, 248_192, 6, true, true),
        (2048, 151_936, 6, true, true),
        (5120, 248_320, 6, true, true),
        (2560, 248_320, 6, true, true),
        (4096, 248_320, 6, true, true),
        (2048, 2048, 6, true, true),
    ] {
        assert!(!q36_head_lane_shape(input, output, k, mcg, m5));
    }
    for rows in -1..=25 {
        let measured = matches!(rows, 3 | 4).then_some((rows, 1, 1));
        assert_eq!(q36_head_lane_layout(rows, true, 1, 8), measured);
        assert_eq!(q36_head_lane_layout(rows, false, 1, 8), None);
        for splits in [0, 2, 4] {
            assert_eq!(q36_head_lane_layout(rows, true, splits, 8), None);
        }
        for simdgroups in [2, 4, 16] {
            assert_eq!(q36_head_lane_layout(rows, true, 1, simdgroups), None);
        }
    }
    for rows in [i32::MIN, i32::MAX] {
        assert_eq!(q36_head_lane_layout(rows, true, 1, 8), None);
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(10)]
fn q36_head_lane_setting_is_strict() {
    let bytes: [u8; 4] = kani::any();
    let length = usize::from(kani::any::<u8>() % 5);
    let present: bool = kani::any();
    let decoded = std::str::from_utf8(&bytes[..length]);
    let value = decoded.unwrap_or("");
    let setting = q36_head_lane_setting(present.then_some(value));
    let expected = if !present || (length == 1 && bytes[0] == b'1') {
        Some(true)
    } else if length == 1 && bytes[0] == b'0' {
        Some(false)
    } else {
        None
    };
    assert_eq!(setting, expected);
    kani::cover!(!present && setting == Some(true));
    kani::cover!(present && setting == Some(true));
    kani::cover!(present && setting == Some(false));
    kani::cover!(present && length == 0 && setting.is_none());
    kani::cover!(present && length > 1 && setting.is_none());
    kani::cover!(present && decoded.is_err() && setting.is_none());
}

#[test]
fn mtp_post_norm_setting_is_exact() {
    for (value, expected) in [
        (None, Some(true)),
        (Some("0"), Some(false)),
        (Some("1"), Some(true)),
        (Some(""), None),
        (Some("2"), None),
        (Some("00"), None),
        (Some("01"), None),
        (Some("10"), None),
        (Some("true"), None),
        (Some("post"), None),
        (Some("1 "), None),
        (Some(" 1"), None),
        (Some("１"), None),
        (Some("1\0"), None),
    ] {
        assert_eq!(mtp_post_norm_setting(value), expected, "{value:?}");
    }
}

#[test]
fn mtp_evict_setting_is_exact() {
    for (value, expected) in [
        (None, Some(true)),
        (Some("0"), Some(false)),
        (Some("1"), Some(true)),
        (Some(""), None),
        (Some("2"), None),
        (Some("01"), None),
        (Some(" 1"), None),
        (Some("true"), None),
    ] {
        assert_eq!(mtp_evict_setting(value), expected, "{value:?}");
    }
}

#[test]
fn binary_setting_is_exact() {
    for default in [false, true] {
        assert_eq!(binary_setting(None, default), Some(default));
        assert_eq!(binary_setting(Some("0"), default), Some(false));
        assert_eq!(binary_setting(Some("1"), default), Some(true));
        for invalid in ["", "2", "01", " 1", "1 ", "true", "on", "１"] {
            assert_eq!(binary_setting(Some(invalid), default), None, "{invalid:?}");
        }
    }
}

#[test]
fn evict_band_matches_calibration_edges() {
    assert_eq!(evict_band(0.0), Some(4));
    assert_eq!(evict_band(f32::NEG_INFINITY), None);
    assert_eq!(evict_band(f32::NAN), None);
    assert_eq!(evict_band(f32::INFINITY), None);
    assert_eq!(evict_band(-100.0), Some(0));
    for (probability, band) in [(0.3f64, 0), (0.6, 1), (0.9, 2), (0.97, 3), (0.995, 4)] {
        assert_eq!(
            evict_band(f64::ln(probability) as f32),
            Some(band),
            "{probability}"
        );
    }
    for (index, edge) in EVICT_LOG_EDGES.into_iter().enumerate() {
        // An edge belongs to the band above it; the next float below does not.
        assert_eq!(evict_band(edge), Some(index + 1));
        assert_eq!(evict_band(f32::from_bits(edge.to_bits() + 1)), Some(index));
        let probability = [0.5f64, 0.8, 0.95, 0.99][index];
        assert!((f64::from(edge) - probability.ln()).abs() < 1e-7);
    }
}

/// Independent oracle of [`evict_width_for`]: floating-point expected tokens per microsecond
/// over every prefix, which must have a unique maximum.
#[cfg(test)]
fn evict_float_oracle(tables: &EvictTables, bands: &[usize]) -> usize {
    let width = bands.len();
    let cost = |k: usize| (tables.draft_us[width] + tables.verify_us[k] + tables.tail_us) as f64;
    let mut values = vec![1.0 / cost(0)];
    let (mut survive, mut expected) = (1.0f64, 0.0f64);
    for (k, &band) in bands.iter().enumerate() {
        survive *= tables.survival[k][band] as f64 / 1000.0;
        expected += survive;
        values.push((1.0 + expected) / cost(k + 1));
    }
    let best = values.iter().cloned().fold(f64::MIN, f64::max);
    assert!(
        values
            .iter()
            .filter(|&&v| (v - best).abs() < best * 1e-12)
            .count()
            == 1,
        "near tie for {bands:?}"
    );
    values.iter().position(|&v| v == best).unwrap()
}

/// How often each kept width wins over every band triple of a width-3 draft, each band
/// combination of widths 0 to 3 checked against [`evict_float_oracle`].
#[cfg(test)]
fn evict_choices(tables: &EvictTables) -> [usize; 4] {
    let mut chosen = [0usize; 4];
    for width in 0..=3usize {
        for code in 0..5usize.pow(width as u32) {
            let bands: Vec<usize> = (0..width)
                .map(|i| code / 5usize.pow(i as u32) % 5)
                .collect();
            let k = evict_width_for(tables, &bands, width).unwrap();
            assert_eq!(k, evict_float_oracle(tables, &bands), "{bands:?}");
            if width == 3 {
                chosen[k] += 1;
            }
        }
    }
    chosen
}

#[test]
fn qwen4_evict_tables_are_valid_and_provisional() {
    // every band combination agrees with the float oracle; with these costs the fourth
    // verification row is cheap next to a cycle, so full width is kept more often than with
    // the 3.6 tables ([0, 41, 14, 70])
    assert_eq!(evict_choices(&QWEN4_EVICT), [0, 30, 58, 37]);
    assert_eq!(evict_width_for(&QWEN4_EVICT, &[], 0), Some(0));
    assert_eq!(evict_width_for(&QWEN4_EVICT, &[0, 0, 0], 3), Some(1));
    // the borrowed survival keeps the 3.6 calibration until Q4M-DIAG replaces it
    assert_eq!(QWEN4_EVICT.survival, QWEN36_EVICT.survival);
    // invalid tables fail closed
    let mut zero = QWEN4_EVICT;
    zero.draft_us = [0; 4];
    zero.verify_us = [0; 4];
    zero.tail_us = 0;
    assert_eq!(evict_width_for(&zero, &[4], 1), None);
    let mut above = QWEN4_EVICT;
    above.survival[2][4] = 1_001;
    assert_eq!(evict_width_for(&above, &[4], 1), None);
    let mut overflow = QWEN4_EVICT;
    overflow.tail_us = u64::MAX;
    assert_eq!(evict_width_for(&overflow, &[4], 1), None);
}

#[test]
fn evict_width_matches_a_float_enumeration() {
    let oracle = |bands: &[usize]| {
        let width = bands.len();
        let cost = |k: usize| (EVICT_DRAFT_US[width] + EVICT_VERIFY_US[k] + EVICT_TAIL_US) as f64;
        let mut values = vec![1.0 / cost(0)];
        let (mut survive, mut expected) = (1.0f64, 0.0f64);
        for (k, &band) in bands.iter().enumerate() {
            survive *= EVICT_SURVIVAL[k][band] as f64 / 1000.0;
            expected += survive;
            values.push((1.0 + expected) / cost(k + 1));
        }
        let best = values.iter().cloned().fold(f64::MIN, f64::max);
        // No near-tie in this table: the float argmax must be unique.
        assert!(
            values
                .iter()
                .filter(|&&v| (v - best).abs() < best * 1e-12)
                .count()
                == 1
        );
        values.iter().position(|&v| v == best).unwrap()
    };
    let mut chosen = [0usize; 4];
    for width in 0..=3usize {
        for code in 0..5usize.pow(width as u32) {
            let bands: Vec<usize> = (0..width)
                .map(|i| code / 5usize.pow(i as u32) % 5)
                .collect();
            let k = evict_width(&bands, width).unwrap();
            assert_eq!(k, oracle(&bands), "{bands:?}");
            if width == 3 {
                chosen[k] += 1;
            }
        }
    }
    // With this calibration the first level always pays for itself (level-1 survival is at
    // least 36.8 %), so k = 0 only occurs for an empty draft; k = 1, 2 and 3 are all reachable.
    assert_eq!(chosen, [0, 41, 14, 70]);
    // Q4M-EVICT: the factored rule with the 3.6 tables is the 3.6 rule
    assert_eq!(evict_choices(&QWEN36_EVICT), chosen);
    assert_eq!(evict_width(&[4, 4, 4], 3), Some(3));
    assert_eq!(evict_width(&[0, 0, 0], 3), Some(1));
    assert_eq!(evict_width(&[], 0), Some(0));
    assert_eq!(evict_width(&[4, 4], 3), None);
    assert_eq!(evict_width(&[5], 1), None);
    assert_eq!(evict_width(&[4, 4, 4, 4], 4), None);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(10)]
fn mtp_evict_setting_is_strict() {
    let bytes: [u8; 4] = kani::any();
    let length = usize::from(kani::any::<u8>() % 5);
    let present: bool = kani::any();
    let decoded = std::str::from_utf8(&bytes[..length]);
    let value = decoded.unwrap_or("");
    let setting = mtp_evict_setting(present.then_some(value));
    let expected = if !present || (length == 1 && bytes[0] == b'1') {
        Some(true)
    } else if length == 1 && bytes[0] == b'0' {
        Some(false)
    } else {
        None
    };
    assert_eq!(setting, expected);
    kani::cover!(!present && setting == Some(true));
    kani::cover!(present && setting == Some(false));
    kani::cover!(present && setting == Some(true));
    kani::cover!(present && length > 1 && setting.is_none());
    kani::cover!(present && decoded.is_err() && setting.is_none());
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(6)]
fn evict_band_is_total_and_monotone() {
    let (a, b): (f32, f32) = kani::any();
    let (band_a, band_b) = (evict_band(a), evict_band(b));
    assert_eq!(band_a.is_some(), a.is_finite());
    if let Some(band) = band_a {
        assert!(band <= 4);
        assert_eq!(band == 4, a >= EVICT_LOG_EDGES[3]);
        assert_eq!(band == 0, a < EVICT_LOG_EDGES[0]);
    }
    if let (Some(x), Some(y)) = (band_a, band_b)
        && a <= b
    {
        assert!(x <= y);
    }
    kani::cover!(band_a == Some(0));
    kani::cover!(band_a == Some(2));
    kani::cover!(band_a == Some(4));
    kani::cover!(band_a.is_none());
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(6)]
fn evict_width_is_bounded_and_rejects_invalid_input() {
    let bands: [usize; 4] = kani::any();
    let length = usize::from(kani::any::<u8>() % 5);
    let width: usize = kani::any();
    kani::assume(width <= 5);
    let result = evict_width(&bands[..length], width);
    let valid = width <= 3 && length == width && bands[..length].iter().all(|&b| b <= 4);
    assert_eq!(result.is_some(), valid);
    if let Some(k) = result {
        assert!(k <= width);
        assert_eq!(k == 0, width == 0);
        if width == 3 && bands[..3].iter().all(|&b| b == 4) {
            assert_eq!(k, 3);
        }
    }
    kani::cover!(result == Some(0) && width == 0);
    kani::cover!(result == Some(1) && width == 3);
    kani::cover!(result == Some(2) && width == 3);
    kani::cover!(result == Some(3));
    kani::cover!(result.is_none() && width <= 3);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(10)]
fn mtp_post_norm_setting_is_strict() {
    let bytes: [u8; 4] = kani::any();
    let length = usize::from(kani::any::<u8>() % 5);
    let present: bool = kani::any();
    let decoded = std::str::from_utf8(&bytes[..length]);
    let value = decoded.unwrap_or("");
    let setting = mtp_post_norm_setting(present.then_some(value));
    let expected = if !present || (length == 1 && bytes[0] == b'1') {
        Some(true)
    } else if length == 1 && bytes[0] == b'0' {
        Some(false)
    } else {
        None
    };
    assert_eq!(setting, expected);
    kani::cover!(!present && setting == Some(true));
    kani::cover!(present && setting == Some(false));
    kani::cover!(present && setting == Some(true));
    kani::cover!(present && length == 0 && setting.is_none());
    kani::cover!(present && length > 1 && setting.is_none());
    kani::cover!(present && decoded.is_err() && setting.is_none());
}

#[cfg(kani)]
#[kani::proof]
fn q36_head_lane_layout_admission_and_grid() {
    let (input, output): (i32, i32) = kani::any();
    let k: usize = kani::any();
    let (mcg, m5, prepared): (bool, bool, bool) = kani::any();
    let shape = q36_head_lane_shape(input, output, k, mcg, m5);
    assert_eq!(
        shape,
        m5 && mcg && input == 2048 && output == 248_320 && k == 6
    );
    let (rows, splits, simdgroups): (i32, i32, i32) = kani::any();
    let layout = q36_head_lane_layout(rows, prepared, splits, simdgroups);
    if let Some((mb, groups, nt)) = layout {
        assert!(prepared && splits == 1 && simdgroups == 8);
        assert!(rows == 3 || rows == 4);
        // One pass, no padded row, the accumulator bound of the measured F3 kernel.
        assert_eq!((mb, groups, nt), (rows, 1, 1));
        assert!(mb * nt <= 4);
        let (group, row): (i32, i32) = kani::any();
        if (0..groups).contains(&group) && (0..mb).contains(&row) {
            assert!(group * mb + row < rows);
        }
        // Every output tile of the head is dispatched exactly once.
        let tiles = 248_320 / 16;
        assert_eq!(tiles % nt, 0);
        let threads = simdgroups * 32;
        let grid = (tiles / nt).checked_mul(threads);
        assert!(grid.is_some());
        let thread: i32 = kani::any();
        let column: i32 = kani::any();
        if let Some(grid) = grid
            && (0..grid).contains(&thread)
            && (0..nt).contains(&column)
        {
            assert!((thread / threads) * nt + column < tiles);
            kani::cover!(thread == grid - 1);
        }
        // The lane gather never leaves the 2048-wide input row.
        let index: u32 = kani::any();
        if index < 2048 {
            assert!(exl3_lane_source_index(index) < 2048);
        }
    } else {
        assert!(!prepared || splits != 1 || simdgroups != 8 || !(rows == 3 || rows == 4));
    }
    kani::cover!(shape);
    kani::cover!(!shape && m5 && mcg && input == 2048 && output == 248_320 && k == 5);
    kani::cover!(layout == Some((3, 1, 1)));
    kani::cover!(layout == Some((4, 1, 1)));
    kani::cover!(prepared && splits == 1 && simdgroups == 8 && rows == 2 && layout.is_none());
    kani::cover!(prepared && splits == 1 && simdgroups == 8 && rows == 5 && layout.is_none());
    kani::cover!(prepared && splits == 2 && simdgroups == 8 && rows == 3 && layout.is_none());
    kani::cover!(!prepared && splits == 1 && simdgroups == 8 && rows == 4 && layout.is_none());
}

#[cfg(any(all(feature = "mlx", feature = "chat"), test, kani))]
pub(crate) mod nano_exact;
