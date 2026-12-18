// SPDX-License-Identifier: GPL-3.0-or-later
const NANO_VOCAB: usize = 262_144;

fn nano_embedding_id(token: usize) -> Option<u32> {
    if token < NANO_VOCAB {
        Some(token as u32)
    } else {
        None
    }
}

fn valid_nano_embedding_rows(n: usize) -> bool {
    (1..=128).contains(&n)
}

fn valid_nano_batch(n: usize, ids: usize, scores: usize) -> bool {
    (1..=128).contains(&n) && ids == n * 10 && scores == n * 10
}

// Flatten the host inputs for up to 16 chronological blocks. Every GPU
// dispatch still uses the original 128-row scratch allocation.
fn valid_nano_span(n: usize, ids: usize, scores: usize, elements: usize) -> bool {
    (1..=2048).contains(&n) && ids == n * 10 && scores == ids && elements == n * 768
}

// A complete safetensors shard can be legal for scalar reads while its
// byte layout cannot be passed to the native Metal loader. End offsets
// are exclusive. The partition and multiplier checks still run on use.
fn nano_native_span(base: u64, offsets: [u64; 2], marker: bool) -> bool {
    let alignment = if marker { 4 } else { 8 };
    (16..=8 + (8 << 20)).contains(&base)
        && base.is_multiple_of(8)
        && offsets[0] < offsets[1]
        && offsets[0].is_multiple_of(alignment)
        && offsets[1] <= u64::from(u32::MAX) - base
}

#[cfg(kani)]
#[kani::proof]
fn nano_native_ranges() {
    let base: u64 = kani::any();
    let offsets: [u64; 2] = kani::any();
    let marker: bool = kani::any();
    let selected = nano_native_span(base, offsets, marker);
    let absolute = u128::from(base) + u128::from(offsets[0]);
    let end = u128::from(base) + u128::from(offsets[1]);
    let aligned = absolute % (if marker { 4 } else { 8 }) == 0;
    assert_eq!(
        selected,
        base >= 16
            && base <= 8388616
            && base % 8 == 0
            && absolute < end
            && end <= u128::from(u32::MAX)
            && aligned
    );
    if selected {
        let start = base + offsets[0];
        let stop = base + offsets[1];
        assert!((start as u32) < (stop as u32));
        assert_eq!(u64::from(start as u32), start);
        assert_eq!(u64::from(stop as u32), stop);
        kani::cover!(marker && start % 8 == 4);
        kani::cover!(!marker && base == 8388616 && offsets[0] == 0 && stop == u64::from(u32::MAX));
    }
    kani::cover!(!selected && base == 16 && absolute == 20 && !marker && end == 1556);
    kani::cover!(!selected && base == 8388624 && offsets[0] == 0 && offsets[1] == 4);
    kani::cover!(!selected && base == 16 && offsets[1] == u64::MAX);
}

// NanoShard uses one pinned handle per routed layer. A new handle may
// not be shared across layers. Existing handles must remain unchanged.
fn accept_nano_bank(banks: &mut [Option<usize>], layer: usize, file: usize) -> bool {
    match banks.get(layer) {
        None => false,
        Some(Some(old)) => *old == file,
        Some(None) if banks.contains(&Some(file)) => false,
        Some(None) => {
            banks[layer] = Some(file);
            true
        }
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(74)]
fn nano_bank_partition() {
    // All layer slots, including the non-routed ones. No assumptions on
    // uniqueness or validity of the supplied array, file, layer or witness.
    let mut banks: [Option<usize>; PATTERN.len()] = kani::any();
    let before = banks;
    let layer: usize = kani::any();
    let file: usize = kani::any();
    let witness: usize = kani::any();
    let ok = accept_nano_bank(&mut banks, layer, file);
    let old = before.get(layer);
    let first = before.iter().position(|v| *v == Some(file));
    assert_eq!(
        ok,
        match old {
            None => false,
            Some(Some(v)) => *v == file,
            Some(None) => first.is_none(),
        }
    );
    if ok {
        assert_eq!(banks[layer], Some(file));
    }
    if witness < banks.len() && (!ok || witness != layer) {
        assert_eq!(before[witness], banks[witness]);
    }
    kani::cover!(ok && old == Some(&None) && layer == PATTERN.len() - 1);
    kani::cover!(ok && old == Some(&Some(file)));
    kani::cover!(!ok && old == Some(&None) && first.is_some());
    kani::cover!(!ok && matches!(old, Some(Some(_))));
    kani::cover!(!ok && layer == usize::MAX);
}

// Accepted I16 trellis shapes. W1 is always K2, W2 may be K1 or K2.
fn nano_exact_trellis(up: bool, shape: &[usize]) -> bool {
    if up {
        shape == [48, 256, 32]
    } else {
        matches!(shape, [256, 48, 16 | 32])
    }
}

#[cfg(kani)]
#[kani::proof]
fn nano_buffers_fit() {
    let up: bool = kani::any();
    let dimensions: [usize; 3] = kani::any();
    let [a, b, c] = dimensions;
    let valid = nano_exact_trellis(up, &dimensions);
    assert_eq!(
        valid,
        (up && a == 48 && b == 256 && c == 32)
            || (!up && a == 256 && b == 48 && (c == 16 || c == 32))
    );
    if valid {
        let bytes = a * b * c * 2;
        assert!(bytes == 786432 || (!up && bytes == 393216));
        kani::cover!(up);
        kani::cover!(!up && c == 16);
        kani::cover!(!up && c == 32);
    }
    kani::cover!(!valid && c == usize::MAX);
    let n: usize = kani::any();
    let token: usize = kani::any();
    let row = nano_embedding_id(token);
    assert_eq!(row.is_some(), token < 262_144);
    if let Some(id) = row {
        assert_eq!(id as usize, token);
        assert!((token + 1) * HIDDEN * 2 <= 1_610_612_736);
    }
    let rows = valid_nano_embedding_rows(n);
    assert_eq!(rows, n > 0 && n <= 128);
    if rows {
        assert!(n as i32 > 0 && n * HIDDEN * 2 <= 786_432);
    }
    kani::cover!(rows && n == 128 && token == 262_143);
    kani::cover!(rows && n == 1 && token == 0);
    kani::cover!(!rows && n == 129 && token == usize::MAX);
    let ids: usize = kani::any();
    let scores: usize = kani::any();
    let valid = valid_nano_batch(n, ids, scores);
    if valid {
        assert!(n > 0 && n <= 128);
        assert!(ids == n * 10 && scores == ids && ids * 4 <= 5120);
        assert!(n * 768 * 2 <= 196608 && n * 768 * 4 <= 393216);
    }
    let elements: usize = kani::any();
    let start: usize = kani::any();
    let span = valid_nano_span(n, ids, scores, elements);
    if span {
        assert!(n > 0 && n <= 2048 && ids == scores && ids <= 20480);
        assert!(elements == n * 768 && elements * 4 <= 6291456);
        if start < n && start % 128 == 0 {
            let count = (n - start).min(128);
            assert!(valid_nano_batch(count, count * 10, count * 10));
            assert!((start + count) * 768 <= elements && (start + count) * 10 <= ids);
            assert!(start + 128 >= n || count == 128);
        }
    }
    kani::cover!(span && n == 2048 && start == 1920);
    kani::cover!(span && n == 129 && start == 128);
    kani::cover!(valid && n == 1);
    kani::cover!(valid && n == 128);
    kani::cover!(!valid && n == usize::MAX);
}

// At most eight reserved positions plus three carried over from a short block.
fn valid_nano_suffix(rows: usize) -> bool {
    (1..=11).contains(&rows)
}

fn nano_prefix(n: usize, block: usize, tail: usize) -> usize {
    if block == 0 || tail == 0 {
        return 0;
    }
    let count = n.saturating_sub(tail);
    let partial = count % block;
    if partial < 4 { count - partial } else { count }
}

// A shorter final block can change the projection shapes on the next turn.
fn nano_checkpoint_end(prefix: usize, block: usize) -> usize {
    if block == 128 {
        prefix - prefix % 128
    } else {
        0
    }
}

#[cfg(kani)]
#[kani::proof]
fn nano_prefix_bounds() {
    let n: usize = kani::any();
    let block: usize = kani::any();
    let tail: usize = kani::any();
    kani::assume(n > 0 && n <= 2048 && block <= 128 && tail >= 1 && tail <= 16);
    let p = nano_prefix(n, block, tail);
    assert!(p < n);
    assert!(p + 1 <= n);
    let boundary = nano_checkpoint_end(p, block);
    assert!(boundary <= p && boundary % 128 == 0);
    assert!(block == 128 || boundary == 0);
    assert!(block != 128 || p - boundary < 128);
    if p > 0 && (tail == 4 || tail == 8) {
        let rows = n - p;
        assert!(valid_nano_suffix(rows));
        assert!(rows * 24 * 3 * 128 <= 101376);
        let row: usize = kani::any();
        if row < rows {
            assert!(row as i32 >= 0 && (row as i32 + 1) <= rows as i32);
            assert!((row + 1) * 1536 <= rows * 24 * 64);
        }
        kani::cover!(block == 128 && rows == 11 && row == 10);
        kani::cover!(block == 128 && rows == 4 && row == 0);
    }
    kani::cover!(boundary == 128 && p > boundary);
    kani::cover!(boundary == 0 && p > 0);
    assert!(p == 0 || (block > 0 && p + tail <= n && p + tail + 3 >= n));
    kani::cover!(n == 1 && p == 0);
    kani::cover!(block == 128 && p == 128 && n == 134);
}

#[test]
fn nano_embedding_inputs_are_checked_before_narrowing() {
    for token in 0..262_144 {
        assert_eq!(nano_embedding_id(token), Some(token as u32));
    }
    for token in [262_144, 1usize << 32, usize::MAX] {
        assert_eq!(nano_embedding_id(token), None);
    }
    for n in [0, 129, usize::MAX] {
        assert!(!valid_nano_embedding_rows(n));
    }
    for n in 1..=128 {
        assert!(valid_nano_embedding_rows(n));
    }
}

#[test]
fn nano_prefix_preserves_the_suffix_and_absorbs_small_remainders() {
    for n in 1..=2048 {
        for block in 0..=128 {
            let tail = if n < 32 { 4 } else { 8 };
            let prefix = nano_prefix(n, block, tail);
            assert!(prefix < n);
            let boundary = nano_checkpoint_end(prefix, block);
            assert!(boundary <= prefix && boundary.is_multiple_of(128));
            assert!(if block == 128 {
                prefix - boundary < 128
            } else {
                boundary == 0
            });
            if prefix > 0 {
                assert!(valid_nano_suffix(n - prefix));
            }
            if block == 0 || n <= tail {
                assert_eq!(prefix, 0);
            } else {
                assert!((tail..=tail + 3).contains(&(n - prefix)));
                assert!(prefix.is_multiple_of(block) || prefix % block >= 4);
            }
        }
    }
    assert_eq!(nano_prefix(138, 128, 8), 128);
    assert_eq!(nano_prefix(140, 128, 8), 132);
    assert!(valid_nano_batch(128, 1280, 1280));
    assert!(!valid_nano_batch(129, 1290, 1290));
    assert!(!valid_nano_batch(128, 1280, 1279));
}

#[test]
fn nano_span_limits_host_inputs_and_keeps_each_gpu_batch_bounded() {
    for n in 1usize..=2048 {
        assert!(valid_nano_span(n, n * 10, n * 10, n * 768));
        assert!(!valid_nano_span(n, n * 10, n * 10 - 1, n * 768));
        assert!(!valid_nano_span(n, n * 10, n * 10, n * 768 - 1));
        for offset in (0..n).step_by(128) {
            let count = (n - offset).min(128);
            assert!(valid_nano_batch(count, count * 10, count * 10));
        }
    }
    assert!(!valid_nano_span(0, 0, 0, 0));
    assert!(!valid_nano_span(2049, 20490, 20490, 2049 * 768));
    assert!(!valid_nano_span(usize::MAX, 0, 0, 0));
}

fn valid_nano_exact_rows(rows: usize) -> bool {
    (1..=2048).contains(&rows)
}

#[cfg(kani)]
#[kani::proof]
fn nano_exact_rows_fit() {
    let n: usize = kani::any();
    let valid = valid_nano_exact_rows(n);
    assert_eq!(valid, n > 0 && n <= 2048);
    if valid {
        let t = n as i32;
        assert!(t > 0 && t as usize == n);
        assert!(valid_nano_span(n, n * TOP, n * TOP, n * LATENT));
        assert!(n * EXPERTS <= 1_048_576);
        assert!(t * 3 * 3072 <= 18_874_368);
        assert!(t * 16 * 256 <= 8_388_608);
        let row: usize = kani::any();
        if row < n {
            assert!(row + 3 < n + 3);
            assert!((row + 1) * 24 * 3 * 128 <= 18_874_368);
            assert!((row + 1) * TOP <= n * TOP);
            assert!(row * EXPERTS + 511 < n * EXPERTS);
        }
        kani::cover!(n == 2048 && row == 2047);
        kani::cover!(n == 1 && row == 0);
    }
    kani::cover!(!valid && n == usize::MAX);
}

include!("mqa_plan.rs");

include!("conv_plan.rs");
include!("ops_plan.rs");
include!("route_plan.rs");

include!("first_plan.rs");
