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

#[cfg(kani)]
#[kani::proof]
fn nano_buffers_fit() {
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

// The approximate block path must not alter the target verified by MTP.
fn nano_block_allowed(block: usize, mtp: bool) -> bool {
    block <= 128 && (!mtp || block == 0)
}

#[test]
fn nano_blocks_and_mtp_are_exclusive() {
    for n in (0..=129).chain([usize::MAX]) {
        assert_eq!(nano_block_allowed(n, true), n == 0);
        assert_eq!(nano_block_allowed(n, false), n < 129);
    }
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
    let request: usize = kani::any();
    let head: bool = kani::any();
    let allowed = nano_block_allowed(request, head);
    assert_eq!(allowed, request == 0 || (!head && request < 129));
    kani::cover!(head && request == 128 && !allowed);
    kani::cover!(!head && request == 128 && allowed);
    kani::cover!(head && allowed);
    let n: usize = kani::any();
    let block: usize = kani::any();
    let tail: usize = kani::any();
    kani::assume(n > 0 && n <= TEXT_CONTEXT && block <= 128 && tail >= 1 && tail <= 16);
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
    kani::cover!(n == 131071 && block == 128 && boundary == 130944);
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
    for n in 1..=TEXT_CONTEXT {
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
