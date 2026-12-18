// SPDX-License-Identifier: GPL-3.0-or-later
fn valid_nano_batch(n: usize, ids: usize, scores: usize) -> bool {
    (1..=128).contains(&n) && ids == n * 10 && scores == n * 10
}

#[cfg(kani)]
#[kani::proof]
fn nano_buffers_fit() {
    let n: usize = kani::any();
    let ids: usize = kani::any();
    let scores: usize = kani::any();
    let valid = valid_nano_batch(n, ids, scores);
    if valid {
        assert!(n > 0 && n <= 128);
        assert!(ids == n * 10 && scores == ids && ids * 4 <= 5120);
        assert!(n * 768 * 2 <= 196608 && n * 768 * 4 <= 393216);
    }
    kani::cover!(valid && n == 1);
    kani::cover!(valid && n == 128);
    kani::cover!(!valid && n == usize::MAX);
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
        assert!(n - p <= 11);
    }
    kani::cover!(boundary == 128 && p > boundary);
    kani::cover!(boundary == 0 && p > 0);
    assert!(p == 0 || (block > 0 && p + tail <= n && p + tail + 3 >= n));
    kani::cover!(n == 1 && p == 0);
    kani::cover!(block == 128 && p == 128 && n == 134);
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
                assert!((1..=11).contains(&(n - prefix)));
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
