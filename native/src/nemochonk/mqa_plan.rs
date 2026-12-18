// SPDX-License-Identifier: GPL-3.0-or-later
// Only the query positions beyond the previous KV prefix are computed.
fn nano_mqa_prefix(heads: i32, total: i32) -> Option<i32> {
    if (1..=2048).contains(&total) && heads >= 16 && heads <= total * 16 && heads % 16 == 0 {
        Some(total - heads / 16)
    } else {
        None
    }
}

// Absolute positions already processed (including an optional KV prefix)
// and the number of KV rows available to this call. Bounds are exclusive.
fn nano_mqa_window(done: i32, total: i32) -> Option<i32> {
    if done < 0 || done >= total || total > 2048 {
        return None;
    }
    // MLX 0.32.2, Metal NAX with TF32, matmul.cpp split-K dispatch.
    // QK splits 256 in half only with 2..127 keys and fewer than 128
    // queries (7 positions x 16 heads). With 1 key MLX calls GEMV.
    // AV starts splitting at 513 keys: variable halves through 1024
    // and fixed 1024 partitions above that if M <= 512 (32 positions).
    let end = match done {
        0 => 1,
        1..=126 => (done + 7).min(127),
        127..=511 => (done + 128).min(512),
        512..=1023 => (done + 128).min(1024),
        _ => done + 32,
    };
    Some(end.min(total))
}

#[cfg(kani)]
#[kani::proof]
fn nano_mqa_ranges() {
    let done: i32 = kani::any();
    let total: i32 = kani::any();
    let heads: i32 = kani::any();
    let old = nano_mqa_prefix(heads, total);
    assert_eq!(
        old.is_some(),
        heads > 0 && heads % 16 == 0 && heads / 16 <= total && total <= 2048
    );
    if let Some(old) = old {
        assert!(old >= 0 && old < total && heads == (total - old) * 16);
        assert!(heads * 256 <= 8_388_608);
        kani::cover!(old == 0 && total == 1924);
        kani::cover!(old == 2047);
    }
    let end = nano_mqa_window(done, total);
    assert_eq!(end.is_some(), done >= 0 && done < total && total <= 2048);
    if let Some(end) = end {
        let n = end - done;
        assert!(done < end && end <= total && (1..=128).contains(&n));
        assert!(n * 16 * end <= 4_194_304);
        if (513..=1024).contains(&end) {
            assert!(end - n >= 512);
            assert!(n * 16 * end <= 2_097_152);
            assert!(n * 16 * 256 <= 524_288);
        }
        let row: i32 = kani::any();
        if done < row && row <= end {
            let m = n * 16;
            assert_eq!(row == 1, end == 1);
            assert_eq!(row < 128, end < 128 && m < 128);
            assert_eq!(row <= 512, end <= 512);
            assert_eq!(row <= 1024, end <= 1024);
            assert!(row <= 1024 || m <= 512);
            let start = (row - done - 1) * end + row;
            assert!(start > 0 && start <= n * end);
            kani::cover!(row == 1 && end == 1);
            kani::cover!(row == 127 && n == 7);
            kani::cover!(row == 128 && n == 128);
            kani::cover!(row == 512 && end == 512);
            kani::cover!(row == 513 && n == 128);
            kani::cover!(row == 1024 && end == 1024);
            kani::cover!(row == 1025 && n == 32);
            kani::cover!(row == 2048 && end == 2048);
        }
    }
    kani::cover!(end.is_none() && done == i32::MIN);
}

#[test]
fn nano_mqa_windows_keep_scalar_partition_boundaries() {
    for heads in [i32::MIN, -16, 0, 15, 17, 32769, i32::MAX] {
        assert_eq!(nano_mqa_prefix(heads, 2048), None);
    }
    for pair in [(i32::MIN, 0), (0, 0), (2, 1), (10, 2049), (0, i32::MAX)] {
        assert_eq!(nano_mqa_window(pair.0, pair.1), None);
    }
    for total in 1..=2048 {
        for done in 0..total {
            assert_eq!(nano_mqa_prefix((total - done) * 16, total), Some(done));
            let end = nano_mqa_window(done, total).unwrap();
            let m = (end - done) * 16;
            assert!(done < end && end <= total && m <= 2048);
            for keys in [done + 1, end] {
                assert_eq!(keys == 1, end == 1);
                assert_eq!(256 > 2 * keys.max(16), 256 > 2 * m.max(end));
                assert_eq!(keys > 512, end > 512);
                assert_eq!(keys > 1024, end > 1024);
                if keys > 1024 {
                    assert!(end > 2 * m.max(256));
                }
            }
        }
        assert_eq!(nano_mqa_window(total, total), None);
    }
}
