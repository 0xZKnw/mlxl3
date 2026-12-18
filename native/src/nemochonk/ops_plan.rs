// SPDX-License-Identifier: GPL-3.0-or-later
// Only the 512-way router uses the shared-weight GEMV. Other widths
// and incomplete four-row groups stay on MLX's column vector path.
fn nano_dense_prefix(rows: i32, width: i32) -> Option<i32> {
    if !(1..=2048).contains(&rows) {
        return None;
    }
    match width {
        24 | 72 => Some(0),
        512 => Some(rows - rows % 4),
        _ => None,
    }
}

fn nano_write_grid(rows: i32) -> Option<[i32; 3]> {
    (1..=2048).contains(&rows).then_some([768, rows, 1])
}

#[cfg(kani)]
#[kani::proof]
fn nano_exact_ops_fit() {
    let n: i32 = kani::any();
    let t: i32 = kani::any();
    let p = nano_dense_prefix(t, n);
    assert_eq!(
        p.is_some(),
        t >= 1 && t <= 2048 && (n == 24 || n == 72 || n == 512)
    );
    let y: i32 = kani::any();
    let x: i32 = kani::any();
    if let Some(p) = p {
        assert!(p >= 0 && p <= t && p % 4 == 0);
        assert_eq!(p > 0, t >= 4 && n == 512);
        if n == 512 {
            assert!(t - p < 4);
        }
        if (0..p / 4).contains(&y) {
            assert!(n == 512 && y * 4 + 3 < p);
            assert!((y * 4 + 3) * 3072 + 3071 < t * 3072);
            assert!((y * 4 + 3) * 512 + 511 < p * n);
            if (0..32).contains(&x) {
                assert!(x * 16 + 15 < n);
            }
            kani::cover!(t == 1924 && y == 480);
            kani::cover!(t - p == 3 && p == 2044);
        }
        kani::cover!(t == 1 && n == 512);
        kani::cover!(t == 2048 && n == 72);
    }
    let grid = nano_write_grid(t);
    assert_eq!(grid.is_some(), t > 0 && t <= 2048);
    if let Some([lanes, height, depth]) = grid {
        assert!(lanes % 128 == 0 && lanes * 4 == 3072 && height == t && depth == 1);
        // A combined writer and reader launches a single group per row.
        assert!(lanes % 32 == 0 && lanes / 32 == 24 && lanes <= 1024);
        assert!(t * 3 * 3072 * 4 <= 75_497_472);
        let s: i32 = kani::any();
        if (0..lanes).contains(&x) && (0..t).contains(&y) && (0..3).contains(&s) {
            assert!(x / 32 < 24 && x * 4 + 3 < 3072);
            kani::cover!(x / 32 == 23 && y == 1923 && t == 1924);
            kani::cover!(x % 32 == 24 && y == 0 && t == 2);
            assert!(y * 3072 + 4 * x + 3 < t * 3072);
            assert!((y * 3 + s) * 3072 + 4 * x + 3 < t * 3 * 3072);
            kani::cover!(x == 767 && y == 2047 && s == 2);
            kani::cover!(t == 1 && x == 0 && y == 0 && s == 0);
        }
    }
    kani::cover!(grid.is_none());
}

#[test]
fn nano_router_and_writer_respect_row_boundaries() {
    for rows in 1..=2048 {
        assert_eq!(nano_write_grid(rows), Some([768, rows, 1]));
        assert_eq!(nano_dense_prefix(rows, 24), Some(0));
        assert_eq!(nano_dense_prefix(rows, 72), Some(0));
        assert_eq!(nano_dense_prefix(rows, 512), Some(rows / 4 * 4));
        assert_eq!(nano_dense_prefix(rows, 511), None);
    }
    for rows in [i32::MIN, 0, 2049, i32::MAX] {
        assert_eq!(nano_write_grid(rows), None);
        assert_eq!(nano_dense_prefix(rows, 512), None);
    }
}
