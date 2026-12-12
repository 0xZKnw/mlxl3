//! Exact Mia v2 GDN prefill geometries. One output column tile belongs to one projection.
pub(crate) fn projections(input: i32, widths: &[i32], bits: usize, mul1: bool) -> bool {
    input == 2048 && widths == [8192, 4096] && bits == 5 && mul1
}

/// Limit the new convolution kernel specializations to three frequent prompt tails.
pub(crate) fn tail(rows: i32) -> bool {
    matches!(rows, 63 | 64 | 128)
}

#[test]
fn mia_gdn_prefill_boundaries() {
    assert!(projections(2048, &[8192, 4096], 5, true));
    assert!(!projections(2048, &[4096, 8192], 5, true));
    assert!(!projections(2048, &[8192, 4096], 6, true));
    assert!(!projections(2048, &[8192, 4096], 5, false));
    for rows in 0..=513 {
        assert_eq!(tail(rows), [63, 64, 128].contains(&rows));
    }
}

#[cfg(kani)]
#[kani::proof]
fn mia_gdn_prefill_domains() {
    let rows: i32 = kani::any();
    let input: i32 = kani::any();
    let widths: [i32; 2] = kani::any();
    let bits: usize = kani::any();
    let mul1: bool = kani::any();
    if projections(input, &widths, bits, mul1) {
        assert_eq!(input, 2048);
        assert!(mul1 && bits == 5);
        assert_eq!(widths[0] / 32, 256);
        assert_eq!((widths[0] + widths[1]) / 32, 384);
        assert_eq!(widths[0] % 128 + widths[1] % 128, 0);
        kani::cover!(true);
    }
    assert_eq!(tail(rows), rows == 63 || rows == 64 || rows == 128);
    kani::cover!(tail(rows));
    kani::cover!(!tail(rows));
}
