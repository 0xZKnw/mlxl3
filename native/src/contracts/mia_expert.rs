/// Gate and up share a bank. Both it and down must have exactly two integer
/// bits, with the checkpoint's full intermediate width.
pub(crate) fn bank(dims: [i32; 5], rates: [usize; 2], integer_mul1_silu: bool) -> bool {
    integer_mul1_silu && dims == [2048, 512, 512, 256, 8] && rates == [2, 2]
}

pub(crate) fn compact_rows(rows: i32, enabled: bool) -> bool {
    enabled && (32..64).contains(&rows)
}

#[test]
fn mia_prefill_expert_boundaries() {
    assert!(bank([2048, 512, 512, 256, 8], [2, 2], true));
    assert!(!bank([2048, 512, 510, 256, 8], [2, 2], true));
    assert!(!bank([2048, 512, 512, 256, 8], [2, 3], true));
    for (rows, use_reader) in [(31, false), (32, true), (63, true), (64, false)] {
        assert_eq!(compact_rows(rows, true), use_reader);
        assert!(!compact_rows(rows, false));
    }
}

#[cfg(kani)]
#[kani::proof]
fn mia_prefill_expert_admission() {
    let dims: [i32; 5] = kani::any();
    let rates: [usize; 2] = kani::any();
    let codec: bool = kani::any();
    let rows: i32 = kani::any();
    let selected = bank(dims, rates, codec);
    if selected {
        assert!(codec && rates[0] == 2 && rates[1] == 2);
        assert!(dims[0] == 2048 && dims[1] == 512 && dims[2] == dims[1]);
        assert!(dims[3] == 256 && dims[4] == 8);
    }
    assert_eq!(
        compact_rows(rows, selected),
        selected && rows >= 32 && rows <= 63
    );
    kani::cover!(selected && rows == 32);
    kani::cover!(selected && rows == 63);
    kani::cover!(!selected && rows == 48);
    kani::cover!(selected && rows == 64);
}
