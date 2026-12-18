//! Geometry of the one-row-equivalent Nano MCG projection on the M5.

pub(crate) const LIMIT: i32 = 2048;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Plan {
    pub(crate) padded: i32,
    pub(crate) depth: i32,
    pub(crate) stride: i32,
    pub(crate) span: i32,
}

pub(crate) struct Grid {
    pub(crate) unpack: i32,
    pub(crate) groups: i32,
    pub(crate) threads: i32,
}

impl Plan {
    // When the whole 128-column Hadamard fits in one group, all eight
    // adjacent SIMD tiles can share its FP16 input in threadgroup memory.
    pub(crate) fn grid(self, output: i32, epilogue: bool) -> Grid {
        let width = if epilogue { 128 } else { 64 };
        Grid {
            unpack: output * self.span / 8,
            groups: output / width,
            threads: width * 2,
        }
    }
}

// Only external, single-split FP32 results with no bias use this epilogue.
// The FFN junction needs the pre-Hadamard FP32 products and bypasses it.
pub(crate) fn nano_epilogue(input: i32, output: i32, k: usize, splits: i32) -> bool {
    splits == 1
        && matches!(
            (input, output, k),
            (768 | 1536, 3072, 5) | (3072, 3072 | 4096 | 4608 | 9216, 4)
        )
}

#[test]
fn nano_epilogue_requires_a_supported_single_split() {
    for (input, output, rate) in [
        (768, 3072, 5),
        (1536, 3072, 5),
        (3072, 3072, 4),
        (3072, 4096, 4),
        (3072, 4608, 4),
        (3072, 9216, 4),
    ] {
        assert!(nano_epilogue(input, output, rate, 1));
        for other in [0, 2, 4, 8, i32::MAX] {
            assert!(!nano_epilogue(input, output, rate, other));
        }
        assert!(!nano_epilogue(input, output, 9 - rate, 1));
        assert!(!nano_epilogue(input + 1, output, rate, 1));
        assert!(!nano_epilogue(input, output - 1, rate, 1));
        let p = plan(1924, input, output, 1).unwrap();
        let g = p.grid(output, true);
        assert_eq!((g.groups, g.threads), (output / 128, 256));
        assert_eq!(g.unpack, p.grid(output, false).unpack);
    }
    for (input, output) in [
        (4096, 3072),
        (3072, 12288),
        (3072, 768),
        (3072, 256),
        (3072, 1536),
    ] {
        for k in [4, 5] {
            assert!(!nano_epilogue(input, output, k, 1));
        }
    }
}

// One row is sent to the ordinary decoder. Each split of the scalar product
// contains 128 independent dot products. The M5 MMA instruction processes
// eight terms at a time, and four 8x8 products form one output tile.
pub(crate) fn plan(rows: i32, input: i32, output: i32, splits: i32) -> Option<Plan> {
    if !(2..=LIMIT).contains(&rows) || !(128..=12_288).contains(&output) || output % 128 != 0 {
        return None;
    }
    let depth = match (input, splits) {
        (768, 1) | (3072, 4) => 6,
        (1536, 1) | (3072, 2) => 12,
        (3072, 1) | (12_288, 4) => 24,
        (4096, 1) => 32,
        _ => return None,
    };
    let stride = ((depth + 7) / 8) * 8;
    Some(Plan {
        padded: ((rows + 15) / 16) * 16,
        depth,
        stride,
        span: stride * 128 * splits,
    })
}

// The Metal self-test returns one nonzero lane number for each matching
// fragment. A failed, empty or incomplete probe must keep the scalar path.
pub(crate) fn hybrid_layout(flags: &[u32]) -> bool {
    flags.len() == 32
        && flags
            .iter()
            .enumerate()
            .all(|(lane, &flag)| flag == lane as u32 + 1)
}

#[test]
fn rejects_partial_or_mismatched_gpu_probes() {
    let mut flags: [u32; 32] = std::array::from_fn(|i| i as u32 + 1);
    assert!(hybrid_layout(&flags));
    for n in 0..32 {
        assert!(!hybrid_layout(&flags[..n]));
        flags[n] ^= 1;
        assert!(!hybrid_layout(&flags));
        flags[n] ^= 1;
    }
    assert!(!hybrid_layout(&[0; 33]));
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(34)]
fn exact_prefill_dense_layout() {
    let flags: [u32; 32] = kani::any();
    let lane: u8 = kani::any();
    let i = usize::from(lane % 32);
    if hybrid_layout(&flags) {
        assert_eq!(flags[i], i as u32 + 1);
        kani::cover!(i == 31);
    } else {
        kani::cover!(flags[0] == 0);
        kani::cover!(flags[0] == 1 && flags[31] == 0);
    }
    assert!(!hybrid_layout(&flags[..i]));
}

#[test]
fn accepts_full_and_partial_groups_only_within_the_nano_budget() {
    for (input, splits) in [
        (768, 1),
        (1536, 1),
        (3072, 1),
        (3072, 2),
        (3072, 4),
        (4096, 1),
        (12288, 4),
    ] {
        for n in 2..=2048 {
            let expected = (n..=2048).find(|v| v % 16 == 0).unwrap();
            let p = plan(n, input, 3072, splits).unwrap();
            assert_eq!(p.padded, expected);
            let grid = p.grid(3072, false);
            assert_eq!(grid.groups * 64, 3072);
            assert_eq!(grid.unpack * 8, 3072 * p.span);
            assert_eq!(p.depth * splits * 128, input);
            assert!(p.stride % 8 == 0 && (0..8).contains(&(p.stride - p.depth)));
            assert_eq!(p.span, p.stride * 128 * splits);
        }
    }
    for n in [i32::MIN, -1, 0, 1, 2049, i32::MAX] {
        assert_eq!(plan(n, 3072, 3072, 1), None);
    }
    for d in [i32::MIN, -128, 0, 1, 127, 129, 12_416, i32::MAX] {
        assert_eq!(plan(4, d, 3072, 1), None);
        assert_eq!(plan(4, 3072, d, 1), None);
    }
    for s in [-1, 0, 3, 5, 8, i32::MAX] {
        assert_eq!(plan(4, 3072, 3072, s), None);
    }
}

#[cfg(kani)]
#[kani::proof]
fn exact_prefill_dense_storage() {
    let rows: i32 = kani::any();
    let input: i32 = kani::any();
    let output: i32 = kani::any();
    let splits: i32 = kani::any();
    let result = plan(rows, input, output, splits);
    let valid_input = match splits {
        1 => matches!(input, 768 | 1536 | 3072 | 4096),
        2 => input == 3072,
        4 => matches!(input, 3072 | 12288),
        _ => false,
    };
    assert_eq!(
        result.is_some(),
        rows >= 2
            && rows <= 2048
            && valid_input
            && output > 0
            && output <= 12288
            && output % 128 == 0
    );
    if let Some(p) = result {
        let n = p.padded;
        assert!(n % 16 == 0 && n >= rows && n - rows < 16 && n <= LIMIT);
        assert_eq!(p.depth * 128 * splits, input);
        assert!(p.stride % 8 == 0 && p.stride >= p.depth && p.stride - p.depth < 8);
        assert_eq!(p.span, p.stride * 128 * splits);
        assert!(p.span >= input && p.span <= 12288);
        // The prefill caller provides and consumes FP32 rows.
        assert!(rows * input * 4 <= 100_663_296);
        assert!(rows * output * 4 <= 100_663_296);
        assert!(n * p.span * 2 <= 50_331_648);
        assert!(output * p.span * 2 <= 301_989_888);
        assert!(n * splits * output * 4 <= 402_653_184);
        assert!(input / 16 * (output / 16) * 40 * 4 <= 94_371_840);
        let k: usize = kani::any();
        let allowed = nano_epilogue(input, output, k, splits);
        let short = k == 5 && (input == 768 || input == 1536) && output == 3072;
        let wide = k == 4
            && input == 3072
            && (output == 3072 || output == 4096 || output == 4608 || output == 9216);
        assert_eq!(allowed, splits == 1 && (short || wide));
        let epilogue = allowed && kani::any::<bool>();
        let grid = p.grid(output, epilogue);
        assert!(grid.unpack > 0 && grid.unpack % 256 == 0);
        assert!(grid.groups > 0 && grid.groups * grid.threads <= 24_576);
        assert_eq!(grid.unpack * 8, output * p.span);
        assert_eq!(grid.groups * grid.threads, 2 * output);
        if epilogue {
            assert_eq!(splits, 1);
            assert_eq!(grid.threads, 256);
            assert_eq!(grid.groups * 128, output);
            let block: i32 = kani::any();
            let tile: i32 = kani::any();
            let lane: i32 = kani::any();
            let group: i32 = kani::any();
            if block >= 0
                && block < grid.groups
                && tile >= 0
                && tile < n / 16
                && lane >= 0
                && lane < 32
                && group >= 0
                && group < 8
            {
                let r = group + if kani::any::<bool>() { 8 } else { 0 };
                assert!(r * 32 + lane < 512);
                let last = block * 32 + lane;
                assert!(last * 4 + 3 < output);
                let dst = ((tile * 16 + r) * (output / 4) + last) * 4;
                assert!(dst >= 0 && dst + 3 < n * output);
                kani::cover!(dst + 4 == n * output && output == 9216);
            }
            kani::cover!(short);
            kani::cover!(wide);
        } else {
            assert_eq!(grid.groups * 64, output);
            assert_eq!(grid.threads, 128);
            kani::cover!(allowed);
        }
        kani::cover!(grid.groups == 192);
        kani::cover!(grid.groups == 2);
        kani::cover!(n == 2048 && rows == 2033 && output == 12288);
        kani::cover!(rows == 1924 && n == 1936 && p.depth == 24);
        kani::cover!(n == 16 && rows == 2 && p.depth == 6);
        kani::cover!(p.depth == 12 && splits == 2);
        kani::cover!(p.depth == 32);
    }
    kani::cover!(rows == i32::MAX && result.is_none());
}

pub(crate) fn nano_ffn_launch(n: i32, channels: i32, splits: i32) -> Option<(i32, i32)> {
    if !(2..=LIMIT).contains(&n) || !matches!(channels, 4096 | 12288) || splits != 1 {
        return None;
    }
    Some((channels / 4, (n + 15) / 16 * 16))
}

#[cfg(kani)]
#[kani::proof]
fn nano_ffn_bounds() {
    let n: i32 = kani::any();
    let c: i32 = kani::any();
    let s: i32 = kani::any();
    let result = nano_ffn_launch(n, c, s);
    assert_eq!(
        result.is_some(),
        n >= 2 && n <= 2048 && (c == 4096 || c == 12288) && s == 1
    );
    if let Some((w, pad)) = result {
        assert_eq!(w * 4, c);
        assert!(w % 256 == 0 && pad % 16 == 0 && pad >= n && pad <= 2048 && pad - n < 16);
        let x: i32 = kani::any();
        let y: i32 = kani::any();
        if (0..w).contains(&x) && (0..pad).contains(&y) {
            let offset = (w * y + x) * 4;
            assert!(offset >= 0 && offset + 3 < pad * c && (offset + 4) * 2 <= 50_331_648);
            if y < n {
                assert!(offset + 3 < n * c && (offset + 4) * 4 <= 100_663_296);
            }
            assert_eq!(offset / c, y);
            assert_eq!((offset % c) / 4, x);
            kani::cover!(n == 1924 && y > n);
            kani::cover!(n == 2048 && y == n - 1 && c == 12288 && x == w - 1);
        }
        kani::cover!(n == 2 && c == 4096);
    }
    kani::cover!(c == 4096 && n == 128 && s == 2 && result.is_none());
}

#[test]
fn nano_ffn_requires_one_split_and_a_complete_transform() {
    for n in [2, 15, 16, 17, 1924, 2047, 2048] {
        for width in [4096, 12288] {
            let (w, padded) = nano_ffn_launch(n, width, 1).unwrap();
            assert_eq!(w * 4, width);
            assert_eq!(padded, (n as u32).div_ceil(16) as i32 * 16);
            assert_eq!(nano_ffn_launch(n, width, 2), None);
        }
    }
    for n in [i32::MIN, 0, 1, 2049, i32::MAX] {
        assert_eq!(nano_ffn_launch(n, 4096, 1), None);
    }
    for width in [i32::MIN, 0, 3072, 4095, 4097, 12287, 12289, i32::MAX] {
        assert_eq!(nano_ffn_launch(1924, width, 1), None);
    }
    // Runtime expert MSL is also compiled as a standalone source.
    assert!(
        include_str!("../nemochonk/nano_exact.metal")
            .contains(include_str!("../../shaders/nano_h128.metal"))
    );
}
