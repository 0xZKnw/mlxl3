//! Shared Qwen4 prefill scheduling. Both projections use one sorted permutation.
//! No host readback of route counts or materialization of padded activations.
#[cfg(feature = "mlx")]
use crate::array::{Array, Dtype, metal_kernel_initialized};
#[cfg(feature = "mlx")]
use anyhow::{Context, Result, ensure};

#[cfg(feature = "mlx")]
pub(crate) fn p0_enabled() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| std::env::var("TRELLIS_Q4_P0").as_deref() != Ok("0"))
}

/// Only consulted inside the existing P0 M5 paths.
#[cfg(feature = "mlx")]
pub(crate) fn p1_enabled() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| std::env::var("TRELLIS_Q4_P1").as_deref() != Ok("0"))
}

// The tile for sorted row r of expert e lives at floor(first/16) + e
// + floor((r-first)/16). Expert 256 holds the (unsigned) invalid tail.
#[cfg(any(feature = "mlx", test, kani))]
fn tile_capacity(slots: i32) -> Option<i32> {
    (slots > 0).then(|| (slots - 1) / 16 + 257)
}

#[cfg(feature = "mlx")]
pub(crate) fn route_tiles_16(ids: &Array, order: &Array) -> Result<Array> {
    let &[slots] = ids.shape() else {
        anyhow::bail!("expected flat Qwen4 routes")
    };
    ensure!(
        ids.dtype() == Dtype::UInt32 && order.dtype() == Dtype::UInt32 && order.shape() == [slots],
        "invalid Qwen4 route order"
    );
    let cap = tile_capacity(slots).context("empty Qwen4 routes")?;
    Ok(metal_kernel_initialized(
        "trellis_q4_segments16",
        &["ids", "order"],
        &["plan"],
        "",
        r#"
        uint e = thread_position_in_grid.x;
        const uint n = uint(ids_shape[0]);
        uint lo = 0, hi = n;
        while (lo < hi) {
            uint mid = lo + (hi - lo) / 2;
            if (ids[order[mid]] < e) lo = mid + 1;
            else hi = mid;
        }
        const uint first = lo;
        hi = n;
        while (lo < hi) {
            uint mid = lo + (hi - lo) / 2;
            if (e == 256 || ids[order[mid]] <= e) lo = mid + 1;
            else hi = mid;
        }
        for (uint r = first; r < lo; r += 16) {
            uint at = 3u * (first / 16u + e + (r - first) / 16u);
            plan[at] = e;
            plan[at + 1] = r;
            plan[at + 2] = min(16u, lo - r);
        }
        "#,
        &[ids, order],
        &[vec![cap, 3]],
        &[Dtype::UInt32],
        [257, 1, 1],
        [32, 1, 1],
        Some(0.),
    )?
    .remove(0))
}

#[cfg(kani)]
#[kani::proof]
fn q4_segment_capacity_covers_every_expert() {
    let slots: i32 = kani::any();
    let first: u32 = kani::any();
    let row: u32 = kani::any();
    let e: u32 = kani::any();
    if let Some(cap) = tile_capacity(slots) {
        assert!(slots > 0 && cap > 0 && cap <= i32::MAX / 3);
        kani::assume(first <= row && row < slots as u32 && e <= 256);
        let b = first / 16 + e + (row - first) / 16;
        assert!(3 * b + 2 < (3 * cap) as u32);
        // Any following segment starts at or after row+1 with a larger e.
        assert!(b < (row + 1) / 16 + e + 1);
        kani::cover!(e == 256 && b == cap as u32 - 1);
        kani::cover!(e == 0 && row - first >= 16);
    } else {
        assert!(slots <= 0);
        kani::cover!(slots == 0);
    }
}

#[test]
fn segment_bounds_include_partial_tiles_and_invalid_ids() {
    assert_eq!(tile_capacity(i32::MIN), None);
    assert_eq!(tile_capacity(0), None);
    assert_eq!(tile_capacity(i32::MAX), Some(134_217_984));
    for n in 1..=4097 {
        assert_eq!(tile_capacity(n), Some((n + 15) / 16 + 256));
    }
}

#[cfg(all(test, feature = "mlx"))]
#[test]
#[ignore = "requires a physical Metal GPU"]
fn q4_route_segments_match_sorted_runs() -> Result<()> {
    for n in [1, 15, 16, 17, 255, 256, 257, 4096, 16384] {
        let v = (0..n)
            .map(|i| match i % 23 {
                0 => u32::MAX,
                1 => 256,
                2..=10 => 42,
                _ => (i * 131 % 256) as u32,
            })
            .collect::<Vec<_>>();
        let ids = Array::from_u32(&v, &[n])?;
        let order = ids.argsort()?;
        let plan = route_tiles_16(&ids, &order)?.to_u32()?;
        let order = order.to_u32()?;
        let mut next = 0;
        for t in plan.as_chunks::<3>().0.iter().filter(|t| t[2] > 0) {
            assert_eq!(t[1], next);
            assert!(t[2] <= 16);
            for &slot in &order[next as usize..(next + t[2]) as usize] {
                assert_eq!(v[slot as usize].min(256), t[0]);
            }
            next += t[2];
        }
        assert_eq!(next, n as u32);
    }
    Ok(())
}
