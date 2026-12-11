/// One writer per ranked complete block, plus one for a partial final block, on each row.
pub(crate) fn qsa_mask_grid(rows: i32, start: i32, end: i32, ratio: i32) -> Option<[i32; 3]> {
    if rows <= 0 || start < 0 || start.checked_add(rows) != Some(end) || ratio <= 0 {
        return None;
    }
    Some([1 + (end - 1) / ratio, rows, 1])
}

#[cfg(kani)]
#[kani::proof]
fn qsa_mask_grid_covers_the_qwen4_blocks() {
    let rows: i32 = kani::any();
    let start: i32 = kani::any();
    let end: i32 = kani::any();
    let grid = qsa_mask_grid(rows, start, end, 4);
    assert_eq!(
        grid.is_some(),
        rows > 0 && start >= 0 && i64::from(start) + i64::from(rows) == i64::from(end)
    );
    if let Some([writers, height, depth]) = grid {
        assert_eq!((height, depth), (rows, 1));
        assert_eq!(writers, end / 4 + i32::from(end % 4 != 0));
        let last = i64::from(writers - 1) * 4;
        assert!(last < i64::from(end) && i64::from(end) <= last + 4);
        kani::cover!(end % 4 == 0, "only complete blocks");
        kani::cover!(end % 4 != 0, "separate tail writer");
        kani::cover!(end == i32::MAX, "largest end");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsa_mask_grid_handles_partial_blocks_and_offset_overflow() {
        for ratio in [1, 2, 3, 4, 17, i32::MAX] {
            for end in [1, 2, 3, 4, 5, 2047, 2048, 2051, 2052, i32::MAX] {
                for rows in [1, end] {
                    assert_eq!(
                        qsa_mask_grid(rows, end - rows, end, ratio),
                        Some([end / ratio + i32::from(end % ratio != 0), rows, 1])
                    );
                }
            }
        }
        for (rows, start, end, ratio) in [
            (0, 0, 0, 4),
            (-1, 2, 1, 4),
            (2, -1, 1, 4),
            (2, 0, 1, 4),
            (1, 0, 1, 0),
            (1, 0, 1, -1),
            (1, i32::MAX, i32::MIN, 4),
        ] {
            assert_eq!(qsa_mask_grid(rows, start, end, ratio), None);
        }
    }
}
