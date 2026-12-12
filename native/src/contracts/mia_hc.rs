//! Launch bounds for the Mia attention residual and following MLP normalization.

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn write_norm_grid(rows: i32, width: i32, groups: i32) -> Option<[i32; 3]> {
    ((2..=512).contains(&rows) && width == 2048 && groups == 4)
        .then(|| [width / 4, rows * groups, 1])
}

#[cfg(test)]
#[test]
fn prefill_write_norm_grid_boundaries() {
    for (rows, width, groups) in [(1, 2048, 4), (513, 2048, 4), (2, 1024, 4), (2, 2048, 1)] {
        assert!(write_norm_grid(rows, width, groups).is_none());
    }
    assert_eq!(write_norm_grid(2, 2048, 4), Some([512, 8, 1]));
    assert_eq!(write_norm_grid(512, 2048, 4), Some([512, 2048, 1]));
}

#[cfg(kani)]
#[kani::proof]
fn mia_hc_write_norm_grid_covers_every_stream_word() {
    let rows: i32 = kani::any();
    let width: i32 = kani::any();
    let groups: i32 = kani::any();
    let grid = write_norm_grid(rows, width, groups);
    assert_eq!(
        grid.is_some(),
        (2..=512).contains(&rows) && width == 2048 && groups == 4
    );
    if let Some([threads, stream_rows, z]) = grid {
        assert_eq!(z, 1);
        assert_eq!(threads * 4, width);
        assert_eq!(stream_rows, rows * groups);
        let word: i32 = kani::any();
        kani::assume((0..rows * groups * width).contains(&word));
        let stream_row = word / width;
        let lane = (word % width) / 4;
        let component = word % 4;
        assert!(stream_row < stream_rows && lane < threads);
        assert_eq!(stream_row * width + lane * 4 + component, word);
        assert!(stream_row / groups * width + lane * 4 + component < rows * width);
        kani::cover!(rows == 512 && word == rows * groups * width - 1);
        kani::cover!(rows == 2 && word == 0);
    }
}
