// SPDX-License-Identifier: GPL-3.0-or-later
// Four adjacent channels per lane. One SIMD group handles 128 values,
// the width of one Q or K vector in the GDP mixer.
fn nano_conv_grid(rows: i32, channels: i32) -> Option<[i32; 3]> {
    if (1..=2048).contains(&rows) && matches!(channels, 3072 | 9216 | 4608) {
        Some([channels / 4, rows, 1])
    } else {
        None
    }
}

// Unroll the four ordered passes only for exact prefill. Keep distinct
// kernel names so the two variants can share an MLX process.
fn nano_gdp_launch(rows: i32, exact: bool) -> Option<(&'static str, &'static str, [i32; 3])> {
    if !(1..=2048).contains(&rows) {
        return None;
    }
    let (name, header) = if exact {
        ("mlxl3_rs_nano_gdp_exact", "#define NANO_EXACT_GDP 1\n")
    } else {
        ("mlxl3_rs_nano_gdp", "")
    };
    Some((name, header, [32, 16, 24]))
}

#[cfg(kani)]
#[kani::proof]
fn nano_conv_ranges() {
    let rows: i32 = kani::any();
    let channels: i32 = kani::any();
    let exact: bool = kani::any();
    let launch = nano_gdp_launch(rows, exact);
    assert_eq!(launch.is_some(), rows >= 1 && rows <= 2048);
    if let Some((name, header, [lanes, cols, heads])) = launch {
        assert_eq!(exact, !header.is_empty());
        assert_eq!(exact, name.len() > "mlxl3_rs_nano_gdp".len());
        assert!(lanes == 32 && cols * 4 == 64 && heads == 24);
        let y: i32 = kani::any();
        if (0..rows).contains(&y) {
            let h = y * heads + heads - 1;
            assert!(h * 128 + 127 < rows * 24 * 128);
            assert!((h * 3 + 2) * 128 + 127 < rows * 24 * 3 * 128);
            assert!((h * 3 + 2) * 64 + 63 < rows * 24 * 3 * 64);
            kani::cover!(exact && y == 2047);
            kani::cover!(!exact && y == 0 && rows == 1);
        }
    }
    let grid = nano_conv_grid(rows, channels);
    assert_eq!(
        grid.is_some(),
        rows >= 1 && rows <= 2048 && (channels == 3072 || channels == 9216 || channels == 4608)
    );
    if let Some([lanes, height, depth]) = grid {
        assert!(height == rows && depth == 1 && lanes * 4 == channels);
        assert!(lanes % 128 == 0);
        assert!((rows + 3) * channels * 4 <= 75_608_064);
        let y: i32 = kani::any();
        let x: i32 = kani::any();
        if y >= 0 && y < rows && x >= 0 && x < lanes {
            assert!(4 * x + 3 < channels);
            assert!((y * lanes + x) * 4 + 3 < rows * channels);
            assert!(4 * (4 * x + 3) + 3 < channels * 4);
            let tap: i32 = kani::any();
            if (0..=3).contains(&tap) {
                let r = y + tap;
                if r < 3 {
                    assert!(r * lanes + x < 3 * lanes);
                } else {
                    assert!((r - 3) * lanes + x < rows * lanes);
                }
                kani::cover!(r == 0 && rows == 1 && x == 0);
                kani::cover!(r == 2050 && lanes == 2304 && x == 2303);
                if tap < 3 {
                    let r = rows + tap;
                    assert!(r <= rows + 2 && tap * lanes + x < 3 * lanes);
                    kani::cover!(r < 3 && rows == 2);
                    kani::cover!(r == 1926 && channels == 4608);
                }
            }
        }
        kani::cover!(rows == 1 && channels == 3072);
        kani::cover!(rows == 2048 && channels == 9216);
    }
    kani::cover!(grid.is_none() && rows == i32::MIN);
}

#[test]
fn nano_conv_geometry_accepts_only_complete_simd_groups() {
    for rows in 1..=2048 {
        assert_eq!(
            nano_gdp_launch(rows, false),
            Some(("mlxl3_rs_nano_gdp", "", [32, 16, 24]))
        );
        assert_eq!(
            nano_gdp_launch(rows, true),
            Some((
                "mlxl3_rs_nano_gdp_exact",
                "#define NANO_EXACT_GDP 1\n",
                [32, 16, 24]
            ))
        );
        for (c, lanes) in [(3072, 768), (9216, 2304), (4608, 1152)] {
            assert_eq!(nano_conv_grid(rows, c), Some([lanes, rows, 1]));
        }
    }
    for rows in [i32::MIN, 0, 2049, i32::MAX] {
        assert_eq!(nano_gdp_launch(rows, false), None);
        assert_eq!(nano_gdp_launch(rows, true), None);
        assert_eq!(nano_conv_grid(rows, 9216), None);
    }
    for channels in [i32::MIN, 0, 128, 3071, 9217, i32::MAX] {
        assert_eq!(nano_conv_grid(1924, channels), None);
    }
}
