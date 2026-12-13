//! A typeset landscape. Each cell records the tonal range of a 6 × 6 sample
//! of the selected Estampe concept, excluding the sky disc. The compositor
//! draws the marks at display resolution and lights the water independently.
pub const GRID: (usize, usize) = (251, 64);
const PRINT: &str = include_str!("estampe.ascii");

// Ink and mark, from fine stippling through horizontal strokes to open rings.
// Green stores the atlas index in steps of 40 (index 5 is the custom ring).
fn mark(c: u8) -> (u8, u8) {
    match c {
        b'.' => (94, 0),
        b':' => (108, 1),
        b';' => (133, 1),
        b'-' => (127, 2),
        b'~' => (158, 2),
        b'=' => (123, 3),
        b'+' => (142, 4),
        b'x' => (142, 3),
        b'*' => (157, 4),
        b'o' => (115, 5),
        b'O' => (133, 5),
        b'0' => (155, 5),
        b'@' => (186, 5),
        _ => (0, 0),
    }
}

pub fn landscape() -> Vec<u8> {
    let mut plate = Vec::with_capacity(GRID.0 * GRID.1 * 4);
    for line in PRINT.lines() {
        let row = line.strip_suffix('|').expect("Estampe row terminator");
        assert_eq!(row.len(), GRID.0);
        for c in row.bytes() {
            let (ink, index) = mark(c);
            plate.extend_from_slice(&[ink, index * 40, 0, 255]);
        }
    }
    assert_eq!(plate.len(), GRID.0 * GRID.1 * 4);
    plate
}

/// Local solar motif. No calendar, network access or location required.
pub fn local_minute(epoch: i64, offset: i64) -> u16 {
    ((epoch.rem_euclid(86400) + offset.rem_euclid(86400)).rem_euclid(86400) / 60) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn estampe_sky_forest_and_shore() {
        let plate = landscape();
        assert_eq!(plate.len(), 251 * 64 * 4);
        for c in PRINT.lines().flat_map(str::bytes) {
            assert!(matches!(c, b' ' | b'|') || mark(c).0 > 0);
        }
        let row = |r: usize| {
            plate[r * 251 * 4..(r + 1) * 251 * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| p[0] as usize)
                .sum::<usize>()
        };
        assert!(row(0) == 0 && row(6) > 0 && row(29) > 10_000);
        assert!(row(46) > row(47) && row(48) > row(47));
        assert!(row(54) > row(62));
        assert!(plate.as_chunks::<4>().0.iter().all(|c| c[1] <= 200));
    }

    #[test]
    fn estampe_clock_crosses_midnight_in_both_directions() {
        assert_eq!(local_minute(0, -3600), 23 * 60);
        assert_eq!(local_minute(86399, 60), 0);
        assert_eq!(local_minute(-1, 0), 1439);
        for minute in 0..1440 {
            assert_eq!(local_minute(minute * 60 + 59, 86400), minute as u16);
        }
    }
}

#[cfg(kani)]
#[kani::proof]
fn landscape_bounds() {
    let c: u8 = kani::any();
    let (a, index) = mark(c);
    assert!(index <= 5 && index * 40 <= 200);
    assert_eq!(
        a == 0,
        !matches!(
            c,
            b'.' | b':'
                | b';'
                | b'-'
                | b'~'
                | b'='
                | b'+'
                | b'x'
                | b'*'
                | b'o'
                | b'O'
                | b'0'
                | b'@'
        )
    );
    kani::cover!(index == 5);
    kani::cover!(a == 0);
    let minutes = local_minute(kani::any(), kani::any());
    assert!(minutes < 1440);
    kani::cover!(minutes == 0);
    kani::cover!(minutes == 1439);
}
