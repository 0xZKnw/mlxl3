//! Exact prefill scheduling for Mia v2. Pure helpers shared by the engine and its proofs.
use super::prefill_span_end;

pub(crate) const CHUNK: usize = 512;
const MIN_TAIL: usize = 64;

/// The caller can require the last whole chunk to end a span for prefix snapshots.
/// A partial chunk takes one slot in the budget just like a full chunk.
pub(crate) fn span_end(
    start: usize,
    len: usize,
    group: usize,
    allow_tail: bool,
    checkpoint: bool,
) -> Option<usize> {
    let end = prefill_span_end(start, len, CHUNK, group)?;
    if allow_tail
        && !checkpoint
        && (2..=4).contains(&group)
        && end - start >= CHUNK
        && (end - start) / CHUNK < group
        && (MIN_TAIL..CHUNK).contains(&(len - end))
    {
        Some(len)
    } else {
        Some(end)
    }
}

/// Submit the first half of each pair while the CPU builds the second.
/// Unpaired last chunks and experimental larger groups keep the synchronous path.
pub(crate) fn submit_early(index: usize, chunks: usize, enabled: bool) -> bool {
    enabled && (2..=4).contains(&chunks) && index < chunks - 1 && index.is_multiple_of(2)
}

/// Rows of the final slice and its predecessors, including a possible partial slice.
pub(crate) fn chunk_bounds(index: usize, rows: usize) -> Option<(usize, usize)> {
    let start = index.checked_mul(CHUNK)?;
    if start >= rows {
        return None;
    }
    Some((start, start + (rows - start).min(CHUNK)))
}

/// Flattened gate/up and down widths keep their old dispatch for decode.
pub(crate) fn mapped_rows(rows: i32, paired: bool) -> bool {
    let width = if paired { 16 } else { 8 };
    rows == width || rows == width * 2 || (rows % width == 0 && (32..64).contains(&(rows / width)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mia_end_keeps_checkpoints_and_respects_the_chunk_budget() {
        for group in 1..=8 {
            for len in 1..=512 * 9 + 1 {
                for checkpoint in [true, false] {
                    let mut start = 0;
                    while let Some(end) = span_end(start, len, group, true, checkpoint) {
                        let rows = end - start;
                        assert!(rows > 0 && end <= len && rows <= group * 512);
                        let tail = rows % 512;
                        if tail != 0 {
                            assert_eq!(end, len);
                            if rows > 512 {
                                assert!(tail >= 64 && !checkpoint && (2..=4).contains(&group));
                            }
                        }
                        if checkpoint || group > 4 || group == 1 {
                            assert_eq!(Some(end), prefill_span_end(start, len, 512, group));
                        }
                        start = end;
                    }
                    assert_eq!(start, len);
                }
            }
        }
        for (len, end) in [
            (575, 512),
            (576, 576),
            (1023, 1023),
            (1087, 1024),
            (1088, 1088),
            (2047, 2047),
            (2048, 2048),
            (2112, 2048),
        ] {
            assert_eq!(span_end(0, len, 4, true, false), Some(end));
        }
        assert_eq!(span_end(0, 576, 4, false, false), Some(512));
        assert_eq!(span_end(0, 576, 0, true, false), None);
        assert_eq!(
            span_end(usize::MAX - 576, usize::MAX, 4, true, false),
            Some(usize::MAX)
        );
    }

    #[test]
    fn mia_pair_schedule_and_partial_chunk_bounds() {
        assert_eq!(chunk_bounds(usize::MAX, usize::MAX), None);
        assert_eq!(chunk_bounds(1, 575), Some((512, 575)));
        assert_eq!(chunk_bounds(2, 575), None);
        for n in 0..=9 {
            for j in 0..=10 {
                assert_eq!(
                    submit_early(j, n, true),
                    matches!((n, j), (2..=4, 0) | (4, 2))
                );
                assert!(!submit_early(j, n, false));
            }
        }
        for paired in [true, false] {
            for rows in -1..=1040 {
                let w = if paired { 16 } else { 8 };
                let expected = (1..=63).any(|n| (n <= 2 || n >= 32) && n * w == rows);
                assert_eq!(mapped_rows(rows, paired), expected);
            }
        }
    }
}

#[cfg(kani)]
#[kani::proof]
fn mia_tail_and_pair_are_bounded() {
    let start: usize = kani::any();
    let len: usize = kani::any();
    let group: usize = kani::any();
    let allow: bool = kani::any();
    let checkpoint: bool = kani::any();
    // Exactly the range accepted by the strict Qwen4 group parser.
    kani::assume((1..=8).contains(&group));
    let end = span_end(start, len, group, allow, checkpoint);
    assert_eq!(end.is_some(), start < len);
    if let Some(end) = end {
        assert!(start < end && end <= len);
        let rows = end - start;
        assert!(rows <= group * CHUNK);
        let joined = rows > CHUNK && rows % CHUNK != 0;
        if joined {
            assert!(allow && !checkpoint && group <= 4 && rows % CHUNK >= 64 && end == len);
        }
        if checkpoint && len - start >= CHUNK {
            assert_eq!(rows % CHUNK, 0);
        }
        kani::cover!(joined);
        kani::cover!(checkpoint && len - start == 576 && rows == 512);
        kani::cover!(end == usize::MAX && joined);
    }
    let j: usize = kani::any();
    let early = submit_early(j, group, allow);
    if early {
        assert!(j + 1 < group && !submit_early(j + 1, group, allow));
    }
    kani::cover!(early && j == 2);
}

#[cfg(kani)]
#[kani::proof]
fn mia_chunk_and_mapped_shapes_are_exact() {
    let index: usize = kani::any();
    let len: usize = kani::any();
    let bounds = chunk_bounds(index, len);
    assert_eq!(bounds.is_some(), index < len.div_ceil(CHUNK));
    if let Some((a, b)) = bounds {
        assert!(a < b && b <= len && b - a <= CHUNK);
        assert_eq!(a / CHUNK, index);
        assert!(b == len || b - a == CHUNK);
        kani::cover!(a > 0 && b - a == 64);
    }
    let paired: bool = kani::any();
    let rows: i32 = kani::any();
    let admitted = mapped_rows(rows, paired);
    let stride = if paired { 16 } else { 8 };
    assert_eq!(
        admitted,
        rows == stride
            || rows == 2 * stride
            || (rows >= 32 * stride && rows <= 63 * stride && rows % stride == 0)
    );
    kani::cover!(admitted && paired && rows == 1008);
    kani::cover!(!admitted && !paired && rows == 512);
}
