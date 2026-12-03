//! Contracts for the standalone conversion service.

/// Scratch includes all predecessor and half-cost buffers used by a single launch.
pub fn tile_search_plan(values: usize, k: u32, scratch_bytes: u64) -> Option<(usize, u64)> {
    if !(2..=8).contains(&k)
        || values == 0
        || values > u32::MAX as usize
        || !values.is_multiple_of(256)
    {
        return None;
    }
    let per_tile = 516 * (1u64 << (16 - k));
    let tiles = u64::try_from(values / 256)
        .ok()?
        .min(scratch_bytes / per_tile);
    (tiles > 0).then_some((usize::try_from(tiles).ok()?, per_tile))
}

#[test]
fn tile_search_budgets_cover_complete_tiles_and_reject_incomplete_input() {
    for k in 2..=8 {
        let per_tile = 516 * (1u64 << (16 - k));
        assert_eq!(tile_search_plan(768, k, per_tile * 2), Some((2, per_tile)));
        assert_eq!(tile_search_plan(256, k, per_tile - 1), None);
        assert_eq!(tile_search_plan(255, k, u64::MAX), None);
        assert_eq!(tile_search_plan(0, k, u64::MAX), None);
    }
    for k in [0, 1, 9, u32::MAX] {
        assert_eq!(tile_search_plan(256, k, u64::MAX), None);
    }
    assert_eq!(tile_search_plan(usize::MAX, 4, u64::MAX), None);
}

#[cfg(kani)]
#[kani::proof]
fn native_tile_search_launch_stays_inside_input_and_scratch() {
    let values: usize = kani::any();
    let k: u32 = kani::any();
    let budget: u64 = kani::any();
    let result = tile_search_plan(values, k, budget);
    if let Some((tiles, bytes)) = result {
        assert!((2..=8).contains(&k) && values > 0 && values <= u32::MAX as usize);
        assert!(values.is_multiple_of(256) && tiles > 0 && tiles <= values / 256);
        assert_eq!(bytes, ((1u64 << 16) >> k) * (256 * 2 + 2 * 2));
        assert!(tiles as u64 <= budget / bytes);
        kani::cover!(k == 2 && values == 768 && tiles == 2);
        kani::cover!(k == 8 && tiles == 1);
    }
}

#[cfg(all(target_os = "macos", feature = "direct-metal"))]
pub(crate) fn publish_directory(
    stage: &std::path::Path,
    destination: &std::path::Path,
) -> std::io::Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let source = CString::new(stage.as_os_str().as_bytes())?;
    let target = CString::new(destination.as_os_str().as_bytes())?;
    // Both names stay owned C strings until the exclusive atomic rename returns.
    if unsafe {
        libc::renameatx_np(
            libc::AT_FDCWD,
            source.as_ptr(),
            libc::AT_FDCWD,
            target.as_ptr(),
            libc::RENAME_EXCL,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "direct-metal"))]
pub fn run_tiles(
    input: &std::path::Path,
    destination: &std::path::Path,
    k: u32,
    codebook: u32,
    scratch: u64,
) -> anyhow::Result<()> {
    let report = run_tiles_with(input, destination, k, codebook, scratch, None)?;
    println!("{report}");
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "direct-metal"))]
fn run_tiles_with(
    input: &std::path::Path,
    destination: &std::path::Path,
    k: u32,
    codebook: u32,
    scratch: u64,
    worker: Option<&crate::gpu::quantize::TileQuantizer>,
) -> anyhow::Result<serde_json::Value> {
    use anyhow::{Context, ensure};
    use std::{
        io::{Read, Write},
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
    };
    let mut file = std::fs::File::open(input)?;
    let bytes = file.metadata()?.len();
    ensure!(
        bytes > 0 && bytes <= 256 * 1024 * 1024 && bytes.is_multiple_of(1024),
        "input must contain complete finite FP32 tiles, at most 256 MiB"
    );
    let values = usize::try_from(bytes / 4)?;
    let (launch_tiles, _) =
        tile_search_plan(values, k, scratch).context("invalid tile count, K or scratch budget")?;
    ensure!(
        worker.is_none() || values / 256 == launch_tiles,
        "worker request exceeds one bounded scratch launch"
    );
    let cb = crate::codec::Codebook::try_from(codebook)?;
    ensure!(
        !destination.try_exists()?,
        "output directory already exists"
    );
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let stage = tempfile::Builder::new()
        .prefix(".mlxl3-tiles-")
        .tempdir_in(parent)?;
    let mut data = Vec::new();
    data.try_reserve_exact(usize::try_from(bytes)? + 1)?;
    (&mut file).take(bytes + 1).read_to_end(&mut data)?;
    ensure!(
        data.len() == usize::try_from(bytes)?,
        "input changed during read"
    );
    let tiles: Vec<f32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    ensure!(
        tiles.iter().all(|v| v.is_finite()),
        "tile values must be finite"
    );
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut signals = Vec::new();
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGUSR1] {
        match signal_hook::flag::register(signal, cancelled.clone()) {
            Ok(id) => signals.push(id),
            Err(error) => {
                for id in signals {
                    signal_hook::low_level::unregister(id);
                }
                return Err(error.into());
            }
        }
    }
    let result = (|| -> anyhow::Result<serde_json::Value> {
        let (decoded, states, retried) = match worker {
            Some(worker) => {
                let (decoded, states) = worker.quantize(&tiles, scratch, &cancelled)?;
                (decoded, states, None)
            }
            None => {
                let (decoded, states, retried) = crate::gpu::quantize::quantize_tiles_counted(
                    &tiles, k, cb, scratch, &cancelled,
                )?;
                (decoded, states, Some(retried))
            }
        };
        let packed = crate::codec::pack(&states, k as usize)?;
        for (name, data) in [
            (
                "decoded.f32",
                decoded
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            (
                "states.u16",
                states.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            (
                "packed.u16",
                packed.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        ] {
            let mut out = std::fs::File::create(stage.path().join(name))?;
            out.write_all(&data)?;
            out.sync_all()?;
        }
        ensure!(!cancelled.load(Ordering::Relaxed), "conversion cancelled");
        let report = serde_json::json!({"schema":1,"status":"complete", "tiles":values / 256,"values":values,"k":k,"codebook":codebook,"launch_tiles":launch_tiles,"max_scratch_bytes":scratch,"retried_tiles":retried});
        std::fs::write(
            stage.path().join("report.json"),
            serde_json::to_vec(&report)?,
        )?;
        publish_directory(stage.path(), destination)?;
        let _ = stage.keep();
        Ok(report)
    })();
    for signal in signals {
        signal_hook::low_level::unregister(signal);
    }
    result
}

/// Input bytes of one LDLQ matrix request, or `None` outside the bounded protocol.
pub fn ldlq_plan(rows: u32, cols: u32, buf_rows: u32, feedback_rows: u32) -> Option<(u64, u64)> {
    let aligned = |v: u32| v > 0 && v.is_multiple_of(16);
    if !(aligned(rows) && aligned(cols) && aligned(buf_rows) && aligned(feedback_rows))
        || feedback_rows > buf_rows
        || rows > 65536
    {
        return None;
    }
    let inner = u64::from(rows) * u64::from(cols) * 4;
    let factor = u64::from(rows) * u64::from(rows) * 4;
    (inner <= 4 << 30 && factor <= 4 << 30).then_some((inner, factor))
}

#[test]
fn ldlq_requests_reject_unaligned_inverted_or_oversized_shapes() {
    assert_eq!(
        ldlq_plan(2048, 1536, 128, 16),
        Some((12_582_912, 16_777_216))
    );
    assert_eq!(ldlq_plan(16, 16, 16, 16), Some((1024, 1024)));
    for bad in [
        [0, 16, 16, 16],
        [16, 0, 16, 16],
        [24, 16, 16, 16],
        [16, 24, 16, 16],
        [16, 16, 16, 32],
        [16, 16, 0, 16],
        [16, 16, 16, 8],
        [65552, 16, 16, 16],
        [32768, 32784, 16, 16],
    ] {
        assert_eq!(ldlq_plan(bad[0], bad[1], bad[2], bad[3]), None, "{bad:?}");
    }
}

#[cfg(all(target_os = "macos", feature = "direct-metal"))]
pub(crate) fn cancellation_flag() -> anyhow::Result<(
    std::sync::Arc<std::sync::atomic::AtomicBool>,
    Vec<signal_hook::SigId>,
)> {
    let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut signals = Vec::new();
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGUSR1] {
        match signal_hook::flag::register(signal, cancelled.clone()) {
            Ok(id) => signals.push(id),
            Err(error) => {
                for id in signals {
                    signal_hook::low_level::unregister(id);
                }
                return Err(error.into());
            }
        }
    }
    Ok((cancelled, signals))
}

/// Read one request, run it on `engine` and publish its directory atomically.
#[cfg(all(target_os = "macos", feature = "direct-metal"))]
fn ldlq_request(
    engine: &mut crate::gpu::ldlq::LdlqEngine,
    [inner, factor, destination]: [&std::path::Path; 3],
    shape: [u32; 6],
    scratch: u64,
    cancelled: &std::sync::atomic::AtomicBool,
) -> anyhow::Result<serde_json::Value> {
    use anyhow::{Context, ensure};
    use std::{io::Write, sync::atomic::Ordering};
    let [rows, cols, k, codebook, buf_rows, feedback_rows] = shape;
    ensure!((2..=8).contains(&k), "invalid quantizer K");
    let (inner_bytes, factor_bytes) = ldlq_plan(rows, cols, buf_rows, feedback_rows)
        .context("invalid LDLQ shape, row buffer or feedback group")?;
    let cb = crate::codec::Codebook::try_from(codebook)?;
    ensure!(
        !destination.try_exists()?,
        "output directory already exists"
    );
    let weight = crate::convert_matmul::read_values(inner, (inner_bytes / 4) as usize)?;
    let l = crate::convert_matmul::read_values(factor, (factor_bytes / 4) as usize)?;
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let stage = tempfile::Builder::new()
        .prefix(".mlxl3-ldlq-")
        .tempdir_in(parent)?;
    let output = engine.run(
        &weight,
        &l,
        rows as usize,
        cols as usize,
        k,
        cb,
        buf_rows as usize,
        feedback_rows as usize,
        scratch,
        cancelled,
    )?;
    let packed_words = rows as usize / 16 * (cols as usize / 16) * 16 * k as usize;
    ensure!(
        output.reconstructed.len() == weight.len() && output.packed.len() == packed_words,
        "incomplete LDLQ result"
    );
    for (name, data) in [
        (
            "reconstructed.f32",
            output
                .reconstructed
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        (
            "packed.u16",
            output.packed.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    ] {
        let mut out = std::fs::File::create(stage.path().join(name))?;
        out.write_all(&data)?;
        out.sync_all()?;
    }
    ensure!(!cancelled.load(Ordering::Relaxed), "conversion cancelled");
    let report = serde_json::json!({"schema":1,"status":"complete","rows":rows,"cols":cols,"k":k,"codebook":codebook,"buf_rows":buf_rows,"feedback_rows":feedback_rows,"max_scratch_bytes":scratch,"values":weight.len(),"packed_words":packed_words,"arithmetic":output.arithmetic});
    std::fs::write(
        stage.path().join("report.json"),
        serde_json::to_vec(&report)?,
    )?;
    publish_directory(stage.path(), destination)?;
    let _ = stage.keep();
    Ok(report)
}

/// `shape` is `[rows, cols, k, codebook, buf_rows, feedback_rows]`.
#[cfg(all(target_os = "macos", feature = "direct-metal"))]
pub fn run_ldlq(
    inner: &std::path::Path,
    factor: &std::path::Path,
    destination: &std::path::Path,
    shape: [u32; 6],
    scratch: u64,
) -> anyhow::Result<()> {
    let (cancelled, signals) = cancellation_flag()?;
    let result = objc::rc::autoreleasepool(|| {
        let mut engine = crate::gpu::ldlq::LdlqEngine::new()?;
        ldlq_request(
            &mut engine,
            [inner, factor, destination],
            shape,
            scratch,
            &cancelled,
        )
    });
    for signal in signals {
        signal_hook::low_level::unregister(signal);
    }
    println!("{}", result?);
    Ok(())
}

/// `id rows cols k codebook buf_rows feedback_rows\n`: canonical decimals, single spaces,
/// sequential ID. Paths never come from stdin.
pub fn ldlq_worker_request(line: &[u8], previous: u64) -> Option<(u64, [u32; 6])> {
    if line.len() > 88 || line.last() != Some(&b'\n') {
        return None;
    }
    let mut fields = line[..line.len() - 1].split(|byte| *byte == b' ');
    let mut head = fields.next()?.to_vec();
    head.push(b'\n');
    let id = worker_request_id(&head, previous)?;
    let mut shape = [0u32; 6];
    for slot in &mut shape {
        let digits = fields.next()?;
        if digits.is_empty()
            || digits.len() > 10
            || (digits[0] == b'0' && digits.len() > 1)
            || !digits.iter().all(u8::is_ascii_digit)
        {
            return None;
        }
        let mut value = 0u32;
        for digit in digits {
            value = value
                .checked_mul(10)?
                .checked_add(u32::from(digit - b'0'))?;
        }
        *slot = value;
    }
    fields.next().is_none().then_some((id, shape))
}

/// Resident whole-matrix LDLQ service: device, pipelines and scratch outlive each matrix.
/// Any invalid request or failure ends the process; the owner never reuses a failed worker.
#[cfg(all(target_os = "macos", feature = "direct-metal"))]
pub fn run_ldlq_worker(root: &std::path::Path, scratch: u64) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::io::{BufRead, Read, Write};
    ensure!(root.is_dir() && !root.is_symlink(), "invalid worker root");
    let root = root.canonicalize()?;
    let (cancelled, _signals) = cancellation_flag()?;
    let mut engine = objc::rc::autoreleasepool(crate::gpu::ldlq::LdlqEngine::new)?;
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();
    let mut previous = 0;
    loop {
        let mut line = Vec::new();
        let count = (&mut stdin).take(89).read_until(b'\n', &mut line)?;
        if count == 0 {
            return Ok(());
        }
        let (id, shape) =
            ldlq_worker_request(&line, previous).context("invalid LDLQ worker request")?;
        let request = root.join(id.to_string());
        ensure!(
            request.is_dir() && !request.is_symlink(),
            "invalid request directory"
        );
        let (inner, factor) = (request.join("inner.f32"), request.join("factor.f32"));
        for input in [&inner, &factor] {
            ensure!(
                input.is_file() && !input.is_symlink(),
                "invalid request input"
            );
        }
        let report = objc::rc::autoreleasepool(|| {
            ldlq_request(
                &mut engine,
                [&inner, &factor, &request.join("result")],
                shape,
                scratch,
                &cancelled,
            )
        })?;
        writeln!(stdout, "{}", serde_json::json!({"id":id,"report":report}))?;
        stdout.flush()?;
        previous = id;
    }
}

#[test]
fn ldlq_worker_requests_are_canonical_sequential_and_bounded() {
    assert_eq!(
        ldlq_worker_request(b"1 2048 1536 4 1 128 16\n", 0),
        Some((1, [2048, 1536, 4, 1, 128, 16]))
    );
    assert_eq!(
        ldlq_worker_request(b"8 16 4294967295 2 0 16 16\n", 7),
        Some((8, [16, u32::MAX, 2, 0, 16, 16]))
    );
    let longest =
        b"18446744073709551615 4294967295 4294967295 4294967295 4294967295 4294967295 4294967295\n";
    assert!(longest.len() <= 88);
    assert_eq!(
        ldlq_worker_request(longest, u64::MAX - 1),
        Some((u64::MAX, [u32::MAX; 6]))
    );
    for line in [
        b"".as_slice(),
        b"1 2048 1536 4 1 128 16",
        b"1 2048 1536 4 1 128\n",
        b"1 2048 1536 4 1 128 16 0\n",
        b"1  2048 1536 4 1 128 16\n",
        b"1 2048 1536 4 1 128 16 \n",
        b" 1 2048 1536 4 1 128 16\n",
        b"2 2048 1536 4 1 128 16\n",
        b"01 2048 1536 4 1 128 16\n",
        b"1 02048 1536 4 1 128 16\n",
        b"1 4294967296 1536 4 1 128 16\n",
        b"1 -16 1536 4 1 128 16\n",
        b"1 +16 1536 4 1 128 16\n",
        b"1 2048 1536 4 1 128 16\r\n",
        b"1 ../x 1536 4 1 128 16\n",
        b"1\t2048 1536 4 1 128 16\n",
    ] {
        assert_eq!(ldlq_worker_request(line, 0), None, "{line:?}");
    }
    assert_eq!(ldlq_worker_request(b"1 16 16 4 0 16 16\n", u64::MAX), None);
}

/// Only canonical, sequential u64 IDs are accepted. Paths/config never come from stdin.
pub fn worker_request_id(line: &[u8], previous: u64) -> Option<u64> {
    if line.len() > 21 || line.last() != Some(&b'\n') {
        return None;
    }
    let digits = &line[..line.len() - 1];
    if digits.is_empty() || digits[0] == b'0' {
        return None;
    }
    let mut value = 0u64;
    for digit in digits {
        if !digit.is_ascii_digit() {
            return None;
        }
        value = value
            .checked_mul(10)?
            .checked_add(u64::from(digit - b'0'))?;
    }
    (previous.checked_add(1)? == value).then_some(value)
}

#[cfg(all(target_os = "macos", feature = "direct-metal"))]
pub fn run_worker(
    root: &std::path::Path,
    k: u32,
    codebook: u32,
    scratch: u64,
) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::io::{BufRead, Read, Write};
    ensure!(
        scratch <= 256 * 1024 * 1024,
        "worker scratch exceeds 256 MiB"
    );
    tile_search_plan(256, k, scratch).context("invalid worker configuration")?;
    ensure!(root.is_dir() && !root.is_symlink(), "invalid worker root");
    let root = root.canonicalize()?;
    let worker = objc::rc::autoreleasepool(|| {
        crate::gpu::quantize::TileQuantizer::new(k, crate::codec::Codebook::try_from(codebook)?)
    })?;
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();
    let mut previous = 0;
    loop {
        let mut line = Vec::new();
        let count = (&mut stdin).take(22).read_until(b'\n', &mut line)?;
        if count == 0 {
            return Ok(());
        }
        let id = worker_request_id(&line, previous).context("invalid worker request ID")?;
        let request = root.join(id.to_string());
        ensure!(
            request.is_dir() && !request.is_symlink(),
            "invalid request directory"
        );
        let input = request.join("tiles.f32");
        ensure!(
            input.is_file() && !input.is_symlink(),
            "invalid request input"
        );
        let report = objc::rc::autoreleasepool(|| {
            run_tiles_with(
                &input,
                &request.join("result"),
                k,
                codebook,
                scratch,
                Some(&worker),
            )
        })?;
        writeln!(stdout, "{}", serde_json::json!({"id":id,"report":report}))?;
        stdout.flush()?;
        previous = id;
    }
}

#[test]
fn worker_requests_reject_replay_paths_overflow_and_unbounded_frames() {
    assert_eq!(worker_request_id(b"1\n", 0), Some(1));
    assert_eq!(
        worker_request_id(b"18446744073709551615\n", u64::MAX - 1),
        Some(u64::MAX)
    );
    for line in [
        b"".as_slice(),
        b"1",
        b"0\n",
        b"01\n",
        b"2\n",
        b"../1\n",
        b"1\n2\n",
        b"18446744073709551616\n",
    ] {
        assert_eq!(worker_request_id(line, 0), None);
    }
    assert_eq!(worker_request_id(b"1\n", u64::MAX), None);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(24)]
fn worker_request_ids_never_replay_or_overflow() {
    let line: [u8; 21] = kani::any();
    let length: usize = kani::any();
    kani::assume(length <= line.len());
    let previous: u64 = kani::any();
    if let Some(id) = worker_request_id(&line[..length], previous) {
        assert!(id > previous && id - previous == 1);
        assert!(length >= 2 && line[length - 1] == b'\n');
        kani::cover!(id == 1);
    }
}

#[cfg(all(test, target_os = "macos", feature = "direct-metal"))]
#[test]
fn published_tile_directory_is_atomic_and_never_replaces_an_existing_path() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let stage = tempfile::tempdir_in(root.path())?;
    std::fs::write(stage.path().join("result"), "complete")?;
    let target = root.path().join("result");
    std::fs::create_dir(&target)?;
    let error = publish_directory(stage.path(), &target).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    assert!(stage.path().join("result").is_file() && target.read_dir()?.next().is_none());
    std::fs::remove_dir(&target)?;
    publish_directory(stage.path(), &target)?;
    assert_eq!(std::fs::read_to_string(target.join("result"))?, "complete");
    Ok(())
}
