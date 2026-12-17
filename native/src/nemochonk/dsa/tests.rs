use super::*;
use half::f16;

fn lines(start: u32, count: u32) -> Result<Array> {
    // All values are exactly representable. Encode all 17 row bits and vary
    // both the scale and the sign across the five groups.
    let mut bits = Vec::with_capacity(count as usize * 640);
    for row in start..start + count {
        for group in 0..5 {
            let sign = (group & 1) << 15;
            let unit = 0x3000 + group * 1024;
            let mut line = [sign | unit; 128];
            line[0] = sign | (unit + 0x2300);
            for bit in 0..17 {
                line[1 + bit] |= (((row >> bit) & 1) << 9) as u16;
            }
            bits.extend_from_slice(&line);
        }
    }
    Array::from_f16_bits(&bits, &[count as i32, 640])
}

#[test]
#[ignore = "requires a physical Apple GPU"]
fn fp8_matches_nearest_even_oracle() -> Result<()> {
    // Enumerate all finite half bit patterns at a fixed scale. Also sweep
    // the scale transitions (448 * 2^e and both adjacent half values).
    let mut bits = vec![0u16; 128];
    let finite: Vec<_> = (0..=u16::MAX).filter(|b| b & 0x7c00 != 0x7c00).collect();
    for chunk in finite.chunks(127) {
        bits.push(f16::from_f32(448.).to_bits());
        bits.extend_from_slice(chunk);
        bits.resize(bits.len().next_multiple_of(128), 0);
    }
    for e in -32..=7 {
        let center = f16::from_f32(448. * 2f32.powi(e)).to_bits();
        for peak in [center - 1, center, center + 1] {
            let mut block = [0; 128];
            block[17] = 0x8000 | peak;
            block[90] = peak / 2;
            bits.extend_from_slice(&block);
        }
    }
    bits.resize(bits.len().next_multiple_of(640), 0x8000);
    let rows = bits.len() / 640;
    let mut cache = DsaCache::new(rows as u32)?;
    cache.append(&Array::from_f16_bits(&bits, &[rows as i32, 640])?)?;
    let (kv, keys, scales) = cache.compressed_page(0)?;
    let kv = kv.to_bytes()?;
    let keys = keys.to_bytes()?;
    let scales = scales.to_f32()?;
    let decoded = cache.page(0)?.to_f32()?;
    assert_eq!(
        (kv.len(), keys.len(), scales.len()),
        (rows * 528, rows * 128, rows)
    );
    assert_eq!(decoded.len(), bits.len());
    let table: [f64; 127] = std::array::from_fn(|i| {
        if i < 8 {
            i as f64 / 512.
        } else {
            (1. + (i % 8) as f64 / 8.) * 2f64.powi((i / 8) as i32 - 7)
        }
    });
    for (g, chunk) in bits.as_chunks::<128>().0.iter().enumerate() {
        let row = g / 5;
        let group = g % 5;
        let values = chunk.iter().map(|&b| f16::from_bits(b).to_f64());
        let peak = values.clone().map(f64::abs).fold(0., f64::max);
        let scale = if peak == 0. {
            0.
        } else {
            2f64.powf((peak / 448.).log2().ceil())
        };
        let (actual, codes) = if group == 4 {
            (scales[row], &keys[row * 128..][..128])
        } else {
            let off = row * 528 + 512 + group * 4;
            (
                f32::from_le_bytes(kv[off..off + 4].try_into()?),
                &kv[row * 528 + group * 128..][..128],
            )
        };
        assert_eq!(
            actual.to_bits(),
            (scale as f32).to_bits(),
            "scale {g}, peak {peak}"
        );
        for (i, v) in values.enumerate() {
            let norm = if scale == 0. { 0. } else { v.abs() / scale };
            let hi = table.partition_point(|&x| x < norm);
            let best = if hi == 0 {
                0
            } else {
                let mid = (table[hi - 1] + table[hi]) / 2.;
                if norm < mid || (norm == mid && hi % 2 == 1) {
                    hi - 1
                } else {
                    hi
                }
            };
            let sign = v.is_sign_negative();
            assert_eq!(
                codes[i],
                best as u8 | ((sign as u8) << 7),
                "group {g}, lane {i}, v={v}"
            );
            let expected = (table[best] * scale).copysign(v) as f32;
            assert_eq!(
                decoded[g * 128 + i].to_bits(),
                expected.to_bits(),
                "group {g}, lane {i}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a physical Apple GPU"]
fn pages_preserve_all_128k_rows() -> Result<()> {
    let mut cache = DsaCache::new(131072)?;
    assert!(cache.page(0).is_err());
    assert!(cache.append(&Array::zeros(&[1, 640])?).is_err());
    assert!(
        cache
            .append(&Array::zeros_dtype(&[1, 639], Dtype::Float16)?)
            .is_err()
    );
    cache.append(&lines(0, 4095)?)?;
    let saved = cache.prefix(0)?;
    saved.eval()?;
    cache.append(&lines(4095, 2)?)?;
    cache.page(0)?.eval()?;
    assert_eq!(
        saved.decode()?.to_f16_bits()?,
        lines(0, 4095)?.to_f16_bits()?
    );
    assert_eq!(cache.page(1)?.shape(), [1, 640]);
    for bad in [&[][..], &[1], &[u32::MAX], &[0; 2049]] {
        assert!(cache.gather_page(1, bad).is_err());
    }
    let selected = cache.gather_page(0, &[4095, 0, 4095])?.to_f32()?;
    let mut expected = Vec::new();
    for row in [4095, 0, 4095] {
        expected.extend(lines(row, 1)?.to_f32()?);
    }
    assert_eq!(selected, expected);
    drop(saved);
    let first = cache.pages[0].kv.backing()?;
    while cache.positions() < 131072 {
        let start = cache.positions();
        cache.append(&lines(start, 4096.min(131072 - start))?)?;
        let n = cache.pages.len();
        cache.pages[n - 2].eval()?;
        cache.pages[n - 1].eval()?;
    }
    assert_eq!(cache.pages[0].kv.backing()?, first);
    assert!(cache.append(&lines(0, 1)?).is_err());
    assert_eq!(cache.positions(), 131072);
    assert!(cache.page(32).is_err());
    for i in 0..32 {
        let actual = cache.page(i)?.to_f16_bits()?;
        assert_eq!(actual.len(), 4096 * 640);
        assert!(
            actual == lines(i as u32 * 4096, 4096)?.to_f16_bits()?,
            "page {i}"
        );
    }
    let mut short = DsaCache::new(4097)?;
    short.append(&lines(0, 4095)?)?;
    assert!(short.append(&lines(4095, 3)?).is_err());
    assert_eq!(short.positions(), 4095);
    short.append(&lines(4095, 2)?)?;
    assert_eq!(
        short.page(1)?.to_f16_bits()?,
        lines(4096, 1)?.to_f16_bits()?
    );
    Ok(())
}

#[test]
#[ignore = "isolated physical MLX allocation check, 660 MiB"]
fn full_context_page_storage() -> Result<()> {
    let mut caches = (0..8)
        .map(|_| DsaCache::new(131072))
        .collect::<Result<Vec<_>>>()?;
    let before = array::memory_stats(true)?;
    for cache in &mut caches {
        for i in 0..32 {
            let rows = if i == 31 { 4095 } else { 4096 };
            cache.append(&Array::zeros_dtype(&[rows, 640], Dtype::Float16)?)?;
            cache.pages[i].eval()?;
        }
    }
    let retained = caches
        .iter()
        .map(|c| c.prefix(31))
        .collect::<Result<Vec<_>>>()?;
    let base = array::memory_stats(false)?;
    for cache in &mut caches {
        cache.append(&lines(131071, 1)?)?;
        cache.pages[31].eval()?;
    }
    let forked = array::memory_stats(false)?;
    drop(retained);
    array::synchronize()?;
    let after = array::memory_stats(false)?;
    eprintln!("before={before:?}\nbase={base:?}\nforked={forked:?}\nafter={after:?}");
    let mut unique = std::collections::BTreeSet::new();
    let mut bytes = 0;
    for cache in caches {
        assert_eq!(cache.positions(), 131072);
        for page in &cache.pages {
            for plane in [&page.kv, &page.keys, &page.scales] {
                let (id, backing) = plane.backing()?;
                assert!(unique.insert(id));
                bytes += backing;
            }
        }
    }
    assert_eq!(unique.len(), 768);
    assert_eq!(bytes, 692_060_160);
    Ok(())
}
