//! Matvec/matmul directly on checkpoint bytes. Only activations and small lookup tables are floating point.
use super::{Book, Family, Packed};
use crate::{
    array::{Array, Dtype, metal_kernel},
    checkpoint::Checkpoint,
    linear::checkpoint_array,
};
use anyhow::{Context, Result, bail, ensure};

const HADAMARD_ORDERS: [usize; 12] = [172, 156, 140, 124, 116, 108, 60, 52, 36, 28, 20, 12];

enum Rotation {
    Full,
    Blocks,
    Block128,
    Qtip(Array, i32),
}

impl Rotation {
    fn new(family: Family, n: usize, input: bool) -> Result<Self> {
        match family {
            Family::Exlr8 => return Ok(Self::Block128),
            Family::Glq => return Ok(Self::Blocks),
            Family::Qtip if n.is_power_of_two() => return Ok(Self::Full),
            _ => {}
        }
        let signs = include_bytes!("../../data/qtip_hadamards.bin");
        let mut offset = 0;
        for order in HADAMARD_ORDERS {
            let count = order * order;
            if n.is_multiple_of(order) && (n / order).is_power_of_two() {
                let values = (0..count)
                    .map(|i| {
                        if signs[offset + i / 8] & (1 << (i % 8)) == 0 {
                            1.
                        } else {
                            -1.
                        }
                    })
                    .collect::<Vec<f32>>();
                let k = i32::try_from(order)?;
                let h = Array::from_f32(&values, &[k, k])?;
                return Ok(Self::Qtip(if input { h.transpose(&[1, 0])? } else { h }, k));
            }
            offset += count / 8;
        }
        bail!("unsupported QTIP Hadamard dimension {n}")
    }

    fn apply(&self, x: &Array) -> Result<Array> {
        let n = x.shape()[1];
        match self {
            Self::Full => x.hadamard_transform(None),
            Self::Block128 => x
                .reshape(&[-1, 128])?
                .hadamard_transform(None)?
                .reshape(x.shape()),
            Self::Qtip(h, k) => h
                .matmul(
                    &x.reshape(&[-1, *k, n / k])?
                        .hadamard_transform(Some((n as f32).sqrt().recip()))?,
                )?
                .reshape(x.shape()),
            Self::Blocks if n.cast_unsigned().is_power_of_two() => x.hadamard_transform(None),
            Self::Blocks => {
                let mut chunks = Vec::new();
                let mut start = 0;
                while start < n {
                    let count = 1 << (n - start).ilog2();
                    chunks.push(x.slice(1, start, start + count)?.hadamard_transform(None)?);
                    start += count;
                }
                Array::concatenate(&chunks.iter().collect::<Vec<_>>(), 1)
            }
        }
    }
}

struct Stage {
    spec: Packed,
    bytes: Array,
    lut: Array,
    internal: Dtype,
    header: String,
}

const BODY: &str = r#"
    uint lane = thread_position_in_threadgroup.x;
    uint o = threadgroup_position_in_grid.y, row = threadgroup_position_in_grid.z;
    float acc = 0;
    for (uint i = lane; i < IN; i += 32) {
        uint component;
        uint state = trellis_state(packed, o, i, component);
        acc = fma(x[size_t(row) * IN + i], trellis_value(state, component, lut), acc);
    }
    float value = simd_sum(acc);
    if (lane == 0) y[size_t(row) * OUT + o] = value;
"#;
impl Stage {
    fn new(spec: Packed, bytes: Array, lut: Option<Array>) -> Result<Self> {
        let internal = lut.as_ref().map_or(Dtype::Float32, Array::dtype);
        let lut = match lut {
            Some(a) => a.astype(Dtype::Float32)?,
            None => Array::from_f32(&[0.], &[1])?,
        };
        let mut header = format!(
            "#define IN {}u\n#define OUT {}u\n#define RATE2 {}u\n#define STATE_BITS {}u\n#define LUT_BITS {}u\n#define VEC {}u\n#define BOOK {}u\n#define TRELLIS_LAYOUT {}u\n#define E4M3 {}\n",
            spec.input,
            spec.output,
            spec.twice_rate,
            spec.state_bits,
            spec.lut_bits,
            spec.vector,
            spec.book as u32,
            spec.layout as u32,
            spec.e4m3 as u8
        );
        header.push_str(include_str!("../../shaders/trellis_packed.h"));
        Ok(Self {
            spec,
            bytes: bytes.view(Dtype::UInt8)?,
            lut,
            internal,
            header,
        })
    }
    fn dot(&self, x: &Array) -> Result<Array> {
        let rows = x.shape()[0];
        let n = self.spec.output as i32;
        let mut outputs = metal_kernel(
            "trellis_packed_linear",
            &["x", "packed", "lut"],
            &["y"],
            &self.header,
            BODY,
            &[x, &self.bytes, &self.lut],
            &[vec![rows, n]],
            &[Dtype::Float32],
            [32, n, rows],
            [32, 1, 1],
        )?;
        outputs.pop().context("missing packed projection output")
    }
}

pub(crate) struct PackedLinear {
    stage: Stage,
    residual: Option<(Stage, Array)>,
    input_scale: Array,
    output_scale: Array,
    weight_scale: Option<Array>,
    widths: (i32, i32),
    left: Rotation,
    right: Rotation,
}

impl PackedLinear {
    pub(crate) fn load(
        cp: &Checkpoint,
        prefix: &str,
        spec: Packed,
        input: i32,
        output: i32,
    ) -> Result<Self> {
        ensure!(
            spec.input == usize::try_from(input)? && spec.output == usize::try_from(output)?,
            "{prefix}: packed dimensions disagree with model config"
        );
        let load = |suffix: &str| checkpoint_array(cp, &format!("{prefix}.{suffix}"));
        let stage = |s: Packed, name: &str, lut: &str| -> Result<Stage> {
            let table = if matches!(s.book, Book::Lut | Book::Sym | Book::QuantLut) {
                Some(load(lut)?)
            } else {
                None
            };
            Stage::new(s, load(name)?, table)
        };
        let (data, su, sv) = match spec.family {
            Family::Qtip => ("trellis", "SU", "SV"),
            Family::Glq => ("trellis_packed", "SV", "SU"),
            Family::Exlr8 => ("trellis", "suh", "svh"),
        };
        let (left, right) = if spec.family == Family::Qtip {
            super::rotation_widths(&cp.tensors, prefix, spec.input, spec.output)?
        } else {
            (spec.input, spec.output)
        };
        let primary = stage(spec, data, "tlut")?;
        let residual = if let Some(s) = cp
            .tensors
            .get(&format!("{prefix}.trellis_packed2"))
            .and_then(|t| t.packed)
        {
            Some((
                stage(s, "trellis_packed2", "tlut")?,
                load("inv_resid_scale2")?,
            ))
        } else {
            None
        };
        let input_scale = load(su)?.astype(Dtype::Float32)?;
        let output_scale = load(sv)?;
        let output_scale = if spec.family == Family::Qtip {
            output_scale.scalar_mul(32.)?
        } else {
            output_scale
        }
        .astype(Dtype::Float32)?;
        Ok(Self {
            stage: primary,
            residual,
            input_scale,
            output_scale,
            weight_scale: if spec.family == Family::Glq {
                Some(load("Wscale")?.reshape(&[])?.astype(Dtype::Float32)?)
            } else {
                None
            },
            widths: (i32::try_from(left)?, i32::try_from(right)?),
            left: Rotation::new(spec.family, left, true)?,
            right: Rotation::new(spec.family, right, false)?,
        })
    }
    pub(crate) fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend([
            &self.stage.bytes,
            &self.stage.lut,
            &self.input_scale,
            &self.output_scale,
        ]);
        out.extend(&self.weight_scale);
        if let Some((s, scale)) = &self.residual {
            out.extend([&s.bytes, &s.lut, scale]);
        }
        for r in [&self.left, &self.right] {
            if let Rotation::Qtip(h, _) = r {
                out.push(h);
            }
        }
    }
    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        let spec = self.stage.spec;
        let mut shape = x.shape().to_vec();
        *shape
            .last_mut()
            .context("packed projection requires an input dimension")? = spec.output as i32;
        let input = x
            .reshape(&[-1, spec.input as i32])?
            .astype(Dtype::Float32)?
            .mul(&self.input_scale)?;
        let mut rotated = self
            .left
            .apply(&input.reshape(&[-1, self.widths.0])?)?
            .reshape(input.shape())?;
        if spec.family == Family::Qtip {
            rotated = rotated
                .scalar_mul(1. / 32.)?
                .astype(self.stage.internal)?
                .astype(Dtype::Float32)?;
        }
        let mut y = self.stage.dot(&rotated)?;
        if spec.family == Family::Qtip {
            y = y.astype(self.stage.internal)?.astype(Dtype::Float32)?;
        }
        if let Some((s, scale)) = &self.residual {
            y = y.add(&s.dot(&rotated)?.mul(scale)?)?;
        }
        if let Some(scale) = &self.weight_scale {
            y = y.mul(scale)?;
        }
        self.right
            .apply(&y.reshape(&[-1, self.widths.1])?)?
            .reshape(y.shape())?
            .mul(&self.output_scale)?
            .reshape(&shape)?
            .astype(x.dtype())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trellis::Layout;
    use sha2::{Digest, Sha256};
    // 32 x 64 reference projections. Cornell QTIP kernel_decompress.py e90c6688 (MMA)
    // and the natural-order big-endian word stream. Sample every input/output weight by
    // multiplying the identity; round to 1/512 for portable 1mad/2mad F32 division.
    #[test]
    #[ignore = "requires a physical Apple GPU"]
    fn qtip_reference_projections() -> Result<()> {
        let cases = [
            (
                Book::Lut,
                Layout::Natural,
                1,
                8,
                2,
                8,
                "c5fe6ef5e2347f69dacafe3e003711d7510b65baa116dd2a82adc6c422061269",
            ),
            (
                Book::QuantLut,
                Layout::Natural,
                3,
                12,
                2,
                7,
                "85e3d8e90ed32e7e0f085ef047d552acee794698e9d1ddab586be88dd403eb54",
            ),
            (
                Book::Sym,
                Layout::Natural,
                1,
                16,
                2,
                9,
                "2bd29d54d8c2b2ac01330875f92536f4b64f72cec1554412cc35be6d338abf77",
            ),
            (
                Book::Sym,
                Layout::Mma,
                2,
                16,
                2,
                9,
                "e8adce59e0a16ea6960d5d6acdea26ceafa6175ca1366338fe1fc05469b2f7a2",
            ),
            (
                Book::Sym,
                Layout::Mma,
                3,
                16,
                2,
                9,
                "3f59abd75a6b3fa331bca9dfc879cbbbbec5589b12e5cf6c40413d94305bc869",
            ),
            (
                Book::Sym,
                Layout::Mma,
                4,
                16,
                2,
                9,
                "77b9dd91ed0fa326b39aeb54af52bf1416cb52acf1f7008edeac1df4da8b33a8",
            ),
            (
                Book::Inst3,
                Layout::Mma,
                4,
                16,
                1,
                0,
                "081739da81a4ae9757f911cb0643bc7600c67090141b3efa330c19ab8717c785",
            ),
            (
                Book::Mad1,
                Layout::Natural,
                3,
                16,
                1,
                0,
                "897bc6ce19041399098500bfb37d63c29a0fd86c2b7c3a57d0972a72635db810",
            ),
            (
                Book::Mad2,
                Layout::Natural,
                3,
                16,
                1,
                0,
                "287f5065bf80f6e7a174bf9f98f99d4f5ce41210356d746b8a27a7cc93c3f81b",
            ),
        ];
        let eye: Vec<_> = (0..64 * 64)
            .map(|i| if i / 64 == i % 64 { 1. } else { 0. })
            .collect();
        let x = Array::from_f32(&eye, &[64, 64])?;
        for (book, layout, k, l, v, b, golden) in cases {
            let p = Packed {
                family: Family::Qtip,
                layout,
                book,
                twice_rate: 2 * k,
                state_bits: l,
                vector: v,
                lut_bits: b,
                e4m3: false,
                input: 64,
                output: 32,
            };
            let data: Vec<_> = (0..p.size().unwrap())
                .map(|i| (i * 37 + 11 + i / 17) as u8)
                .collect();
            let lut: Vec<_> = (0..(1 << b) * v)
                .map(|i| ((i % 67) as i32 - 33) as f32 / 16.)
                .collect();
            let s = Stage::new(
                p,
                Array::from_bytes(&data, &[data.len() as i32], Dtype::UInt8)?,
                Some(Array::from_f32(&lut, &[lut.len() as i32])?),
            )?;
            let y = s.dot(&x)?.to_f32()?;
            assert_eq!(y.len(), 64 * 32);
            assert!(y.iter().all(|x| x.is_finite()));
            let mut hash = Sha256::new();
            for value in y {
                hash.update(((value * 512.).round_ties_even() as i32).to_le_bytes());
            }
            assert_eq!(
                format!("{:x}", hash.finalize()),
                golden,
                "{book:?} {layout:?} at K{k}"
            );
        }
        Ok(())
    }

    // Official EXLR8 FORMAT.md golden tiles, revision 4376bd6. Byte j = (37*j+11) mod 256.
    // Keep the matrix in input/output order, including signed zero, for the published hash.
    #[test]
    #[ignore = "requires a physical Apple GPU"]
    fn exlr8_published_tiles() -> Result<()> {
        let cases: &[(Book, u32, bool, &str)] = &[
            (Book::Mcg, 2, true, "0f55b1ebabddf3dc"),
            (Book::Mcg, 4, true, "8dde4d941e508fa7"),
            (Book::Mcg, 6, true, "640c2065964c409d"),
            (Book::Mcg, 8, true, "43b9bff37b64f579"),
            (Book::Mcg, 10, true, "cc48fcc66caf3a41"),
            (Book::Mul1, 2, true, "24848da1282fbd70"),
            (Book::Mul1, 4, true, "5828c7200d079dad"),
            (Book::Mul1, 6, true, "eaa28e21af3b58e2"),
            (Book::Mul1, 8, true, "e24c0798dc46e799"),
            (Book::Mul1, 10, true, "3d1043cb44bdf76d"),
            (Book::Pmcgx, 1, true, "dd6bc537b173f3e8"),
            (Book::Pmcgx, 2, true, "f0c40ae8fe7f23d1"),
            (Book::Pmcgx, 3, true, "36a1897a31ccd5d4"),
            (Book::Pmcgx, 4, true, "d5b6cc4ed594469f"),
            (Book::Pmcgx, 5, true, "1428ff10cbc4044b"),
            (Book::Pmcgx, 6, true, "d4005af0b8591dc1"),
            (Book::Pmcgx, 7, true, "b9898c3e54ae2d7e"),
            (Book::Pmcgx, 8, true, "e407108ab19f224c"),
            (Book::Pmcgx, 9, true, "143277248d13e27c"),
            (Book::Pmcgx, 10, true, "c037dde67a1f5de4"),
            (Book::Mcg, 12, false, "626bfe33614027e1"),
            (Book::Mul1, 12, false, "8194763e86479b2e"),
            (Book::Pmcgx, 11, false, "8d06db3bf149c785"),
            (Book::Pmcgx, 12, false, "b888e32d22699015"),
            (Book::Pmul1x, 1, true, "2d5246bb48deff89"),
            (Book::Pmul1x, 2, true, "8025036245972646"),
            (Book::Pmul1x, 3, true, "37f9be48867ea152"),
            (Book::Pmul1x, 4, true, "98da956a07adbc79"),
            (Book::Pmul1x, 5, true, "f4946c25b34b2fe0"),
            (Book::Pmul1x, 6, true, "7a72d1dd5f2c8478"),
            (Book::Pmul1x, 7, true, "90a0efed5e77528e"),
            (Book::Pmul1x, 8, true, "79d9ba536e499ff0"),
            (Book::Pmul1x, 9, true, "62c17e5462268df4"),
            (Book::Pmul1x, 10, true, "8829e7991f56a46c"),
            (Book::Pmul1x, 11, false, "77a36b43b71e4c6b"),
            (Book::Pmul1x, 12, false, "aebf5b38d2a71e33"),
        ];
        assert_eq!(cases.len(), 36);
        for &(book, rate, e4m3, expected) in cases {
            let vector = if matches!(book, Book::Pmcgx | Book::Pmul1x) {
                2
            } else {
                1
            };
            let spec = Packed {
                family: Family::Exlr8,
                layout: Layout::Exlr8In,
                book,
                twice_rate: rate,
                state_bits: if vector == 2 { 20 } else { 16 },
                vector,
                lut_bits: 0,
                e4m3,
                input: 128,
                output: 128,
            };
            let data: Vec<_> = (0..spec.size().unwrap())
                .map(|i| ((i % spec.tile_bytes()) * 37 + 11) as u8)
                .collect();
            let stage = Stage::new(
                spec,
                Array::from_bytes(&data, &[data.len() as i32], Dtype::UInt8)?,
                None,
            )?;
            let y=metal_kernel("trellis_tile_reference",&["packed","lut"],&["y"],&stage.header,
                "uint t = thread_position_in_grid.x; uint c; uint s = trellis_state(packed,t%16,t/16,c); y[t]=trellis_value(s,c,lut);",
                &[&stage.bytes,&stage.lut],&[vec![256]],&[Dtype::Float32],[256,1,1],[32,1,1])?.pop().unwrap();
            let raw = y.to_bytes()?;
            assert_eq!(raw.len(), 1024);
            assert_eq!(
                &format!("{:x}", Sha256::digest(raw))[..16],
                expected,
                "{book:?} at rate {rate}/2 rounded={e4m3}"
            );
        }
        Ok(())
    }
}
