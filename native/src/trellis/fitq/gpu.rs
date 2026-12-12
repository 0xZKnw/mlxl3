use super::{CENTRES, Kind, Spec};
use crate::{
    array::{Array, Dtype, metal_kernel},
    checkpoint::Checkpoint,
    linear::checkpoint_array,
};
use anyhow::{Context, Result, ensure};

pub struct Matrix {
    spec: Spec,
    streams: Array,
    scale: Array,
    sign_in: Option<Array>,
    sign_out: Option<Array>,
    header: String,
    // Retain the actual compact bytes so equality doesn't depend on a filename or hash.
    q4_signs: Option<Vec<u8>>,
}
const DOT: &str = r#"
    uint lane = thread_position_in_threadgroup.x, o=threadgroup_position_in_grid.y, r=threadgroup_position_in_grid.z;
    float sum = 0.f;
    for(uint i=lane;i<IN;i+=32){
#if PLAIN
        float q = float(packed[size_t(o)*IN+i]);
#else
        const size_t tile=(size_t(o/16)*(IN/16)+i/16)*WORDS;
        float q=float(fitq_decode(packed+tile,(o%16)*16+i%16,256));
#endif
        sum=fma(x[size_t(r)*IN+i],q-CENTRE,sum);
    }
    float v=simd_sum(sum);
    if(lane==0) y[size_t(r)*OUT+o]=v;
"#;
// Each lane decodes one word of four adjacent columns. Regroup those bytes
// into the original four stride-32 passes, preserving every FMA and simd_sum.
const DOT_ROWS: &str = r#"
    uint lane=thread_position_in_threadgroup.x;
    uint o=threadgroup_position_in_grid.y, first=threadgroup_position_in_grid.z*BATCH;
    float sums[BATCH]={};
    for(uint k=0;k<IN;k+=128){
#if !PLAIN
        uint column=k+4*lane;
        size_t tile=(size_t(o/16)*(IN/16)+column/16)*WORDS;
        uint word=fitq_decode4<CODE>(packed+tile,(o%16)*4+(column%16)/4,256);
#endif
        #pragma unroll
        for(uint j=0;j<4;j++){
            uint i=k+j*32+lane;
#if PLAIN
            float q=float(packed[size_t(o)*IN+i]);
#else
            uint full=simd_shuffle(word,ushort(j*8+lane/4));
            float q=float((full>>(8*(lane%4)))&255u);
#endif
            #pragma unroll
            for(uint b=0;b<BATCH;b++){
                if(first+b<x_shape[0]) sums[b]=fma(x[size_t(first+b)*IN+i],q-CENTRE,sums[b]);
            }
        }
    }
    #pragma unroll
    for(uint b=0;b<BATCH;b++){
        float v=simd_sum(sums[b]);
        if(lane==0 && first+b<x_shape[0]) y[size_t(first+b)*OUT+o]=v;
    }
"#;
const GATHER: &str = r#"
    uint col=thread_position_in_grid.x,r=thread_position_in_grid.y, id=ids[r];
    if(id>=OUT) { y[size_t(r)*IN+col]=0.f; return; }
#if PLAIN
    float q=float(packed[size_t(id)*IN+col]);
#else
    const uint idx=col/256, count=min(256u, IN-idx*256u);
    float q=float(fitq_decode(packed+size_t(id)*ROW_WORDS+idx*WORDS,col%256,count));
#endif
    y[size_t(r)*IN+col]=((q-CENTRE)*UNIT)*float(scale[id]);
"#;

impl Matrix {
    pub(crate) fn load(cp: &Checkpoint, p: &str, spec: Spec) -> Result<Self> {
        ensure!(spec.valid(), "invalid FITQ projection {p}");
        let load = |s: &str| checkpoint_array(cp, &format!("{p}.fitq_{s}"));
        let signs = |suffix: &str, n: usize, b: usize| -> Result<Option<Array>> {
            if b == 1 {
                return Ok(None);
            }
            let bytes = cp.tensors[&format!("{p}.fitq_{suffix}")].read_bytes()?;
            let values: Vec<_> = (0..n)
                .map(|i| {
                    if bytes[i / 8] & (1 << (i % 8)) == 0 {
                        1.
                    } else {
                        -1.
                    }
                })
                .collect();
            Ok(Some(Array::from_f32(&values, &[n as i32])?))
        };
        let scale = load("s_row")?
            .view(Dtype::Float16)?
            .astype(Dtype::Float32)?;
        let plain = matches!(spec.kind, Kind::Plain8 | Kind::Int8Row);
        let mut header = format!(
            "#define CODE {}u\n#define IN {}u\n#define OUT {}u\n#define WORDS {}u\n#define ROW_WORDS {}u\n#define PLAIN {}\n#define CENTRE ({}.0f/256.f)\n#define UNIT as_type<float>({}u)\n",
            spec.code,
            spec.input,
            spec.output,
            spec.words(),
            spec.row_words().context("FITQ row size")?,
            plain as u8,
            if plain { 32768 } else { CENTRES[spec.code] },
            spec.unit.to_bits()
        );
        header.push_str(include_str!("../../../shaders/fitq.h"));
        let streams = load("streams")?.view(if plain { Dtype::UInt8 } else { Dtype::UInt32 })?;
        Ok(Self {
            q4_signs: (cp.model_type == "qwen4_moe" && spec.rot_in > 1)
                .then(|| {
                    cp.tensors
                        .get(&format!("{p}.fitq_sign_in"))
                        .context("missing Qwen4 input signs")?
                        .read_bytes()
                })
                .transpose()?,
            spec,
            streams,
            scale,
            sign_in: signs("sign_in", spec.input, spec.rot_in)?,
            sign_out: signs("sign_out", spec.output, spec.rot_out)?,
            header,
        })
    }
    pub(crate) fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend([&self.streams, &self.scale]);
        out.extend(&self.sign_in);
        out.extend(&self.sign_out);
    }
    pub(crate) fn gather(&self, tokens: &[u32], dtype: Dtype) -> Result<Array> {
        let s = self.spec;
        let m = i32::try_from(tokens.len())?;
        ensure!(
            matches!(s.kind, Kind::Int8Row | Kind::PackedRow)
                && m > 0
                && tokens.iter().all(|&i| (i as usize) < s.output),
            "invalid FITQ table lookup"
        );
        self.take(&Array::from_u32(tokens, &[m])?, dtype)
    }
    pub(crate) fn take(&self, ids: &Array, dtype: Dtype) -> Result<Array> {
        let s = self.spec;
        ensure!(
            matches!(s.kind, Kind::Int8Row | Kind::PackedRow)
                && matches!(ids.dtype(), Dtype::UInt32 | Dtype::Int32),
            "invalid FITQ lookup"
        );
        let mut shape = ids.shape().to_vec();
        shape.push(s.input as i32);
        let ids = ids.reshape(&[-1])?.view(Dtype::UInt32)?;
        let m = ids.shape()[0];
        let n = s.input as i32;
        metal_kernel(
            "trellis_fitq_gather",
            &["packed", "scale", "ids"],
            &["y"],
            &self.header,
            GATHER,
            &[&self.streams, &self.scale, &ids],
            &[vec![m, n]],
            &[Dtype::Float32],
            [n, m, 1],
            [32.min(n), 1, 1],
        )?
        .remove(0)
        .reshape(&shape)?
        .astype(dtype)
    }
    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        let s = self.spec;
        ensure!(
            matches!(s.kind, Kind::Packed | Kind::Plain8)
                && x.shape().last() == Some(&(s.input as i32)),
            "invalid FITQ input"
        );
        let v = self.prepare(x)?;
        self.project(
            x,
            &v,
            self.q4_signs.is_some() && crate::trellis::q4_fast_path(),
        )
    }

    pub(crate) fn shares_input(&self, other: &Self) -> bool {
        self.q4_signs.is_some()
            && self.q4_signs == other.q4_signs
            && self.spec.a8 == other.spec.a8
            && self.spec.input == other.spec.input
            && self.spec.rot_in == other.spec.rot_in
            && matches!(self.spec.kind, Kind::Packed | Kind::Plain8)
            && matches!(other.spec.kind, Kind::Packed | Kind::Plain8)
            && crate::trellis::q4_fast_path()
    }

    pub(crate) fn prepare(&self, x: &Array) -> Result<Array> {
        let s = self.spec;
        ensure!(
            x.shape().last() == Some(&(s.input as i32)),
            "invalid FITQ bundle input"
        );
        let mut v = x.reshape(&[-1, s.input as i32])?.astype(Dtype::Float32)?;
        let rows = v.shape()[0];
        if let Some(sign) = &self.sign_in {
            v = v
                .mul(sign)?
                .reshape(&[-1, s.rot_in as i32])?
                .hadamard_transform(None)?
                .reshape(&[rows, s.input as i32])?;
            if s.a8 {
                let body = r#"uint l=thread_position_in_threadgroup.x, r=threadgroup_position_in_grid.y;
                size_t p=size_t(r)*IN; float a=1e-8f;
                for(uint i=l;i<IN;i+=32) a=max(a,abs(x[p+i]));
                a=simd_max(a);float k=127.f/a;float d=a/127.f;
                for(uint i=l;i<IN;i+=32) y[p+i]=clamp(rint(x[p+i]*k),-127.f,127.f)*d;"#;
                v = metal_kernel(
                    "trellis_fitq_a8",
                    &["x"],
                    &["y"],
                    &self.header,
                    body,
                    &[&v],
                    &[vec![rows, s.input as i32]],
                    &[Dtype::Float32],
                    [32, rows, 1],
                    [32, 1, 1],
                )?
                .remove(0);
            }
        }
        Ok(v)
    }

    pub(crate) fn project(&self, x: &Array, v: &Array, enabled: bool) -> Result<Array> {
        let s = self.spec;
        let rows = v.shape()[0];
        let mut shape = x.shape().to_vec();
        *shape.last_mut().context("missing FITQ dimension")? = s.output as i32;
        let (batch, groups) =
            crate::trellis::row_batch(rows, enabled && s.input.is_multiple_of(128))
                .context("empty FITQ activation")?;
        let header = format!("#define BATCH {batch}u\n{}", self.header);
        let tile = crate::trellis::q4_dense::g32_tile_grid(rows, s.output as i32)
            .filter(|_| enabled && batch == 4 && crate::trellis::p0_enabled());
        let mut header = header;
        let vectors;
        let expanded;
        let mut inputs = [v, &self.streams];
        let mut names = ["x", "packed"];
        let mut threads = [32, 1, 1];
        let (name, body, grid) = if enabled
            && crate::trellis::q4_decode(rows, s.input as i32, s.output as i32)
            && crate::array::is_m5_gpu()?
        {
            header.push_str("\n#define G32 0\n#define CHANNELS 4u\n");
            threads = [32, 2, 1];
            // Plain8's unit is exactly one. With no output rotation, its row scale
            // and the final FP16 rounding are the only remaining operations.
            if s.kind == Kind::Plain8
                && s.rot_out == 1
                && self.sign_out.is_none()
                && s.unit == 1.0
                && crate::trellis::q4_dense::fused_head(s.input as i32, s.output as i32, x.dtype())
            {
                header.push_str("#define FITQ_HEAD_SCALE 1\n");
                return metal_kernel(
                    "trellis_q4_fitq_head",
                    &["x", "packed", "head_scale"],
                    &["y"],
                    &header,
                    crate::trellis::q4_dense::DECODE,
                    &[v, &self.streams, &self.scale],
                    &[vec![1, s.output as i32]],
                    &[Dtype::Float16],
                    [32, s.output as i32 / 4, 1],
                    threads,
                )?
                .remove(0)
                .reshape(&shape);
            }
            (
                "trellis_q4_fitq_decode",
                crate::trellis::q4_dense::DECODE,
                [32, s.output as i32 / 4, 1],
            )
        } else if let Some(grid) = tile
            && crate::array::is_m5_gpu()?
        {
            use crate::trellis::q4_dense;
            if crate::trellis::p1_enabled()
                && q4_dense::vector_tile(rows, s.input as i32, s.output as i32)
            {
                vectors = q4_dense::interleave(v)?;
                inputs[0] = &vectors;
                names[1] = "q";
                if s.kind == Kind::Packed {
                    // Expand exactly once per call, without changing the FITQ centre.
                    expanded = metal_kernel(
                        "trellis_fitq_expand_quads",
                        &["packed"],
                        &["y"],
                        &header,
                        include_str!("../../../shaders/q4_fitq_expand.metal"),
                        &[&self.streams],
                        &[vec![s.output as i32 / 4, s.input as i32, 4]],
                        &[Dtype::UInt8],
                        [(s.input * s.output / 4) as i32, 1, 1],
                        [256, 1, 1],
                    )?
                    .remove(0);
                    inputs[1] = &expanded;
                }
                header.push_str("\n#define Q4_G32 0\n#define ACT4 float4\n");
                ("trellis_fitq_vectors", q4_dense::VECTORS, grid)
            } else {
                (
                    "trellis_fitq_tile_8x4",
                    include_str!("../../../shaders/q4_fitq_dense_tile.metal"),
                    grid,
                )
            }
        } else if batch == 1 {
            ("trellis_fitq_matmul", DOT, [32, s.output as i32, groups])
        } else {
            (
                "trellis_fitq_q4_rows",
                DOT_ROWS,
                [32, s.output as i32, groups],
            )
        };
        let mut y = metal_kernel(
            name,
            &names,
            &["y"],
            &header,
            body,
            &inputs,
            &[vec![rows, s.output as i32]],
            &[Dtype::Float32],
            grid,
            threads,
        )?
        .remove(0)
        .scalar_mul(s.unit)?
        .mul(&self.scale)?;
        if let Some(sign) = &self.sign_out {
            y = y
                .reshape(&[-1, s.rot_out as i32])?
                .hadamard_transform(None)?
                .reshape(&[rows, s.output as i32])?
                .mul(sign)?;
        }
        y.reshape(&shape)?.astype(x.dtype())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    #[derive(Deserialize)]
    struct Vector {
        code: String,
        ring: usize,
        words: Vec<u32>,
        q_prefix: Vec<u32>,
        sum: u64,
        check: u64,
        unit_f32: Option<String>,
        srow_f16: Option<String>,
        #[serde(default)]
        w_f32: Vec<u32>,
    }
    #[derive(Deserialize)]
    struct Vectors {
        vectors: Vec<Vector>,
    }
    #[test]
    #[ignore = "requires a physical Apple GPU"]
    fn original_basis_projections_and_lookup_rows() -> Result<()> {
        use sha2::{Digest, Sha256};
        use std::{collections::BTreeMap, fs};
        #[derive(Deserialize)]
        struct Expected {
            a16: Vec<f32>,
            a8: Vec<f32>,
            tables: BTreeMap<String, String>,
        }
        let expected: Expected = serde_json::from_str(include_str!(
            "../../../tests/fixtures/fitq-projections.json"
        ))?;
        let dir = tempfile::tempdir()?;
        fs::write(
            dir.path().join("weights.fitq"),
            include_bytes!("../../../tests/fixtures/fitq-ends.fitq"),
        )?;
        fs::write(dir.path().join("config.json"), r#"{"model_type":"llama"}"#)?;
        let cp = crate::checkpoint::inspect(dir.path())?;
        let input: Vec<_> = (0..2)
            .flat_map(|t| {
                (0..256).map(move |i| {
                    (((i * 13 + t * 19) % 101) as f32 - 50.) / (32. * (2 * t + 1) as f32)
                })
            })
            .collect();
        let x = Array::from_f32(&input, &[2, 256])?;
        // GPTQModel stores the same words, signs and half-float scale bits in signed integer buffers.
        let export = tempfile::tempdir()?;
        fs::write(
            export.path().join("config.json"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"fitq"}}"#,
        )?;
        fs::write(export.path().join("tokenizer.json"), "{}")?;
        let spec = cp.fitq("mtp.fc").context("fixture missing projection")?;
        let metadata = [
            spec.code as u32,
            spec.rot_in as u32,
            spec.rot_out as u32,
            spec.unit.to_bits(),
        ];
        let mut records = vec![(
            "mtp.fc.fitq_meta",
            "I32",
            vec![4],
            metadata.into_iter().flat_map(u32::to_le_bytes).collect(),
        )];
        for (name, dtype) in [
            ("mtp.fc.fitq_streams", "I32"),
            ("mtp.fc.fitq_sign_in", "I32"),
            ("mtp.fc.fitq_sign_out", "I32"),
            ("mtp.fc.fitq_s_row", "I16"),
        ] {
            let t = &cp.tensors[name];
            records.push((name, dtype, t.shape.clone(), t.read_bytes()?));
        }
        crate::trellis::tests::shard(
            &export.path().join("model.safetensors"),
            serde_json::json!({}),
            records,
        );
        let exported = crate::checkpoint::inspect(export.path())?;
        let projection =
            crate::lfm2::Projection::load_logical(&exported, "mtp.fc", 256, 64, false)?;
        let actual = projection.forward(&x)?.to_f32()?;
        assert_eq!(actual.len(), 128);
        assert!(
            actual
                .iter()
                .zip(&expected.a16)
                .all(|(x, y)| (x - y).abs() < 2e-5)
        );
        for (a8, reference) in [(false, expected.a16), (true, expected.a8)] {
            let mut spec = cp.fitq("mtp.fc").context("fixture missing projection")?;
            spec.a8 = a8;
            let out = Matrix::load(&cp, "mtp.fc", spec)?.forward(&x)?;
            assert_eq!(out.shape(), &[2, 64]);
            let values = out.to_f32()?;
            assert_eq!((values.len(), reference.len()), (128, 128));
            for (i, (actual, wanted)) in values.iter().zip(reference).enumerate() {
                assert!(
                    (actual - wanted).abs() < 2e-5,
                    "A8={a8} element {i}: {actual} vs {wanted}"
                );
            }
        }
        for (name, hash) in expected.tables {
            let p = name.strip_suffix(".weight").unwrap();
            let spec = cp.fitq(p).context("fixture missing table")?;
            let table = Matrix::load(&cp, p, spec)?;
            let rows = table.gather(&[31, 3, 0, 3], Dtype::Float32)?;
            assert_eq!(rows.shape(), &[4, spec.input as i32]);
            assert_eq!(
                format!("{:x}", Sha256::digest(rows.to_bytes()?)),
                hash,
                "{name}"
            );
            assert!(table.gather(&[32], Dtype::Float32).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Apple GPU"]
    fn published_fitq_vectors() -> Result<()> {
        let all: Vectors =
            serde_json::from_str(include_str!("../../../tests/fixtures/fitq_vectors.json"))?;
        assert_eq!(all.vectors.len(), 19);
        for v in all.vectors {
            let code = super::super::CODES
                .iter()
                .position(|c| *c == v.code)
                .unwrap();
            let words = Array::from_u32(&v.words, &[v.words.len() as i32])?;
            let header = format!(
                "#define CODE {code}u\n{}",
                include_str!("../../../shaders/fitq.h")
            );
            let source = format!(
                "uint i=thread_position_in_grid.x; q[i]=fitq_decode(words,i,{}u);",
                v.ring
            );
            let arr = metal_kernel(
                "trellis_fitq_step_vectors",
                &["words"],
                &["q"],
                &header,
                &source,
                &[&words],
                &[vec![v.ring as i32]],
                &[Dtype::UInt32],
                [v.ring as i32, 1, 1],
                [32, 1, 1],
            )?
            .remove(0);
            let bytes = arr.to_bytes()?;
            let q: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            assert_eq!(q.len(), v.ring);
            assert_eq!(
                &q[..v.q_prefix.len()],
                v.q_prefix.as_slice(),
                "{}, ring {}",
                v.code,
                v.ring
            );
            assert_eq!(q.iter().map(|&n| u64::from(n)).sum::<u64>(), v.sum);
            assert_eq!(
                q.iter()
                    .enumerate()
                    .map(|(i, &n)| (i as u64 + 1) * u64::from(n))
                    .sum::<u64>(),
                v.check
            );
            if v.ring != 256 {
                assert!(v.w_f32.is_empty());
                continue;
            }
            assert_eq!(v.w_f32.len(), 8);
            let unit = f32::from_bits(u32::from_str_radix(
                v.unit_f32.as_deref().context("missing unit")?,
                16,
            )?);
            let scale = half::f16::from_bits(u16::from_str_radix(
                v.srow_f16.as_deref().context("missing row scale")?,
                16,
            )?)
            .to_f32();
            let weights: Vec<_> = q
                .iter()
                .take(v.w_f32.len())
                .map(|&n| ((n as f32 - CENTRES[code] as f32 / 256.) * unit * scale).to_bits())
                .collect();
            assert_eq!(weights, v.w_f32);
        }
        Ok(())
    }
}
