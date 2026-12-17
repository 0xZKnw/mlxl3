use super::*;
use crate::{
    array::{Array, Dtype},
    checkpoint::Checkpoint,
    codec::Codebook,
    flash_support::ExpertCache,
    lfm2::Projection,
    linear::{self, ExpertSlots},
};

const H: i32 = HIDDEN as i32;
const L: i32 = LATENT as i32;
const I: i32 = INNER as i32;
const N: i32 = TOP as i32;

pub(super) fn relu2(x: &Array, routed: bool) -> Result<Array> {
    let clamped = x
        .astype(Dtype::Float32)?
        .scalar_mul(1. / 16.)?
        .tanh()?
        .scalar_mul(16.)?;
    let positive = clamped.maximum(&Array::from_f32(&[0.], &[1])?)?;
    // The routed path rounds before squaring, the shared FFN after it.
    let y = if routed {
        positive.astype(x.dtype())?
    } else {
        positive
    };
    y.mul(&y)?.astype(x.dtype())
}

struct Bank {
    records: Records,
    cache: ExpertCache,
    buffers: Vec<Array>,
    last: Option<Array>,
    readers: usize,
    read_bytes: u64,
}

impl Bank {
    fn new(records: Records, capacity: usize, readers: usize) -> Result<Self> {
        let cache = ExpertCache::new(capacity)?;
        ensure!((1..=4).contains(&readers), "expected 1..4 SSD readers");
        let s = capacity as i32;
        let mut buffers = Vec::with_capacity(8);
        for ((input, output), k) in [(L, I), (I, L)].into_iter().zip(records.layout.0) {
            for (dims, dtype) in [
                (vec![s, 1, input], Dtype::Float16),
                (vec![s, 1, output], Dtype::Float16),
                (vec![s], Dtype::Int32),
                (
                    vec![s, 1, input / 16, output / 16, 16 * k as i32],
                    Dtype::UInt16,
                ),
            ] {
                // SAFETY: private buffers, only completely filled slots reach expert_slots.
                // A failed read invalidates all reservations before returning.
                buffers.push(unsafe { Array::uninitialized(&dims, dtype)? });
            }
        }
        Ok(Self {
            records,
            cache,
            buffers,
            last: None,
            readers,
            read_bytes: 0,
        })
    }

    fn reserve(&mut self, ids: &[u32; TOP]) -> Result<ExpertSlots> {
        // No aliased bank storage may be overwritten while a lazy consumer is live.
        if let Some(last) = &self.last {
            last.eval()?;
            self.last = None;
        }
        let slots = self.cache.reserve(ids)?;
        let mut sources = Vec::new();
        let mut writes = Vec::new();
        let mut indices = [0; TOP];
        for (i, (slot, hit)) in slots.into_iter().enumerate() {
            indices[i] = slot as u32;
            if !hit {
                sources.push(self.records.sources[ids[i] as usize].source()?);
                writes.push(self.records.layout.destinations(slot));
            }
        }
        if !sources.is_empty() {
            let views = writes.iter().map(|w| w.as_slice()).collect::<Vec<_>>();
            Array::read_records(&sources, &mut self.buffers, &views, self.readers)?;
            self.read_bytes = self
                .read_bytes
                .saturating_add(self.records.layout.bytes() * sources.len() as u64);
        }
        ExpertSlots::new(&indices, self.cache.capacity() as i32)
    }

    fn forward(&mut self, latent: &Array, ids: &[u32; TOP], weights: &[f32; TOP]) -> Result<Array> {
        let slots = self.reserve(ids).inspect_err(|_| self.cache.invalidate())?;
        let project = |x: &Array, index: usize, input, output| {
            let b = &self.buffers[index * 4..];
            linear::expert_slots(
                x,
                &b[3],
                &slots.gather_scales(&b[0])?.reshape(&[N, input])?,
                &slots.gather_scales(&b[1])?.reshape(&[N, output])?,
                &slots,
                output,
                1,
                self.records.layout.0[index],
                Codebook::Mul1,
                true,
                false,
            )
        };
        let w1 = project(&latent.broadcast_to(&[N, L])?, 0, L, I)?;
        let w2 = project(&relu2(&w1, true)?, 1, I, L)?;
        let result = w2
            .astype(Dtype::Float32)?
            .mul(&Array::from_f32(weights, &[N, 1])?)?
            .sum(0, true)?;
        self.last = Some(result.try_clone()?);
        Ok(result)
    }
}

/// One decode token. The normalized shortcut is available before the mixer.
/// The shared expert reads the separate post-mixer FFN input.
pub struct ShortcutMoe {
    gate: Array,
    bias: Vec<f32>,
    down: Projection,
    norm: Array,
    up: Projection,
    shared: [Projection; 2],
    bank: Bank,
}

impl ShortcutMoe {
    pub fn load(
        c: &Checkpoint,
        params: &Value,
        layer: usize,
        slots: usize,
        readers: usize,
    ) -> Result<Self> {
        check_params(params)?;
        let records = Records::inspect(&c.tensors, layer)?;
        let dense = |suffix: &str, shape: &[i32]| {
            let name = format!("layers.{layer}.{suffix}");
            let a = linear::checkpoint_array(c, &name)?;
            ensure!(
                a.shape() == shape
                    && matches!(a.dtype(), Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32),
                "invalid {name}"
            );
            a.astype(Dtype::Float32)
        };
        let proj = |suffix: &str, input, output| {
            Projection::load(c, &format!("layers.{layer}.{suffix}"), input, output, false)
        };
        let gate = dense("gate.weight", &[EXPERTS as i32, H])?.transpose(&[1, 0])?;
        gate.eval()?;
        Ok(Self {
            gate,
            bias: dense("router_biases", &[EXPERTS as i32])?.to_f32()?,
            down: proj("routed_expert_down_proj", H, L)?,
            norm: dense("routed_expert_norm.weight", &[L])?,
            up: proj("routed_expert_up_proj", L, H)?,
            shared: [
                proj("shared_experts.w1", H, I)?,
                proj("shared_experts.w2", I, H)?,
            ],
            bank: Bank::new(records, slots, readers)?,
        })
    }

    pub fn routed(&mut self, shortcut: &Array) -> Result<Array> {
        ensure!(
            shortcut.shape() == [1, H],
            "expected one normalized shortcut"
        );
        let scores = shortcut
            .astype(Dtype::Float32)?
            .matmul(&self.gate)?
            .sigmoid()?;
        let latent = self.down.forward(shortcut)?;
        Array::async_eval_all(&[&scores, &latent])?;
        let (ids, weights) = route(&scores.to_f32()?, &self.bias)?;
        let mixed = self.bank.forward(&latent, &ids, &weights)?;
        self.up.forward(&mixed.rms_norm(&self.norm, 1e-5)?)
    }

    pub fn shared(&self, ffn: &Array) -> Result<Array> {
        ensure!(ffn.shape() == [1, H], "expected one normalized FFN row");
        self.shared[1].forward(&relu2(&self.shared[0].forward(ffn)?, false)?)
    }

    pub fn read_bytes(&self) -> u64 {
        self.bank.read_bytes
    }
}

#[test]
#[ignore = "requires a physical Apple GPU"]
fn nemochonk_mlx_ssd_decode() -> Result<()> {
    use super::tests::{fixture, params};
    use std::os::unix::fs::FileExt;
    for bits in [[2, 2], [1, 3]] {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let tensors = fixture(&path, bits)?;
        let file = fs::OpenOptions::new().write(true).open(&path)?;
        let fill = |suffix: &str, value: f32, count: usize| -> Result<()> {
            let t = &tensors[&format!("layers.5.{suffix}")];
            let bytes = half::f16::from_f32(value)
                .to_bits()
                .to_le_bytes()
                .repeat(count);
            file.write_all_at(&bytes, t.payload_offset + t.data_offsets[0])?;
            Ok(())
        };
        // A zero MUL1 trellis decodes to a constant -3.453125 matrix. The two
        // normalized Hadamards turn it into 128*c at each pair of block origins.
        for id in 0..11 {
            for (name, scale, n) in [
                ("w1.suh", 1. / 128., 768),
                ("w1.svh", 1., 4096),
                ("w2.suh", 1. / 4096., 4096),
                ("w2.svh", (id + 1) as f32 / 16., 768),
            ] {
                fill(&format!("experts.{id}.{name}"), scale, n)?;
            }
        }
        for suffix in [
            "routed_expert_down_proj.weight",
            "routed_expert_up_proj.weight",
            "shared_experts.w1.weight",
            "shared_experts.w2.weight",
        ] {
            fill(suffix, 1., 1)?;
        }
        fill("routed_expert_norm.weight", 1., 768)?;
        // Expert 10 loses at first, then wins via bias. Nonzero words make a
        // stale bank or a swapped w1/w2 visible before RMS normalization.
        let gate = &tensors["layers.5.gate.weight"];
        file.write_all_at(
            &0x3c00u16.to_le_bytes(),
            gate.payload_offset + gate.data_offsets[0] + 10 * 3072 * 2,
        )?;
        let w2 = &tensors["layers.5.experts.10.w2.trellis"];
        file.write_all_at(
            &vec![0xff; 393216 * bits[1]],
            w2.payload_offset + w2.data_offsets[0],
        )?;
        let c = Checkpoint {
            path: dir.path().to_owned(),
            model_type: "test".into(),
            bits: None,
            size_bytes: file.metadata()?.len(),
            modules: vec![],
            tensors,
        };
        let mut m = ShortcutMoe::load(&c, &params(), 5, 10, 4)?;
        let input = |a: f32| {
            let mut x = [0.; 3072];
            x[0] = a;
            Array::from_f32(&x, &[1, H])
        };
        let x = input(-1.)?;
        let cold = m.routed(&x)?;
        assert_eq!(cold.shape(), [1, H]);
        let bytes = 15_923_280;
        assert_eq!(m.read_bytes(), bytes);
        let hot = m.routed(&x)?;
        assert_eq!(m.read_bytes(), bytes);
        let actual = m.bank.last.as_ref().unwrap().to_f32()?;
        let c0 = 3.453125f32;
        let expected = -c0 * (16. * (c0 / 16.).tanh()).powi(2) * 3.16 * 5.5 / 16.;
        assert_eq!(actual.len(), 768);
        for (i, &v) in actual.iter().enumerate() {
            if i % 128 == 0 {
                assert!(
                    (v - expected).abs() < expected.abs() * 0.01,
                    "{bits:?}: {i} {v} vs {expected}"
                );
            } else {
                assert_eq!(v, 0.);
            }
        }
        // Keep both lazy results until after slot replacement.
        m.bias[10] = 1.;
        let moved = m.routed(&x)?;
        assert_eq!(m.read_bytes(), bytes + 1_592_328);
        let s10 = 1. / (1. + 1f32.exp());
        let mean = (45. * 0.5 * c0 + 11. * s10 * 0.6513672) / (4.5 + s10);
        let replaced = -(16. * (c0 / 16.).tanh()).powi(2) * 3.16 * mean / 16.;
        let observed = m.bank.last.as_ref().unwrap().to_f32()?[0];
        assert!(
            (observed - replaced).abs() < replaced.abs() * 0.01,
            "{bits:?}: {observed} vs {replaced}"
        );
        let y = cold.to_f32()?;
        assert_eq!(y, hot.to_f32()?);
        assert_eq!(y.len(), 3072);
        assert!((y[0] + 128f32.sqrt()).abs() < 0.01 && y[1..].iter().all(|&v| v == 0.));
        assert!(moved.to_f32()?.iter().all(|v| v.is_finite()));
        let shared = m.shared(&input(16.)?)?.to_f32()?;
        assert_eq!(shared.len(), 3072);
        assert!((shared[0] - (16. * 1f32.tanh()).powi(2)).abs() < 0.01);
        assert!(shared[1..].iter().all(|&v| v == 0.));
        assert!(m.shared(&Array::zeros(&[2, H])?).is_err());
        assert!(m.routed(&Array::zeros(&[1, L])?).is_err());

        // Simulate a truncated source without touching the actual shard or its other readers.
        let source = &mut m.bank.records.sources[511];
        let saved = source
            .handle
            .replace(std::sync::Arc::new(tempfile::tempfile()?));
        m.bias[511] = 2.;
        assert!(m.routed(&x).is_err());
        assert!(!m.bank.cache.contains(511));
        m.bank.records.sources[511].handle = saved;
        m.bias.fill(0.);
        assert_eq!(m.routed(&x)?.to_f32()?, y);
        assert_eq!(m.read_bytes(), 2 * bytes + 1_592_328);
    }
    Ok(())
}
