//! Mistral Large 5 Nano. Keep the one-row EXL3 reduction for every prompt row.
use super::*;
use crate::contracts::nano_exact::{LIMIT, hybrid_layout, nano_epilogue, nano_ffn_launch, plan};

const HYBRID_HEADER: &str = "#include <metal_simdgroup_matrix>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";
const PROBE: &str = include_str!("../../shaders/nano_hybrid_probe.metal");

fn probe_layout(name: &str, body: &str) -> Result<bool> {
    let ids: [f32; 64] = std::array::from_fn(|i| i as f32);
    let positions = Array::from_f32(&ids, &[8, 8])?.astype(Dtype::Float16)?;
    let flags = array::metal_kernel(
        name,
        &["positions"],
        &["flags"],
        HYBRID_HEADER,
        body,
        &[&positions],
        &[vec![32]],
        &[Dtype::UInt32],
        [32, 1, 1],
        [32, 1, 1],
    )?
    .remove(0);
    Ok(flags.shape() == [32] && flags.dtype() == Dtype::UInt32 && hybrid_layout(&flags.to_u32()?))
}

// Keep the FP16 rounding before a bias even when the caller uses FP32.
// A one-row call must still run the decoder on its original FP16 input.
fn projection_type(input: Dtype, rows: i32, bias: bool) -> Option<Dtype> {
    if !(1..=LIMIT).contains(&rows) {
        return None;
    }
    match input {
        Dtype::Float32 if rows > 1 && !bias => Some(Dtype::Float32),
        Dtype::Float16 | Dtype::Float32 => Some(Dtype::Float16),
        _ => None,
    }
}

impl Exl3Linear {
    pub(crate) fn nano_hybrid_available() -> bool {
        static LAYOUT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        array::supports_exl3_tensor_ops().unwrap_or(false)
            && *LAYOUT.get_or_init(|| probe_layout("nano_hybrid_probe", PROBE).unwrap_or(false))
    }

    // Decoder and exact prefill must use the same split and SIMD layout.
    pub(crate) fn supports_nano_exact(&self) -> bool {
        self.cb == Codebook::Mcg
            && matches!(self.k, 4 | 5)
            && self.simdgroups == 8
            && !self.reference_accumulation
            && plan(
                2,
                self.rows,
                self.cols,
                self.splits(self.rows / 16, self.cols / 16),
            )
            .is_some()
    }

    pub(crate) fn forward_nano_exact(&self, x: &Array) -> Result<Array> {
        let [n, input] = *x.shape() else {
            anyhow::bail!("expected a matrix of Nano activations");
        };
        ensure!(input == self.rows, "invalid Nano activation width");
        let dtype = projection_type(x.dtype(), n, self.bias.is_some())
            .context("invalid Nano activation matrix")?;
        let y = if n == 1 {
            self.forward(&x.astype(dtype)?)?
        } else {
            self.nano_matrix(x, n, dtype)?
        };
        if dtype != x.dtype() {
            y.astype(x.dtype())
        } else {
            Ok(y)
        }
    }

    fn nano_matrix(&self, x: &Array, n: i32, dtype: Dtype) -> Result<Array> {
        if dtype == Dtype::Float32
            && self.bias.is_none()
            && nano_epilogue(
                self.rows,
                self.cols,
                self.k,
                self.splits(self.rows / 16, self.cols / 16),
            )
        {
            let svh = self.svh.reshape(&[self.cols])?.astype(Dtype::Float16)?;
            return self
                .nano_product(x, n, false, Some(&svh))?
                .reshape(&[n, self.cols]);
        }
        let partials = self.nano_product(x, n, false, None)?;
        self.nano_finish(&partials, n, dtype)
    }

    /// Keep the FP16 round trips of both projections around the FP32
    /// tanh and squared ReLU. Only the single-split W1 can use this path.
    pub(crate) fn forward_nano_ffn(&self, down: &Self, x: &Array) -> Result<Option<Array>> {
        let [n, input] = *x.shape() else {
            anyhow::bail!("expected a matrix of Nano FFN activations");
        };
        let d = self.cols;
        ensure!(
            input == self.rows && d == down.rows && x.dtype() == Dtype::Float32,
            "invalid Nano FFN input"
        );
        if self.bias.is_some() || down.bias.is_some() {
            return Ok(None);
        }
        let Some((w, padded)) = nano_ffn_launch(n, d, self.splits(input / 16, d / 16)) else {
            return Ok(None);
        };
        let mid = self.nano_product(x, n, false, None)?;
        let svh = self.svh.reshape(&[d])?.astype(Dtype::Float16)?;
        let suh = down.suh.reshape(&[d])?.astype(Dtype::Float16)?;
        let next = array::metal_kernel(
            "mlxl3_rs_nano_ffn",
            &["mid", "svh", "suh"],
            &["xhat"],
            include_str!("../../shaders/nano_h128.metal"),
            include_str!("../../shaders/nano_ffn.metal"),
            &[&mid, &svh, &suh],
            &[vec![padded, d]],
            &[Dtype::Float16],
            [w, padded, 1],
            [128, 1, 1],
        )?
        .pop()
        .context("missing Nano FFN activation")?;
        let partials = down.nano_product(&next, n, true, None)?;
        down.nano_finish(&partials, n, Dtype::Float32).map(Some)
    }

    fn nano_product(
        &self,
        x: &Array,
        n: i32,
        rotated: bool,
        output_scale: Option<&Array>,
    ) -> Result<Array> {
        let input = self.rows;
        ensure!(
            self.supports_nano_exact() && Self::nano_hybrid_available(),
            "unsupported exact Nano projection"
        );
        let output = self.cols;
        let splits = self.splits(input / 16, output / 16);
        let p = plan(n, input, output, splits).context("invalid Nano projection plan")?;
        let padded = p.padded;
        let k = self.k;
        let grid = p.grid(output, output_scale.is_some());
        let id = format!("hybrid_{input}_{output}_{k}_{splits}");
        let header = format!(
            "#define D {input}u\n#define N {output}u\n#define K {k}\n#define NS {splits}u\n#define DEPTH {}u\n#define TK {}u\n",
            p.depth, p.stride
        );

        // Each split contains eight SIMD groups of sixteen independent dot
        // products. Put the terms 128 apart next to one another for MMA.
        let xhat = if rotated {
            ensure!(
                x.shape() == [padded, input] && x.dtype() == Dtype::Float16,
                "invalid transformed Nano activation"
            );
            x.try_clone()?
        } else {
            glue_prologue(x, &self.suh, n, padded, input, false, 1)?
        };
        let u = array::metal_kernel(
            &format!("nano_activation_{id}"),
            &["xhat"],
            &["u"],
            &header,
            include_str!("../../shaders/nano_hybrid_activation.metal"),
            &[&xhat],
            &[vec![padded, p.span]],
            &[Dtype::Float16],
            [padded * p.span, 1, 1],
            [256, 1, 1],
        )?
        .remove(0);

        // Decode just this projection once, with the original FP16 MCG sum.
        let mut unpack_header = codebook_header(self.cb) + &header;
        if k == 5 {
            unpack_header.push_str(include_str!("../../shaders/ar20_trellis.metal"));
        }
        let words = self.trellis.reshape(&[-1])?.view(Dtype::UInt32)?;
        let v = array::metal_kernel(
            &format!("nano_mcg_{id}"),
            &["trellis"],
            &["v"],
            &unpack_header,
            include_str!("../../shaders/nano_hybrid_mcg.metal"),
            &[&words],
            &[vec![output, p.span]],
            &[Dtype::Float16],
            [grid.unpack, 1, 1],
            [256, 1, 1],
        )?
        .remove(0);
        let mut kernel = format!("nano_mma_{id}");
        let mut product_header = format!("{HYBRID_HEADER}{header}");
        let mut names = vec!["u", "v"];
        let mut operands = vec![&u, &v];
        if let Some(svh) = output_scale {
            ensure!(
                splits == 1 && svh.shape() == [output] && svh.dtype() == Dtype::Float16,
                "invalid Nano output scale"
            );
            kernel.push_str("_h128");
            product_header.push_str("#define NANO_EPILOGUE 1\n");
            product_header.push_str(include_str!("../../shaders/nano_h128.metal"));
            names.push("svh");
            operands.push(svh);
        }
        let partials = array::metal_kernel(
            &kernel,
            &names,
            &["y"],
            &product_header,
            include_str!("../../shaders/nano_hybrid_mma.metal"),
            &operands,
            &[vec![padded, splits, output]],
            &[Dtype::Float32],
            [grid.groups * grid.threads, padded / 16, splits],
            [grid.threads, 1, 1],
        )?
        .remove(0);
        if padded == n {
            Ok(partials)
        } else {
            partials.slice(0, 0, n)
        }
    }

    fn nano_finish(&self, partials: &Array, n: i32, dtype: Dtype) -> Result<Array> {
        let output = self.cols;
        let splits = self.splits(self.rows / 16, output / 16);
        let y = glue_epilogue(partials, &self.svh, splits, n, n, output, dtype, true)?;
        match &self.bias {
            Some(bias) => y.add(bias),
            None => Ok(y),
        }
    }
}

#[cfg(test)]
mod tests;
