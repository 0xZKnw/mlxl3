//! One- and two-row MCG projections for the fixed, non-routed part of NemoChonk.
//! The three kernels keep the half rounding points of the original path.
use super::{Exl3Linear, LANE_HADAMARD_HEADER, codebook_header};
use crate::{
    array::{Array, Dtype, PreparedKernel, prepared_kernel},
    codec::Codebook,
    nemochonk::{DRAFT_BLOCKS, nemo_tile},
};
use anyhow::{Result, ensure};
use std::rc::Rc;

pub(crate) struct Plan {
    prepare: Rc<PreparedKernel>,
    product: Rc<PreparedKernel>,
    finish: Rc<PreparedKernel>,
    words: Array,
    suh: Array,
    svh: Array,
    input: i32,
    output: i32,
    splits: i32,
    grid: i32,
    rows: i32,
    compact: bool,
}

impl Plan {
    pub(crate) fn new(p: &Exl3Linear) -> Result<Option<Self>> {
        Self::build(p, 1, false, false)
    }

    pub(crate) fn window(p: &Exl3Linear, tune_pair: bool) -> Result<Option<Self>> {
        Self::build(p, 2, false, tune_pair)
    }

    pub(crate) fn tile_width(&self) -> i32 {
        self.output / (self.grid / 256) / 16
    }

    pub(crate) fn draft(p: &Exl3Linear) -> Result<Option<Self>> {
        ensure!(
            (p.rows, p.cols, p.k) == (3072, 262144, 6),
            "invalid draft matrix"
        );
        Self::build(p, 1, true, false)
    }

    fn build(p: &Exl3Linear, rows: i32, compact: bool, tune_pair: bool) -> Result<Option<Self>> {
        let (input, k) = (p.rows, p.k);
        let output = if compact {
            DRAFT_BLOCKS as i32 * 128
        } else {
            p.cols
        };
        let Some((nt, grid)) = nemo_tile(input, output, k, rows == 2 && tune_pair) else {
            return Ok(None);
        };
        if p.cb != Codebook::Mcg
            || p.fractional()
            || p.bias.is_some()
            || p.reference_accumulation
            || p.simdgroups != 8
            || p.suh.dtype() != Dtype::Float16
            || p.svh.dtype() != Dtype::Float16
        {
            return Ok(None);
        }
        let words = p.trellis.reshape(&[-1])?.view(Dtype::UInt32)?;
        ensure!(
            words.shape() == [input / 16 * (p.cols / 16) * 8 * k as i32],
            "invalid Nemo trellis extent"
        );
        words.eval()?;
        let splits = p.splits(input / 16, p.cols / 16);
        let scale = (1.0 / 128.0f32.sqrt()).to_bits();
        let mut key = [0; 16];
        key[0] = input.into();
        let prepare = prepared_kernel("nemo_dense_in", key, || {
            PreparedKernel::new(
                &format!("nemo_dense_in_{input}"),
                &["x", "suh"],
                &["xhat"],
                &format!(
                    "{LANE_HADAMARD_HEADER}#define INPUT_DIMS {input}u\n#define SCALE_BITS {scale}u\n#define LANE_ORDER 1\n#define GROUPS 1u\n"
                ),
                include_str!("../../shaders/_lane_prologue.metal"),
            )
        })?;
        key[..5].copy_from_slice(&[
            input.into(),
            output.into(),
            k as i64,
            nt.into(),
            splits.into(),
        ]);
        key[5] = rows.into();
        key[6] = compact.into();
        let product = prepared_kernel("nemo_dense_tile", key, || {
            let mut header = codebook_header(Codebook::Mcg)
                + &format!(
                    "\n#define MLXL3_QMV_LANE_ORDER 1\n#define MLXL3_QMV_NT {nt}u\n#define MLXL3_QMV_MB {rows}u\n#define MLXL3_MATRIX_ROWS {rows}u\n#define MLXL3_QMV_SG 8u\n#define MLXL3_K_BITS {k}u\n#define MLXL3_FUSE_OUTPUT 0\n#define K {k}\n#define CB {}\n#define PACKED_U32 {}\n#define INPUT_DIMS {input}\n#define TILES_K {}\n#define TILES_N {}\n#define N_SPLITS {splits}\n#define OUTPUT_DIMS {output}\n",
                    Codebook::Mcg as u32,
                    k * 8,
                    input / 16,
                    p.cols / 16
                );
            let mut names = vec!["xhat", "trellis", "svh"];
            let suffix = if compact {
                names.push("blocks");
                header.push_str("#define MLXL3_NEMO_DRAFT_BLOCKS 1\n");
                "_draft"
            } else {
                ""
            };
            PreparedKernel::new(
                &format!("nemo_dense_tile_{input}_{output}_{k}_{nt}_{splits}_{rows}{suffix}"),
                &names,
                &["yhat"],
                &header,
                include_str!("../../shaders/_qmv_tile_kernel.metal"),
            )
        })?;
        let mut key = [0; 16];
        key[0] = output.into();
        let finish = prepared_kernel("nemo_dense_out", key, || {
            PreparedKernel::new(
                &format!("nemo_dense_out_{output}"),
                &["partials", "svh"],
                &["y"],
                &format!(
                    "{LANE_HADAMARD_HEADER}#define OUTPUT_DIMS {output}u\n#define OUT_T float\n#define SCALE_BITS {scale}u\n#define SPLIT_AXIS 1\n#define PARTIAL_OFFSET(s, row) ((ulong(row) * splits + ulong(s)) * OUTPUT_DIMS)\n"
                ),
                include_str!("../../shaders/_lane_epilogue.metal"),
            )
        })?;
        Ok(Some(Self {
            prepare,
            product,
            finish,
            words,
            suh: p.suh.try_clone()?,
            svh: p.svh.try_clone()?,
            input,
            output,
            splits,
            grid,
            rows,
            compact,
        }))
    }

    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        ensure!(!self.compact, "draft plan requires block indices");
        self.run(x, &self.svh, None)
    }

    pub(crate) fn forward_draft(&self, x: &Array, blocks: &[u32; DRAFT_BLOCKS]) -> Result<Array> {
        ensure!(
            self.compact
                && blocks.windows(2).all(|p| p[0] < p[1])
                && blocks[DRAFT_BLOCKS - 1] < 2048,
            "invalid draft blocks"
        );
        let ids = Array::from_u32(blocks, &[DRAFT_BLOCKS as i32])?;
        let svh = self
            .svh
            .reshape(&[2048, 128])?
            .take(&ids, 0)?
            .reshape(&[self.output])?;
        self.run(x, &svh, Some(&ids))
    }

    fn run(&self, x: &Array, svh: &Array, blocks: Option<&Array>) -> Result<Array> {
        ensure!(
            x.shape() == [self.rows, self.input] && x.dtype() == Dtype::Float32,
            "invalid Nemo dense input"
        );
        let xhat = self
            .prepare
            .run(
                &[x, &self.suh],
                &[&[self.rows, self.input]],
                &[Dtype::Float16],
                [self.input / 128 * 8, self.rows, 1],
                [8, 1, 1],
            )?
            .remove(0);
        let inputs = [&xhat, &self.words, svh, blocks.unwrap_or(svh)];
        let partials = self
            .product
            .run(
                &inputs[..3 + usize::from(self.compact)],
                &[&[self.rows, self.splits, self.output]],
                &[Dtype::Float32],
                [self.grid, 1, self.splits],
                [256, 1, 1],
            )?
            .remove(0);
        Ok(self
            .finish
            .run(
                &[&partials, svh],
                &[&[self.rows, self.output]],
                &[Dtype::Float32],
                [self.output / 128 * 8, self.rows, 1],
                [8, 1, 1],
            )?
            .remove(0))
    }
}
