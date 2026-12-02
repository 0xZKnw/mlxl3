//! One linear module, weight and calibration rows in, EXL3 scales and trellis out:
//! basis, global scale, activation rotation, Hessian/LDL and the LDLQ loop in one process.
use crate::{
    codec::{self, Codebook},
    convert_basis, convert_prepare,
    gpu::ldlq::LdlqEngine,
};
use anyhow::{Context, Result, ensure};
use std::sync::atomic::AtomicBool;

pub struct Request<'a> {
    /// Source weight, `[outputs, inputs]` row-major (the checkpoint's linear layout).
    pub source: &'a [f32],
    pub inputs: usize,
    pub outputs: usize,
    /// Public calibration rows, `[activation_rows, inputs]`.
    pub activations: &'a [f32],
    pub activation_rows: usize,
    pub k: u32,
    pub codebook: Codebook,
    pub seed: u64,
    pub sigma_reg: f64,
    pub shrinkage: f64,
    pub buf_rows: usize,
    pub feedback_rows: usize,
    pub scratch_bytes: u64,
    pub global_scale: bool,
    /// Also compute the measurement statistics (public and output errors).
    pub metrics: bool,
}

pub struct Module {
    pub suh: Vec<f32>,
    pub svh: Vec<f32>,
    pub packed: Vec<u16>,
    /// Quantized inner matrix, `[inputs, outputs]`.
    pub reconstructed: Vec<f32>,
    pub report: serde_json::Value,
}

pub fn quantize(
    engine: &mut LdlqEngine,
    request: &Request,
    cancelled: &AtomicBool,
) -> Result<Module> {
    let (rows, cols) = (request.inputs, request.outputs);
    ensure!(
        rows > 0 && cols > 0 && rows.checked_mul(cols) == Some(request.source.len()),
        "source weight shape mismatch"
    );
    // The converter works on the transposed (public) view of the checkpoint tensor.
    let mut public = convert_basis::zeros::<f32>(request.source.len())?;
    for (output, line) in request.source.chunks_exact(rows).enumerate() {
        for (input, value) in line.iter().enumerate() {
            public[input * cols + output] = *value;
        }
    }
    let mut basis = convert_basis::regularize(&public, rows, cols, request.seed)?;
    let mut search = serde_json::json!({"scale":1.0,"mse":null,"evaluations":0});
    if request.global_scale {
        let sample = convert_basis::sample_tiles(&basis.inner, rows, cols, 3)?;
        let perm = codec::permutation();
        let quantizer = engine.search(request.k, request.codebook)?;
        let mut tiles = vec![0f32; sample.len()];
        let mut restored = vec![0f32; sample.len()];
        let found = convert_basis::global_scale(|scale| {
            let factor = scale as f32;
            for (kernel, tile) in tiles
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(sample.as_chunks::<256>().0)
            {
                for (slot, p) in kernel.iter_mut().zip(&perm) {
                    *slot = tile[*p] * factor;
                }
            }
            let (decoded, _) = quantizer.quantize(&tiles, request.scratch_bytes, cancelled)?;
            ensure!(decoded.len() == tiles.len(), "incomplete scale search");
            for (tile, kernel) in restored
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(decoded.as_chunks::<256>().0)
            {
                for (value, p) in kernel.iter().zip(&perm) {
                    tile[*p] = *value;
                }
            }
            Ok(convert_basis::scale_error(&sample, &restored, factor))
        })?;
        convert_basis::apply_global_scale(&mut basis, found.scale);
        search = serde_json::json!({"scale":found.scale,"mse":found.mse,"evaluations":found.evaluations});
    }
    let inner_rows = convert_basis::activations_to_inner(
        request.activations,
        request.activation_rows,
        rows,
        &basis.suh,
    )?;
    let prepared = convert_prepare::prepare(
        &inner_rows,
        request.activation_rows,
        rows,
        request.sigma_reg,
        request.shrinkage,
    )?;
    drop(inner_rows);
    let output = engine
        .run(
            &basis.inner,
            &prepared.factor,
            rows,
            cols,
            request.k,
            request.codebook,
            request.buf_rows,
            request.feedback_rows,
            request.scratch_bytes,
            cancelled,
        )
        .context("LDLQ loop failed")?;
    let words = rows / 16 * (cols / 16) * 16 * request.k as usize;
    ensure!(
        output.packed.len() == words && output.reconstructed.len() == rows * cols,
        "incomplete module result"
    );
    let mut stats = serde_json::Value::Null;
    if request.metrics {
        stats = metrics(request, &public, &basis, &output.reconstructed)?;
    }
    let report = serde_json::json!({"schema":1,"stats":stats,"status":"complete","inputs":rows,"outputs":cols,"activation_rows":request.activation_rows,"k":request.k,"codebook":request.codebook as u32,"seed":request.seed,"sigma_reg":request.sigma_reg,"hessian_shrinkage":request.shrinkage,"buf_rows":request.buf_rows,"feedback_rows":request.feedback_rows,"max_scratch_bytes":request.scratch_bytes,"global_scale":search,"zero_out_scales":basis.zero_out,"zero_in_scales":basis.zero_in,"hessian_diag_mean":prepared.diag_mean,"dead_channels":prepared.dead,"ldl_retries":prepared.retries,"packed_words":words,"arithmetic":output.arithmetic});
    Ok(Module {
        suh: basis.suh,
        svh: basis.svh,
        packed: output.packed,
        reconstructed: output.reconstructed,
        report,
    })
}

/// `float(np.sum(v * v))` in FP32, pairwise over the given order.
fn sum_squares(values: impl Iterator<Item = f32>, count: usize) -> Result<f64> {
    let mut squares = convert_basis::zeros::<f32>(count)?;
    for (slot, value) in squares.iter_mut().zip(values) {
        *slot = value * value;
    }
    Ok(f64::from(0.0 + convert_basis::pairwise(&squares)))
}

fn relative_rms(sse: f64, reference: f64, count: usize) -> f64 {
    (sse / count as f64).sqrt() / ((reference / count as f64).sqrt() + 1e-20)
}

/// The measurement statistics of `ldlq_quantize_layer` without oracle or proxy.
fn metrics(
    request: &Request,
    public: &[f32],
    basis: &convert_basis::Basis,
    reconstructed: &[f32],
) -> Result<serde_json::Value> {
    let (rows, cols, samples) = (request.inputs, request.outputs, request.activation_rows);
    let restored =
        convert_basis::inner_to_public(reconstructed, rows, cols, &basis.suh, &basis.svh)?;
    // The source sum runs in the checkpoint tensor's own memory order.
    let public_reference = sum_squares(request.source.iter().copied(), public.len())?;
    let public_sse = sum_squares(
        restored.iter().zip(public).map(|(q, w)| q - w),
        public.len(),
    )?;
    let source_y = convert_basis::product_transposed(
        request.activations,
        request.source,
        samples,
        rows,
        cols,
    )?;
    let converted_y =
        convert_basis::product_dense(request.activations, &restored, samples, rows, cols)?;
    let output_sse = sum_squares(
        converted_y.iter().zip(&source_y).map(|(q, y)| q - y),
        source_y.len(),
    )?;
    let output_reference = sum_squares(source_y.iter().copied(), source_y.len())?;
    Ok(serde_json::json!({
        "public_mse": public_sse / public.len() as f64,
        "public_rel_rms": relative_rms(public_sse, public_reference, public.len()),
        "output_mse": output_sse / source_y.len() as f64,
        "output_rel_rms": relative_rms(output_sse, output_reference, source_y.len()),
    }))
}

/// `quantize-module`: FP32 files in, `suh.f32`, `svh.f32`, `packed.u16`,
/// `reconstructed.f32` and `report.json` published atomically.
/// `shape` is `[inputs, outputs, activation_rows, k, codebook, buf_rows, feedback_rows]`.
#[allow(clippy::too_many_arguments)]
pub fn run(
    source: &std::path::Path,
    activations: &std::path::Path,
    destination: &std::path::Path,
    shape: [u32; 7],
    seed: u64,
    sigma_reg: f64,
    shrinkage: f64,
    scratch: u64,
    [global_scale, metrics]: [bool; 2],
) -> Result<()> {
    use std::io::Write;
    let [
        inputs,
        outputs,
        activation_rows,
        k,
        codebook,
        buf_rows,
        feedback_rows,
    ] = shape.map(|v| v as usize);
    ensure!((2..=8).contains(&k), "invalid quantizer K");
    crate::quantize::ldlq_plan(shape[0], shape[1], shape[5], shape[6])
        .context("invalid module shape, row buffer or feedback group")?;
    let rows_values = activation_rows
        .checked_mul(inputs)
        .filter(|v| *v <= 1 << 32)
        .context("calibration activations exceed 16 GiB")?;
    let codebook = Codebook::try_from(codebook as u32)?;
    ensure!(
        !destination.try_exists()?,
        "output directory already exists"
    );
    let weight = crate::convert_matmul::read_values(source, inputs * outputs)?;
    let rows = crate::convert_matmul::read_values(activations, rows_values)?;
    let (cancelled, signals) = crate::quantize::cancellation_flag()?;
    let result = objc::rc::autoreleasepool(|| {
        let mut engine = LdlqEngine::new()?;
        quantize(
            &mut engine,
            &Request {
                source: &weight,
                inputs,
                outputs,
                activations: &rows,
                activation_rows,
                k: k as u32,
                codebook,
                seed,
                sigma_reg,
                shrinkage,
                buf_rows,
                feedback_rows,
                scratch_bytes: scratch,
                global_scale,
                metrics,
            },
            &cancelled,
        )
    });
    for signal in signals {
        signal_hook::low_level::unregister(signal);
    }
    let module = result?;
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let stage = tempfile::Builder::new()
        .prefix(".mlxl3-module-")
        .tempdir_in(parent)?;
    let floats = |values: &[f32]| {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    for (name, data) in [
        ("suh.f32", floats(&module.suh)),
        ("svh.f32", floats(&module.svh)),
        ("reconstructed.f32", floats(&module.reconstructed)),
        (
            "packed.u16",
            module.packed.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    ] {
        let mut out = std::fs::File::create(stage.path().join(name))?;
        out.write_all(&data)?;
        out.sync_all()?;
    }
    std::fs::write(
        stage.path().join("report.json"),
        serde_json::to_vec(&module.report)?,
    )?;
    crate::quantize::publish_directory(stage.path(), destination)?;
    let _ = stage.keep();
    println!("{}", module.report);
    Ok(())
}
