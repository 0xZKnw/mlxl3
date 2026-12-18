use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "trellis",
    version,
    about = "Native Trellis Rust/Metal runtime",
    after_help = "Powered by MTPLX https://github.com/youssofal/mtplx"
)]
pub(crate) struct Cli {
    #[arg(long, global = true)]
    pub(crate) registry: Option<PathBuf>,
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Subcommand)]
pub(crate) enum Command {
    /// Machine-readable engine identity; no model or registry mutation.
    RuntimeInfo,
    /// Generate text with a local NemoChonk Nano MCG checkpoint (experimental, 131072 tokens).
    #[cfg(all(feature = "mlx", feature = "chat"))]
    Nemo {
        path: PathBuf,
        #[arg(short, long)]
        prompt: String,
        #[arg(short = 'n', long, default_value_t = 32)]
        max_tokens: usize,
        /// Complete plain text instead of wrapping a user instruction.
        #[arg(long)]
        raw: bool,
        /// Allow a reasoning trace instead of prefilling an empty THINK block.
        #[arg(long, conflicts_with = "raw")]
        think: bool,
    },
    /// Estimate slots for the experimental uniform MUL1 SSD cache.
    PlanNemochonk {
        source: PathBuf,
        #[arg(long)]
        exl3: Option<PathBuf>,
        #[arg(long)]
        cache_mib: Option<u64>,
        #[arg(long, default_value_t = 131072)]
        context: u32,
    },
    #[command(alias = "ls")]
    List {
        #[arg(long)]
        json: bool,
    },
    Inspect {
        path: PathBuf,
        /// Validate the complete checkpoint and omit the per-tensor inventory from stdout.
        #[arg(long)]
        summary: bool,
    },
    #[command(alias = "add")]
    Register {
        name: String,
        path: PathBuf,
        #[arg(long)]
        force: bool,
    },
    #[command(alias = "rm")]
    Remove {
        name: String,
        #[arg(long)]
        expected_path: Option<PathBuf>,
    },
    /// JSON-line codec oracle used for differential tests (not a chat bridge).
    Codec,
    /// Quantize complete FP32 kernel-order tiles with the autonomous Metal trellis.
    QuantizeTiles {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        k: u32,
        #[arg(long, default_value_t = 0)]
        codebook: u32,
        #[arg(long, default_value_t = 256 * 1024 * 1024)]
        max_scratch_bytes: u64,
    },
    /// Owned sequential tile service; retains one Metal device, queue and pipeline.
    QuantizeWorker {
        root: PathBuf,
        #[arg(long)]
        k: u32,
        #[arg(long, default_value_t = 0)]
        codebook: u32,
        #[arg(long, default_value_t = 256 * 1024 * 1024)]
        max_scratch_bytes: u64,
    },
    /// Multiply finite FP32 matrices for the converter's feedback boundary.
    ConvertMatmul {
        left: PathBuf,
        right: PathBuf,
        output: PathBuf,
        #[arg(long)]
        m: u32,
        #[arg(long)]
        n: u32,
        #[arg(long)]
        k: u32,
        #[arg(long)]
        full_fp32: bool,
    },
    /// Run the whole LDLQ feedback recursion of one inner matrix on one Metal device.
    LdlqMatrix {
        inner: PathBuf,
        factor: PathBuf,
        output: PathBuf,
        #[arg(long)]
        rows: u32,
        #[arg(long)]
        cols: u32,
        #[arg(long)]
        k: u32,
        #[arg(long, default_value_t = 0)]
        codebook: u32,
        #[arg(long, default_value_t = 128)]
        buf_rows: u32,
        #[arg(long, default_value_t = 16)]
        feedback_rows: u32,
        #[arg(long, default_value_t = 512 * 1024 * 1024)]
        max_scratch_bytes: u64,
    },
    /// Capture per-module calibration rows by running a source (BF16) LFM2/LFM3 checkpoint
    /// over a text through the engine's forward pass; writes F16 `.safetensors`.
    CaptureCalibration {
        source: PathBuf,
        output: PathBuf,
        /// UTF-8 calibration text.
        #[arg(long)]
        text: PathBuf,
        #[arg(long, default_value_t = 250)]
        rows: usize,
        #[arg(long, default_value_t = 2048)]
        seq_len: usize,
        #[arg(long)]
        max_seqs: Option<usize>,
    },
    /// Next-token logits of a BF16 source checkpoint over a validation text, as FP32
    /// `.npy` `[tokens - 1, vocab]` (the teacher of the studio's quality validation).
    TeacherLogits {
        source: PathBuf,
        output: PathBuf,
        /// UTF-8 validation text.
        #[arg(long)]
        text: PathBuf,
        #[arg(long, default_value_t = 257)]
        max_tokens: usize,
    },
    /// Convert a dense safetensors checkpoint to an EXL3 bundle from captured calibration
    /// rows: discovery, candidate measurement, bit allocation and HF-standard shards.
    ConvertModel {
        source: PathBuf,
        output: PathBuf,
        /// Per-module calibration rows (`calibration.safetensors`).
        #[arg(long)]
        calibration: PathBuf,
        /// Target weighted bits per weight of the quantized linears.
        #[arg(long)]
        bits: f64,
        #[arg(long, default_value_t = 6)]
        head_bits: u32,
        /// `mcg`, `mul1` or `3inst`.
        #[arg(long, default_value = "mcg")]
        codebook: String,
        /// `generic`, `lfm2`, `lfm3`, `lfm2_moe`, `ling`, `qwen3_5` or `inkling2_loop` (routed experts).
        #[arg(long, default_value = "generic")]
        family: String,
        #[arg(long, default_value_t = 5.0)]
        shard_size_gb: f64,
        #[arg(long, default_value_t = 0.025)]
        sigma_reg: f64,
        #[arg(long, default_value_t = 128)]
        buf_rows: u32,
        #[arg(long, default_value_t = 16)]
        feedback_rows: u32,
        #[arg(long, default_value_t = 512 * 1024 * 1024)]
        max_scratch_bytes: u64,
        /// Module prefix kept unquantized (repeatable).
        #[arg(long)]
        exclude: Vec<String>,
    },
    /// Quantize one linear module: `[outputs, inputs]` weight and calibration rows to EXL3
    /// scales and trellis.
    QuantizeModule {
        source: PathBuf,
        activations: PathBuf,
        output: PathBuf,
        #[arg(long)]
        inputs: u32,
        #[arg(long)]
        outputs: u32,
        #[arg(long)]
        activation_rows: u32,
        #[arg(long)]
        k: u32,
        #[arg(long, default_value_t = 0)]
        codebook: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 0.025)]
        sigma_reg: f64,
        #[arg(long, default_value_t = 0.0)]
        hessian_shrinkage: f64,
        #[arg(long, default_value_t = 128)]
        buf_rows: u32,
        #[arg(long, default_value_t = 16)]
        feedback_rows: u32,
        #[arg(long, default_value_t = 512 * 1024 * 1024)]
        max_scratch_bytes: u64,
        #[arg(long)]
        skip_global_scale: bool,
        /// Also report the measurement statistics (public and output errors).
        #[arg(long)]
        metrics: bool,
    },
    /// Calibration Hessian, damping and block LDL factor of one module's inner activations.
    PrepareLdl {
        activations: PathBuf,
        output: PathBuf,
        #[arg(long)]
        rows: u32,
        #[arg(long)]
        features: u32,
        #[arg(long, default_value_t = 0.025)]
        sigma_reg: f64,
        #[arg(long, default_value_t = 0.0)]
        hessian_shrinkage: f64,
    },
    /// Resident whole-matrix LDLQ service: one process for every matrix of a conversion.
    LdlqWorker {
        root: PathBuf,
        #[arg(long, default_value_t = 512 * 1024 * 1024)]
        max_scratch_bytes: u64,
    },
    /// Feed a JSON array of text chunks on stdin; return reasoning/answer fragments.
    Split {
        #[arg(long, default_value = "")]
        prompt: String,
    },
    /// Chat with a local or registered model using the compiled inference backend.
    Run {
        model: String,
        #[arg(short, long)]
        prompt: Option<String>,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// Image files for LFM3-VL or Inkling 2 Mini (PNG, JPEG or WebP). Requires --prompt.
        #[arg(long = "image", requires = "prompt")]
        images: Vec<PathBuf>,
    },
    /// Resident JSON-lines bridge consumed by Trellis Desktop.
    Bridge {
        model: String,
        #[arg(long, default_value_t = 0)]
        context_length: i32,
    },
    /// Answer named questions over a state with a Liquid d1 decision model: one pass, no token generated.
    Decide {
        model: String,
        /// JSON request `{"state", "questions", "media"}`; standard input when omitted.
        #[arg(long)]
        request: Option<PathBuf>,
        /// Folder receiving ids, slots and raw values of every sequence (parity checks).
        #[arg(long)]
        trace: Option<PathBuf>,
    },
    /// Resident JSON-lines decision bridge consumed by Trellis Desktop.
    DecideBridge { model: String },
    /// Serve a d1 decision model over HTTP: `POST /v1/decide`.
    DecideServe {
        model: String,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8100)]
        port: u16,
        #[arg(long, default_value = "")]
        api_key: String,
        /// Read a private bearer key from standard input, up to 512 bytes.
        #[arg(long, conflicts_with = "api_key")]
        api_key_stdin: bool,
    },
    /// Serve a local model over HTTP: the OpenAI Chat Completions, Anthropic Messages and Ollama
    /// APIs. An embedding model (LFM2.5-Embedding) is served behind `/v1/embeddings` and
    /// `/api/embed` instead.
    Serve {
        model: String,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, default_value = "")]
        api_key: String,
        /// Read a private bearer key from standard input, up to 512 bytes.
        #[arg(long, conflicts_with = "api_key")]
        api_key_stdin: bool,
        #[arg(long, default_value_t = 0)]
        context_length: i32,
        /// Speculative decoding with this MTP head folder (Qwen 3.5/3.6/3.8; for Flash Next, the
        /// model folder itself). Proposals are verified by the target model.
        #[arg(long, conflicts_with = "dflash_draft")]
        mtp_head: Option<PathBuf>,
        /// MTP proposals per step (1 to 3; Flash Next: 1).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=3))]
        mtp_depth: u8,
        /// Speculative decoding with this DFlash2 draft folder (`mlxl3 dflash-draft --target`).
        /// Inkling 2 uses its installed DFlash2 drafter by default without it.
        #[arg(long)]
        dflash_draft: Option<PathBuf>,
        /// DFlash2 mode (1 to 3).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=3))]
        dflash_mode: u8,
    },
    /// Browse trellis-quantized models on Hugging Face.
    Hub {
        #[arg(value_enum)]
        action: HubAction,
        query: String,
        #[arg(long)]
        revision: Option<String>,
        #[arg(long, default_value = "")]
        folder: String,
        #[arg(long, default_value_t = 60)]
        limit: usize,
    },
    /// Install or validate the pinned Qwen DFlash2 draft (no target weights).
    DflashDraft {
        #[arg(long)]
        inspect: Option<PathBuf>,
        /// Download/validate the draft matching this target's configuration.
        #[arg(long)]
        target: Option<PathBuf>,
    },
    /// Install or inspect a native Qwen MTP head without downloading the target.
    MtpHead {
        #[arg(long)]
        inspect: Option<PathBuf>,
        /// Select/validate the head against this target's configuration.
        #[arg(long)]
        target: Option<PathBuf>,
    },
    /// Configure and inspect Model Context Protocol servers.
    Mcp {
        #[command(subcommand)]
        action: McpAction,
    },
    /// Emit logits for an imposed token sequence (native parity check).
    #[cfg(any(
        feature = "hybrid-dispatch",
        all(
            feature = "chat",
            any(feature = "mlx", all(target_os = "macos", feature = "direct-metal"))
        )
    ))]
    Forward {
        model: PathBuf,
        #[arg(long, value_delimiter = ',', required = true)]
        tokens: Vec<u32>,
        #[arg(long)]
        states: bool,
        #[arg(long)]
        batch: bool,
    },
    /// Vectorize an image into SVG with Unlimited-SVG (EXL3); JSON lines on stdout.
    #[cfg(all(feature = "mlx", feature = "chat"))]
    Svg {
        model: PathBuf,
        #[arg(long)]
        image: PathBuf,
        /// Generated tokens at most; the default keeps prompt + SVG within the 8192 tokens the EXL3 quant was
        /// calibrated and checked on (the model itself declares 32768 positions).
        #[arg(long, default_value_t = 7132)]
        max_tokens: usize,
        /// 0 = greedy (icons, illustrations, charts); ~0.6 for photos.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Progress event period in tokens (0 disables progress events).
        #[arg(long, default_value_t = 64)]
        progress_every: usize,
        /// Keep generating when the model loops (by default the generation stops once 90 % of the last 1024
        /// tokens repeat earlier 32-token stretches, and the text before the repeated copies is kept).
        #[arg(long)]
        no_repetition_stop: bool,
        /// Also write the SVG document to this file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum HubAction {
    Search,
    Details,
    Download,
    Pending,
    Resume,
    Discard,
    Auth,
}

#[derive(Subcommand)]
pub(crate) enum McpAction {
    #[command(alias = "ls")]
    List {
        #[arg(long)]
        json: bool,
    },
    Check {
        #[arg(long)]
        json: bool,
    },
    Config,
    Add {
        name: String,
        command: String,
        args: Vec<String>,
    },
    #[command(alias = "rm")]
    Remove {
        name: String,
    },
}

#[cfg(any(
    feature = "hybrid-dispatch",
    all(
        feature = "chat",
        any(feature = "mlx", all(target_os = "macos", feature = "direct-metal"))
    )
))]
#[allow(dead_code)] // The CPU-only main parses Forward but cannot execute an inference backend.
pub(crate) fn resolve_model_path(
    registry_path: Option<&std::path::Path>,
    model: &str,
) -> anyhow::Result<PathBuf> {
    use anyhow::Context;
    use mlxl3_native::registry;
    let candidate = registry::expand_home(&PathBuf::from(model))?;
    if candidate.is_dir() {
        return Ok(candidate);
    }
    let path = registry_path
        .map(PathBuf::from)
        .map(Ok)
        .unwrap_or_else(registry::default_path)?;
    Ok(PathBuf::from(
        &registry::load(&path)?
            .get(model)
            .context("unknown registered model")?
            .path,
    ))
}

#[cfg(test)]
mod attribution_tests {
    use super::Cli;
    use clap::CommandFactory;

    /// The MTPLX NOTICE requires "Powered by MTPLX" and its link in-product; the CLI help is
    /// one of the places it names, alongside Settings → License in the Desktop app.
    #[test]
    fn help_shows_mtplx_attribution() {
        for help in [
            Cli::command().render_help(),
            Cli::command().render_long_help(),
        ] {
            let help = help.to_string();
            assert!(
                help.contains("Powered by MTPLX https://github.com/youssofal/mtplx"),
                "{help}"
            );
        }
    }
}
