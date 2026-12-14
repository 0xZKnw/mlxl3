<p align="center">
  <img src="website/assets/trellis-steel.png" alt="Trellis" width="120">
</p>

<h1 align="center">Trellis Desktop</h1>

<p align="center">
  <b>Run local AI on Apple Silicon and Windows GPUs.</b><br>
  Chat with your files, review an agent’s edits, generate images or serve a model to other apps.
</p>

<p align="center">
  <a href="https://github.com/0xZKnw/trellis/releases/latest"><img alt="Latest Desktop release" src="https://img.shields.io/github/v/release/0xZKnw/trellis?label=desktop&style=flat-square&color=7c5cff"></a>
  <a href="https://github.com/0xZKnw/trellis/releases"><img alt="Downloads" src="https://img.shields.io/github/downloads/0xZKnw/trellis/total?style=flat-square&color=7c5cff"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/platforms-macOS%20%C2%B7%20Windows-1f1f1f?style=flat-square">
  <a href="LICENSE"><img alt="GPL-3.0-or-later license" src="https://img.shields.io/github/license/0xZKnw/trellis?style=flat-square&color=1f1f1f"></a>
  <a href="https://discord.gg/9hU46NVNnY"><img alt="Discord" src="https://img.shields.io/badge/discord-join-5865F2?style=flat-square&logo=discord&logoColor=white"></a>
  <a href="https://t.me/mlxl3"><img alt="Telegram" src="https://img.shields.io/badge/telegram-follow-26A5E4?style=flat-square&logo=telegram&logoColor=white"></a>
</p>

<p align="center">
  <a href="#get-started"><b>Install on Mac with Homebrew</b></a> ·
  <a href="https://github.com/0xZKnw/trellis/releases/latest">Stable downloads</a> ·
  <a href="https://github.com/0xZKnw/trellis/releases">All releases</a> ·
  <a href="https://mlxl3.0xzknw.tech/">Website</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/releases/desktop/README.md">Changelog</a> ·
  <a href="https://discord.gg/9hU46NVNnY">Discord</a> ·
  <a href="https://t.me/mlxl3">Telegram</a>
</p>

<p align="center">
  <img src="docs/desktop/assets/trellis-home.png" alt="Trellis Desktop on macOS" width="880">
</p>

---

> [!IMPORTANT]
> **Upgrading from MLXL3 2 or a Trellis 3 beta?** This repository moved to `0xZKnw/trellis`. Older updaters reject the new GitHub download addresses. [Back up your workspace](docs/desktop/trellis-v3.md#move-a-workspace), then install Trellis 3 manually once it appears on the [stable channel](https://github.com/0xZKnw/trellis/releases/latest). Your conversations, model registrations and preferences use the same local storage.

## Why Trellis

- **Runs entirely on your machine.** Models, conversations, files and generated images stay local. The network is used only for the things you ask for: downloading a model, checking for updates, or letting the agent browse.
- **Built for quantized models.** [EXL3](https://github.com/turboderp-org/exllamav3) checkpoints are executed straight from their compressed form, so large models fit in the memory of an ordinary laptop or gaming PC.
- **More than a chat box.** An agent that edits real projects under review, image generation, single-pass decision models, a local API server and a lab to measure it all, in one native app.
- **Honest engineering.** Every optimization is recorded with its protocol, failures included, in a public [optimization journal](opti.md). Release notes state what was verified and what was not.

## Performance

Measured on one Apple M5 (10-core GPU, 24 GB) with the macOS engine. Each figure links to its full protocol and limits; results depend on the model, the prompt and your Mac.

| Model | Measurement | Result |
| --- | --- | --- |
| **Inkling 2 Mini** · 26B MoE, 3.4B active · EXL3 3.33 bpw | Decode: coding prompt, 1,200 tokens, temperature 1, 4 passes, on battery | **37.6 tok/s** with the DFlash2 drafter (32.9–40.2) · 28.4 tok/s with prompt lookup only · [engine 2.0.32](docs/releases/engine/release-engine-v2.0.32.md) |
| **Inkling 2 Mini** · same checkpoint | Prefill (prompt processing): prompt of about 1,135 tokens, fresh process per run, on battery | **269–294 tok/s** · first token in 3.9–4.2 s · [engine 2.0.36](docs/releases/engine/release-engine-v2.0.36.md) |
| **Qwen3.6-35B-A3B** · EXL3 2.49 bpw | Prefill (prompt processing): document of 1,097 tokens, through the app bridge, on AC power | **868 tok/s** · first token in 1.26 s · [engine 2.0.18](docs/releases/engine/release-engine-v2.0.18.md) |
| **LFM2.5 24B-A2B** · EXL3 4.15 bpw | WikiText-2 perplexity against the BF16 model, llama.cpp protocol (8 × 1,024 tokens, 4,088 labels) | **+4.61 %** with a **12.44 GB** file, vs +4.50 % for GGUF UD-Q4_K_XL at 14.88 GB · [report (French)](docs/modeles/lfm/lfm25-measurements-2026-10-14.md) |

Speeds were measured on the engine release that introduced each change, not re-measured on the latest one. The perplexity comparison shows the same quality within noise for a file about 16 % smaller; it is a single model and corpus, not proof that EXL3 beats GGUF in general, and it says nothing about agent or coding quality.

## Platforms

| | **macOS** | **Windows** |
| --- | --- | --- |
| Hardware | Apple Silicon (M-series) | NVIDIA GPU (CUDA) · AMD GPU through WSL2 *(experimental)* |
| Engine | MLXL3 engine: Rust, [Apple MLX](https://github.com/ml-explore/mlx) and custom Metal kernels | Upstream [ExLlamaV3](https://github.com/turboderp-org/exllamav3) in a private, managed Python runtime |
| App | Rune in Trellis 3, SwiftUI in MLXL3 2 | [Tauri](https://tauri.app/) |
| Install | Homebrew, DMG or Terminal installer, with the `mlxl3` CLI | `setup.exe` installer |

Both apps support EXL3. The Mac backend also supports selected MLX affine, QTIP, GLQ, EXLR8 and FITQ checkpoints. See the [Trellis 3 workspace guide](docs/desktop/trellis-v3.md) for model profiles, recovery and local diagnostics on Mac. Windows uses a separate interface and backend. The macOS app is the reference: new features usually land there first. Each [release](https://github.com/0xZKnw/trellis/releases/latest) states which platform it covers.

## Get started

**macOS** · [Install the stable Mac app with Homebrew](https://github.com/0xZKnw/homebrew-mlxl3)

```sh
brew install --cask 0xzknw/mlxl3/mlxl3-desktop
```

Homebrew installs the latest stable version. Check [the cask](https://github.com/0xZKnw/homebrew-mlxl3/blob/main/Casks/mlxl3-desktop.rb) before switching from a preview. For an existing Homebrew installation, quit Desktop and run `brew update` followed by `brew upgrade --cask --greedy 0xzknw/mlxl3/mlxl3-desktop`. The tap and CLI keep their existing names.

For the command-line engine alone use `brew install 0xzknw/mlxl3/mlxl3`. To install the stable Desktop app and CLI together without Homebrew, run

```sh
curl -fsSL https://mlxl3.0xzknw.tech/install.sh | bash
```

For a manual installation, open the Apple Silicon DMG from [GitHub Releases](https://github.com/0xZKnw/trellis/releases) and drag the app into Applications. The engine, Metal assets and converter are bundled. On macOS, Trellis 3 uses Rune and requires Apple Silicon and macOS 26.2 or later.

**Windows** — download `MLXL3-Desktop-…-Windows-x64-setup.exe` from the [latest release](https://github.com/0xZKnw/trellis/releases/latest) that ships one and run it. On first launch the app detects your GPU and prepares its own isolated engine runtime.

**Start a conversation**

1. Open **Models**, pick a recommended model (or import a local EXL3 folder) and download it.
2. Select it from the model picker at the top of the window.
3. Ask a question, attach files or a folder, and let it work.

> [!NOTE]
> The macOS app is ad-hoc signed, not notarized. If macOS blocks the first launch, allow it once in **System Settings → Privacy & Security**. Agent features that track changes use Git from Apple's Command Line Tools.

## What you can do

The tour below follows the macOS app. The Windows app covers Chat, Agent, Server and Lab with the same look; each release lists the differences.

### 🧑‍💻 Agent

Give the model a task and, optionally, a folder. It reads, searches, edits files and runs commands with native tools, then hands you its work for review.

- **Work in your folder or in a private copy.** Every change is recorded per turn; open **Review** under a reply to see exactly which files that turn touched.
- **Stay in control.** Reading, writing, running commands and Internet access are separate switches. Destructive commands (`rm`, `git reset --hard`, forced pushes…) wait for your approval when the agent works in your own folder.
- **Sandboxed by the OS.** On macOS, commands run under a native sandbox that keeps them inside the workspace and away from credential stores, the keychain and other apps.
- **Agent Studio.** File browser, editor, diffs, Git history, checkpoints, restore and ZIP export for every task.
- **Steer it while it works.** Send a follow-up mid-task; the current step finishes and your instruction is picked up next.
- **Long sessions.** When a conversation fills the context, earlier turns are summarized by the model instead of being cut off. Your full history stays on screen.
- **Bring your tools.** [MCP](https://modelcontextprotocol.io/) servers from your own configuration are offered next to the built-in tools.

A plain question is simply a task in which the model uses no tool: answers stream with reasoning, Markdown, tables, syntax-highlighted code, math and live HTML previews. Attach documents, PDFs and images; branch, search, pin and export conversations.

### 🎨 Image

Generate images locally with Qwen Image in EXL3, in a fast few-step **Turbo** variant or an adjustable **Base** variant. Every image keeps its prompt, size, steps and seed so you can reuse them, and an optional history keeps your generations on disk.

### ⚖️ Decision

Run [Liquid d1](https://huggingface.co/LiquidAI/d1-2B) decision models: ask typed questions (yes/no, choices, scores, numbers, boxes on a picture…) about text, JSON, images or audio, and get calibrated probabilities in a single forward pass, with no generated text. Expose them on `POST /v1/decide` with one click.

### 🌐 Server

Keep a model resident behind **OpenAI, Anthropic and Ollama-compatible APIs** on loopback or your local network, with a generated bearer key, live logs and copy-ready `curl` commands.

### 🧪 Lab

See token usage per model and per day, time to first text and decode speed, compare two models side by side on the same prompt, and inspect or export individual generations as JSON. **Benchmark card** turns a measured generation or a finished comparison into a shareable PNG (model and bits per weight, Mac chip and memory, engine version, decode and prefill speed, time to first token, prompt and output length, drafter) that you can copy, save or share. It only shows values the Lab measured, never the prompt text or a file path.

### 📦 Models

Browse Hugging Face from the app, read model cards, and download pinned revisions with resume, size and hash checks. Existing `mlxl3://` links still work. A link such as `trellis://models/download?repo=turboderp/Qwen3.8-27B-exl3` opens that repository in Models: you check the variant and its size, and nothing downloads until you click **Download**. Links to repositories without a complete EXL3 checkpoint, or with an architecture Trellis does not run, are refused. **Quantization Studio** converts supported Safetensors models (dense LFM2, LFM3 and Qwen 3.5, and the routed experts of Inkling 2 Mini) to EXL3 on your Mac with the engine's native converter — no NVIDIA GPU needed — with a simple mode and an expert mode for calibration and quality checks, then publishes the result to your Hugging Face account in one click with a generated model card. For Inkling, select the original ModelOpt checkpoint with NVFP4/MXFP8 experts; the converter keeps the other weights at source precision, and Inkling conversion is tested on miniature text models. See [EXL3 conversion on a Mac](docs/engine/exl3-conversion.md). **Qwen3.8 Flash Next** routed experts convert too, from the original BF16 Safetensors checkpoint: the Studio defaults to 4-bit MUL1 with 128 calibration rows per expert and keeps the other weights at source precision. On two locally generated Flash Next miniatures, 4 and 6 bits met the fidelity thresholds and 2 bits did not; at official dimensions the 2-, 4- and 6-bit exports are estimated at 145, 176 and 206 GB, and calibration needs about 37 GB of temporary storage. Full-model quality, vision and speculative generation remain unverified.

## Models

EXL3 is a quantization format: a usable checkpoint also needs a supported architecture, its configuration, tokenizer and every weight shard. The in-app catalogue lists tested, pinned checkpoints for each family.

| Family | Highlights on macOS |
| --- | --- |
| **Inkling 2** | Text, vision and native tool calls; DFlash2 speculative decoding |
| **Qwen 3.5 · 3.6 · 3.8** | Dense and MoE, hybrid attention; optional MTP and DFlash2 |
| **Qwen 3.8 Flash Next** | Large MoE with experts streamed from SSD and a bounded memory cache |
| **Qwen4** | 35B-A3B MoE with QSA sparse attention, hyper-connections and an Engram n-gram table read from SSD (BF16 or EXL3 trellis) |
| **LFM2 · LFM2.5 · LFM3** | Dense and MoE text; **LFM3-VL** for images |
| **Gemma 4** | Text with native tool-call parsing |
| **Ling / Bailing** | Routed experts with native tool-call parsing |
| **MiniCPM5** | 160-expert MoE with gated attention, thinking mode and native tool-call parsing |
| **Liquid d1** | Decision models (text, image, audio inputs) |
| **Qwen Image** | Image generation, Turbo and Base |

On Windows, the app runs the architectures supported by the bundled ExLlamaV3 release. Model licenses apply separately from the Trellis license.

**Faster decoding.** Compatible models can use **MTP** heads or **DFlash2** draft models. Proposals are always verified by the target model before tokens are accepted, and a built-in tuner records the best settings for your model, context and Mac. Speedups depend on the model, the prompt and the hardware; see the [engine release notes](docs/releases/engine/README.md) for measured results and their protocols.

## Command line and API

The macOS installer adds `mlxl3` to your shell, and `brew install 0xzknw/mlxl3/mlxl3` installs it on its own, without the app. For a new Trellis DMG installation use `/Applications/Trellis Desktop.app/Contents/Resources/runtime/mlxl3`. An upgrade can retain the original bundle path.

```sh
mlxl3 hub search LFM3                         # browse, download and resume EXL3 models
mlxl3 register lfm3 /path/to/LFM3-1.7B-EXL3-8bpw
mlxl3 run lfm3 --prompt 'Explain a ring buffer.' --max-tokens 128
printf %s "$MLXL3_KEY" | mlxl3 serve lfm3 --port 8000 --api-key-stdin
```

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $MLXL3_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"lfm3","messages":[{"role":"user","content":"Explain a mutex."}],"stream":true}'
```

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/models` | Loaded model |
| `POST /v1/chat/completions` | Chat Completions, JSON or SSE streaming, tools, images for vision models, `reasoning_effort`, `stop`, `seed` |
| `POST /v1/messages` | Anthropic Messages, so Claude Code and the Anthropic SDKs can use a local model |
| `POST /api/chat` · `/api/generate` · `GET /api/tags` | Ollama API, for Ollama clients |
| `POST /v1/embeddings` · `/api/embed` | Embeddings, when serving `LFM2.5-Embedding-350M` |
| `GET /v1/capabilities` | What the running engine supports: query it rather than assuming |
| `POST /v1/decide` | Decision models (`mlxl3 decide-serve`) |
| `GET /health` · `GET /ready` | Liveness and readiness |

A non-loopback host always requires an API key. `mlxl3 --help` lists every command, including `inspect`, `mcp` and the speculative-decoding helpers. Details are in the [engine documentation](native/README.md).

`mlxl3 serve --mtp-head` or `--dflash-draft` adds speculative decoding to every request. Requests that arrive while one runs wait their turn.

**Use it from other tools.** Claude Code, OpenCode, Continue, Zed, Ollama clients and the OpenAI or Anthropic SDKs can use the served model, with tool calling. Setup and limits are in [Use MLXL3 with other tools](docs/integrations.md).

## Privacy and security

- Inference, history and generated images are stored locally (on macOS under `~/Library/Application Support/io.mlxl3.desktop`).
- Network access happens only for Hugging Face downloads, GitHub update checks, agent browsing you have enabled, and MCP servers you configure. MCP is off by default.
- Engine updates are checked for identity, compatibility, hashes and architecture before use, and a managed engine that fails to start falls back to the bundled one.
- Chat-template control markers typed in messages or tool definitions are neutralized before rendering, so content cannot impersonate the system or a tool.
- Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## Architecture

```mermaid
flowchart LR
  subgraph mac["macOS"]
    S["Rune Desktop"] -->|bridge protocol| E["MLXL3 engine<br/>Rust · MLX · Metal"]
    C["mlxl3 CLI / HTTP server"] --> E
  end
  subgraph win["Windows"]
    T["Tauri app"] -->|bridge protocol| X["ExLlamaV3 worker<br/>CUDA · ROCm (WSL2)"]
  end
  E --> M[("EXL3 checkpoints")]
  X --> M
```

The macOS engine owns checkpoint validation, tokenization, chat templates, generation, streaming and model state in Rust, and evaluates EXL3 projections directly from their quantized representation with MLX and dedicated Metal kernels. The app and the CLI talk to it over the same JSON-lines bridge, which the Windows worker also speaks.

## Build from source

<details>
<summary><b>macOS app and engine</b></summary>

Requires Apple Silicon, Xcode 27, rustup with the [pinned Rune toolchain](apps/MLXL3Rune/rust-toolchain.toml) and Python 3.12. MLX and the other build dependencies are pinned in [`packaging/constraints-macos.txt`](packaging/constraints-macos.txt).

```sh
git clone https://github.com/0xZKnw/trellis.git && cd trellis
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,bundle]' -c packaging/constraints-macos.txt
export MLXL3_BUILD_PYTHON="$PWD/.venv/bin/python"
export MLXL3_MLX_ROOT="$PWD/.venv/lib/python3.12/site-packages/mlx"
export MLXL3_ENGINE_BACKEND=mlx
scripts/build-rune-dmg.sh         # Trellis Desktop → dist/rune/*.dmg
```

</details>

<details>
<summary><b>Windows app</b></summary>

Requires Node.js, Rust and the [Tauri prerequisites](https://tauri.app/start/prerequisites/) for Windows. The installer bundles pinned, hash-checked `uv` binaries that set up the engine runtime; the [`windows-desktop`](.github/workflows/windows-desktop.yml) workflow is the reference build and shows how they are fetched.

```sh
cd apps/MLXL3Windows
bun install --no-save
bun run build                     # NSIS installer
```

CI builds the installer on every change to the Windows app and attaches it to Desktop releases.

</details>

<details>
<summary><b>Checks</b></summary>

```sh
cargo fmt --check
cargo clippy --locked --all-targets --no-default-features --features chat -- -D warnings
cargo test --locked --no-default-features --features chat
cargo kani --lib --no-default-features                      # bounded proofs of engine helpers
(cd apps/MLXL3Rune && cargo test --locked --bin mlxl3-rune-prototype -- --test-threads=1)
```

CPU tests and Kani proofs do not cover MLX, Metal or physical GPU behavior; GPU checks are selected explicitly on real hardware. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow and the CI in [`.github/workflows`](.github/workflows).

</details>

## Repository

| Path | Contents |
| --- | --- |
| [`apps/MLXL3Rune`](apps/MLXL3Rune/README.md) | Trellis 3 for macOS |
| [`apps/MLXL3Studio`](apps/MLXL3Studio/README.md) | MLXL3 2 SwiftUI app and shared helpers |
| [`apps/MLXL3Windows`](apps/MLXL3Windows) | Windows Tauri app and its Rust core |
| [`native`](native/README.md) | Rust engine, CLI, HTTP server and Metal kernels |
| [`engines/exl3`](engines/exl3) | ExLlamaV3 worker used by the Windows app |
| [`src/mlxl3_quantizer`](src/mlxl3_quantizer) | Python EXL3 conversion helpers (reference; Desktop uses the native converter in `native`) |
| [`scripts`](scripts), [`tests`](tests), [`benchmarks`](benchmarks) | Packaging, regression checks, measurement campaigns |
| [`website`](website) | Landing page and installer |
| [`docs`](docs/README.md), [`opti.md`](opti.md) | Documentation, measurements and the optimization journal |

## Community

- **Questions and help:** [Discord](https://discord.gg/9hU46NVNnY)
- **Release announcements:** [Telegram channel](https://t.me/mlxl3)
- **Bugs and ideas:** [open an issue](https://github.com/0xZKnw/trellis/issues/new/choose)
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md) (English and French welcome) · [Code of Conduct](CODE_OF_CONDUCT.md)
- **What changed:** [Desktop releases](docs/releases/desktop/README.md) · [Engine releases](docs/releases/engine/README.md)

## Credits

Created by [0xZKnw](https://github.com/0xZKnw), with major contributions from [Lucas Bauduin / HENK0O](https://github.com/HENK0O) and [everyone in the contributor graph](https://github.com/0xZKnw/trellis/graphs/contributors).

Trellis builds on [Rune](https://github.com/anomalyco/rune) (macOS interface), [Apple MLX](https://github.com/ml-explore/mlx) (array runtime), [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (the EXL3 format and the Windows engine), [PonyExl3](https://github.com/beamivalice/PonyExl3) (the conversion pipeline our native converter was ported from), [MTPLX](https://github.com/youssofal/mtplx) and [TensorFold](https://github.com/ashhart/TensorFold) (speculative decoding references), [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (agent tool design), [MFLUX](https://github.com/mflux-community/mflux) (image pipeline), [minijinja](https://github.com/mitsuhiko/minijinja) (chat templates), [Tauri](https://tauri.app/) and [SwiftMath](https://github.com/mgriebling/SwiftMath). Thanks to the model authors and quantizers whose checkpoints the app recommends.

## License

Trellis is free software released under the [GNU General Public License, version 3 or later](LICENSE) (`GPL-3.0-or-later`). You may redistribute and modify it under those terms; it comes with no warranty. Releases published before 2026-12-01 remain available under the [MIT license](LICENSES/MLXL3-MIT.txt) they shipped with. Upstream components and model weights keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
