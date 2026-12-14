<p align="center">
  <img src="website/assets/trellis-steel.png" width="88" alt="">
</p>

<h1 align="center">Trellis</h1>

<p align="center">
  Run language models locally on Apple Silicon and Windows GPUs.<br>
  Ask questions about your files, review code changes or connect your editor to a local model.
</p>

<p align="center">
  <strong><a href="https://github.com/0xZKnw/homebrew-mlxl3#install">Install on Mac with Homebrew</a></strong> ·
  <a href="https://github.com/0xZKnw/trellis/releases/latest">Downloads</a> ·
  <a href="docs/desktop/trellis-v3.md">User guide</a> ·
  <a href="https://discord.gg/9hU46NVNnY">Discord</a> ·
  <a href="https://t.me/mlxl3">Telegram</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/desktop/assets/trellis-home.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/desktop/assets/trellis-home-light.png">
    <img src="docs/desktop/assets/trellis-home.png" width="980" alt="Trellis 3 on macOS with a local Qwen model selected, a folder picker and the Woodcut mountain landscape">
  </picture>
</p>

## Get started

**Mac** · Trellis 3 requires Apple Silicon and macOS 26.2 or later. [Homebrew](https://github.com/0xZKnw/homebrew-mlxl3#install) installs the latest stable version. For a manual install, open the [Apple Silicon disk image](https://github.com/0xZKnw/trellis/releases/latest) and drag the app into Applications. The app is ad-hoc signed and macOS may ask for approval on first launch.

**Windows** · Choose the [x64 installer](https://github.com/0xZKnw/trellis/releases) for your release. On first launch, Trellis prepares a separate runtime for your GPU. NVIDIA uses CUDA. AMD support through WSL2 is experimental.

> **Upgrading from v2 or a v3 preview through Beta 16?** The built-in updater can miss releases after the repository move. [Back up your workspace](docs/desktop/trellis-v3.md#move-a-workspace), then use Homebrew or install the new version manually. Check the version on the download page before switching from a preview.

## Try it with a project on Mac

1. Open **Models**. Pick a recommended model that fits your memory, or import an existing EXL3 folder. Select the model at the top of the window.
2. Click **Choose a folder** and open a project. Try asking *“Where does this app save drafts? Show me the files and explain what happens when I quit.”*
3. Switch to **Plan** to outline a change without running tools. Use **Agent** to make the change, then open **Review** under the reply to inspect the diff.

**⌘K** finds a conversation, file or command. **⌘⇧J** opens Activity to check memory pressure, pause a download or stop a task. Trellis saves drafts locally so you can pick up where you left off.

You can also generate images with **Qwen Image** or use a **Liquid d1** decision model to classify a document, score an answer or locate an object in a picture.

## Models

Trellis runs EXL3 models directly from compressed weights. The Mac catalogue includes Qwen, Inkling, LFM and Gemma checkpoints. Windows uses [ExLlamaV3](https://github.com/turboderp-org/exllamav3) and has its own list of supported architectures.

A link like `trellis://models/download?repo=turboderp/Qwen3.8-27B-exl3` opens the model page. You can check the variant and file size before choosing **Download**. Interrupted downloads can resume.

On Mac, [Quantization Studio](docs/engine/exl3-conversion.md) converts supported Safetensors checkpoints to EXL3. **Lab** compares models on the same prompt and shows time to first token separately from generation speed. The [measurement journal](opti.md) records hardware, settings and results.

## Connect your tools

Open **Server**, select a model and start it. Copy the address and API key into your client. The Mac engine supports OpenAI Chat Completions, Anthropic Messages and Ollama clients. [Set up Zed, Continue, Claude Code or an SDK](docs/integrations.md).

Inference runs on your machine. Model downloads, update checks, web access and remote tools use the network. In Agent, you can control file access, command execution and internet access separately.

## Build from source

Trellis for macOS uses [Rune](apps/MLXL3Rune/README.md), a [Rust engine](native/README.md), Apple MLX and Metal. The [Windows app](apps/MLXL3Windows) uses Tauri. See the [development setup](CONTRIBUTING.md#set-up-a-development-checkout), [packaging instructions](CONTRIBUTING.md#packaging) and [test guide](CONTRIBUTING.md#run-the-checks-relevant-to-your-change).

[Website](https://trellis.0xzknw.tech/) · [Documentation](docs/README.md) · [Command line](docs/desktop/cli.md) · [Desktop releases](docs/releases/desktop/README.md) · [Engine releases](docs/releases/engine/README.md)

## Community

Ask for help on [Discord](https://discord.gg/9hU46NVNnY), [report a bug](https://github.com/0xZKnw/trellis/issues/new/choose) or [contribute](CONTRIBUTING.md) in English or French. Please [report security issues privately](SECURITY.md).

Created by [0xZKnw](https://github.com/0xZKnw) with major contributions from [Lucas Bauduin](https://github.com/HENK0O) and [the Trellis contributors](https://github.com/0xZKnw/trellis/graphs/contributors).

<details>
<summary>Open source credits</summary>

Trellis builds on [Rune](https://github.com/anomalyco/rune) (macOS interface), [Apple MLX](https://github.com/ml-explore/mlx) (array runtime), [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (the EXL3 format and the Windows engine), [PonyExl3](https://github.com/beamivalice/PonyExl3) (the conversion pipeline our native converter was ported from), [MTPLX](https://github.com/youssofal/mtplx) and [TensorFold](https://github.com/ashhart/TensorFold) (speculative decoding references), [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (agent tool design), [MFLUX](https://github.com/mflux-community/mflux) (image pipeline), [minijinja](https://github.com/mitsuhiko/minijinja) (chat templates), [Tauri](https://tauri.app/) and [SwiftMath](https://github.com/mgriebling/SwiftMath) (math rendering). Thanks to the model authors and quantizers whose checkpoints the app recommends.

</details>

## License

[GNU GPL v3 or later](LICENSE). Releases before December 1, 2026 retain their [original MIT license](LICENSES/MLXL3-MIT.txt). [Third-party components](THIRD_PARTY_NOTICES.md) and model weights have their own licenses.
