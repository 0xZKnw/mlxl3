<p align="center">
  <a href="https://trellis.0xzknw.tech/"><img src="docs/desktop/assets/trellis.svg" width="100%" alt="Trellis — Local AI for Mac and Windows"></a>
</p>

<p align="center">
  <a href="https://github.com/0xZKnw/trellis/releases/latest"><img height="18" alt="Stable release" src="https://img.shields.io/github/v/release/0xZKnw/trellis?label=stable&amp;style=flat&amp;labelColor=302f2e&amp;color=ac531c"></a>
  <a href="https://github.com/0xZKnw/trellis/releases"><img height="18" alt="All downloads" src="https://img.shields.io/github/downloads/0xZKnw/trellis/total?label=downloads&amp;style=flat&amp;labelColor=302f2e&amp;color=55534f"></a>
  <a href="https://discord.gg/9hU46NVNnY"><img height="18" alt="Join Discord" src="https://img.shields.io/badge/Discord-5865f2?logo=discord&amp;logoColor=white"></a>
  <a href="https://t.me/mlxl3"><img height="18" alt="Follow on Telegram" src="https://img.shields.io/badge/Telegram-137db8?logo=telegram&amp;logoColor=white"></a>
</p>

<p align="center">
  <strong>Bring a model into your project</strong><br>
  Ask about a document, review code changes or connect your editor to a local API.
</p>

<p align="center">
  <a href="https://github.com/0xZKnw/homebrew-mlxl3#install"><img alt="Install with Homebrew" src="docs/desktop/assets/homebrew.svg" width="184"></a>&nbsp;
  <a href="https://github.com/0xZKnw/trellis/releases"><img alt="Downloads" src="docs/desktop/assets/downloads.svg" width="128"></a>
</p>

<p align="center">
  <a href="https://trellis.0xzknw.tech/">Website</a> &nbsp;·&nbsp;
  <a href="#get-started">Install</a> &nbsp;·&nbsp;
  <a href="docs/README.md">Docs</a> &nbsp;·&nbsp;
  <a href="docs/releases/desktop/README.md">Releases</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/desktop/assets/trellis-home.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/desktop/assets/trellis-home-light.png">
    <img src="docs/desktop/assets/trellis-home.png" width="980" alt="Trellis 3 on macOS with a local Qwen model selected, a folder picker and the Woodcut mountain landscape">
  </picture>
</p>
<p align="center"><sub>Trellis 3 on macOS · Woodcut theme</sub></p>

## Get started

**Mac** · [Install with Homebrew](https://github.com/0xZKnw/homebrew-mlxl3#install) for the latest stable version, or download the [Apple Silicon DMG](https://github.com/0xZKnw/trellis/releases/latest). Trellis 3 requires macOS 26.2 or later. The app is ad-hoc signed and macOS may ask for approval on first launch.

**Windows** · Download the [x64 installer](https://github.com/0xZKnw/trellis/releases). Trellis sets up the runtime for your GPU on first launch. NVIDIA uses CUDA. AMD support through WSL2 is experimental.

> **Upgrading from v2 or a preview through Beta 16?** The previous updater can miss releases after the repository move. [Back up your workspace](docs/desktop/trellis-v3.md#move-a-workspace), check the version you’re installing and use Homebrew or the disk image to upgrade manually.

### Your first project

1. **Pick a model.** Open **Models** to see recommendations or import a local EXL3 folder. Check the download size and select the installed model in the toolbar.
2. **Choose a folder.** Try asking *“Where does this app save drafts? Show me the files and explain what happens when I quit.”*
3. **Review a change.** Ask **Agent** to add a test for the behavior you just explored. Open **Review** under its reply to see each file it changed.

## Inside Trellis

The Mac app has a workspace for each task. **⌘K** finds messages, files and commands. **⌘⇧J** opens Activity to check memory pressure, pause downloads or stop a task. [Explore the workspace →](docs/desktop/trellis-v3.md)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/desktop/assets/trellis-chat.png" alt="A local Qwen model explains Rust code in a conversation">
      <br><br><strong>Chat and code</strong><br>
      Ask about a PDF or a function. Review edits and preview HTML right in the conversation.
    </td>
    <td width="50%" valign="top">
      <img src="docs/desktop/assets/trellis-models-hub.png" alt="Hugging Face model catalogue filtered by model family">
      <br><br><strong>Find a model</strong><br>
      Browse Hugging Face, compare variants, resume downloads or import a local folder.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <img src="docs/desktop/assets/trellis-svg-result.png" alt="A photograph of a blue teapot beside the editable vector graphic in Trellis">
      <br><br><strong>Image to SVG</strong><br>
      Turn a photo into editable paths. Inspect the SVG code, copy it or save it to a file.
    </td>
    <td valign="top">
      <img src="docs/desktop/assets/trellis-server-online.png" alt="Server controls with the address, masked key and example request">
      <br><br><strong>Local server</strong><br>
      Keep a model loaded for your editor. Copy the address, key and example request.
    </td>
  </tr>
</table>

<sub>Mac screenshots from build 136 using demo data. The Windows app has a separate interface and runtime.</sub>

## Models and performance

Trellis reads EXL3 weights in their compressed form. On Apple Silicon the Rust engine uses Apple MLX and Metal. Windows runs [ExLlamaV3](https://github.com/turboderp-org/exllamav3) in a managed environment.

<details>
<summary><strong>Model families, downloads and conversion</strong></summary>

The Mac catalogue includes Qwen, Inkling, LFM, Gemma, Ling and MiniCPM checkpoints. Qwen Image generates images from prompts. Liquid d1 models can classify text, score an answer or locate objects in images. Available tools, vision and speculative decoding depend on the checkpoint.

A model link opens the repository in Trellis. Nothing downloads until you choose a variant and press **Download**.

```text
trellis://models/download?repo=turboderp/Qwen3.8-27B-exl3
```

[Quantization Studio](docs/engine/exl3-conversion.md) converts supported Safetensors checkpoints to EXL3 on a Mac. See the [model guide](docs/desktop/trellis-v3.md#models-and-downloads) for space checks, downloads and recovery.

</details>

<details>
<summary><strong>Apple Silicon measurements and methodology</strong></summary>

**Lab** compares models on the same prompt and separates time to first token from generation speed. These historical measurements used Inkling 2 Mini EXL3 at 3.33 bits per weight on a 24 GB M5 MacBook Pro with a 10-core GPU, on battery. They describe the linked engine builds.

| Stage | Workload | Result |
| :--- | :--- | :--- |
| [Prompt processing](docs/releases/engine/release-engine-v2.0.36.md#performance) | About 1,135 tokens, fresh CLI process per run | 269–294 tokens/s · first token in 3.9–4.2 s |
| [Generation](docs/releases/engine/release-engine-v2.0.32.md#performance) | Coding prompt through the bridge, temperature 1, 1,200 tokens, four passes per setting | Mean 37.6 tokens/s with DFlash2 (32.9–40.2), 28.4 with prompt lookup alone (28.3–28.5) |

[Measurement journal](opti.md) · [Engine release notes](docs/releases/engine/README.md)

</details>

## Connect your tools

Open **Server**, select a model and start it. The Mac engine supports OpenAI Chat Completions, Anthropic Messages and Ollama clients.

[Zed](docs/integrations.md#zed) · [Continue](docs/integrations.md#continue) · [Claude Code](docs/integrations.md#claude-code) · [OpenCode](docs/integrations.md#opencode) · [Ollama](docs/integrations.md#ollama-clients) · [Command line](docs/desktop/cli.md)

<details>
<summary><strong>Send a request with curl</strong></summary>

Set `TRELLIS_KEY` to the key shown in Server. The default port is 8000. The Mac server uses the loaded model, so you can use `local` as its name.

```sh
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $TRELLIS_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Explain a ring buffer."}]
  }'
```

See [client compatibility](docs/integrations.md#what-works-today) for streaming, tool calls and supported parameters.

</details>

**Privacy.** Inference runs on your machine. Model downloads, update checks, web access and remote tools use the network. In Agent you can control file access, command execution and internet access separately.

## Build from source

```sh
git clone https://github.com/0xZKnw/trellis.git
cd trellis
```

[Set up your environment](CONTRIBUTING.md#set-up-a-development-checkout) · [Build a package](CONTRIBUTING.md#packaging) · [Run the tests](CONTRIBUTING.md#run-the-checks-relevant-to-your-change)

<details>
<summary><strong>Repository map</strong></summary>

| Component | Source |
| :--- | :--- |
| macOS | [Rune Desktop](apps/MLXL3Rune/README.md) · [Rust runtime, CLI and Metal kernels](native/README.md) |
| Windows | [Tauri Desktop](apps/MLXL3Windows) · [ExLlamaV3 worker](engines/exl3) |
| Development | [Tests](tests) · [Benchmarks](benchmarks) · [Packaging](scripts) · [CI](.github/workflows) |
| Distribution | [Website and installer](website) · [Homebrew](https://github.com/0xZKnw/homebrew-mlxl3) |

</details>

## Community

Ask for help on [Discord](https://discord.gg/9hU46NVNnY), [report a bug](https://github.com/0xZKnw/trellis/issues/new/choose) or [contribute](CONTRIBUTING.md) in English or French. Please [report security issues privately](SECURITY.md).

Created by [0xZKnw](https://github.com/0xZKnw) with major contributions from [Lucas Bauduin](https://github.com/HENK0O) and [the Trellis contributors](https://github.com/0xZKnw/trellis/graphs/contributors).

<details>
<summary>Open source credits</summary>

Trellis builds on [Rune](https://github.com/anomalyco/rune) (macOS interface), [Apple MLX](https://github.com/ml-explore/mlx) (array runtime), [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (the EXL3 format and the Windows engine), [PonyExl3](https://github.com/beamivalice/PonyExl3) (the conversion pipeline our native converter was ported from), [MTPLX](https://github.com/youssofal/mtplx) and [TensorFold](https://github.com/ashhart/TensorFold) (speculative decoding references), [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (agent tool design), [MFLUX](https://github.com/mflux-community/mflux) (image pipeline), [minijinja](https://github.com/mitsuhiko/minijinja) (chat templates), [Tauri](https://tauri.app/) and [SwiftMath](https://github.com/mgriebling/SwiftMath) (math rendering). Thanks to the model authors and quantizers whose checkpoints the app recommends.

</details>

## License

[GNU GPL v3 or later](LICENSE). Releases before December 1, 2026 retain their [original MIT license](LICENSES/MLXL3-MIT.txt). [Third-party components](THIRD_PARTY_NOTICES.md) and model weights have their own licenses.
