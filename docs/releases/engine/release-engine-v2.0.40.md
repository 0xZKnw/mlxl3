# MLXL3 Engine 2.0.40

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Flash Next Agent turns reuse their prompt state between tool calls, chat markers typed in a message can no longer open a turn of their own, and `/v1/chat/completions` accepts more OpenAI fields.**

## Security

- **Control-token prompt injection is closed.** A chat marker such as `<|im_start|>` typed in a message, an attached file, a tool result or an MCP tool description was tokenized as the control token itself and could open a turn of its own. System, user and tool text and every string of the tool definitions are now rendered with those markers made literal (a zero-width space after the first character). Assistant messages keep their markers (thinking, tool calls).
- **Keyless local servers no longer answer any web page.** Without an API key, `Host` and `Origin` must now be this machine; with a key nothing changes. API keys are compared in constant time.

## New

- **Flash Next prompt reuse between Agent tool calls.** When the full token prefix and the model's committed position match, an Agent step on Qwen 3.8 Flash Next resumes its prompt state instead of reading the whole conversation again; otherwise it falls back to a full prefill. This also covers the DFlash2 drafter state. The `ready` event advertises support for the loaded profile; API clients can request it with `live_prompt_cache`.
- **Per-message thinking targets for Agent.** A request can ask for a thinking target (256, 1,024 or 4,096 tokens); the bridge reserves room for the answer and limits the target to the available context. Without the field nothing changes.
- **Experimental cold prefill for Flash Next** (`MLXL3_FLASH_COLD_PREFILL=1`, off by default). Groups eligible fresh prompts of 64 to 512 tokens with the 3 GiB expert-cache layout; resumed Agent suffixes keep the serial path.
- **`/v1/chat/completions` accepts more OpenAI fields:**
  - `top_p` in (0, 1] and `presence_penalty` in [−2, 2], with the bridge sampler's own bounds (previously refused unless 1 and 0);
  - `reasoning_effort`, checked against the levels the loaded chat template actually renders (reported in `ready` as `reasoning_effort_template_levels`), with a 400 before inference for an unsupported level;
  - `chat_template_kwargs.preserve_thinking` (`true`/`false`); other keys are refused with a 400.
  - `/v1/capabilities` reports all of them.
- **Inkling 2 tool-call blocks on rounds without tools are rescued.** On a round that offers no tools (every `/v1/chat/completions` request, Chat mode with no tool allowed), a tool-call block the model writes anyway is shown as a fenced code block or a readable note instead of raw markup. Tokens, sampling and caches are untouched. `MLXL3_INKLING_STRAY_CALLS=0` turns it off.
- **Inkling vision weights released in memory-saving mode.** In Desktop's Memory saving mode, Inkling's vision encoder is released once the image features are evaluated and reloaded for the next image.

## Performance

Figures come from the pull requests that introduced each change (Apple M5, 24 GB, MLX 0.32.2). **They were not measured again on this archive.**

- Flash Next Agent prompt reuse ([#215](https://github.com/0xZKnw/mlxl3/pull/215), Qwen 3.8 Flash Next EXL3 2.05 bpw, one three-tool task, same binary): task wall time 385.15 s → 95.62 s, evaluated prompt tokens 1,859 → 459, same tool results and final token hash. With DFlash2 ([#216](https://github.com/0xZKnw/mlxl3/pull/216), ABBA): median task time 449.66 s → 118.53 s.
- Flash Next cold prefill ([#218](https://github.com/0xZKnw/mlxl3/pull/218), CLI, 32 generated tokens, one document, on AC): median wall time including load 94.35 s → 52.02 s, identical text. Agent timing inconclusive.
- Inkling vision release ([#221](https://github.com/0xZKnw/mlxl3/pull/221), Inkling 2 Mini EXL3 3.33 bpw): peak footprint during a text request after an image 15,537.6 → 14,887.6 MiB, same token fingerprints.

## Installation and compatibility

Install the archive through the Desktop engine updater, or extract all its files into the same directory. It requires Apple Silicon and macOS 26.2 or later, and its manifest requires Desktop 1.4.0 or later. The archive is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security. The bridge protocol is unchanged (1); new request fields are optional. [Desktop 2.2.0](https://github.com/0xZKnw/mlxl3/releases/tag/v2.2.0) bundles this engine.

## Verification and limits

**Most checks were skipped at the maintainer's request to publish quickly.** Each change was checked in its own pull request before merge (see the PRs for their tests, oracles and Kani harnesses).

- On the released sources: the shipped `mlx,chat` engine was built by the release script; the archive was checked as described under Artifacts.
- **Not run on the released sources:** `cargo test` suites, GPU tests, Kani, any model run with this archive. CI of `main` for this source had not finished when this release was published, and `Regression checks` already failed on the two previous `main` commits (one `studio-modes-check` assertion of the Lab, "Reject two identical targets").

## Artifacts

| File | Size | SHA-256 |
|---|---|---|
| `MLXL3-Engine-v2.0.40-arm64.tar.gz` | 69,381,146 bytes | `a1259b6b6f0c1c415f49918fe25954041740cb0552e24ccba7a34fcd4dfb866f` |
| `MLXL3-Engine-v2.0.40-arm64.tar.gz.sha256` | 100 bytes | |

Source: `3a8f8d7cc` (tag `engine-v2.0.40`). The archive was extracted into a new directory: `mlxl3` passes a strict signature check and is arm64 (15,716,304 bytes, SHA-256 `c8f0dc8e0c155491d305acdc4a88333ae719a3cd439f731e2e80d8419fe25008`); `mlxl3 runtime-info` reports version 2.0.40, commit `3a8f8d7cc828`, backend `mlx`, bridge protocol 1. Its five files are identical to those bundled in Desktop 2.2.0. **No model was loaded with this binary.**

## Thanks

- [HENK0O](https://github.com/HENK0O) for Flash Next prompt reuse ([#215](https://github.com/0xZKnw/mlxl3/pull/215), [#216](https://github.com/0xZKnw/mlxl3/pull/216)), Agent thinking targets ([#217](https://github.com/0xZKnw/mlxl3/pull/217)), the cold-prefill profile ([#218](https://github.com/0xZKnw/mlxl3/pull/218)) and the Inkling vision release ([#221](https://github.com/0xZKnw/mlxl3/pull/221)).
- [EnriqueGalindo](https://github.com/EnriqueGalindo) for `preserve_thinking` ([#222](https://github.com/0xZKnw/mlxl3/pull/222)) and `reasoning_effort` ([#223](https://github.com/0xZKnw/mlxl3/pull/223)) on the OpenAI server.
- [0xZKnw](https://github.com/0xZKnw) for `top_p`/`presence_penalty` ([#227](https://github.com/0xZKnw/mlxl3/pull/227)), the stray-call rescue ([#237](https://github.com/0xZKnw/mlxl3/pull/237)), the security audit ([#238](https://github.com/0xZKnw/mlxl3/pull/238)) and the request to publish.
- professorpalmer and [MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) (Apache-2.0) for the stray-call reading rules this follows.
- Runtime: [Apple MLX](https://github.com/ml-explore/mlx), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [minijinja](https://github.com/mitsuhiko/minijinja).
