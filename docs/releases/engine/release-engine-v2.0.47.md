# MLXL3 Engine 2.0.47

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **In Agent mode, the model can now see where its turn stands: each step's last tool result ends with a one-line status (step and context use), without advice.**

## New

### Agent status line

Until now the model never saw how much of its context it had used. Old tool outputs are pruned at 70 % of the context and older steps summarized at 75 %, without the model knowing. The only note it got was the round-limit note on the last allowed round.

Following the "meter" of Freehand ([arXiv:2612.02442](https://arxiv.org/abs/2612.02442)), the last tool result of each step now ends with:

```
[Status: step 5 of 256 · context 9812 of 32768 tokens (29%)]
```

- **Opt-in.** The bridge adds it only when the request carries `agent_status: true`. It is never added for client tools (the OpenAI-compatible HTTP server) or for structured JSON output. The bridge announces `agent_status_supported` in its `ready` event.
- **No advice.** The line states the step, the round limit and the context use, nothing else. It goes after the existing notes (round limit, repeated calls).
- **Prompt cache unchanged.** The line is written once and never edited, so the messages the model already read stay identical to the byte and the prompt cache still holds.
- **No extra work.** The context figure is the loop's own running estimate: the chat template is not rendered again.
- **Not shown in the UI.** The `tool_result` events carry the result without the line; the stored turn keeps what the model read.

## Installation and compatibility

Install the archive through the Desktop engine updater, or extract all its files into the same directory. It requires Apple Silicon and macOS 26.2 or later, and its manifest requires Desktop 1.4.0 or later. The archive is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security. The bridge protocol is unchanged (1). [Desktop 2.5.3](https://github.com/0xZKnw/mlxl3/releases/tag/v2.5.3) bundles this engine and turns the status line on in Agent mode.

- Clients that do not send `agent_status` get exactly the previous behaviour.
- Unknown request fields are still ignored, so a newer app talking to this engine keeps working (now covered by a test).

## Verification and limits

Details: `opti.md`, entry `AGENT-2026-12-03-STATUS-LINE`; evidence in `docs/measurements/agent-status-line-2026-12-03/`.

- **Loop tests.** The new tests drive the real turn loop with a scripted model. They check:
  - the exact text of the line and its bounds (0 %, 100 %, beyond the limit, limit 0);
  - one line per step, after the round-limit note, also on an unreadable-call note;
  - off by default and for client tools;
  - each request extends the previous one byte for byte;
  - the line never reaches the UI events.

  Five temporary mutants were all caught: line missing, flag ignored, line on the first message, wrong limit, line added twice.
- **GPU behaviour check.** Inkling 2 Mini (EXL3 3.33 bpw), real bridge and real Agent sandbox, native tools, temperature 1, 32,768-token context. One pair of runs per task (bugfix, rename, question), without then with the line:
  - all 6 runs passed their independent checks;
  - no unreadable call and no engine error;
  - the line never appeared in an answer or a call argument.

  The lower token count and time with the line (2,922 vs 3,629 tokens, 135 vs 177 s) come from 3 runs per arm and are **not claimed as a gain**.
- **Checks on the source of this change**:
  - `cargo test --no-default-features --features chat`: 873 passed, 0 failed, 22 ignored (before the last two edits of the change, whose test was rerun and passes);
  - `mlx,chat`: the bridge tests (27 passed, 6 ignored: they need an Apple GPU) and the agent loop tests (67 passed, 3 ignored);
  - `cargo clippy --all-targets -D warnings` for `chat` and `mlx,chat`, and `cargo fmt --check`: clean.
- **Not run for this release, at the maintainer's request:** the release build was not tested again, and no smoke test was run on the published binary.
- **Not verified:**
  - the effect near the pruning threshold (the test tasks are short);
  - other model families than Inkling 2 Mini;
  - Kani, which was not run.

## Artifacts

- Source: [`6ba3fbc85`](https://github.com/0xZKnw/mlxl3/commit/6ba3fbc850321fd4d935fc5bd2975587b80f3e92) (tag `engine-v2.0.47`).
- `MLXL3-Engine-v2.0.47-arm64.tar.gz`: 69,663,989 bytes, SHA-256 `eac559c1b5e59b9ebee68850b87bb9cc9514e18b5867643bdcf3a4eba6514677`.
- `MLXL3-Engine-v2.0.47-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,246,912 bytes, SHA-256 `2cc9e429f56a9cc52bbc76fbdadb8acb5a3131920aacdc7a5db18da4016f3cb1`.
  - `runtime-info`: 2.0.47, commit `6ba3fbc85032`, bridge protocol 1, MLX and chat enabled.
  - The binary is identical to the runtime bundled in Desktop 2.5.3.
- No smoke test was run on the published binary (see above).
- CI: when this was written, the GitHub runs of `main` for this source had not finished; no CI result is claimed here.

## Acknowledgements

- Zezi Zeng, Yuke Zhao, Muzhao Tian, Yifan Yang, Qi Dai, Bei Liu, Kai Qiu, Bohan Zhuang, Jihua Zhu and Chong Luo for Freehand ([arXiv:2612.02442](https://arxiv.org/abs/2612.02442), [microsoft/FreeHand](https://github.com/microsoft/FreeHand)), whose status footer this follows.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format.
- [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the pull request [#262](https://github.com/0xZKnw/mlxl3/pull/262).
