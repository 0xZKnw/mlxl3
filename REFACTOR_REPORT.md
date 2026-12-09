# Refactor report — dead code and test-suite hardening

Status: **Phase 0 (baseline) — nothing modified yet.** Phases 1–3 wait for approval.

## Source measured

| Item | Value |
| --- | --- |
| Commit | `origin/main` = `62754f63aa9b45052868ecc70fccfab474ffad4d` (engine 2.0.64 / Desktop 2.5.20), fetched 2026-12-09 |
| Checkout | fresh worktree `/Users/justin/Documents/mix-refactor`, branch `claude/refactor-baseline`, no local change |
| Machine | Apple Silicon Mac, macOS 27.2; other apps and another session's Swift build were running (local timings are indicative only) |
| Rust | stable (rustc from `rustup` default), nightly-2026-08-21 for branch coverage only |
| Python | main checkout `.venv` (Python 3.12.16); coverage/vulture/pytest-cov/pytest-xdist installed `--no-deps` into a scratch directory, not into the venv |
| Node | v24.20.0 |

## Stacks and tools chosen

| Stack | Where | Tests | Coverage | Mutation | Dead code |
| --- | --- | --- | --- | --- | --- |
| Rust engine (`mlxl3-native`) | `native/`, `tests/*.rs`, `build.rs` | `cargo test` (+ Kani proofs in CI) | `cargo-llvm-cov` 0.9.4 (lines/regions on stable, branches on nightly) | `cargo-mutants` 27.1.0 | `rustc`/`clippy -D warnings` (already in CI), `cargo-machete` 0.10.1, a reference-count script over `pub` items |
| Rust Windows core / Tauri | `apps/MLXL3Windows/core`, `src-tauri` | `cargo test` | not measured | not measured | `cargo-machete` |
| Python tooling | `src/`, `scripts/`, `benchmarks/`, `engines/` + `tests/test_*.py` | `pytest` (+ xdist) | `coverage.py` 7.18 via `pytest-cov` (branch mode) | **not run** (mutmut not installed; see plan) | `ruff` F401/F811/F841/F821, `vulture` 2.16 |
| Swift Desktop | `apps/MLXL3Studio`, `tests/*.swift` | 58 `swiftc` check programs (`scripts/check-desktop.sh`) | **not measured** (no coverage tooling for these script checks) | not run | **not measured** (Periphery not installed) |
| Windows UI (JS) | `apps/MLXL3Windows/src`, `tests/*.test.js` | `node --test` | `node --experimental-test-coverage` | not run (Stryker needs an npm install) | export reference count |
| Website | `website/` | `node --test` with Playwright | not measured (Playwright not installed locally) | not run | not measured |

## Baseline (before)

### Test count and test LOC

| Suite | Tests declared | Run locally (variant) | Result | Test LOC |
| --- | --- | --- | --- | --- |
| Rust engine | 1 671 `#[test]` (648 `#[ignore]`, mostly GPU/physical), 414 `#[kani::proof]` | `cargo test --locked --no-default-features --features chat` (CI Linux variant) | **909 passed, 0 failed, 25 ignored** in unfiltered suites, plus 16 filtered child re-runs (lib 737+19, bin 78+3, `contracts` 17, `openai_transport` 76+3, `quantize_fixtures` 1, `quantize_cli`/`quantize_fixtures`/`runtime_gpu` 0 in this variant) | 82 050 lines in `#[cfg(test)]` code under `native/src` (60 separate test files) + 2 251 in `native/tests` and `tests/*.rs`; 8 662 lines of `#[cfg(kani)]` code |
| Rust Windows core | 122 `#[test]` (+2 in `src-tauri`) | `cargo test --locked` in `apps/MLXL3Windows/core` | 135 passed, 0 failed | 4 006 in-module + 329 in `core/tests` |
| Python | 984 `def test_` in 105 files | `pytest -n 6` (CI uses `-n auto`) | **2 841 passed, 146 skipped** (torch, local models, compiled MLX helper), 492 subtests | 27 514 |
| Swift Desktop | 58 check programs in `tests/*.swift` (~2 700 `check`/`expect`/`assert` calls) | **not run locally** (CI: ~59 job-minutes) | CI `desktop-units` green on the scheduled run of `62754f63a` | 20 932 |
| Windows UI (JS) | 96 `node:test` tests in 11 files | `node --test tests/*.test.js` | 96 passed | 1 436 |
| Website | `test.mjs`, `installer.test.mjs` | **not run** (Playwright absent locally) | CI green on `b25924f0d` | not counted |

The `mlx,chat` engine variant (the shipped one, 83 428 lines gated on `feature = "mlx"`) was **not run locally** in this baseline; CI runs its CPU tests (`--min-passed 900`).

### Production LOC (for scale)

| Area | Lines |
| --- | --- |
| `native/src` total / minus test and Kani code | 229 289 / ≈138 600 |
| … of which gated only on `feature = "mlx"` | 83 428 |
| … of which gated only on `direct-metal` (macOS) | 35 582 (`gpu/` 32 927, `convert_model` 2 360, `convert_module` 295) |
| Windows core + Tauri Rust (non-test) | ≈10 400 |
| Python `src/` / `scripts`+`benchmarks`+`engines` | 417 / 27 496 |
| Swift `apps/MLXL3Studio/Sources` | 39 736 |
| Windows UI JS `apps/MLXL3Windows/src` | 4 662 |

### Coverage

| Suite | Scope instrumented | Line | Branch | Other |
| --- | --- | --- | --- | --- |
| Rust engine, `chat` variant | 97 files / 43 445 lines compiled without `mlx`/`direct-metal` | **90.5 %** (39 305/43 445) | **81.8 %** (6 200/7 578, nightly `--branch`) | functions 90.1 %, regions 88.5 % |
| Python | in-process only (scripts run as subprocesses are not counted) | **47.0 %** (6 988/14 666) | **45.4 %** (2 495/5 496) | `src` 75.3 % / `scripts` 51.9 % / `benchmarks` 31.9 % lines |
| Windows UI JS | files imported by tests | **96.4 %** | **93.0 %** | functions 95.4 %; `app.js` (2 507 lines) is imported by no test, so it is outside this figure (0 %) |
| Swift, Windows Rust, website | — | not measured | not measured | |

Critical engine modules (`chat` variant, lines): `tool_call` 98.7 %, `structured` 98.2 %, `prefix_store` 98.5 %, `live_cache` 100 %, `stop_sequences` 100 %, `openai_io` 95.5 %, `vision_input` 95.2 %, `sampling` 93.0 %, `checkpoint` 91.5 %, `mcp` 91.0 %, `openai` 89.5 %, `codec` 87.7 %, `tokenizer` 85.2 %, `hub` 69.7 %.

### Mutation score

`cargo-mutants` 27.1.0, `chat` variant, 5 modules only (a full run is ≈3 h+ on this machine). Protocol, reused unchanged for every later comparison:

- `stop_sequences`: `--lib` suite minus `flash_cache_profile` and `d1_parsing` (`-j 3`);
- `checkpoint`, `live_cache`, `prefix_store`: `--lib` filtered to `checkpoint:: prefix_store:: live_cache::` (tests of these modules only, `-j 5`);
- `openai_io`: the `openai_transport` integration test, which compiles `openai.rs`/`openai_io.rs` (`-j 3`).

Score = (caught + timeout) / (caught + missed + timeout); unviable mutants excluded.

| Module | Mutants | Caught | Timeout | Missed | Unviable | Score |
| --- | --- | --- | --- | --- | --- | --- |
| `stop_sequences.rs` | 29 | 25 | 2 | 2 | 0 | **93.1 %** |
| `prefix_store.rs` | 93 | 76 | 0 | 3 | 14 | **96.2 %** |
| `openai_io.rs` | 43 | 7 | 3 | 3 | 30 | **76.9 %** |
| `live_cache.rs` | 79 | 52 | 0 | 27 | 0 | **65.8 %** |
| `checkpoint.rs` | 57 | 15 | 0 | 36 | 6 | **29.4 %** |
| **Total** | 301 | 175 | 5 | 71 | 50 | **71.7 %** |

Reading the misses (lower bound: tests outside the filter may kill some):

- `checkpoint.rs`: `dtype_size` arms, `TensorInfo::read_bytes`/`read_u16`, `indexed_shard_names`, `flash_expert_records`, and the boolean conditions of `inspect`, `inspect_dense` and `artifact_key` survive the module's 2 tests. It parses untrusted checkpoint files: first target for new behavior tests (malformed headers, offsets, dtypes, shard indexes), not for deletion.
- `live_cache.rs`: the 27 misses are in `flash_agent_cache_requires_…`, `flash_draft_live_offset_requires_…` and `live_start_requires_exact_tokens_and_committed_offset`, contract functions checked by Kani proofs, which mutation testing does not run. Not a test gap to fill with copies; the Kani job is their oracle.
- `openai_io.rs`: `DeadlineIo::is_write_vectored` and `poll_shutdown` (HTTP transport wrapper).
- `stop_sequences.rs`: two arithmetic mutants in `StopWatch::feed` (lines 89 and 92).
- `prefix_store.rs`: `evict` boundary (`>` vs `>=`, `-=`) and a shift at line 434.

Not run (time): `tool_call` (367 mutants), `structured` (203), `tokenizer` (166), `codec` (293), `sampling`, `hub`, `vision_input`, `openai`, and any Python, Swift or JS mutation.

### CI runtime

Job-minutes of the scheduled full runs (all paths) on `62754f63a`, 2026-12-09:

| Workflow | Jobs | Job-minutes |
| --- | --- | --- |
| Kani proofs | 6 parts | 122.2 |
| Desktop checks | units (app) 42.7, units (preferences) 16.2, sdk27 4.0 | 62.9 |
| Native Rust checks | macOS 14.2, Linux 5.2, mlx-package 6.1 | 25.5 |
| Regression checks | python-tools 5.4, pytest 2.9 | 8.3 |
| EXL3 conversion contracts | | 8.0 |
| Website / Windows Desktop (push runs on `b25924f0d`, wall) | | 14.6 / 7.6 |
| **Total** | | **≈249 job-minutes**; longest workflow ≈43 min wall |

Local wall times (machine under other load, indicative): Rust `chat` lib suite 64 s of test execution (one test alone takes 73 s CPU: `flash_cache_profile::profile53::…held_out_routes…`), `cargo llvm-cov` 86 s, pytest with coverage 146 s, JS UI 1.5 s, Windows core 24 s with build.

Known flaky test on `main`: `tests/test_native_ar_profile.py::…test_recording_window_integer_boundaries…` failed on the push run of `62754f63a` (“profile child cleanup failed”) and passed on the scheduled run and locally. Pre-existing, not touched.

## Dead-code candidates (static tools, nothing deleted)

| Tool | Scope | Finding |
| --- | --- | --- |
| `rustc`/`clippy -D warnings` | every CI variant | already enforced: no private dead code in compiled variants |
| `cargo-machete` | root crate, Windows `core`, `src-tauri` | **no unused dependency**. It flags archived crate copies under `docs/measurements/{mia-prefill-20261027,decode-research-r2-20261116}` (partial source snapshots kept as evidence: not code to clean) |
| reference count of `pub` items (`native/src`, all Rust in repo, comments included) | 12 items never referenced anywhere: `qwen35::supports_dflash`, `d1::picture_markup`, `inkling2_dflash2::batches_context`, `array::{clamp_min, astype_f16, kernel_key}`, `dflash::{DYNAMIC, INTERMEDIATE, row_argmax}`, `inkling2_draft::GREEDY_8BIT_COSTS`, `flash_support::{NGRAM_DIM, NGRAM_WORDS}` |
| same, outside test/Kani code | 38 items referenced only by tests or Kani (list in appendix A) — **needs human decision**: test-only helpers or oracles, not necessarily dead |
| `ruff` F401/F811/F841/F821 | Python | 0 |
| `vulture` ≥ 80 % | Python | 42 hits, all false positives (pytest fixtures used for side effects, `urllib` handler signatures) |
| `vulture` ≥ 60 % (without `tests/`) | Python | 11 functions/methods, e.g. `src/mlxl3_quantizer/transforms.py::{public_matrix_to_inner_native, public_activations_to_inner_native}`, `capture.py::read_native_capture`, `scripts/check_flash_drafts.py::native_diagnostic` — may be used by tests or by name; needs checking |
| export reference count | Windows UI JS | 6 exports used only by tests (`ICONS`, `LICENSE_ID`, `GREETING_POOLS`, `LANGUAGES`, `KEYS`, `profileSampling`) — test seams, keep |

Large structural items that only a human can decide (not candidates for automatic deletion):

- the suspended direct-Metal engine (`gpu/`, 32 927 lines, default feature `direct-metal`): the EXL3 converter (`quantize` CLI) still uses it and CI keeps it compilable;
- “legacy” paths kept on purpose as oracles or for old file formats (`router::topk_legacy`, `ssd_reads::legacy_bytes`, `codec` legacy headers, Ollama legacy endpoints);
- `docs/measurements/` (5 132 files, including archived source copies): evidence required by `AGENTS.md`.

## Plan (awaiting approval)

### Phase 1 — Dead code (small batches, one area per commit)

1. Delete the 12 never-referenced `pub` items above, one module per commit. Justification for each: the reference count (0 uses in the repo, comments included) **and** a clean build of every variant CI builds: `cargo clippy --all-targets -D warnings` for `chat`, `mlx,chat`, `direct-metal,chat` and `hybrid-dispatch`, plus `cargo test` (`chat`) and the Kani job in CI for `#[cfg(kani)]` code. No `#[no_mangle]`/`extern "C"` item is in the list.
2. Python: delete a `vulture` 60 % function only if `rg` finds no other use (including tests, string dispatch, CLI entry points); otherwise list it under “needs human decision”.
3. No change to the direct-Metal engine, the legacy oracles or `docs/measurements`: listed for a human decision.
4. Legacy APIs that have a newer replacement: none is marked `#[deprecated]`; I will list the pairs I find (old path → replacement) before removing anything.

### Phase 2 — Tests

1. Classify the tests of the modules under mutation (a–e of the brief) with their mutation result per test (which mutants each test kills).
2. Fill the surviving mutants first with behavior tests (one test per real gap), then propose deleting only tests that kill no mutant the others do not already kill, never tests on security, untrusted parsing (tool calls, JSON, chat templates, HTTP), concurrency, caches, or regressions.
3. Re-run `cargo-mutants` on the touched module after each batch; restore or strengthen tests if the score falls below the baseline.

### Phase 3 — Gates

- CI: `cargo-machete` on the three Rust crates; `ruff` unused rules (F401/F841) over the Python tree; a line-coverage floor for the `chat` engine variant (start at the baseline rounded down, e.g. 90 %); `cargo-mutants` on the modules measured here, in a scheduled job (score floor = baseline), not on every PR, because it takes tens of minutes.
- Not proposed: a coverage floor for Python (47 % in-process only, many scripts run as subprocesses) until subprocess coverage is collected.

### Limits of this baseline

- Mutation covers only the modules listed, with the `chat` lib tests (integration tests and the slow tests named in the command skipped); the score is a lower bound for those modules.
- Swift, website, Windows Rust coverage and mutation, Python mutation and the `mlx,chat` variant were not measured.
- Local timings were taken with other applications running.

## Appendix A — `pub` items referenced only by tests or Kani

`qwen35::{verify_tokens_exact, supports_dflash}`, `speculation_plan::{measured_depth, suffix_proposals}`, `checkpoint::read_u16`, `inkling2::load_with`, `d1::picture_markup`, `speculative::speculative_cycles`, `unlimited_svg_vision::clip_from_sam`, `gated_delta::step_with_gates_history`, `inkling2_dflash2::batches_context`, `array::{clamp_min, astype_f16, kernel_key}`, `codec::reconstruct_inner_half`, `dflash::{LAYERS, DYNAMIC, INTERMEDIATE, TARGET_HIDDEN, row_argmax}`, `lfm2::lazy_embeddings`, `qwen4_moe::forget_encoded_images`, `inkling2_draft::{with_overlap, looks_up, with_coupling, with_ratio, with_device_rounds, GREEDY_8BIT_COSTS, generate_greedy}`, `flash_support::{NGRAM_DIM, NGRAM_WORDS, publish_prefetch}`, `gpu::memory::admitted_mtp_depth`, `gpu::ldlq::ldlq_matrix`, `gpu::qwen::layer_trace`, `gpu::model_ops::{model_rms, model_dense, model_gqa}`.

Raw outputs (scratch, may be cleared on reboot): `/private/tmp/claude-501/s/858827806103/scratchpad/base/`.

## Phase 1 — Dead code (done)

Justification for every deletion: zero references in the repository besides the definition (reference count over every Rust file, comments, Kani and test code included; no `#[no_mangle]`/`extern "C"`), then `cargo clippy --locked --all-targets -- -D warnings` clean for `chat`, `mlx,chat`, `direct-metal,chat`, `hybrid-dispatch` and `mlx,direct-metal,chat`, and the test suites below.

| Item | File | Tool |
| --- | --- | --- |
| `Array::clamp_min`, `Array::astype_f16`, `kernel_key` | `native/src/array.rs` | reference count + rustc/clippy, all variants |
| `picture_markup` | `native/src/d1.rs` | same |
| `DYNAMIC`, `INTERMEDIATE`, `DFlashWeights::row_argmax` | `native/src/dflash.rs` | same |
| `NGRAM_DIM`, `NGRAM_WORDS` | `native/src/flash_support.rs` | same |
| `Inkling2Dflash2::batches_context` | `native/src/inkling2_dflash2.rs` | same |
| `Qwen35Moe::supports_dflash` | `native/src/qwen35.rs` | same |

102 lines removed. Public behavior is unchanged: none of these items was reachable from the CLI, the HTTP API, the bridge or the Desktop app.

Kept, needs human decision:

- `inkling2_draft::GREEDY_8BIT_COSTS`: unused, but it is the measured cost table of a rejected trial (P10b); deleting it loses the number its comment documents.
- Code left unreachable by the deletions, not flagged by any tool: MLX bridge op `44` (`mx::maximum` with a scalar) in `native/ffi/mlx_bridge.cpp`, only called by `clamp_min`; stage `DFLASH_STAGE == 4` (`mlxl3_dflash_target_argmax_v1`) in `native/shaders/dflash_select.metal`, only compiled by `row_argmax`.
- The 38 `pub` items used only by tests or Kani (appendix A).
- Python `vulture` 60 % candidates: all are used by tests (`tests/test_native_transforms.py`, `test_native_capture.py`, `test_flash_drafts.py`, `test_exl3_moe_calibration.py`, `test_lfm25_v3_calibration.py`, `test_image21_edit_vision.py`) and `prepare_edit_vision` is also called by `Image21/render.py`; `_body` is a dynamic chat-template hook. Nothing deleted.
- Legacy APIs with a newer replacement: none is marked `#[deprecated]`; the `legacy` paths found (`router::topk_legacy`, `ssd_reads::legacy_bytes`, codec legacy headers, Ollama `/api/embeddings`) are oracles or old-format/public endpoints, so removing them changes behavior or loses an oracle.

Checks after the deletions (same commit as the base plus these deletions):

| Check | Result |
| --- | --- |
| `cargo fmt --check` | clean |
| `cargo clippy --locked --all-targets -- -D warnings`, 5 variants | clean (only the pre-existing future-incompat notice for the `block` 0.1.6 dependency) |
| `cargo test --locked --no-default-features --features chat` | 909 passed, 0 failed, 25 ignored (= baseline) |
| `cargo test --locked --lib --bin mlxl3-rs --features mlx,chat -- --test-threads=1` + `scripts/check_test_counts.py --suites 2 --min-passed 900` | 971 passed, 0 failed, 504 ignored; count check passed |
| Kani | not run locally (the CI `kani.yml` job covers it); no `#[cfg(kani)]` code referenced a deleted item |
| Physical GPU / bridge request | not run: no deleted item was reachable from a runtime path |

## Phase 2 — Tests (done for the five measured modules)

### Baseline correction

Two kinds of “missed” mutants in the Phase 0 table could never be killed by a test, because the mutated code is not compiled in the `chat` test build:

- `live_cache.rs`: all 27 missed mutants are inside `#[kani::proof]` harnesses (`cfg(kani)` only). Their oracle is the CI Kani job. The module's real score is **52/52 = 100 %**.
- `checkpoint.rs`: 2 mutants in `flash_expert_records`, compiled only with `mlx` or `direct-metal`.

`checkpoint.rs` is mostly tested by `native/tests/contracts.rs`, which the module filter excluded. Its baseline was re-measured on the Phase 1 tree (`66f110939` before the rebase onto `59867bca5`, same content as `2723df27f`) with `--lib --test contracts` (slow unrelated tests skipped as in the `stop_sequences` protocol): **64.7 %** (33 caught, 18 missed, 6 unviable), instead of 29.4 %.

### New behavior tests (written before any deletion)

| Module | Test | Behavior locked |
| --- | --- | --- |
| `checkpoint` (`native/tests/contracts.rs`) | `shards_named_by_the_index_load_whatever_their_file_names` | a shard is read when the index names it, whatever its file name, and not otherwise |
| | `every_tokenizer_file_kind_counts_as_a_tokenizer` | `tokenizer*`, `*.model` and `vocab.json` each satisfy the tokenizer check; other files do not |
| | `qwen4_moe_loads_its_ngram_table_but_not_the_qwen4_exp_mixer_patch` | sidecar selection per model family |
| | `only_lfm2_moe_feed_forward_router_biases_resolve_under_their_stored_name` | the `gate.expert_bias` alias is limited to `lfm2_moe` and `model.layers.*.feed_forward.*` |
| | `dense_checkpoints_read_only_model_shards` | `inspect_dense` ignores non-`model*` and non-safetensors files |
| | `artifact_key_follows_model_files_and_ignores_the_rest` | the revision key used by MTP tuning and the direct bridge changes with `.json`/`.safetensors`/`.bin` files, not with others, and differs per folder |
| `stop_sequences` | `a_tail_cut_inside_a_character_moves_forward_and_stays_within_the_bound` | the kept tail never exceeds `longest - 1` bytes when the cut falls inside a character |
| `prefix_store` | `one_eviction_removes_as_many_old_entries_as_the_budget_needs` | one eviction pass frees several entries; plus `DEFAULT_BUDGET` = 4 GiB asserted in `budget_setting_is_strict` |
| `openai_io` | `shutdown_reaches_the_socket_so_the_peer_sees_the_end`, `vectored_writes_are_reported_as_the_socket_reports_them` | shutdown and the vectored-write flag reach the wrapped socket |

### Mutation score after (same protocol per module as its baseline)

| Module | Before | After | Remaining missed |
| --- | --- | --- | --- |
| `checkpoint.rs` (lib + `contracts`) | 64.7 % (33/51) | **96.1 %** (49/51) | 2 in `flash_expert_records` (not compiled in `chat`) |
| `stop_sequences.rs` | 93.1 % | **96.6 %** (26 caught + 2 timeouts / 29) | `>` → `>=` at line 89: equivalent (`drain(..0)` is a no-op) |
| `prefix_store.rs` | 96.2 % | **98.7 %** (78/79) | `> 3600` → `>= 3600` s on a wall-clock age: not testable deterministically without a clock seam |
| `openai_io.rs` | 76.9 % | **100 %** (10 caught + 3 timeouts / 13) | none |
| `live_cache.rs` | 65.8 % (artifact) / 100 % real | unchanged | Kani harnesses only |

### Classification of the existing tests of these modules and deletions

| Module | Tests | Class | Decision |
| --- | --- | --- | --- |
| `checkpoint` | 2 in-module + 8 in `contracts` | (a) behavior on untrusted files (headers, offsets, shards, layouts) | keep: parsing of untrusted input |
| `stop_sequences` | 5 | (b) stable logic, including an exhaustive property test over all short streams | keep: request input |
| `prefix_store` | 10 | (a)/(b) persistence, damaged/foreign files, eviction, strict env parsing | keep: cache and untrusted files |
| `live_cache` | 4 tests + 3 Kani proofs | (b) safety gates of cache reuse | keep: cache safety; tests and proofs check different things (concrete cases vs bounded symbolic) |
| `openai_io` | 3 | (a) timeouts on real duplex streams | keep: concurrency |

**No test deleted.** Every existing test of these modules falls under a protected category of the brief (untrusted input, cache, concurrency or regression), and none was found duplicated (d) or trivial (e). The test suite grows by 12 tests (`chat`: 909 → 921 passed), and the mutation score rises on every measured module.

Checks: `cargo fmt --check` clean; `cargo clippy --locked --all-targets --no-default-features --features chat -- -D warnings` clean; `cargo test --locked --no-default-features --features chat`: lib 739, bin 80, `contracts` 23, `openai_transport` 78 passed, 0 failed, 25 ignored. Only tests changed, so the other variants are not affected (the touched tests compile in `chat`, which every CI variant includes).
