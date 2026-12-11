# Third-party notices

## Flash attention on Metal

The one- and two-pass attention reductions in `native/shaders/flash_qsa.metal`
follow Apple MLX 0.32.2. The sparse index kernel dispatch in
`native/src/gpu/qsa.rs` follows the device and matrix capability selection in
that version. See the [vector attention source](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/sdpa_vector.h),
[device capabilities](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/device.cpp)
and [MLX license](https://github.com/ml-explore/mlx/blob/v0.32.2/LICENSE).

## Experimental DEC-ONE arrival and exact dense finish

`native/shaders/flash_dec_one_finish.metal` adapts the device-fence and last-group
arrival protocol from [TurboEXL3](https://github.com/davidtai/turboexl3/blob/087c75724863e71710d4615453d3d131d8f7accb/src/kernels/dense/dec_gemv_arrive.metal),
Copyright (c) 2026 David Tai. Its canonical reduction and Hadamard finish reuse
the MLX 0.32.2 adaptation credited in `flash_dense_epilogue.metal`,
Copyright © 2023-2024 Apple Inc. Both contributions are MIT licensed:

The optional native AR20 kernels in `native/shaders/exl3.metal`,
`ar20_trellis.metal` and `_qmv_tile_kernel.metal` also adapt TurboEXL3's
packed-byte MUL1 sum, eight-codeword window staging, K-tile preloading and
register/SIMD Hadamard mechanisms from revision
[`c3bb0e260091709f8ad64c84d1fd02808b12dfd1`](https://github.com/davidtai/turboexl3/tree/c3bb0e260091709f8ad64c84d1fd02808b12dfd1),
especially `src/kernels/lane/helpers.metal`, `decode/gemv_core.metal` and
`decb/had128.metal`. Copyright (c) 2026 David Tai; MIT licensed under the
terms below. The native adaptations preserve MLXL3's original Half
rounding points, accumulator chains and reduction order; they do not import
TurboEXL3's deferred affine map or numerical tolerances.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Flash Next architecture and SSD integration

`native/src/qwen4.rs` and its independent verification script follow Qwen's
released Flash Next configuration and the MIT-licensed MLX-VLM 0.7.3 text
architecture, including HyperConnections, sparse attention and PLE.
`native/shaders/flash_rope.metal` adapts the text half-split MRoPE body from
MLX-VLM `models/rope_utils.py` under the same MIT license:
<https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/qwen4_exp>.
Copyright © 2025 Prince Canuma. The MIT license is provided in
`LICENSES/MLX-VLM-MIT.txt`. Existing EXL3 kernels retain their PonyExl3
attribution and Apache-2.0 license.

The SSD design was compared with the user's `localqwen3.8flash` project and
Sushi <https://github.com/beamivalice/sushi> at
`eaaca12c5508e6a24a01671384a9a41089370058` (HC, QSA, EXL3 and n-gram kernels).
Sushi kernel source has not been copied; its compiled bank/n-gram format and
optional approximate expert selection are not used by this implementation.

MLXL3 is an independent implementation that adapts algorithms and kernel
structures from the following projects.


MLXL3 is an independent implementation that adapts algorithms and kernel
structures from the following projects.

## MTPLX

Source: <https://github.com/youssofal/MTPLX>, revision
`9882703f3105363ddc37eca9f97aa09a1d387112`, Apache-2.0
(`LICENSES/Apache-2.0.txt`). Qwen MTP pre-normalization residual feedback,
device-side recursive drafting, accepted-history KV repair and warm candidate
tuning informed the independent Rust implementation. EXL3 target kernels and
exact greedy verification remain MLXL3 implementations. Upstream performance
numbers are not MLXL3 measurements.

The optional full-vocabulary affine4 draft projection and output-chunked
conversion in `scripts/experimental-draft-head.py` are independently implemented,
informed by `mtplx/draft_lm_head.py`. EXL3 reconstruction/rotations are MLXL3's
implementation; no upstream timing is treated as a local result.

The optional `native/shaders/mtp_add_rms.metal` prototype adapts
`mtplx/kernels/fused_norm.py` at that revision, preserving the rounded
residual and MLX RMSNorm reduction order. Copyright 2026 Youssof Altoukhi,
Apache-2.0. Its 5120-wide variant keeps both groups of lane values in
registers; eligibility is limited to FP16 Qwen MTP rows1..4. The engine's
`--help` and the footer of the app's Settings → License section display
"Powered by MTPLX" with the source link.

`native/src/router.rs` adapts the two-stage SIMD row-owned top-8 structure
from `mtplx/qwen_row_owned_router.py` to FP16 monotone keys, legacy tie order
and half accumulation. Copyright MTPLX contributors; Apache-2.0. The small
EXL3 verify batching uses MLXL3's own trellis kernels and arithmetic.

## OpenBMB LES

Source: <https://github.com/OpenBMB/llama.cpp-omni>, revision
`a64932ec615e1463158129feaf2f0752d0c07a2e`, especially
`docs/les/lookahead-expert-scheduling.md`, `src/models/qwen35moe.cpp`, and
`src/llama-moe-slot.cpp`. Cross-layer routing prediction and expert loading
overlapped with current-layer computation informed MLXL3's independent
experimental Rust implementation. It uses the existing EXL3 banks and
checked readers, preserving actual routing and reduction order. OpenBMB's
quantization and DSpark results are separate from MLXL3 measurements.

## Strata

Sources: <https://github.com/Niko1221/Strata>, revision
`cbfd5b926b794b356195d3cb600191b0c3567540`, and the distinct MLX project
<https://github.com/yibie/strata-mlx>, revision
`295c96594dd79cbd080052da8740b1a8e44d7d76`.
Their GPU expert planning, grouped weight reuse, streamed-cache scheduling
and host/GPU overlap informed the independently implemented Flash Next
resident-routing experiment. The comparison of implemented and outstanding
mechanisms is recorded in `docs/performance/flash-dflash/flash-next-ssd-strata-56-2026-10-20.md`.
MLXL3 preserves its EXL3 arithmetic and routing contract; Strata's source
and performance results are references, not bundled kernels or local timings.

## TensorFold

Source: <https://github.com/ashhart/TensorFold>, revision
`cb2ebf0540f42604e2759b2ddef497861e928248`, Apache-2.0
(`LICENSES/Apache-2.0.txt`). Its draft-only vocabulary pruning and grouped target-layer submission
informed independent Q4 row selection, native token-ID remapping and MLX
graph submission. The public
`src/tensorfold/families/qwen4_exp/cuda/draft_vocab.txt` list is bundled as
`native/data/qwen36_mtp_vocab.txt` (SHA-256
`88d5b483a849ae9245b78b69f41f11cdfc8b5c024f0786c1c8196263857cc93e`)
for the default Qwen3.6-35B-A3B compact MTP projection. Copyright TensorFold
contributors; Apache-2.0. No upstream implementation code is bundled.
The target retains its full vocabulary and exact verification.

## Inkling 2 Mini TensorFold recipe: stray-call rescue

Source: <https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold>, revision
`c039d7dc116f38778efbaad8aee78bc8e608aaef`, Apache-2.0 (`LICENSES/Apache-2.0.txt`).
Patch 0050 (`patches/0050-inkling2-stray-tool-calls-on-requests-with-no-tools.patch`),
designed by professorpalmer (<https://github.com/professorpalmer/kintsugi-method>) and
tested and published by MiaAI-Lab, defines how an Inkling 2 tool-call block written on a
request with no tools is returned as a fenced code block or a noted call. Its reading
rules (code argument keys, tool-name lists, Python first-line test, bare-call printing,
note text) were ported to Rust in `native/src/inkling_stray.rs`, which streams them over
MLXL3's own splitter output; javascript tools and fences longer than the code's backtick
runs are MLXL3 additions. No Zig code is bundled; the upstream measurements are not
MLXL3 results.

## Sushi

Source: <https://github.com/beamivalice/sushi>, revision
`cac6a1ed9284bcd13609eaf80ceed74e0db6cea3`, MIT (`LICENSE` at that revision).
The bounded prompt-lookup and cross-line matching concepts informed an
independent Rust implementation. Proposals still use MLXL3's exact target
verification and accepted-history KV repair. No Sushi code or kernel is bundled;
upstream throughput is not an MLXL3 measurement.

## IncoAI Splash

Source: <https://github.com/incoai/splash>.

MLXL3 reads Splash's public DFlash 2 draft package ABI and uses its published
geometry as a compatibility reference. Runtime kernels remain independently
benchmarked MLXL3 implementations and may differ from Splash. Splash is
licensed under the Apache License, Version 2.0; a copy is provided in
`LICENSES/Apache-2.0.txt`.

`native/shaders/flash_draft_ring.h` adapts the split attention and fixed-order
reduction from `runtime/metal/kernels/decode/draft.metal` at revision
`1482f6bbc2abf12375332725302019594150b6cb`. MLXL3 changes its bindings to
immutable MLX inputs, separate partial buffers, one lane and variable query
counts. `native/src/flash_draft_budget.rs` adapts that revision's single-lane
VerifyBudget cost/acceptance model to Rust, with bounded labels and verified
prefix updates. Upstream performance figures do not describe these ports.

## SGLang DFlash2 and DSpark

The experimental Flash Next draft tests in `native/src/flash_draft.rs` and
the independent NumPy oracle in `scripts/check_flash_drafts.py` implement
the DFlash2 and vanilla DSpark equations documented by SGLang, revision
`e00930c5489053f26d86b179cee0d087f846acbb`:
<https://github.com/sgl-project/sglang/tree/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/models>.
SGLang is licensed under Apache-2.0 (`LICENSES/Apache-2.0.txt`).
The locally downloaded IncoAI DFlash2 and shadowpa0327 DSpark checkpoints
are not bundled; their respective model cards document their weight licenses.

## ExLlamaV3

Source: <https://github.com/turboderp-org/exllamav3>, pinned during development
at `ca5270c4b842876ddbe9a28594fbb6eac516cdf2`.

The EXL3 serialized format, trellis codec, procedural codebooks, permutation,
Hadamard reconstruction, and CUDA kernel algorithms are derived from
ExLlamaV3.

MIT License

Copyright (c) 2025 Turboderp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## PonyExl3

Source: <https://github.com/beamivalice/PonyExl3>, pinned during development at
`8e7fa6b1556f59fc669e25087903b279b9b0346f`.

Copyright 2026 Theinruj Toranavikrai

The native Metal QMV/QMM shaders incorporate modified and independently
integrated kernel structures from PonyExl3. MLXL3 changes the
dispatch API, compile-time specialization, permutation embedding, split-K
policy, row crossover, output layout, and integration/tests. PonyExl3 is
licensed under the Apache License, Version 2.0; a copy is provided in
`LICENSES/Apache-2.0.txt`, and PonyExl3's NOTICE in `LICENSES/PonyExl3-NOTICE.txt`.

MLXL3 no longer vendors or runs PonyExl3: the former Python converter
(`src/mlxl3_quantizer/metal.py` and the PonyExl3 patches) was removed on
2026-12-08. The engine's trellis-search shaders, which adapt PonyExl3's Metal
trellis-search source (MLXL3 modifies predecessor sharing, exact codebook
lookups, backpointer storage, search ordering, synchronization and scratch
batching), keep this attribution.

## MLX Swift LM

Source: <https://github.com/ml-explore/mlx-swift-lm>, pinned during development
at `5694a2f6705f7c8b9cf195f29ec6d05938d42d22`.

The stable single-row MoE router top-k algorithm in the native Metal runtime is
an adaptation of MLX Swift LM's `MoERouterTopK.swift`. MLXL3 adds its
own runtime dispatch and EXL3 integration. MLX Swift LM is licensed under the
MIT License.

Copyright (c) 2024 ml-explore

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## MLX and MLX LM

The Flash router in `native/shaders/flash_gate.metal` follows the GEMV and
softmax reduction order in Apple's MLX 0.32.2 Metal backend. It compiles
independently using the Metal SDK. The reference implementations are in
[`gemv.h`](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/gemv.h)
and [`softmax.h`](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/softmax.h).

The scalar shared-expert switch and weighted expert reduction in
`native/shaders/flash_moe.metal` follow the arithmetic order in Apple's
[`dot.h`](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/dot.h)
and [strided reduction](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/reduction/reduce_col.h).

The direct Flash hyper-connection uses the shared GEMV body and the last-axis sum
order from Apple's [Metal row reduction](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/reduction/reduce_row.h).
Its sigmoid follows the [unary operator](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/unary_ops.h).

The direct GDN uses the previously qualified MLXL3 Flash convolution and packed
Gated DeltaNet bodies. The normalization follows Apple's [Metal RMS kernel](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/rms_norm.metal).

Sources: <https://github.com/ml-explore/mlx>, version 0.32.2, and
<https://github.com/ml-explore/mlx-lm>, version 0.32.0.

The packed Gated DeltaNet Metal kernel in
`native/shaders/gated_delta_packed.metal` is carried from MLX LM for exact
behavior during the native Rust migration. MLX LM is licensed under the MIT
License. The dense verification gate in `native/src/lfm2.rs` reproduces MLX's
GEMV reduction geometry so multi-row verification remains bit-exact; MLX is
also licensed under the MIT License. The mixed HC GEMV in
`native/shaders/flash_hc_gemv.metal` adapts the same MLX 0.32.2 GEMV
geometry and accumulation order, with FP16 weight loads and FP32 outputs;
`native/shaders/flash_hc_gemv_rows.metal` is the same body for two to four
input rows per launch (Qwen4 MTP verification).

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The native Flash QSA single-pass kernel specializes the vector SDPA implementation from [MLX 0.32.2](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/scaled_dot_product_attention/sdpa_vector.h), Copyright © 2024 Apple Inc., under the MIT license above.

The FP16 vocabulary reduction in `native/shaders/flash_logsumexp.metal` specializes Apple's looped [MLX 0.32.2 logsumexp kernel](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/logsumexp.h), Copyright © 2025 Apple Inc., under the MIT license above.

## Native Metal trellis conversion

The native tile search in `native/shaders/quantize_tiles.metal` adapts
PonyExl3's Metal reference at 8e7fa6b1556f59fc669e25087903b279b9b0346f,
Copyright 2026 Theinruj Toranavikrai, under Apache-2.0. The port preserves
the two tail-biting passes, FP16 costs and predecessor tie order. The engine
manifest includes PonyExl3's NOTICE and the Apache-2.0 license text.

## Desktop EXL3 converter and calibration corpus

Desktop's `mlxl3-convert` (the engine built with `mlx,direct-metal,chat`) ports
PonyExl3's conversion pipeline at 8e7fa6b1556f59fc669e25087903b279b9b0346f
(Hessian regularization, LDL/LDLQ, candidate measurement, bit allocation, bundle
layout) and MLXL3's LFM adapters; PonyExl3 is Apache-2.0 and the conversion
package ships its license and NOTICE (`LICENSES/Apache-2.0.txt`,
`LICENSES/PonyExl3-NOTICE.txt`). The converter is self-contained: PonyExl3 is
neither shipped nor needed to convert or to test conversions. The default
calibration text, `native/calibration/wikitext2.txt` (`calibration/wikitext2.txt`
in the package), is the WikiText-2 (raw) excerpt prepared by PonyExl3
(Salesforce/wikitext `wikitext-2-raw-v1`; Merity, Xiong, Bradbury and Socher,
"Pointer Sentinel Mixture Models", 2016), redistributed unmodified under
Creative Commons Attribution-ShareAlike 3.0; its NOTICE ships beside it.

## LFM3 / LFM3-VL architecture references

The native LFM3 text and vision implementation follows the reference model code
from [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) and
[LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B), including
`modeling_lfm3.py` and `modeling_lfm3_vl.py` (Copyright 2026 The HuggingFace Team,
Apache License 2.0). Model weights remain subject to the separate LFM Open
License v1.0 distributed with each checkpoint. The EXL3 loading conventions also
follow [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (MIT).

## Rune

The macOS desktop interface uses [Rune](https://github.com/anomalyco/rune/tree/6365b8198c58fc295ca0a532d671b5c98f9c8cb3), including Rune Kit and Rune Notify, under the MIT License. The distributed application includes Anomaly's copyright and the [license text](LICENSES/Rune-MIT.txt).

## pi coding agent

Desktop's Agent mode runs [pi](https://github.com/earendil-works/pi) 1.8.0, the
coding agent by Earendil Inc. and Mario Zechner, over its RPC protocol. The app
ships the unmodified official `pi-darwin-arm64.tar.gz` build of release
[`v1.8.0`](https://github.com/earendil-works/pi/releases/tag/v1.8.0)
(SHA-256 `d5e34f47eea56ec0aad6ef1a3bebb7256dc33392cae5b642f51a35a8443604c4`,
fetched and verified by `scripts/fetch-pi.sh`) in
`MLXL3 Desktop.app/Contents/Resources/pi`. Copyright (c) 2026 Earendil Inc.;
MIT license. The complete license is in `LICENSES/pi-MIT.txt` and is included
with the desktop app. The packages bundled inside that build keep their own
licenses, listed by the pi project.

## Marked

Model cards use [Marked 18.0.14](https://github.com/markedjs/marked/tree/v18.0.14)
to render GitHub-flavored Markdown. Copyright 2018–2026 MarkedJS and
2011–2018 Christopher Jeffrey; MIT license. The complete license is in
`apps/MLXL3Studio/Resources/marked.LICENSE` and is included with the desktop app.

## Schibsted Grotesk

Source: <https://github.com/schibsted/schibsted-grotesk>, as published in
<https://github.com/google/fonts/tree/main/ofl/schibstedgrotesk>.

MLXL3 Desktop for macOS bundles the unmodified Schibsted Grotesk variable fonts
(upright and italic) in `apps/MLXL3Studio/Resources/Fonts/`, renamed
`SchibstedGrotesk.ttf` and `SchibstedGrotesk-Italic.ttf`. It is the interface
and message typeface. Copyright 2023 The Schibsted-Grotesk Project Authors.
Licensed under the SIL Open Font License, Version 1.1; a copy is shipped next to
the fonts as `SchibstedGrotesk-OFL.txt`.

## OpenMono and OpenMono Nerd

Source: <https://github.com/anomalyco/openmono> (release v1.001).

MLXL3 Desktop for macOS bundles six unmodified OpenMono styles (Regular,
Medium, MediumItalic, SemiBold, Bold, BoldItalic) and OpenMono Nerd Regular
in `apps/MLXL3Studio/Resources/Fonts/`. OpenMono is the code typeface (code,
logs, paths, versions and the ASCII aurora); OpenMono Nerd draws the language, file and tool icons. OpenMono is derived from
Iosevka. Copyright (c) 2015-2026, Renzhi Li (aka. Belleve Invis); Copyright (c)
2025, Ahmed Hatem; Copyright (c) 2026, Anomaly. Both fonts are licensed under
the SIL Open Font License, Version 1.1; a copy is shipped next to the fonts as
`OpenMono-OFL.txt`.

OpenMono Nerd adds the Nerd Fonts icons (Nerd Fonts patcher v3.5.1), scaled to
one cell; each icon set keeps its own license (MIT, OFL-1.1, Apache-2.0,
CC-BY-4.0, Unlicense). `Fonts/OpenMonoNerd-licenses/NERD-FONTS.md` lists the
sets, their code points, copyright lines and sources, and the folder holds each
license text as published by OpenMono. MLXL3 uses Seti-UI icons (MIT, Copyright
(c) 2014 Jesse Weed), Nerd Fonts custom icons (MIT, Copyright (c) 2014 Ryan L
McIntyre) and Codicons (CC-BY-4.0, Copyright (c) Microsoft Corporation).

### QTIP Hadamard matrices

The sign matrices in `native/data/qtip_hadamards.bin` come from
[Cornell RelaxML QTIP, matmul_had.py](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/matmul_had.py).
Their rows are packed least significant bit first, with a set bit for −1. See the
[upstream license](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/LICENSE).

### FITQ decode format and test vectors

Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0. Trellis implements FITQ 1.0. The decoder constants and conformance vectors come from
[FORMAT.md](https://github.com/Morrowmake/fitq/blob/06529180b5362799fbd9252a6b619152e55c26aa/FORMAT.md),
Copyright 2026 Morrowmake, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The Rust reader and Metal code adapt the specified formulas for native execution. The JSON transcription
of the normative vectors is from [GPTQModel](https://github.com/ModelCloud/GPTQModel/blob/bb6cb7af82942165a9d513ac9e4370bb2e172866/tests/fixtures/fitq_spec_vectors.json).

The [ends conformance file](https://github.com/Morrowmake/fitq/blob/06529180b5362799fbd9252a6b619152e55c26aa/vectors/ends.fitq) is reproduced unchanged under CC BY 4.0. The projection and lookup expectations were generated with the upstream independent NumPy reader.
