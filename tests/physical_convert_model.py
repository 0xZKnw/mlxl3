"""Byte parity of the engine's whole-model conversion against PonyExl3's e2e converter.

Physical Metal test: run alone on the GPU. Synthetic BF16 checkpoints and FP16
calibration rows are converted twice: by `mlxl3-rs convert-model`, and by the
maintained converter (`ponyexl3.cli.convert`, or the `scripts/quantize_lfm26.py`
adapter) run unchanged in a child process with its `native` search backend and the
calibration pre-placed in its work directory so the resumable pipeline skips capture.
Every output file except the two run manifests must be byte-identical, and the bit
plan, measured scores and budget accounting must be equal.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "apps/MLXL3Studio/Vendor/PonyExl3"
MANIFESTS = {"ponyexl3_convert_manifest.json", "mlxl3_convert_report.json"}
HIDDEN, INTERMEDIATE, VOCAB = 256, 512, 384


def bf16(values):
    """Round FP32 to BF16 words (nearest even)."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def write_safetensors(path, tensors):
    """Minimal independent writer: `{name: (dtype, shape, bytes)}`."""
    header, blobs, offset = {}, [], 0
    for name in sorted(tensors):
        dtype, shape, blob = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with open(path, "wb") as handle:
        handle.write(len(encoded).to_bytes(8, "little") + encoded)
        for blob in blobs:
            handle.write(blob)
    return 8 + len(encoded) + offset


def linear(rng, outputs, inputs, scale=0.02):
    weight = rng.standard_normal((outputs, inputs), dtype=np.float32) * np.float32(scale)
    weight[rng.integers(outputs)] *= np.float32(12)  # one outlier row per matrix
    return ("BF16", (outputs, inputs), bf16(weight).tobytes())


def vector(rng, size, dtype="BF16"):
    values = np.float32(1) + rng.standard_normal(size, dtype=np.float32) * np.float32(0.1)
    if dtype == "BF16":
        return ("BF16", (size,), bf16(values).tobytes())
    if dtype == "F16":
        return ("F16", (size,), values.astype("<f2").tobytes())
    return ("F32", (size,), values.astype("<f4").tobytes())


def calibration_rows(rng, rows, features):
    mix = rng.standard_normal((features, features), dtype=np.float32) / np.float32(
        np.sqrt(features)
    )
    acts = rng.standard_normal((rows, features), dtype=np.float32) @ (
        np.eye(features, dtype=np.float32) + np.float32(0.35) * mix
    )
    return acts.astype(np.float16)


def generic_checkpoint(root, rng):
    """Llama-like, untied head, 2 shards + index, F16/F32/I32 plain tensors, mtp head."""
    tensors = {
        "model.embed_tokens.weight": linear(rng, VOCAB, HIDDEN),
        "model.norm.weight": vector(rng, HIDDEN),
        "lm_head.weight": linear(rng, VOCAB, HIDDEN),
        # Non-quantized integer buffer: 2049 rounds, 65519 rounds down, 70000 overflows.
        "model.rope_buffer": (
            "I32",
            (6,),
            np.array([0, -7, 2049, 4097, 65519, 70000], "<i4").tobytes(),
        ),
        "model.mtp.fc.weight": linear(rng, 128, 128),
    }
    sizes = {"q_proj": HIDDEN, "k_proj": 128, "v_proj": 128, "o_proj": HIDDEN}
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.input_layernorm.weight"] = vector(rng, HIDDEN)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = vector(rng, HIDDEN, "F32")
        for name, outputs in sizes.items():
            tensors[f"{prefix}.self_attn.{name}.weight"] = linear(rng, outputs, HIDDEN)
        tensors[f"{prefix}.self_attn.q_proj.bias"] = vector(rng, HIDDEN, "F16")
        tensors[f"{prefix}.mlp.gate_proj.weight"] = linear(rng, INTERMEDIATE, HIDDEN)
        tensors[f"{prefix}.mlp.up_proj.weight"] = linear(rng, INTERMEDIATE, HIDDEN)
        tensors[f"{prefix}.mlp.down_proj.weight"] = linear(rng, HIDDEN, INTERMEDIATE)
    # Not a multiple of 128: stays an FP16 plain tensor.
    tensors["model.layers.1.self_attn.extra_proj.weight"] = linear(rng, 192, HIDDEN)
    names = sorted(tensors)
    weight_map, total = {}, 0
    for number, part in enumerate((names[::2], names[1::2]), start=1):
        shard = f"source-{number}.safetensors"
        total += write_safetensors(root / shard, {name: tensors[name] for name in part})
        weight_map.update(dict.fromkeys(part, shard))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map})
    )
    (root / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": HIDDEN}))
    (root / "tokenizer.json").write_text('{"version": "1.0", "model": {"type": "BPE"}}\n')
    (root / "generation_config.json").write_text('{"eos_token_id": 2}\n')
    (root / "README.md").write_text("not an asset\n")
    acts = {}
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        attention = calibration_rows(rng, 300 if layer else 160, HIDDEN)
        for name in sizes:
            acts[f"{prefix}.self_attn.{name}"] = attention
        gate = calibration_rows(rng, 260, HIDDEN)
        acts[f"{prefix}.mlp.gate_proj"] = gate
        acts[f"{prefix}.mlp.up_proj"] = gate
        acts[f"{prefix}.mlp.down_proj"] = calibration_rows(rng, 220, INTERMEDIATE)
    acts["lm_head"] = calibration_rows(rng, 200, HIDDEN)
    return acts


def lfm2_checkpoint(root, rng):
    """Dense LFM2-like, tied embeddings, one shard without index, conv + attention layers."""
    tensors = {
        "model.embed_tokens.weight": linear(rng, VOCAB, HIDDEN),
        "model.embedding_norm.weight": vector(rng, HIDDEN),
    }
    acts = {}
    for layer, kind in enumerate(("conv", "full_attention")):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.operator_norm.weight"] = vector(rng, HIDDEN)
        tensors[f"{prefix}.ffn_norm.weight"] = vector(rng, HIDDEN)
        if kind == "conv":
            tensors[f"{prefix}.conv.in_proj.weight"] = linear(rng, 3 * HIDDEN, HIDDEN)
            tensors[f"{prefix}.conv.out_proj.weight"] = linear(rng, HIDDEN, HIDDEN)
            weight = rng.standard_normal((HIDDEN, 1, 3), dtype=np.float32)
            tensors[f"{prefix}.conv.conv.weight"] = ("BF16", (HIDDEN, 1, 3), bf16(weight).tobytes())
            acts[f"{prefix}.conv.in_proj"] = calibration_rows(rng, 240, HIDDEN)
            acts[f"{prefix}.conv.out_proj"] = calibration_rows(rng, 240, HIDDEN)
        else:
            for name, outputs in {
                "q_proj": HIDDEN,
                "k_proj": 128,
                "v_proj": 128,
                "out_proj": HIDDEN,
            }.items():
                tensors[f"{prefix}.self_attn.{name}.weight"] = linear(rng, outputs, HIDDEN)
            tensors[f"{prefix}.self_attn.q_layernorm.weight"] = vector(rng, 64)
            tensors[f"{prefix}.self_attn.k_layernorm.weight"] = vector(rng, 64)
            attention = calibration_rows(rng, 200, HIDDEN)
            for name in ("q_proj", "k_proj", "v_proj"):
                acts[f"{prefix}.self_attn.{name}"] = attention
            acts[f"{prefix}.self_attn.out_proj"] = calibration_rows(rng, 200, HIDDEN)
        tensors[f"{prefix}.feed_forward.w1.weight"] = linear(rng, INTERMEDIATE, HIDDEN)
        tensors[f"{prefix}.feed_forward.w3.weight"] = linear(rng, INTERMEDIATE, HIDDEN)
        tensors[f"{prefix}.feed_forward.w2.weight"] = linear(rng, HIDDEN, INTERMEDIATE)
        ffn = calibration_rows(rng, 260, HIDDEN)
        acts[f"{prefix}.feed_forward.w1"] = ffn
        acts[f"{prefix}.feed_forward.w3"] = ffn
        acts[f"{prefix}.feed_forward.w2"] = calibration_rows(rng, 220, INTERMEDIATE)
    write_safetensors(root / "model.safetensors", tensors)
    config = {
        "model_type": "lfm2",
        "tie_word_embeddings": True,
        "layer_types": ["conv", "full_attention"],
        "hidden_size": HIDDEN,
    }
    (root / "config.json").write_text(json.dumps(config))
    (root / "tokenizer_config.json").write_text('{"model_max_length": 4096}\n')
    (root / "chat_template.jinja").write_text("{{ messages }}\n")
    (root / "LICENSE").write_text("synthetic test license\n")
    return acts


def word_tokenizer(root):
    """A word-level `tokenizer.json`: the LFM2 MoE capture tokenizes the corpus first."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "the": 1, ",": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(root / "tokenizer.json"))


def f32(values):
    values = np.asarray(values, dtype="<f4")
    return ("F32", values.shape, values.tobytes())


def experts_block(rng, tensors, acts, prefix, names, count, width=128):
    """Routed experts (`<prefix>.experts.<e>.<name>`), gate/up rows shared per expert."""
    gate, up, down = names
    for expert in range(count):
        base = f"{prefix}.experts.{expert}"
        tensors[f"{base}.{gate}.weight"] = linear(rng, width, HIDDEN)
        tensors[f"{base}.{up}.weight"] = linear(rng, width, HIDDEN)
        tensors[f"{base}.{down}.weight"] = linear(rng, HIDDEN, width)
        rows = calibration_rows(rng, 150 + 20 * expert, HIDDEN)
        acts[f"{base}.{gate}"] = rows
        acts[f"{base}.{up}"] = rows
        acts[f"{base}.{down}"] = calibration_rows(rng, 140 + 25 * expert, width)


def lfm2_moe_checkpoint(root, rng, experts=8):
    """LFM2 MoE: dense conv layer + attention layer with routed experts (9 + 3 per expert modules)."""
    tensors = {
        "model.embed_tokens.weight": linear(rng, VOCAB, HIDDEN),
        "model.embedding_norm.weight": vector(rng, HIDDEN),
    }
    acts = {}
    prefix = "model.layers.0"
    tensors[f"{prefix}.conv.in_proj.weight"] = linear(rng, 3 * HIDDEN, HIDDEN)
    tensors[f"{prefix}.conv.out_proj.weight"] = linear(rng, HIDDEN, HIDDEN)
    weight = rng.standard_normal((HIDDEN, 1, 3), dtype=np.float32)
    tensors[f"{prefix}.conv.conv.weight"] = ("BF16", (HIDDEN, 1, 3), bf16(weight).tobytes())
    acts[f"{prefix}.conv.in_proj"] = calibration_rows(rng, 240, HIDDEN)
    acts[f"{prefix}.conv.out_proj"] = calibration_rows(rng, 240, HIDDEN)
    for name, outputs in (("w1", INTERMEDIATE), ("w3", INTERMEDIATE), ("w2", HIDDEN)):
        inputs = INTERMEDIATE if name == "w2" else HIDDEN
        tensors[f"{prefix}.feed_forward.{name}.weight"] = linear(rng, outputs, inputs)
    ffn = calibration_rows(rng, 260, HIDDEN)
    acts[f"{prefix}.feed_forward.w1"] = ffn
    acts[f"{prefix}.feed_forward.w3"] = ffn
    acts[f"{prefix}.feed_forward.w2"] = calibration_rows(rng, 220, INTERMEDIATE)
    prefix = "model.layers.1"
    attention = calibration_rows(rng, 200, HIDDEN)
    for name, outputs in (
        ("q_proj", HIDDEN),
        ("k_proj", 128),
        ("v_proj", 128),
        ("out_proj", HIDDEN),
    ):
        tensors[f"{prefix}.self_attn.{name}.weight"] = linear(rng, outputs, HIDDEN)
        acts[f"{prefix}.self_attn.{name}"] = attention
    tensors[f"{prefix}.self_attn.q_layernorm.weight"] = vector(rng, 64)
    tensors[f"{prefix}.self_attn.k_layernorm.weight"] = vector(rng, 64)
    # FP32 router and bias stay FP32 in the MoE adapters' bundles.
    tensors[f"{prefix}.feed_forward.gate.weight"] = f32(rng.standard_normal((experts, HIDDEN)))
    tensors[f"{prefix}.feed_forward.expert_bias"] = f32(rng.standard_normal(experts))
    experts_block(rng, tensors, acts, f"{prefix}.feed_forward", ("w1", "w3", "w2"), experts)
    for layer in range(2):
        tensors[f"model.layers.{layer}.operator_norm.weight"] = vector(rng, HIDDEN)
        tensors[f"model.layers.{layer}.ffn_norm.weight"] = vector(rng, HIDDEN)
    write_safetensors(root / "model.safetensors", tensors)
    config = {
        "model_type": "lfm2_moe",
        "tie_word_embeddings": True,
        "num_hidden_layers": 2,
        "num_dense_layers": 1,
        "num_experts": experts,
        "layer_types": ["conv", "full_attention"],
        "hidden_size": HIDDEN,
    }
    (root / "config.json").write_text(json.dumps(config))
    (root / "LICENSE").write_text("synthetic test license\n")
    word_tokenizer(root)
    return acts


def ling_checkpoint(root, rng, experts=4):
    """Bailing hybrid: fused QKV, a dense then an MoE layer with shared experts."""
    tensors = {
        "model.word_embeddings.weight": linear(rng, VOCAB, HIDDEN),
        "model.norm.weight": vector(rng, HIDDEN),
        "lm_head.weight": linear(rng, VOCAB, HIDDEN),
    }
    acts = {"lm_head": calibration_rows(rng, 230, HIDDEN)}
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.input_layernorm.weight"] = vector(rng, HIDDEN)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = vector(rng, HIDDEN)
        tensors[f"{prefix}.attention.query_key_value.weight"] = linear(rng, 3 * 128, HIDDEN)
        tensors[f"{prefix}.attention.dense.weight"] = linear(rng, HIDDEN, HIDDEN)
        acts[f"{prefix}.attention.query_key_value"] = calibration_rows(rng, 210, HIDDEN)
        acts[f"{prefix}.attention.dense"] = calibration_rows(rng, 210, HIDDEN)
        mlp = f"{prefix}.mlp"
        if layer == 0:
            rows = calibration_rows(rng, 250, HIDDEN)
            for name in ("gate_proj", "up_proj"):
                tensors[f"{mlp}.{name}.weight"] = linear(rng, INTERMEDIATE, HIDDEN)
                acts[f"{mlp}.{name}"] = rows
            tensors[f"{mlp}.down_proj.weight"] = linear(rng, HIDDEN, INTERMEDIATE)
            acts[f"{mlp}.down_proj"] = calibration_rows(rng, 250, INTERMEDIATE)
            continue
        # Router and MLA `kv_b_proj` are never quantized; the FP32 router stays FP32.
        tensors[f"{prefix}.attention.kv_b_proj.weight"] = linear(rng, HIDDEN, 128)
        tensors[f"{mlp}.gate.weight"] = f32(rng.standard_normal((experts, HIDDEN)))
        tensors[f"{mlp}.gate.expert_bias"] = f32(rng.standard_normal(experts))
        experts_block(rng, tensors, acts, mlp, ("gate_proj", "up_proj", "down_proj"), experts)
        shared = calibration_rows(rng, 260, HIDDEN)
        for name in ("gate_proj", "up_proj"):
            tensors[f"{mlp}.shared_experts.{name}.weight"] = linear(rng, 128, HIDDEN)
            acts[f"{mlp}.shared_experts.{name}"] = shared
        tensors[f"{mlp}.shared_experts.down_proj.weight"] = linear(rng, HIDDEN, 128)
        acts[f"{mlp}.shared_experts.down_proj"] = calibration_rows(rng, 180, 128)
    names = sorted(tensors)
    weight_map, total = {}, 0
    for number, part in enumerate((names[: len(names) // 2], names[len(names) // 2 :]), start=1):
        shard = f"model-{number:05d}-of-00002.safetensors"
        total += write_safetensors(root / shard, {name: tensors[name] for name in part})
        weight_map.update(dict.fromkeys(part, shard))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map})
    )
    # Unsorted keys, `auto_map`, Python float spellings, non-ASCII text and nesting.
    (root / "config.json").write_text(
        '{"model_type": "bailing_hybrid", "auto_map": {"AutoConfig": "configuration_bailing.'
        'BailingConfig"}, "num_hidden_layers": 2, "rms_norm_eps": 1e-06, "rope_theta": '
        '10000.0, "initializer_range": 0.006, "hidden_size": 256, "description": '
        '"Ling \\u2014 synth\u00e9tique \\ud83d\\ude00", "layer_group": [1, 2.5e-5, null, true, '
        '{}], "big": 12345678901234, "neg": -0, "ratio": 1E+2}'
    )
    (root / "generation_config.json").write_text('{"eos_token_id": 2}\n')
    word_tokenizer(root)
    return acts


# name -> (family, builder, bits, head bits, codebook, shard size in GiB)
CASES = {
    "generic": ("generic", generic_checkpoint, 4.5, 6, "mcg", 0.0002),
    "lfm2": ("lfm2", lfm2_checkpoint, 4.5, 6, "mcg", 0.0003),
    "uniform": ("generic", generic_checkpoint, 4.0, 4, "mul1", 5.0),
    "lfm2_moe": ("lfm2_moe", lfm2_moe_checkpoint, 4.5, 6, "mcg", 0.0003),
    "ling": ("ling", ling_checkpoint, 3.5, 6, "mcg", 0.0003),
    # 45 modules: the second group of 32 holds experts 9-11, so a global sort would differ.
    "lfm2_moe_wide": (
        "lfm2_moe",
        lambda root, rng: lfm2_moe_checkpoint(root, rng, experts=12),
        4.5,
        6,
        "mcg",
        0.0003,
    ),
}
# Fixed per case so adding cases never changes another case's data.
SEEDS = {"generic": 0, "lfm2": 1, "uniform": 2, "lfm2_moe": 3, "ling": 4, "lfm2_moe_wide": 5}
MOE = {"lfm2_moe", "ling"}
SETS = {
    "smoke": ["lfm2"],
    "full": ["generic", "lfm2", "uniform"],
    "moe": ["lfm2_moe", "ling", "lfm2_moe_wide"],
}


def oracle_child(argv):
    """Child process: the maintained converter, unchanged except its backend choice."""
    family = argv.pop(0)
    sys.path[:0] = [str(ROOT / "src"), str(VENDOR), str(ROOT / "scripts")]
    options = dict(zip(argv[::2], argv[1::2], strict=True))
    source, work = Path(options["--in-dir"]), Path(options["--work-dir"])

    def adapter(name):
        spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    if family in MOE:
        from ponyexl3.convert.capture import default_calibration_text

        text = default_calibration_text()
        # The adapters' capture returns early on a matching `complete.json` signature
        # (`--calibration-rows 250 --calibration-seq-len 2048` defaults).
        signature = {"rows": 250, "seq_len": 2048, "max_seqs": None}
        if family == "ling":
            from ponyexl3.convert import capture
            from ponyexl3.convert.discovery import discover_exl3_module_keys

            module = adapter("quantize_ling")
            # As in the adapter: installed before `ponyexl3.cli.convert` is imported.
            capture.capture_calibration_activations = module.capture_ling
            modules = discover_exl3_module_keys(source, include_routed_experts=True)
            signature |= {
                "source": str(source.resolve()),
                "text_sha256": hashlib.sha256(Path(text).read_bytes()).hexdigest(),
            }
        else:
            from ponyexl3.convert.fixtures import SafetensorIndex

            module = adapter("quantize_lfm25_moe")
            config = json.loads((source / "config.json").read_text())
            modules = module.expected_projections(config)
            index = SafetensorIndex(source)
            signature |= module.calibration_source_identity(source, index, text)
        signature["modules"] = sorted(modules)
        (work / "calibration.safetensors" / "complete.json").write_text(json.dumps(signature))
    import ponyexl3.cli.convert as cli

    # The CLI offers auto/cpu/metal only; `native` is the per-module engine path.
    cli._resolve_search_backend = lambda _value: "native"
    if family == "lfm2":
        entry = adapter("quantize_lfm26").main
    elif family in MOE:
        entry = module.main
    else:
        entry = cli.main
    sys.argv = ["convert", *argv]
    code = entry()
    print(json.dumps({"mlx_imported": "mlx.core" in sys.modules}), file=sys.stderr)
    raise SystemExit(code)


def run(command, *, timeout, env=None, cwd=None):
    started = time.perf_counter()
    process = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd, check=False
    )
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(f"{command[1]} failed ({process.returncode}): {process.stderr[-3000:]}")
    return process, elapsed


def files(directory):
    out = {}
    for path in sorted(directory.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"unexpected entry {path}")
        if path.name not in MANIFESTS:
            out[path.name] = path.read_bytes()
    return out


def convert_case(name, binary, root, timeout):
    family, builder, bits, head_bits, codebook, shard_gb = CASES[name]
    rng = np.random.default_rng(20261202 + SEEDS[name])
    source = root / "source"
    source.mkdir()
    acts = builder(source, rng)
    work = root / "oracle-work"
    work.mkdir()
    if family in MOE:
        # The MoE captures write one `<module>.npy` per module into a folder.
        calibration = root / "calibration"
        calibration.mkdir()
        for key, rows in acts.items():
            np.save(calibration / f"{key}.npy", rows)
        shutil.copytree(calibration, work / "calibration.safetensors")
    else:
        from safetensors.numpy import save_file

        calibration = root / "calibration.safetensors"
        save_file(acts, str(calibration))
        shutil.copy2(calibration, work / "calibration.safetensors")
    common = ["--bits", str(bits), "--head-bits", str(head_bits), "--codebook", codebook]
    common += ["--shard-size-gb", str(shard_gb)]
    env = {**os.environ, "MLXL3_NATIVE_ENGINE": str(binary)}
    env.pop("MLXL3_QUANT_EXCLUDE_PREFIXES", None)
    env.pop("PONYEXL3_E2E_NO_REUSE", None)
    oracle_out = root / "oracle"
    child = [sys.executable, str(Path(__file__).resolve()), "--oracle-child", family]
    child += [
        "--in-dir",
        str(source),
        "--out-dir",
        str(oracle_out),
        "--work-dir",
        str(work),
        *common,
    ]
    oracle_process, oracle_seconds = run(child, timeout=timeout, env=env)
    mlx_imported = json.loads(oracle_process.stderr.strip().splitlines()[-1])["mlx_imported"]
    engine_out = root / "engine"
    command = [str(binary), "convert-model", str(source), str(engine_out)]
    command += ["--calibration", str(calibration), "--family", family, *common]
    engine_process, engine_seconds = run(command, timeout=timeout)
    summary = json.loads(engine_process.stdout)
    report = json.loads((engine_out / "mlxl3_convert_report.json").read_text())
    if summary.get("status") != "complete" or report.get("status") != "complete":
        raise RuntimeError("incomplete engine conversion")

    expected, actual = files(oracle_out), files(engine_out)
    shards = [n for n in expected if n.endswith(".safetensors")]
    if not shards or "quantization_config.json" not in expected:
        raise RuntimeError("the oracle produced no bundle")
    different = sorted(n for n in expected.keys() & actual.keys() if expected[n] != actual[n])
    config = json.loads(expected["quantization_config.json"])["tensor_storage"]
    layers = {k: v for k, v in config.items() if v.get("quant_format") == "exl3"}

    plan = json.loads((work / "measurement.plan.json").read_text())
    ours = report["plan"]
    plan_fields = ["bit_plan"]
    if plan.get("mode") != "fixed_uniform":
        plan_fields += [
            "total_weight",
            "target_weighted_bits",
            "spent_weighted_bits",
            "baseline_weighted_bits",
            "average_bits",
            "feasible",
            "objective",
            "baseline_objective",
            "selected",
        ]
    plan_diff = sorted(f for f in plan_fields if plan.get(f) != ours.get(f))
    records = json.loads((work / "measurements.json").read_text()).get("records", [])
    expected_scores = sorted((r["module"], r["k"], r["score"]) for r in records)
    actual_scores = sorted(
        (r["module"], r["k"], r["score"])
        for r in report["measurements"]
        if plan.get("mode") != "fixed_uniform"
    )
    ks = sorted({int(v) for v in plan["bit_plan"].values()})
    return {
        "case": name,
        "family": family,
        "bits": bits,
        "head_bits": head_bits,
        "codebook": codebook,
        "shard_size_gb": shard_gb,
        "plan_mode": plan.get("mode"),
        "modules": len(layers),
        "plain_tensors": len(config) - len(layers),
        "plan_ks": ks,
        "upgrades": len(plan.get("upgrades", [])),
        "files": {"oracle": sorted(expected), "engine": sorted(actual)},
        "file_bytes": {n: len(b) for n, b in expected.items()},
        "shards": len(shards),
        "different_files": different,
        "plan_fields_different": plan_diff,
        "scores": {"count": len(expected_scores), "equal": expected_scores == actual_scores},
        "oracle_imported_mlx": mlx_imported,
        "equal": (
            sorted(expected) == sorted(actual)
            and not different
            and not plan_diff
            and expected_scores == actual_scores
            and (plan.get("mode") == "fixed_uniform" or len(expected_scores) > 0)
        ),
        "seconds": {"oracle_process": oracle_seconds, "engine_process": engine_seconds},
        "bundle_sha256": hashlib.sha256(b"".join(actual[n] for n in sorted(actual))).hexdigest(),
    }


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--oracle-child":
        oracle_child(sys.argv[2:])
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", choices=sorted(SETS), default="smoke")
    parser.add_argument("--case", action="append", choices=sorted(CASES))
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()
    binary = args.engine.resolve(strict=True)
    if args.output.exists():
        parser.error("--output already exists")
    busy = subprocess.run(["pgrep", "-x", "mlxl3-rs"], capture_output=True, text=True, check=False)
    if busy.stdout.strip():
        parser.error(f"another mlxl3-rs process is running: {busy.stdout.split()}")
    report = {
        "schema": 1,
        "status": "failed",
        "parity": False,
        "set": args.set,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "engine_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "cases": [],
    }
    try:
        parity = True
        for name in args.case or SETS[args.set]:
            with tempfile.TemporaryDirectory(prefix="mlxl3-convert-model-") as directory:
                case = convert_case(name, binary, Path(directory), args.timeout)
            parity &= case["equal"]
            report["cases"].append(case)
            print(
                json.dumps(
                    {
                        k: case[k]
                        for k in ("case", "equal", "different_files", "plan_fields_different")
                    }
                )
            )
        report["parity"] = parity
        report["status"] = "complete" if parity else "diverged"
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "parity")}))
    if not report["parity"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
