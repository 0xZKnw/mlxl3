"""Offline Inkling 2 fixture and numerical oracle for the real Quantization Studio worker.

Run with --engine PATH --output NEW_DIRECTORY on an idle Apple GPU. --fixture-only
exercises the original NVFP4/MXFP8 checkpoint and Transformers on CPU without MLX.
The tiny untrained text model tests implementation accuracy, not natural language quality.
"""

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from native_json_process import JsonProcess, positive_seconds

SEED = 21127
HIDDEN = 128
EXPERTS = 2
VOCAB = 96


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def make_source(folder, variant):
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers

    folder.mkdir()
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    config = {
        "model_type": "inkling2_loop_text",
        "vocab_size": 128,
        "unpadded_vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 1 if variant == "sparse" else 2,
        "n_shared_experts": 0,
        "route_scale": 2.0,
        "use_gate_bias": True,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "swa_num_attention_heads": 2,
        "swa_num_key_value_heads": 1,
        "swa_head_dim": 64,
        "local_layer_ids": [0],
        "sliding_window_size": 32,
        "d_rel": 8,
        "rel_extent": 32,
        "sconv_kernel_size": 4,
        "model_max_length": 256,
        "log_scaling_n_floor": 64,
        "log_scaling_alpha": 0.1,
        "qk_l2_clip_threshold": 22.627,
        "rel_l2_clip_threshold": 8.0,
        "final_logit_softcapping": 30.0,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "n_layers_per_attn_res_block": 1,
        "rms_norm_eps": 1e-6,
        "loop_config": {
            "core_start": 1,
            "core_end": 2,
            "num_passes": 2,
            "gate_rank": 16,
            "is_varloop": False,
        },
    }
    write_json(
        folder / "config.json",
        {
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "dtype": "bfloat16",
            "eos_token_id": 1,
            "text_config": config,
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        },
    )
    words = ["<unk>", "<eos>"] + [f"word{i}" for i in range(VOCAB - 2)]
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token=words[0])
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(folder / "tokenizer.json"))
    write_json(
        folder / "tokenizer_config.json",
        {"eos_token": "<eos>", "chat_template": "{{ messages[0].content }}"},
    )
    tensors = {}

    def weight(name, shape, scale=0.075, center=0.0, dtype=torch.bfloat16):
        tensors[f"model.llm.{name}"] = (
            torch.randn(shape, generator=generator) * scale + center
        ).to(dtype)

    for name in ("embed", "unembed"):
        weight(name + ".weight", (128, HIDDEN))
    for name in ("norm", "embed_norm"):
        weight(name + ".weight", (HIDDEN,), 0.03, 1)
    weight("attn_res.output_query", (HIDDEN,))
    weight("attn_res.attn_queries.0", (3, HIDDEN))
    for name in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
        weight(name, (2, HIDDEN))
    for layer in range(2):
        prefix = f"layers.{layer}."
        weight(f"attn_res.mlp_queries.{layer}", (HIDDEN,))
        for name in (
            ("attn_norm",) if layer == 0 else ("q_input_norm", "k_input_norm", "v_input_norm")
        ) + ("mlp_norm",):
            weight(prefix + name + ".weight", (HIDDEN,), 0.03, 1)
        for name in ("attn_sconv", "mlp_sconv"):
            weight(prefix + name + ".weight", (HIDDEN, 1, 4))
        for name, output in {
            "wq_du": 128,
            "wk_dv": 64,
            "wv_dv": 64,
            "wo_ud": 128,
            "wr_du": 16,
            "gate_attn": 128,
            "attn_sink_proj": 2,
        }.items():
            weight(prefix + "attn." + name + ".weight", (output, HIDDEN))
        weight(prefix + "attn.rel_logits_proj.proj", (8, 32))
        for name, dim in (("q", 64), ("rel", 8)):
            weight(prefix + f"attn.{name}_l2_clip.scale", (2, dim), 0.03, 1)
        for name in ("k", "v"):
            conv = prefix + f"attn.{name}_sconv."
            if layer == 0:
                weight(conv + "weight", (64, 1, 4))
            else:
                weight(conv + "static_w", (4, 64))
                weight(conv + "weight_proj", (4, HIDDEN))
        if layer == 1:
            for name in ("attn", "k", "v", "mlp"):
                controller = prefix + f"controllers.{name}."
                weight(controller + "down_weight", (16, 2 * HIDDEN))
                weight(controller + "gain_weight", (HIDDEN, 16))
                weight(controller + "forget_weight", (HIDDEN, 16))
        weight(prefix + "mlp.gate.weight", (EXPERTS, HIDDEN), dtype=torch.float32)
        weight(prefix + "mlp.gate.bias", (EXPERTS,), 0.03, dtype=torch.float32)
        if variant == "sparse":
            # A signed projection separates the routes; no small top-k tie from a sigmoid saturation.
            gate = tensors["model.llm." + prefix + "mlp.gate.weight"]
            gate[1] = -gate[0]
            tensors["model.llm." + prefix + "mlp.gate.bias"].zero_()
        for role, rows in (("w13", 256), ("w2", 128)):
            base = "model.llm." + prefix + f"mlp.experts.{role}_weight"
            if layer == 0:
                tensors[base] = torch.randint(
                    256, (EXPERTS, rows, 64), generator=generator, dtype=torch.uint8
                )
                scales = torch.randint(1, 5, (EXPERTS, rows, 8), generator=generator)
                tensors[base + "_scale"] = (scales.float() / 128).to(torch.float8_e4m3fn)
                tensors[base + "_amax"] = torch.tensor([1.0, 1.5])
                tensors[base + "_outer_scale_denominator"] = torch.tensor([1.0])
            else:
                tensors[base] = torch.randn((EXPERTS, rows, 128), generator=generator).to(
                    torch.float8_e4m3fn
                )
                tensors[base + "_scale"] = torch.randint(
                    122, 125, (EXPERTS, rows, 4), generator=generator, dtype=torch.uint8
                )
    save_file(tensors, folder / "model-00001-of-00001.safetensors")
    write_json(
        folder / "model.safetensors.index.json",
        {
            "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
            "weight_map": dict.fromkeys(tensors, "model-00001-of-00001.safetensors"),
        },
    )
    return config, tokenizer


def check_bundle(source, destination, bits):
    """Compare every protected tensor's dtype, shape and bytes, and all 12 expert records."""
    import torch
    from safetensors.torch import load_file

    original = load_file(next(source.glob("model-*.safetensors")))
    stored = {}
    for path in destination.glob("model*.safetensors"):
        shard = load_file(path)
        if shard.keys() & stored.keys():
            raise ValueError("Duplicate output tensor")
        stored.update(shard)
    remaining = set(stored)
    for key, tensor in original.items():
        if ".mlp.experts." in key:
            continue
        out = stored.get(key)
        if (
            out is None
            or tensor.dtype != out.dtype
            or tensor.shape != out.shape
            or not torch.equal(tensor.view(torch.uint8), out.view(torch.uint8))
        ):
            raise ValueError(f"Protected tensor changed: {key}")
        remaining.remove(key)
    prefixes = {
        f"model.llm.layers.{layer}.mlp.experts.{expert}.{role}_proj"
        for layer in range(2)
        for expert in range(EXPERTS)
        for role in ("gate", "up", "down")
    }
    if {key.rsplit(".", 1)[0] for key in remaining} != prefixes:
        raise ValueError("Incomplete expert bank or unrecognized output")
    disk_plan = {}
    sizes = {}
    payload_bits = 0
    for prefix in prefixes:
        parts = {key.rsplit(".", 1)[1] for key in remaining if key.startswith(prefix + ".")}
        if not {"trellis", "mcg"} <= parts or not (
            {"suh", "svh"} <= parts or {"su", "sv"} <= parts
        ):
            raise ValueError(f"Missing EXL3 scales, codebook or codes for {prefix}: {parts}")
        codes = stored[prefix + ".trellis"]
        rows, columns = len(stored[prefix + ".svh"]), len(stored[prefix + ".suh"])
        if (
            codes.ndim != 3
            or tuple(codes.shape[:2]) != (columns // 16, rows // 16)
            or codes.element_size() != 2
            or codes.shape[2] % 16
        ):
            raise ValueError(f"Invalid EXL3 tile geometry for {prefix}")
        disk_plan[prefix] = codes.shape[2] // 16
        sizes[prefix] = rows * columns
        payload_bits += codes.numel() * codes.element_size() * 8
    conversion = json.loads((destination / "mlxl3_convert_report.json").read_text())
    plan = conversion["plan"]
    metadata = json.loads((destination / "quantization_config.json").read_text())
    for layer in range(2):
        for roles in (("gate", "up"), ("down",)):
            keys = [
                f"model.llm.layers.{layer}.mlp.experts.{expert}.{role}_proj"
                for expert in range(EXPERTS)
                for role in roles
            ]
            widths = {disk_plan[k] for k in keys}
            if len(widths) != 1 or not widths <= {2, 3, 4, 5, 6, 8}:
                raise ValueError(f"Inconsistent packed widths for {keys}")
    average = payload_bits / sum(sizes.values())
    if (
        disk_plan != plan["bit_plan"]
        or any(
            metadata["tensor_storage"][key]["bits_per_weight"] != width
            for key, width in disk_plan.items()
        )
        or not math.isclose(metadata["bits"], average, rel_tol=0, abs_tol=1e-8)
        or not math.isclose(plan["average_bits"], average, rel_tol=0, abs_tol=1e-8)
        or average > bits + 1e-8
    ):
        raise ValueError("Published widths, weighted bit counts or expert budget disagree")
    if bits == 10 / 3 and (
        plan.get("feasible") is not True
        or plan.get("candidate_count") != 2 * len(prefixes)
        or set(disk_plan.values()) != {3, 4}
    ):
        raise ValueError("Fractional budget did not exercise the measured 3/4-bit allocation")
    if bits == 10 / 3:
        expected = {(key, width) for key in prefixes for width in (3, 4)}
        measured = [
            (row["module"], row["k"])
            for row in conversion["measurements"]
            if isinstance(row["score"], (float, int))
            and math.isfinite(row["score"])
            and row["score"] >= 0
        ]
        if set(measured) != expected or len(measured) != len(expected):
            raise ValueError("Incomplete measured distortion scores at both candidate widths")
    return {
        "modules": len(prefixes),
        "average_code_bits": average,
        "widths": dict(sorted(disk_plan.items())),
    }


def load_reference_model(folder, config):
    import torch
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    # The published JSON uses local_layer_ids. Supply the equivalent Transformers
    # layer_types explicitly: its default schedules one full layer per six layers.
    cfg = Inkling2LoopTextConfig(**config, layer_types=["hybrid_sliding", "hybrid"], eos_token_id=1)
    model, loading = Inkling2LoopForCausalLM.from_pretrained(
        folder,
        config=cfg,
        dtype=torch.float32,
        local_files_only=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    problems = {k: v for k, v in loading.items() if v}
    if problems:
        raise ValueError(f"Incomplete Transformers oracle weights: {problems}")
    return model


def decoded_oracle(folder, destination, config, ids):
    """Reconstruct EXL3 matrices with the independent NumPy decoder inside this physical test."""
    import torch
    from exl3_reference import public_weight
    from safetensors.torch import load_file

    model = load_reference_model(folder, config)
    tensors = {}
    for path in destination.glob("model*.safetensors"):
        tensors.update(load_file(path))
    errors = {}
    with torch.inference_mode():
        for layer, block in enumerate(model.model.layers):
            for expert in range(EXPERTS):
                bank = block.mlp.experts
                gate, up = bank.gate_up_proj[expert].chunk(2, dim=0)
                for role, parameter in (
                    ("gate", gate),
                    ("up", up),
                    ("down", bank.down_proj[expert]),
                ):
                    key = f"model.llm.layers.{layer}.mlp.experts.{expert}.{role}_proj"
                    trellis = tensors[key + ".trellis"].numpy()
                    # Independent NumPy decode, `[outputs, inputs]` like F.linear.
                    decoded = (
                        public_weight(
                            trellis,
                            tensors[key + ".suh"].numpy(),
                            tensors[key + ".svh"].numpy(),
                            trellis.shape[-1] // 16,
                            mcg=key + ".mcg" in tensors,
                            mul1=key + ".mul1" in tensors,
                        )
                        .astype(np.float16)
                        .astype(np.float32)
                    )
                    original = parameter.float().numpy()
                    if decoded.shape != original.shape or not np.isfinite(decoded).all():
                        raise ValueError(f"Malformed reconstructed weight at {key}")
                    norm = np.linalg.norm(original)
                    errors[key] = {
                        "relative_l2": float(np.linalg.norm(decoded - original) / norm),
                        "transposed_l2": float(np.linalg.norm(decoded.T - original) / norm),
                        "norm_ratio": float(np.linalg.norm(decoded) / norm),
                    }
                    parameter.copy_(torch.from_numpy(decoded))
        logits = model(torch.tensor([ids[:-1]]), use_cache=False).logits[0].float().cpu().numpy()
    return logits, errors


def source_oracle(folder, config, ids, calibration_ids, variant, rows):
    import torch

    model = load_reference_model(folder, config)
    routes = None
    with torch.inference_mode():
        inputs = torch.tensor([ids[:-1]])
        reference = model(inputs, use_cache=False).logits[0].float().cpu().numpy()
        if variant == "sparse":
            routes = routed_inputs(model, calibration_ids, rows)
        for block in model.model.layers:
            block.mlp.experts.down_proj.zero_()
        mutant = model(inputs, use_cache=False).logits[0].float().cpu().numpy()
    if (
        reference.shape != (len(ids) - 1, VOCAB)
        or not np.isfinite(reference).all()
        or not np.isfinite(mutant).all()
        or np.max(np.abs(reference - mutant)) < 0.1
    ):
        raise ValueError("Missing, nonfinite or insensitive expert oracle")
    return reference, routes


def routed_inputs(model, token_ids, requested):
    """Observe the original Transformers router choices and inputs of each selected expert."""
    import torch

    pools = {}
    handles = []

    def observe(layer, module, args):
        x, selected, _ = args
        for expert in range(EXPERTS):
            mask = selected.eq(expert).any(dim=1)
            gate_inputs = x[mask]
            if not len(gate_inputs):
                continue
            gate, up = torch.nn.functional.linear(gate_inputs, module.gate_up_proj[expert]).chunk(
                2, dim=-1
            )
            down_inputs = module.act_fn(gate, up)
            prefix = f"model.llm.layers.{layer}.mlp.experts.{expert}"
            for role, values in (("gate_proj", gate_inputs), ("down_proj", down_inputs)):
                pools.setdefault(f"{prefix}.{role}", []).append(values.float().cpu().numpy())

    import functools

    for layer, block in enumerate(model.model.layers):
        handles.append(
            block.mlp.experts.register_forward_pre_hook(functools.partial(observe, layer))
        )
    try:
        for start in range(0, len(token_ids), 64):
            model(torch.tensor([token_ids[start : start + 64]]), use_cache=False)
            if len(pools) == 2 * EXPERTS * 2 and all(
                sum(map(len, rows)) >= requested for rows in pools.values()
            ):
                return {key: np.concatenate(rows) for key, rows in pools.items()}
    finally:
        for handle in handles:
            handle.remove()
    raise ValueError("The deterministic calibration text did not route enough rows to every expert")


def distinct_visits(paired):
    """Match sampled rows injectively, including repeated values from distinct token visits."""
    eligible = [np.flatnonzero(row <= 0.04).tolist() for row in paired]
    matched = {}

    def claim(row, visited):
        for candidate in eligible[row]:
            if candidate in visited:
                continue
            visited.add(candidate)
            if candidate not in matched or claim(matched[candidate], visited):
                matched[candidate] = row
                return True
        return False

    return all(claim(row, set()) for row in range(len(paired)))


def check_capture(captured, reference, requested=32):
    """Each sampled gate/up row must match a routed token and that token's own down input."""
    gates = {
        f"model.llm.layers.{layer}.mlp.experts.{expert}.gate_proj"
        for layer in range(2)
        for expert in range(EXPERTS)
    }
    original = gates | {k.replace(".gate_proj", ".down_proj") for k in gates}
    expected = original | {k.replace(".gate_proj", ".up_proj") for k in gates}
    if set(captured) != expected or set(reference) != original:
        raise ValueError("Wrong set of routed expert keys")
    worst = 0.0
    for key in sorted(gates):
        down = key.replace(".gate_proj", ".down_proj")
        gate = captured[key]
        if (
            gate.shape != (requested, HIDDEN)
            or captured[down].shape != (requested, HIDDEN)
            or not np.isfinite(gate).all()
            or not np.isfinite(captured[down]).all()
            or not np.array_equal(gate, captured[key.replace(".gate_proj", ".up_proj")])
        ):
            raise ValueError(f"Malformed routed calibration at {key}")

        def distance(chosen, pool):
            pool = pool.astype(np.float64)
            return np.linalg.norm(chosen[:, None, :] - pool[None, :, :], axis=2) / np.maximum(
                np.linalg.norm(pool, axis=1), 1e-10
            )

        paired = np.maximum(
            distance(gate, reference[key]), distance(captured[down], reference[down])
        )
        relative = float(paired.min(axis=1).max())
        if not np.isfinite(relative) or relative > 0.04:
            raise ValueError(
                f"Invalid routed calibration at {key}, maximum paired error {relative}"
            )
        if not distinct_visits(paired):
            raise ValueError(f"Duplicated routed calibration rows at {key}")
        worst = max(worst, relative)
    return worst


def command(args, env, timeout, request=None):
    with subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        start_new_session=True,
    ) as child:
        try:
            stdout, stderr = child.communicate(
                json.dumps(request) if request is not None else "", timeout=timeout
            )
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.communicate()
            raise
    if child.returncode:
        raise RuntimeError(
            f"{args[:2]} exited {child.returncode}: {stderr[-2000:]} {stdout[-1000:]}"
        )
    return [json.loads(line) for line in stdout.splitlines() if line.strip()]


def bridge_greedy(argv, env, log, prompt, count, expected_token, timeout):
    """Run one user turn and match the actual bridge token to standalone forward."""
    digest = 0xCBF29CE484222325
    for byte in expected_token.to_bytes(4, "little"):
        digest = ((digest ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    expected_hash = f"{digest:016x}"
    request_id = "inkling-mini"
    deadline = time.monotonic() + timeout
    with log.open("w") as stderr, JsonProcess(argv, stderr=stderr, env=env) as process:
        event = process.receive(deadline)
        if event.get("type") == "loading":
            event = process.receive(deadline)
        if event.get("type") != "ready":
            raise ValueError(f"Bridge failed to load converted model: {event}")
        process.send(
            {
                "type": "generate",
                "request_id": request_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "top_k": 0,
                "repetition_penalty": 1.0,
                "max_tokens": 1,
                "mtp": False,
                "dflash2": False,
            },
            deadline,
        )
        for _ in range(64):
            event = process.receive(deadline)
            if event.get("request_id") != request_id or event.get("type") == "error":
                raise ValueError(f"Unexpected bridge response: {event}")
            if event.get("type") == "complete":
                stats = event.get("stats") or {}
                if (
                    stats.get("generated_tokens") != 1
                    or stats.get("prompt_tokens") != count
                    or event.get("token_hash") != expected_hash
                ):
                    raise ValueError(f"Bridge prompt, count or generated token diverged: {event}")
                return {
                    "prompt_tokens": count,
                    "generated_token": expected_token,
                    "token_hash": expected_hash,
                }
    raise ValueError("Bridge never completed the one-token request")


def check_distances(relative: float, kl: float, relative_limit: float, kl_limit: float) -> None:
    """Reject invalid or divergent metrics before a run can be marked complete.

    raises: ValueError
    post: 0 <= relative <= relative_limit
    post: -1e-10 <= kl <= kl_limit
    """
    if not (
        math.isfinite(relative)
        and 0 <= relative <= relative_limit
        and math.isfinite(kl)
        and -1e-10 <= kl <= kl_limit
    ):
        raise ValueError(f"logits diverged: relative L2 {relative}, mean KL {kl}")


def compare(actual, reference, relative_limit, kl_limit):
    if (
        actual.shape != reference.shape
        or actual.ndim != 2
        or min(actual.shape) < 2
        or not (np.isfinite(actual).all() and np.isfinite(reference).all())
    ):
        raise ValueError("Malformed, empty, nonfinite or mismatched logits")
    values = actual.astype(np.float64)
    expected = reference.astype(np.float64)
    relative = float(np.linalg.norm(values - expected) / max(np.linalg.norm(expected), 1e-12))

    def logsoftmax(x):
        x = x - np.max(x, axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))

    p = logsoftmax(expected)
    kl = float(np.mean(np.sum(np.exp(p) * (p - logsoftmax(values)), axis=1)))
    check_distances(relative, kl, relative_limit, kl_limit)
    return {
        "relative_l2": relative,
        "mean_kl": kl,
        "top1_agreement": float(np.mean(actual.argmax(1) == reference.argmax(1))),
    }


def qualify(
    root, engine, fixture_only, timeout, report, variant, bits, requested, inference_engine
):
    import torch

    torch.set_num_threads(1)
    source = root / "source"
    cfg, tokenizer = make_source(source, variant)
    calibration = root / "calibrate.txt"
    heldout = root / "heldout.txt"
    if requested == 32:
        words = [(i * 11 + 3) % 59 for i in range(256 if variant == "sparse" else 128)]
    else:
        # Cover the full toy vocabulary in changing contexts as the row budget grows.
        rng = np.random.default_rng(SEED + 1)
        words = rng.integers(0, VOCAB - 2, size=requested * 8)
    calibration.write_text(" ".join(f"word{i}" for i in words))
    heldout.write_text(" ".join(f"word{(i * 7 + 4) % 89}" for i in range(41)))
    ids = tokenizer.encode(heldout.read_text()).ids
    reference, routes = source_oracle(
        source, cfg, ids, tokenizer.encode(calibration.read_text()).ids, variant, requested
    )
    if routes is not None:
        np.savez(root / "expected-routes.npz", **routes)
        report["oracle_route_counts"] = {
            key: len(rows) for key, rows in routes.items() if key.endswith(".gate_proj")
        }
        sample = {key: value[:requested] for key, value in routes.items()}
        sample.update(
            {
                k.replace(".gate_proj", ".up_proj"): v
                for k, v in sample.items()
                if k.endswith(".gate_proj")
            }
        )
        check_capture(sample, routes, requested)
        swapped = {key: value for key, value in sample.items()}
        for key in sample:
            if ".experts.0." in key:
                swapped[key] = sample[key.replace(".experts.0.", ".experts.1.")]
        try:
            check_capture(swapped, routes, requested)
        except ValueError as exc:
            if "Invalid routed calibration" not in str(exc):
                raise
        else:
            raise ValueError("The calibration oracle missed a wrong expert assignment")
    np.save(root / "transformers.npy", reference)
    report.update(
        {
            "fixture_bytes": sum(p.stat().st_size for p in source.iterdir()),
            "oracle_rows": len(reference),
            "vocabulary": reference.shape[1],
            "tokens": ids,
            "fixture_sha256": hashlib.sha256(
                next(source.glob("*.safetensors")).read_bytes()
            ).hexdigest(),
        }
    )
    if fixture_only:
        return
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from eval_lfm25_quality import native_logits

    engine = engine.resolve(strict=True)
    inference_engine = inference_engine.resolve(strict=True)
    report["engine_sha256"] = hashlib.sha256(engine.read_bytes()).hexdigest()
    report["inference_engine_sha256"] = (
        report["engine_sha256"]
        if inference_engine == engine
        else hashlib.sha256(inference_engine.read_bytes()).hexdigest()
    )
    report["converter_path"] = str(engine)
    report["inference_engine_path"] = str(inference_engine)
    env = {
        **os.environ,
        "MLXL3_CONVERTER": str(engine),
        "MLXL3_INKLING_HEAD_BITS": "16",
        "MLXL3_INKLING_DENSE_BITS": "16",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": str(ROOT / "benchmarks"),
    }
    worker = [sys.executable, str(ROOT / "scripts/quantization_studio.py")]

    def studio(request):
        events = command(worker, env, timeout, request)
        if not events or events[-1].get("type") != "result":
            raise ValueError(f"Missing Studio result: {events[-1:]}")
        return events[-1]["result"]

    probe = studio({"operation": "probe", "source": str(source)})
    if not probe.get("conversion_supported"):
        raise ValueError(f"Studio did not recognize the source: {probe.get('reason')}")
    if routes is not None:
        from safetensors.numpy import load_file

        capture = root / "routed.safetensors"
        capture_cmd = [
            engine,
            "capture-calibration",
            source,
            capture,
            "--text",
            calibration,
            "--rows",
            str(requested),
            "--seq-len",
            "64",
        ]
        [summary] = command(capture_cmd, env, timeout)
        if (
            summary.get("captured_count") != 12
            or summary.get("minimum_routed_rows", 0) < requested
            or summary.get("expert_fallback") != []
        ):
            raise ValueError("Incomplete calibration coverage")
        captured = load_file(capture)
        report["max_capture_row_error"] = check_capture(captured, routes, requested)
        report["capture_ranks"] = {
            key: int(np.linalg.matrix_rank(value.astype(np.float64)))
            for key, value in captured.items()
        }
        short = root / "too-short.txt"
        short.write_text(" ".join(calibration.read_text().split()[:8]))
        incomplete = root / "incomplete.safetensors"
        try:
            command(
                [
                    engine,
                    "capture-calibration",
                    source,
                    incomplete,
                    "--text",
                    short,
                    "--rows",
                    str(requested),
                    "--seq-len",
                    "64",
                ],
                env,
                timeout,
            )
        except RuntimeError as exc:
            if "too few routed rows" not in str(exc) or incomplete.exists():
                raise
        else:
            raise ValueError("Incomplete capture succeeded")
    destination = root / "converted"
    result = studio(
        {
            "operation": "convert",
            "source": probe,
            "output": str(destination),
            "jobs": str(root / "jobs"),
            "engine": str(inference_engine),
            "settings": {
                "rows": requested,
                "sequence": 64,
                "bits": bits,
                "calibration": str(calibration),
                "validation": str(heldout),
            },
        }
    )
    if (
        result.get("status") != "complete"
        or result.get("quality", {}).get("tokens") != len(ids) - 1
    ):
        raise ValueError("Studio job or held-out validation incomplete")
    report["expert_plan"] = check_bundle(source, destination, bits)
    (teacher_dir,) = list((root / "jobs").glob("*/work"))
    teacher = np.load(teacher_dir / "teacher.npy", allow_pickle=False)
    report["source"] = compare(teacher, reference, 0.035, 0.001)
    rows = command(
        [inference_engine, "forward", destination, "--tokens", ",".join(map(str, ids[:-1]))],
        env,
        timeout,
    )
    candidate = np.stack(
        [native_logits(row, token, VOCAB) for row, token in zip(rows, ids[:-1], strict=True)]
    )
    np.save(root / "engine-exl3.npy", candidate)
    decoded, errors = decoded_oracle(source, destination, cfg, ids)
    np.save(root / "decoded-transformers.npy", decoded)
    report["weight_errors"] = errors
    report["decoded_vs_source"] = compare(decoded, reference, math.inf, math.inf)
    report["exl3"] = compare(candidate, reference, math.inf, math.inf)
    report["engine_vs_decoded"] = compare(candidate, decoded, math.inf, math.inf)
    report["studio_quality"] = result["quality"]
    write_json(root / "report.json", report)
    prompt = " ".join(heldout.read_text().split()[:-1])
    if tokenizer.encode(prompt).ids != ids[:-1]:
        raise ValueError("Bridge prompt differs from imposed tokens")
    report["bridge"] = bridge_greedy(
        [inference_engine, "bridge", destination, "--context-length", "128"],
        env,
        root / "bridge.log",
        prompt,
        len(ids) - 1,
        int(candidate[-1].argmax()),
        timeout,
    )
    for metric, l2, kl in (("engine_vs_decoded", 0.035, 0.001), ("exl3", 0.30, 0.05)):
        values = report[metric]
        check_distances(values["relative_l2"], values["mean_kl"], l2, kl)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture-only", action="store_true")
    mode.add_argument("--engine", type=Path)
    parser.add_argument(
        "--inference-engine",
        type=Path,
        help="Shipped inference binary for Studio validation, forward and bridge (defaults to --engine)",
    )
    parser.add_argument("--variant", choices=("all", "sparse"), default="all")
    parser.add_argument("--rows", type=int, choices=(32, 128), default=32)
    parser.add_argument(
        "--bits",
        type=Fraction,
        default=Fraction(4),
        help="Expert code bits per weight, e.g. 4 or 10/3",
    )
    parser.add_argument("--timeout", type=positive_seconds, default=300)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.fixture_only and args.inference_engine is not None:
        parser.error("--inference-engine requires --engine")
    if not 2 <= args.bits <= 8:
        parser.error("--bits must be in [2,8]")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "passed": False,
        "scope": "CPU fixture" if args.fixture_only else "Studio to engine miniature",
        "variant": args.variant,
        "target_code_bits": float(args.bits),
        "calibration_rows_per_expert": args.rows,
    }
    path = root / "report.json"
    write_json(path, report)
    try:
        qualify(
            root,
            args.engine,
            args.fixture_only,
            args.timeout,
            report,
            args.variant,
            float(args.bits),
            args.rows,
            args.inference_engine or args.engine,
        )
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(path, report)
        raise
    report.update(status="complete", passed=True)
    write_json(path, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
