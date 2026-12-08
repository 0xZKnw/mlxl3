"""Qualify MLXL3's Flash Next converter on tiny, locally generated BF16 checkpoints.

The offline CPU fixture uses Transformers' Qwen4Exp modules. The physical run invokes
Studio, reloads the EXL3 model and checks every imposed-token logit and a bridge turn.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import resource
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "benchmarks")]
from eval_lfm25_quality import log_probabilities, native_logits
from native_json_process import JsonProcess, positive_seconds

SEED = 19381
HIDDEN = 128
VOCAB = 96
EXPERTS = 2
PREFIX = "model.language_model.layers"
ROLES = ("down_proj", "gate_proj", "up_proj")
PARTS = ("suh", "svh", "mul1", "trellis")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def mini_config(variant):
    if variant not in ("all", "sparse"):
        raise ValueError(f"Unknown routing variant {variant}")
    config = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "language_model_only": False,
        "tie_word_embeddings": False,
        "image_token_id": 92,
        "video_token_id": 93,
        "vision_start_token_id": 94,
        "vision_end_token_id": 95,
        "vision_config": {
            "model_type": "qwen4_exp",
            "depth": 1,
            "hidden_size": 32,
            "num_heads": 2,
            "out_hidden_size": HIDDEN,
            "intermediate_size": 64,
            "num_position_embeddings": 16,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "deepstack_visual_indexes": [],
        },
        "text_config": {
            "model_type": "qwen4_exp_text",
            "dtype": "bfloat16",
            "hidden_size": HIDDEN,
            "vocab_size": VOCAB,
            "num_hidden_layers": 2,
            "num_experts": EXPERTS,
            "num_experts_per_tok": 2 if variant == "all" else 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "hc_count": 4,
            "hc_lowrank": 16,
            "ple_layer_ids": [1],
            "ple_embed_dim": 128,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 107,
            "make_ngram_vocab_size_divisible_by": 16,
            "split_ngram_parts": 2,
            "seed": 1234,
            "max_position_embeddings": 512,
            "bos_token_id": 1,
            "eos_token_id": 1,
            "indexer_budget": 16 if variant == "sparse" else 256,
            "indexer_compress_ratio": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 32,
            "output_gate_type": "sigmoid",
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [3, 3, 2],
                "mrope_interleaved": True,
            },
            "mtp_num_hidden_layers": 0,
        },
    }
    if variant == "sparse":
        config["text_config"].update(
            mtp_num_hidden_layers=1,
            mtp={
                "hybrid": True,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": None,
                "rope_theta": 10000000,
            },
        )
    return config


def new_model(config):
    import torch
    from transformers import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration

    torch.manual_seed(SEED)
    cfg = Qwen4ExpConfig.from_dict(config)
    cfg._attn_implementation = "eager"
    cfg.text_config._experts_implementation = "eager"
    model = Qwen4ExpForConditionalGeneration(cfg).float().eval()
    if config["text_config"]["mtp_num_hidden_layers"]:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

        text = model.model.language_model
        draft = torch.nn.Module()
        draft.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(HIDDEN, eps=cfg.text_config.rms_norm_eps)
        draft.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(
            HIDDEN * cfg.text_config.hc_count, eps=cfg.text_config.rms_norm_eps
        )
        draft.fc_embedding = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        draft.fc_hidden = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        # Upstream Transformers exposes the QSA and HC blocks; the published draft has
        # one QSA decoder, its own HC mixer and one projection for each input stream.
        draft.layers = torch.nn.ModuleList([copy.deepcopy(text.layers[1])])
        draft.hyper_connection_mixer = copy.deepcopy(text.hyper_connection_mixer)
        model.add_module("mtp", draft.eval())
    return model


def source_tensors(model):
    import torch

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".mlp.experts." in name:
                parameter.normal_(std=0.075)
            elif name.endswith(".mlp.gate.weight"):
                parameter[1].copy_(-parameter[0])
            elif hasattr(model, "mtp") and name.endswith(".indexer.index_qk_proj.weight"):
                # Antipodal query heads eliminate ambiguous all-zero ReLU ties at the
                # top-k boundary. The last third is the independently sampled key.
                q0, q1, _ = parameter.chunk(3)
                q1.copy_(-q0)
            elif name.endswith(".ple.conv1d.weight"):
                # Its upstream initializer is zero. Exercise the dilated PLE convolution.
                parameter.normal_(std=0.015)
    weights = {}
    for key, tensor in model.state_dict().items():
        if tensor.is_floating_point():
            tensor = tensor.to(torch.bfloat16)
        if key.endswith(".ngram_embedding.weight"):
            stem = key.removesuffix(".weight")
            for i, sub in enumerate(tensor.chunk(2)):
                weights[f"{stem}.shard_{i}.weight"] = sub.contiguous().clone()
        else:
            weights[key] = tensor.contiguous()
    return weights


def write_source(folder, variant):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers

    folder.mkdir()
    config = mini_config(variant)
    write_json(folder / "config.json", config)
    words = ["<unk>", "<eos>"] + [f"word{i}" for i in range(VOCAB - 2)]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token=words[0]))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(folder / "tokenizer.json"))
    write_json(
        folder / "tokenizer_config.json",
        {"eos_token": "<eos>", "chat_template": "{{ messages[0].content }}"},
    )
    weights = source_tensors(new_model(config))
    # Separate the fused gate/up banks from down banks to exercise the HF weight map.
    shards = [{}, {}]
    for name in sorted(weights):
        index = 1 if name.endswith((".experts.down_proj", ".shard_1.weight")) else 0
        shards[index][name] = weights[name]
    mapping = {}
    for i, shard in enumerate(shards, 1):
        name = f"model-{i:05d}-of-00002.safetensors"
        save_file(shard, folder / name)
        mapping.update(dict.fromkeys(shard, name))
    total = sum(t.numel() * t.element_size() for t in weights.values())
    write_json(
        folder / "model.safetensors.index.json",
        {"metadata": {"total_size": total}, "weight_map": mapping},
    )
    return tokenizer


def read_shards(folder):
    from safetensors.torch import load_file

    tensors = {}
    for shard in sorted(folder.glob("*.safetensors")):
        values = load_file(shard)
        if set(tensors) & set(values):
            raise ValueError("Duplicate safetensors key across shards")
        tensors.update(values)
    if not tensors:
        raise ValueError("Checkpoint is empty")
    return tensors


def reference_model(folder):
    import torch

    model = new_model(json.loads((folder / "config.json").read_text()))
    stored = read_shards(folder)
    stem = f"{PREFIX}.0.ple.ple_embedding.ngram_embedding"
    stored[stem + ".weight"] = torch.cat([stored.pop(f"{stem}.shard_{i}.weight") for i in range(2)])
    model.load_state_dict(stored, strict=True)
    return model


def expert_prefix(layer, expert):
    block = "mtp.layers.0" if layer == 2 else f"{PREFIX}.{layer}"
    return f"{block}.mlp.experts.{expert}"


def logits(model, ids):
    import torch

    with torch.inference_mode():
        result = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
    if result.shape != (len(ids), VOCAB) or not np.isfinite(result).all():
        raise ValueError("Malformed Transformers logits")
    return result


def blocks(model):
    layers = list(model.model.language_model.layers)
    if hasattr(model, "mtp"):
        layers.extend(model.mtp.layers)
    return layers


def draft_logits(model, inputs, streams):
    """Teacher forcing pairs each t's target streams with the embedding of token t+1."""
    import torch

    text, draft = model.model.language_model, model.mtp
    tokens = torch.tensor([inputs[1:]])
    n = tokens.shape[1]
    emb = draft.fc_embedding(draft.pre_fc_norm_embedding(text.embed_tokens(tokens)))
    previous = draft.pre_fc_norm_hidden(streams[:, :-1]).unflatten(-1, (4, HIDDEN))
    fused = (draft.fc_hidden(previous) + emb.unsqueeze(-2)).flatten(-2)
    pos = torch.arange(n).view(1, 1, n).expand(3, 1, n)
    mask = torch.zeros((n, n)).masked_fill(
        torch.ones((n, n), dtype=torch.bool).triu(1), float("-inf")
    )
    out = draft.layers[0](
        fused, position_embeddings=text.rotary_emb(fused, pos), attention_mask=mask[None, None]
    )
    result = model.lm_head(draft.hyper_connection_mixer(out))[0].float().numpy()
    if result.shape != (n, VOCAB) or not np.isfinite(result).all():
        raise ValueError("Invalid draft logits")
    return result


def source_and_draft(model, inputs):
    """Record the expanded final target streams before HC reduction for draft input."""
    import torch

    streams = []
    with torch.inference_mode():
        hook = model.model.language_model.hyper_connection_mixer.register_forward_pre_hook(
            lambda _, args: streams.append(args[0])
        )
        try:
            target = logits(model, inputs)
        finally:
            hook.remove()
        (last,) = streams
        return target, draft_logits(model, inputs, last)


def route_oracle(model, ids, sequence):
    import torch.nn.functional as F

    samples = {}
    cutoffs = []
    handles = []
    for i, layer in enumerate(blocks(model)):

        def collect(bank, args, index=i):
            values, selected, _ = args
            for expert in range(EXPERTS):
                chosen = values[(selected == expert).any(dim=-1)]
                if chosen.numel():
                    gate, up = F.linear(chosen, bank.gate_up_proj[expert]).chunk(2, dim=-1)
                    base = expert_prefix(index, expert)
                    for role, rows in (("gate_proj", chosen), ("down_proj", F.silu(gate) * up)):
                        samples.setdefault(f"{base}.{role}", []).append(rows.float().numpy())

        handles.append(layer.mlp.experts.register_forward_pre_hook(collect))
    try:
        for i in range(0, len(ids), sequence):
            tokens = ids[i : i + sequence]
            if hasattr(model, "mtp"):
                source_and_draft(model, tokens)
            else:
                logits(model, tokens)
            cutoffs.append({key: sum(map(len, batches)) for key, batches in samples.items()})
    finally:
        for handle in handles:
            handle.remove()
    return {key: np.concatenate(rows) for key, rows in samples.items()}, cutoffs


def make_fixture(root, variant, rows):
    import torch
    import transformers

    torch.set_num_threads(1)
    source = root / "source"
    tokenizer = write_source(source, variant)
    rng = np.random.default_rng(SEED + 1)
    calibration = " ".join(f"word{x}" for x in rng.integers(0, 89, size=rows * 6))
    heldout = " ".join(f"word{(i * 13 + 5) % 89}" for i in range(41))
    (root / "calibration.txt").write_text(calibration)
    (root / "heldout.txt").write_text(heldout)
    ids = tokenizer.encode(heldout).ids
    model = reference_model(source)
    masks = {}

    def observe_indexer(label):
        def observe(_, __, mask):
            visible = mask[0, 0].sum(dim=-1).numpy()
            masks[label] = int((visible < np.arange(1, len(visible) + 1)).sum())

        return observe

    indexers = [("target", model.model.language_model.layers[1].self_attn.indexer)]
    if hasattr(model, "mtp"):
        indexers.append(("draft", model.mtp.layers[0].self_attn.indexer))
    hooks = [idx.register_forward_hook(observe_indexer(label)) for label, idx in indexers]
    try:
        if hasattr(model, "mtp"):
            reference, draft = source_and_draft(model, ids[:-1])
            np.save(root / "draft-reference.npy", draft)
        else:
            reference = logits(model, ids[:-1])
    finally:
        for hook in hooks:
            hook.remove()
    if len(masks) != len(indexers) or any((n > 0) != (variant == "sparse") for n in masks.values()):
        raise ValueError(f"Unexpected indexed attention selection on heldout: {masks}")
    np.save(root / "reference.npy", reference)
    routes, cutoffs = route_oracle(model, tokenizer.encode(calibration).ids, 64)
    counts = {key: len(rows_) for key, rows_ in routes.items() if key.endswith(".gate_proj")}
    if len(counts) != len(blocks(model)) * EXPERTS or min(counts.values()) < rows:
        raise ValueError(f"Insufficient distinct routed tokens: {counts}")
    np.savez(root / "routes.npz", **routes)
    write_json(root / "route-cutoffs.json", cutoffs)
    # Confirm the reference is sensitive to the very expert weights being converted.
    with torch.no_grad():
        for layer in model.model.language_model.layers:
            layer.mlp.experts.down_proj.zero_()
    removed = distances(logits(model, ids[:-1]), reference)
    if removed["relative_l2"] < 0.05:
        raise ValueError("Oracle is insensitive to the routed experts")
    return {
        "tokens": ids,
        "rows": rows,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "bytes": sum(p.stat().st_size for p in source.iterdir()),
        "route_counts": counts,
        "zeroed_experts": removed,
        "qsa_pruned_queries": masks,
        "shards": {p.name: sha256(p) for p in sorted(source.glob("*.safetensors"))},
    }


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def distances(values, reference):
    a, b = np.asarray(values, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if (
        a.shape != b.shape
        or a.ndim != 2
        or min(a.shape) < 2
        or not (np.isfinite(a).all() and np.isfinite(b).all())
    ):
        raise ValueError("Invalid, incomplete or nonfinite logits")
    norm = np.linalg.norm(b)
    if norm == 0:
        raise ValueError("Degenerate reference logits")
    log_p = np.stack([log_probabilities(row) for row in b])
    log_q = np.stack([log_probabilities(row) for row in a])
    return {
        "relative_l2": float(np.linalg.norm(a - b) / norm),
        "mean_kl": float(np.sum(np.exp(log_p) * (log_p - log_q), axis=1).mean()),
        "top1_agreement": float(np.mean(a.argmax(1) == b.argmax(1))),
    }


def gate(relative: float, kl: float, max_relative: float, max_kl: float) -> None:
    """Reject nonfinite and divergent reports.

    raises: ValueError
    post: 0 <= relative <= max_relative
    post: -1e-10 <= kl <= max_kl
    """
    if not (
        math.isfinite(relative)
        and 0 <= relative <= max_relative
        and math.isfinite(kl)
        and -1e-10 <= kl <= max_kl
    ):
        raise ValueError(f"Divergent logits: relative L2 {relative}, mean KL {kl}")


def record_offsets(folder):
    layout = {}
    for path in folder.glob("*.safetensors"):
        with path.open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            if length > min(16 << 20, path.stat().st_size - 8):
                raise ValueError(f"Invalid miniature shard header length in {path.name}")
            header = json.loads(stream.read(length))
        for key, entry in header.items():
            if key != "__metadata__":
                layout[key] = (path.name, *entry["data_offsets"])
    return layout


def checked_extent(start: int, end: int, values: int, element_bytes: int) -> int:
    """Verify the actual byte span of a scalar, vector or packed EXL3 component.

    raises: ValueError
    post: __return__ > start >= 0
    post: __return__ - start == values * element_bytes
    """
    if start < 0 or values <= 0 or element_bytes <= 0 or end - start != values * element_bytes:
        raise ValueError("Invalid packed expert byte span")
    return end


def check_plan(manifest, conversion, tensor_fields, projections, bits, shard_count):
    """Require both published reports to describe the actual fixed-width tensor payload."""
    if bits not in (2, 4, 6):
        raise ValueError("Unsupported Flash bit width")
    if (manifest.get("quant_method"), manifest.get("bits"), manifest.get("codebook")) != (
        "exl3",
        bits,
        "mul1",
    ):
        raise ValueError("Wrong global quantization profile")
    records = manifest["tensor_storage"]
    observed = {}
    for key, entry in records.items():
        tensors = entry["stored_tensors"]
        if observed.keys() & tensors.keys():
            raise ValueError("Duplicate entry in the published tensor plan")
        observed.update(tensors)
        if key in projections:
            if (
                entry.get("quant_format"),
                entry.get("bits_per_weight"),
                entry.get("mul1_multiplier"),
                entry.get("mcg_multiplier"),
            ) != ("exl3", bits, True, False):
                raise ValueError(f"Wrong per-projection profile for {key}")
            if set(tensors) != {f"{key}.{part}" for part in PARTS}:
                raise ValueError(f"Incomplete per-projection manifest at {key}")
        elif "bits_per_weight" in entry or "quant_format" in entry:
            raise ValueError(f"Unexpected quantized projection in the plan at {key}")
    if observed != tensor_fields or not projections <= records.keys():
        raise ValueError("Published per-tensor plan differs from actual shards")
    expected = {
        "status": "complete",
        "family": "qwen4_exp",
        "codebook": "mul1",
        "bits": bits,
        "average_bits": bits,
        "shards": shard_count,
        "modules": len(projections),
        "protected_tensors": len(observed) - len(PARTS) * len(projections),
        "tensor_bytes": sum(t["n_bytes"] for t in tensor_fields.values()),
    }
    if any(conversion.get(k) != v for k, v in expected.items()):
        raise ValueError("Native conversion report disagrees with the physical export")


def check_record(fields, prefix, offsets, bits):
    previous = None
    for role in ROLES:
        for part in PARTS:
            name = f"{prefix}.{role}.{part}"
            shape, dtype, width = {
                "trellis": ([8, 8, 16 * bits], "int16", 2),
                "mul1": ([], "int32", 4),
                "suh": ([128], "float16", 2),
                "svh": ([128], "float16", 2),
            }[part]
            field = fields[name]
            if field != {"shape": shape, "dtype": dtype, "n_bytes": width * math.prod(shape)}:
                raise ValueError(f"Invalid {bits}-bit mul1 record at {name}")
            file, first, last = offsets[name]
            if previous is not None and previous != (file, first):
                raise ValueError(f"Non-contiguous expert record at {name}")
            previous = (file, checked_extent(first, last, math.prod(shape), width))


def decode_output(source, destination, ids, bits):
    """Use the independent CPU EXL3 reference for weights and Transformers for the network."""
    import torch

    sys.path.insert(0, str(ROOT / "scripts"))
    from exl3_reference import public_weight

    torch.set_num_threads(1)
    original, stored = read_shards(source), read_shards(destination)
    offsets = record_offsets(destination)
    index = json.loads((destination / "model.safetensors.index.json").read_text())
    if index.get("weight_map") != {key: file for key, (file, _, _) in offsets.items()}:
        raise ValueError("Published weight map disagrees with safetensors headers")
    total = sum(last - first for _, first, last in offsets.values())
    if index.get("metadata", {}).get("total_size") != total:
        raise ValueError("Published weight index has incorrect payload size")
    fields = {
        k: {
            "dtype": str(t.dtype).removeprefix("torch."),
            "n_bytes": t.numel() * t.element_size(),
            "shape": list(t.shape),
        }
        for k, t in stored.items()
    }
    model = reference_model(source)
    protected = {
        k for k in original if not k.endswith((".experts.gate_up_proj", ".experts.down_proj"))
    }
    for key in protected:
        a, b = original[key], stored[key]
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        ):
            raise ValueError(f"Protected tensor changed: {key}")
    seen = set(protected)
    errors = {}
    with torch.inference_mode():
        for layer, block in enumerate(blocks(model)):
            bank = block.mlp.experts
            for expert in range(EXPERTS):
                prefix = expert_prefix(layer, expert)
                check_record(fields, prefix, offsets, bits)
                left, right = bank.gate_up_proj[expert].chunk(2)
                for role, parameter in zip(
                    ROLES, (bank.down_proj[expert], left, right), strict=True
                ):
                    name = f"{prefix}.{role}"
                    seen.update(f"{name}.{part}" for part in PARTS)
                    # Independent NumPy decode, `[outputs, inputs]` like torch Linear.
                    decoded = (
                        public_weight(
                            stored[name + ".trellis"].numpy(),
                            stored[name + ".suh"].numpy(),
                            stored[name + ".svh"].numpy(),
                            bits,
                            mul1=True,
                        )
                        .astype(np.float16)
                        .astype(np.float32)
                    )
                    if decoded.shape != parameter.shape or not np.isfinite(decoded).all():
                        raise ValueError(f"Invalid decoded projection {name}")
                    w = parameter.numpy()
                    errors[name] = float(np.linalg.norm(decoded - w) / np.linalg.norm(w))
                    parameter.copy_(torch.from_numpy(decoded))
    if set(stored) != seen:
        raise ValueError("Unrecognized or missing output tensors")
    check_plan(
        json.loads((destination / "quantization_config.json").read_text()),
        json.loads((destination / "mlxl3_convert_report.json").read_text()),
        fields,
        set(errors),
        bits,
        len({file for file, _, _ in offsets.values()}),
    )
    original_config = json.loads((source / "config.json").read_text())
    published_config = json.loads((destination / "config.json").read_text())
    if (
        published_config.pop("mlxl3_text_runtime", None) != "qwen4_exp_exl3_v1"
        or published_config != original_config
    ):
        raise ValueError("Changed Flash configuration or missing native runtime marker")
    for key in ("tokenizer.json", "tokenizer_config.json"):
        if (source / key).read_bytes() != (destination / key).read_bytes():
            raise ValueError(f"Tokenizer asset changed: {key}")
    target = logits(model, ids)
    draft = source_and_draft(model, ids)[1] if hasattr(model, "mtp") else None
    return (
        target,
        draft,
        {
            "packed_code_bits": bits,
            "verified_plan_projections": len(errors),
            "protected_tensors": len(protected),
            "weight_relative_l2": errors,
        },
    )


def distinct_visits(paired):
    options = [np.flatnonzero(row <= 0.04).tolist() for row in paired]
    matched = {}

    def claim(i, visited):
        for j in options[i]:
            if j not in visited:
                visited.add(j)
                if j not in matched or claim(matched[j], visited):
                    matched[j] = i
                    return True
        return False

    return all(claim(i, set()) for i in range(len(paired)))


def check_capture(captured, reference, rows, mtp=False, details=None):
    """Each sampled pair must correspond to one real visit to that expert, even on top-1."""
    expected = {
        f"{expert_prefix(layer, e)}.{role}"
        for layer in range(2 + int(mtp))
        for e in range(EXPERTS)
        for role in ROLES
    }
    if set(captured) != expected or set(reference) != {
        k for k in expected if not k.endswith(".up_proj")
    }:
        raise ValueError("Wrong routed capture keys")
    worst = 0.0
    failures = []
    for key in sorted(k for k in reference if k.endswith(".gate_proj")):
        base = key.removesuffix(".gate_proj")
        chosen = captured[key]
        if not np.array_equal(chosen, captured[base + ".up_proj"]):
            raise ValueError("Gate/up calibration inputs disagree")
        distances_ = []
        for role in ("gate_proj", "down_proj"):
            a = captured[f"{base}.{role}"].astype(np.float32)
            b = reference[f"{base}.{role}"].astype(np.float32)
            if a.shape != (rows, HIDDEN) or b.ndim != 2 or b.shape[1] != HIDDEN or len(b) < rows:
                raise ValueError("Invalid routed calibration row geometry")
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError("Nonfinite calibration row")
            # Pairwise squared distances using a small Gram matrix (no 3-D temporary).
            bn = np.einsum("ij,ij->i", b, b)
            diff = np.einsum("ij,ij->i", a, a)[:, None] + bn - 2 * a @ b.T
            distances_.append(np.sqrt(np.maximum(0, diff) / np.maximum(1e-14, bn)))
        paired = np.maximum(*distances_)
        nearest = paired.min(axis=1)
        maximum = float(nearest.max())
        exact_expert = bool(maximum <= 0.04 and distinct_visits(paired))
        if details is not None:
            details[base] = {
                "max_paired_relative_l2": maximum,
                "unmatched_rows": np.flatnonzero(nearest > 0.04).tolist(),
                "distinct_routed_visits": exact_expert,
            }
        if maximum > 0.04:
            failures.append(f"Wrong routed calibration pair at {key}, relative error {maximum}")
        elif not exact_expert:
            failures.append(f"Repeated routed calibration visit at {key}")
        worst = max(worst, maximum)
    if failures:
        raise ValueError("; ".join(failures))
    return worst


def command(argv, env, timeout, log, request=None):
    with (
        log.open("w+") as errors,
        subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            env=env,
            start_new_session=True,
        ) as child,
    ):
        try:
            out, _ = child.communicate(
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
            errors.seek(0)
            raise RuntimeError(
                f"{Path(argv[0]).name} exited {child.returncode}: {errors.read()[-1200:]} {out[-500:]}"
            )
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def bridge(engine, model, prompt, count, next_id, log, env, timeout):
    digest = 0xCBF29CE484222325
    for byte in next_id.to_bytes(4, "little"):
        digest = ((digest ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    deadline = time.monotonic() + timeout
    with (
        log.open("w") as errors,
        JsonProcess(
            [engine, "bridge", model, "--context-length", "128"], stderr=errors, env=env
        ) as proc,
    ):
        event = proc.receive(deadline)
        if event.get("type") == "loading":
            event = proc.receive(deadline)
        if event.get("type") != "ready":
            raise ValueError(f"Bridge load failed: {event}")
        request = {
            "type": "generate",
            "request_id": "flash-mini",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_k": 0,
            "repetition_penalty": 1.0,
            "max_tokens": 1,
            "mtp": False,
            "dflash2": False,
        }
        proc.send(request, deadline)
        for _ in range(64):
            reply = proc.receive(deadline)
            if reply.get("request_id") != request["request_id"] or reply.get("type") == "error":
                raise ValueError(f"Unexpected bridge event: {reply}")
            if reply.get("type") == "complete":
                stats = reply.get("stats") or {}
                if (
                    stats.get("prompt_tokens"),
                    stats.get("generated_tokens"),
                    reply.get("token_hash"),
                ) != (count, 1, f"{digest:016x}"):
                    raise ValueError(f"Bridge generation differs from imposed forward: {reply}")
                return {
                    "prompt_tokens": count,
                    "next_token": next_id,
                    "token_hash": reply["token_hash"],
                }
    raise ValueError("Incomplete bridge generation")


def qualify(root, args, report):
    from safetensors.numpy import load_file

    engine = args.engine.resolve(strict=True)
    inference = (args.inference_engine or args.engine).resolve(strict=True)
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "MLXL3_CONVERTER": str(engine),
        "PYTHONPATH": str(ROOT / "benchmarks"),
        "VECLIB_MAXIMUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    report.update(converter_sha256=sha256(engine), inference_sha256=sha256(inference))
    # Separate processes release Torch before the native quantizer, capture and bridge load.
    fixture = root / "fixture"
    python = [sys.executable, str(Path(__file__).resolve())]
    command(
        [
            *python,
            "--fixture-only",
            "--output",
            fixture,
            "--variant",
            args.variant,
            "--rows",
            str(args.rows),
        ],
        env,
        args.timeout,
        root / "fixture.log",
    )
    source = fixture / "source"
    report["fixture"] = json.loads((fixture / "report.json").read_text())
    ids = report["fixture"]["tokens"]
    reference = np.load(fixture / "reference.npy", allow_pickle=False)
    capture = root / "capture.safetensors"
    short = root / "short.txt"
    short.write_text("word0 word1")
    call = [
        engine,
        "capture-calibration",
        source,
        capture,
        "--rows",
        str(args.rows),
        "--seq-len",
        "64",
        "--text",
    ]
    try:
        command([*call, short], env, args.timeout, root / "short.log")
    except RuntimeError as err:
        if capture.exists() or "too few routed rows" not in str(err).lower():
            raise
    else:
        raise ValueError("Capture accepted insufficient routed rows")
    (capture_summary,) = command(
        [*call, fixture / "calibration.txt"], env, args.timeout, root / "capture.log"
    )
    cutoffs = json.loads((fixture / "route-cutoffs.json").read_text())
    n = capture_summary.get("seqs_run")
    expected_records = 18 if args.variant == "sparse" else 12
    if (
        type(n) is not int
        or not 1 <= n <= len(cutoffs)
        or capture_summary.get("captured_count") != expected_records
        or capture_summary.get("expert_fallback") != []
        or capture_summary.get("min_seen", 0) < args.rows
    ):
        raise ValueError("Incomplete native calibration report")
    report["captured_sequences"] = n
    strict = {"passed": False, "banks": {}}
    report["strict_routed_capture"] = strict
    with np.load(fixture / "routes.npz", allow_pickle=False) as expected:
        report["max_capture_relative_l2"] = check_capture(
            load_file(capture),
            {k: v[: cutoffs[n - 1][k]] for k, v in expected.items()},
            args.rows,
            mtp=args.variant == "sparse",
            details=strict["banks"],
        )
    strict["passed"] = True

    def studio(request):
        events = command(
            [sys.executable, ROOT / "scripts/quantization_studio.py"],
            env,
            args.timeout,
            root / f"studio-{request['operation']}.log",
            request,
        )
        if not events or events[-1].get("type") != "result":
            raise ValueError(f"Missing Studio result: {events[-1:]}")
        return events[-1]["result"]

    probe = studio({"operation": "probe", "source": str(source)})
    if not probe.get("conversion_supported"):
        raise ValueError(f"Studio did not recognize the source: {probe.get('reason')}")
    output = root / "converted"
    result = studio(
        {
            "operation": "convert",
            "source": probe,
            "output": str(output),
            "jobs": str(root / "jobs"),
            "engine": str(inference),
            "settings": {
                "rows": args.rows,
                "bits": args.bits,
                "sequence": 64,
                "calibration": str(fixture / "calibration.txt"),
                "validation": str(fixture / "heldout.txt"),
            },
        }
    )
    if (
        result.get("status") != "complete"
        or result.get("quality", {}).get("tokens") != len(ids) - 1
    ):
        raise ValueError("Studio job or held-out validation incomplete")
    (work,) = (root / "jobs").glob("*/work")
    report["source_vs_transformers"] = distances(
        np.load(work / "teacher.npy", allow_pickle=False), reference
    )
    data = command(
        [inference, "forward", output, "--tokens", ",".join(map(str, ids[:-1]))],
        env,
        args.timeout,
        root / "forward.log",
    )
    actual = np.stack(
        [native_logits(row, token, VOCAB) for row, token in zip(data, ids[:-1], strict=True)]
    )
    np.save(root / "engine.npy", actual)
    decode_path = root / "decode"
    command(
        [
            *python,
            "--decode",
            output,
            "--fixture",
            fixture,
            "--bits",
            str(args.bits),
            "--output",
            decode_path,
        ],
        env,
        args.timeout,
        root / "decode.log",
    )
    decoded = np.load(decode_path / "decoded.npy", allow_pickle=False)
    report.update(
        decode=json.loads((decode_path / "report.json").read_text()),
        engine_vs_decoded=distances(actual, decoded),
        decoded_vs_source=distances(decoded, reference),
        engine_vs_source=distances(actual, reference),
        studio_quality=result["quality"],
    )
    write_json(root / "report.json", report)
    prompt = " ".join((fixture / "heldout.txt").read_text().split()[:-1])
    report["bridge"] = bridge(
        inference,
        output,
        prompt,
        len(ids) - 1,
        int(actual[-1].argmax()),
        root / "bridge.log",
        env,
        args.timeout,
    )
    for metric, r, k in (
        ("source_vs_transformers", 0.035, 0.001),
        ("engine_vs_decoded", 0.035, 0.001),
        ("engine_vs_source", 0.30, 0.05),
    ):
        gate(report[metric]["relative_l2"], report[metric]["mean_kl"], r, k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture-only", action="store_true")
    mode.add_argument("--engine", type=Path)
    mode.add_argument(
        "--decode",
        type=Path,
        help="Independently decode and evaluate a converted checkpoint on CPU",
    )
    parser.add_argument(
        "--fixture", type=Path, help="Existing fixture directory, required with --decode"
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=(2, 4, 6),
        default=2,
        help="Uniform code width of all projected experts",
    )
    parser.add_argument("--inference-engine", type=Path)
    parser.add_argument("--variant", choices=("all", "sparse"), default="all")
    parser.add_argument("--rows", type=int, choices=(32, 128), default=128)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=positive_seconds, default=300)
    args = parser.parse_args()
    if (args.decode is None) != (args.fixture is None) or (
        args.inference_engine and not args.engine
    ):
        parser.error("--decode and --fixture must be paired; --inference-engine requires --engine")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    path = root / "report.json"
    report = {"status": "running", "passed": False}
    if not args.fixture_only:
        report["bits"] = args.bits
    write_json(path, report)
    try:
        if args.fixture_only:
            report.update(variant=args.variant, **make_fixture(root, args.variant, args.rows))
        elif args.decode:
            ids = json.loads((args.fixture / "report.json").read_text())["tokens"]
            decoded, draft, summary = decode_output(
                args.fixture / "source", args.decode, ids[:-1], args.bits
            )
            np.save(root / "decoded.npy", decoded)
            if draft is not None:
                np.save(root / "draft-decoded.npy", draft)
                summary["draft_decoded_vs_source"] = distances(
                    draft, np.load(args.fixture / "draft-reference.npy", allow_pickle=False)
                )
            report.update(summary)
        else:
            qualify(root, args, report)
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(path, report)
        raise
    # macOS returns bytes, Linux reports KiB. RSS is for this process only.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["peak_rss_bytes"] = int(rss if sys.platform == "darwin" else rss * 1024)
    report.update(status="complete", passed=True)
    write_json(path, report)
    print(json.dumps({"status": "complete", "passed": True}))


if __name__ == "__main__":
    main()
