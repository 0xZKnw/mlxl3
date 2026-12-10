"""Compare native logits with CPU Transformers and the upstream GLQ reference decoder.

Use a local dense-Llama GLQ-trellis model and a checkout of cnygaard/glq.
The CPU reference materializes its floating-point projections. The native engine reads the packed checkpoint.
"""

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding


def compare(model_dir, upstream, engine, tokens):
    # Only the pure reference submodules are needed, no CUDA extension.
    package = types.ModuleType("glq")
    package.__path__ = [str(upstream / "glq")]
    sys.modules["glq"] = package
    tcq = importlib.import_module("glq.trellis")
    had = importlib.import_module("glq.hadamard")
    config = LlamaConfig.from_dict(json.loads((model_dir / "config.json").read_text()))
    config._attn_implementation = "eager"
    params = config.quantization_config
    weights = load_file(model_dir / "model.safetensors")
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
    model.model.rotary_emb = LlamaRotaryEmbedding(config, device="cpu")
    floating = {k: v for k, v in weights.items() if k.endswith((".weight", ".bias"))}
    model.load_state_dict(floating, strict=False, assign=True)
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    class ReferenceLinear(torch.nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name
            self.decoded = None

        def forward(self, x):
            def get(key):
                return weights[self.name + "." + key]

            su, sv = get("SU").float(), get("SV").float()
            result = self.decoded
            for stage, name in enumerate(("trellis_packed", "trellis_packed2")):
                if self.decoded is not None or self.name + "." + name not in weights:
                    continue
                packed = get(name)
                book = tcq.TrellisCodebook(
                    params["variant"],
                    packed.shape[1] // 16,
                    tlut=weights.get(self.name + ".tlut"),
                    device="cpu",
                )
                decoded = tcq.decode_layer(
                    book, packed, len(su), len(sv), params["trellis_layout"] == "kernel"
                ).float()
                if stage == 0:
                    result = decoded
                else:
                    result = result + decoded * get("inv_resid_scale2")
            self.decoded = result
            rotation = had.block_diagonal_fht(x.float() * sv, had._block_decompose(len(sv)))
            y = rotation @ (result * get("Wscale")).T
            y = had.block_diagonal_fht(y, had._block_decompose(len(su))) * su
            return y.to(x.dtype)

    prefixes = [k.removesuffix(".trellis_packed") for k in weights if k.endswith(".trellis_packed")]
    assert prefixes
    for prefix in prefixes:
        parent, name = prefix.rsplit(".", 1)
        setattr(model.get_submodule(parent), name, ReferenceLinear(prefix))
    assert all(not p.is_meta for p in model.parameters()) and config.vocab_size > 0
    with torch.inference_mode():
        model.eval()
        batch = model(torch.tensor([tokens]), use_cache=False).logits[0, -1:].float().numpy()
        assert batch.shape == (1, config.vocab_size)
        cache = None
        serial = []
        for token in tokens:
            output = model(torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            serial.append(output.logits[0, -1].float().numpy())
    check(engine, model_dir, tokens, np.stack(serial), batch_mode=False)
    check(engine, model_dir, tokens, batch, batch_mode=True)


def check(engine, model_dir, tokens, expected, batch_mode):
    run = subprocess.run(
        [
            engine,
            "forward",
            model_dir,
            "--tokens",
            ",".join(map(str, tokens)),
            *(["--batch"] if batch_mode else []),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    rows = [json.loads(line) for line in run.stdout.splitlines()]
    assert [r["token"] for r in rows] == (tokens[-1:] if batch_mode else tokens)
    actual = (
        np.array([r["logits"] for r in rows], dtype=np.uint16).view(np.float16).astype(np.float32)
    )
    assert expected.shape == actual.shape and expected.shape[1] > 0
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    delta = actual - expected
    cosines = (actual * expected).sum(1) / (
        np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1)
    )
    print(
        json.dumps(
            dict(
                batch=batch_mode,
                tokens=tokens,
                count=actual.size,
                max_abs=float(np.max(np.abs(delta))),
                rms=float(np.sqrt(np.mean(delta**2))),
                cosine=cosines.tolist(),
                top_native=actual.argmax(1).tolist(),
                top_reference=expected.argmax(1).tolist(),
            )
        )
    )
    # BLAS reductions and BF16 normalization differ across GPU MLX and CPU PyTorch.
    assert float(np.min(cosines)) > 0.999 and float(np.sqrt(np.mean(delta**2))) < 0.12
    assert np.array_equal(actual.argmax(1), expected.argmax(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--glq", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--tokens", default="1,2,3")
    args = parser.parse_args()
    torch.set_num_threads(2)
    compare(args.model, args.glq, args.engine.resolve(), [int(t) for t in args.tokens.split(",")])
