# PyTorch reference embeddings (sentence-transformers, CPU f32) for E1(a).
import json, sys
import torch
from sentence_transformers import SentenceTransformer
snap, texts_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
texts = json.load(open(texts_path))
long = "document: " + " ".join(f"word{i} la ville de Paris est belle" for i in range(200))
texts = [long if t == "LONG" else t for t in texts]
model = SentenceTransformer(snap, trust_remote_code=True, device="cpu", model_kwargs={"torch_dtype": torch.float32})
print("max_seq_length", model.max_seq_length, file=sys.stderr)
tok = model.tokenizer
lengths = [len(tok(t)["input_ids"]) for t in texts]
vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=False, batch_size=1)
json.dump({"texts": texts, "token_lengths": lengths, "vectors": vectors.tolist(),
           "torch": torch.__version__, "dtype": str(next(model.parameters()).dtype)}, open(out, "w"))
print("ok", vectors.shape, lengths, file=sys.stderr)
