# E1(a): server embeddings vs PyTorch reference. Exit 1 on any failed check.
import base64, json, math, struct, sys, urllib.request, urllib.error
base, key, ref_path, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
ref = json.load(open(ref_path))
texts = ref["texts"]
def call(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(),
        {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
def unit(v):
    n = math.sqrt(sum(x * x for x in v)); return [x / n for x in v]
def cos(a, b): return sum(x * y for x, y in zip(unit(a), unit(b)))
report = {"checks": {}, "cosines": [], "ok": False}
st, oa = call("/v1/embeddings", {"model": "any", "input": texts})
assert st == 200, (st, oa)
vecs = [d["embedding"] for d in oa["data"]]
c = report["checks"]
c["count"] = len(vecs) == len(texts)
c["indices"] = [d["index"] for d in oa["data"]] == list(range(len(texts)))
c["width"] = all(len(v) == len(ref["vectors"][0]) for v in vecs)
c["finite"] = all(math.isfinite(x) for v in vecs for x in v)
norms = [math.sqrt(sum(x * x for x in v)) for v in vecs]
c["unit_norm"] = all(abs(n - 1) <= 1e-3 for n in norms)
report["cosines"] = [cos(v, r) for v, r in zip(vecs, ref["vectors"])]
c["cosine_ge_0.999"] = all(x >= 0.999 for x in report["cosines"])
report["usage"] = oa["usage"]
report["reference_token_lengths"] = ref["token_lengths"]
c["usage_tokens"] = oa["usage"]["prompt_tokens"] == sum(min(n, 512) for n in ref["token_lengths"])
# a distinct-text sanity: query vs its own document closer than vs the other document
c["retrieval_sanity"] = cos(vecs[0], vecs[1]) > cos(vecs[0], vecs[3]) and cos(vecs[2], vecs[3]) > cos(vecs[2], vecs[1])
st, ol = call("/api/embed", {"model": "any", "input": texts})
c["ollama_same"] = st == 200 and max(abs(a - b) for v, w in zip(vecs, ol["embeddings"]) for a, b in zip(v, w)) <= 1e-6
st, ob = call("/v1/embeddings", {"input": texts[:2], "encoding_format": "base64"})
dec = [list(struct.unpack(f"<{len(vecs[0])}f", base64.b64decode(d["embedding"]))) for d in ob["data"]]
c["base64_same"] = st == 200 and max(abs(a - b) for v, w in zip(vecs[:2], dec) for a, b in zip(v, w)) <= 1e-6
# batch independence: one text alone gives the same vector as inside the batch
st, one = call("/v1/embeddings", {"input": texts[3]})
c["batch_independent"] = st == 200 and max(abs(a - b) for a, b in zip(one["data"][0]["embedding"], vecs[3])) <= 1e-5
st, err = call("/api/embed", {"input": texts[-1], "truncate": False})
c["no_truncate_400"] = st == 400 and "512" in json.dumps(err)
st, err = call("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
c["chat_refused_400"] = st == 400
report["ok"] = all(c.values())
json.dump(report, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in report.items() if k != "cosines"}), "min cosine", min(report["cosines"]))
sys.exit(0 if report["ok"] else 1)
