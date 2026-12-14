# Trellis command line and API on Mac

The macOS Terminal installer adds `mlxl3` to your shell, and `brew install 0xzknw/mlxl3/mlxl3` installs it separately. For a new Trellis DMG installation, use `/Applications/Trellis Desktop.app/Contents/Resources/runtime/mlxl3`. An upgrade can retain the original bundle path.

Use a local checkpoint path and set `MLXL3_KEY` to a private key of your choice.

```sh
mlxl3 hub search LFM3                         # browse, download and resume EXL3 models
mlxl3 register lfm3 /path/to/LFM3-1.7B-EXL3-8bpw
mlxl3 run lfm3 --prompt 'Explain a ring buffer.' --max-tokens 128
printf %s "$MLXL3_KEY" | mlxl3 serve lfm3 --port 8000 --api-key-stdin
```

Run this in a second shell with the same key.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $MLXL3_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"lfm3","messages":[{"role":"user","content":"Explain a mutex."}],"stream":true}'
```

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/models` | Loaded model |
| `POST /v1/chat/completions` | Chat Completions, JSON or SSE streaming, tools, images for vision models, `reasoning_effort`, `stop`, `seed` |
| `POST /v1/messages` | Anthropic Messages, so Claude Code and the Anthropic SDKs can use a local model |
| `POST /api/chat` · `/api/generate` · `GET /api/tags` | Ollama API, for Ollama clients |
| `POST /v1/embeddings` · `/api/embed` | Embeddings, when serving `LFM2.5-Embedding-350M` |
| `GET /v1/capabilities` | What the running engine supports: query it rather than assuming |
| `POST /v1/decide` | Decision models (`mlxl3 decide-serve`) |
| `GET /health` · `GET /ready` | Liveness and readiness |

A non-loopback host always requires an API key. `mlxl3 --help` lists every command, including `inspect`, `mcp` and the speculative-decoding helpers. Details are in the [engine documentation](../../native/README.md).

`mlxl3 serve --mtp-head` or `--dflash-draft` adds speculative decoding to every request. Requests that arrive while one runs wait their turn.

See [Use Trellis with other tools](../integrations.md) for client configuration and supported features.
