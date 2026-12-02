# Use MLXL3 with other tools

[Documentation](README.md)

MLXL3 serves the loaded model behind an **OpenAI-compatible Chat Completions API**. Any tool that lets you set a base URL, a model name and an API key can use it for chat, within the [limits](#what-works-today) below.

| Tool | Status |
| --- | --- |
| Your own code (OpenAI SDKs, `curl`) | Works |
| [Continue](#continue) | Chat and Edit work. Agent mode and autocomplete do not yet. |
| [Zed](#zed) | Works with tools turned off for the model |
| [OpenCode](#opencode) | Not yet: it always sends tool definitions |

## 1. Start the server

**Desktop:** open **Server**, pick a model and start it. The app shows the address, a generated API key and ready-to-copy `curl` commands. The default port is 8000.

**Command line:**

```sh
printf %s "$MLXL3_API_KEY" | mlxl3 serve my-model --port 8000 --api-key-stdin
```

`my-model` is a name from `mlxl3 list` or a path to an EXL3 model folder. The base URL is then `http://127.0.0.1:8000/v1`. Binding to the local network (`--host 0.0.0.0`, or the network option in Desktop) always requires a key.

## 2. Find the model ID

Every request must name the model the server is running, exactly. Ask the server:

```sh
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $MLXL3_API_KEY"
```

```json
{"data":[{"id":"Inkling-2-Mini-EXL3-3.33bpw-5d8cff98","object":"model","owned_by":"mlxl3"}],"object":"list"}
```

Use that `id` in the configurations below. It is the model's name in your local library, so it can differ from one Mac to another.

## What works today

| Supported | Rejected with HTTP 400 |
| --- | --- |
| Streaming and non-streaming chat, `stream_options.include_usage` | Tool and function calling (`tools`, `tool_choice`) |
| `system`, `user` and `assistant` messages, text content parts | Stop sequences (`stop`, except an empty list) |
| Images for vision models (local data, no remote URLs) | `frequency_penalty` other than 0, `n` other than 1, `seed`, `logit_bias` |
| `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `presence_penalty`, `repetition_penalty` | Any field MLXL3 does not know (for example `user`) |
| `reasoning_effort` | A `model` that is not the one being served |
| `response_format`: `text`, `json_object`, `json_schema` | |

- **One generation at a time.** A second request while one is running gets HTTP 429 with `Retry-After: 1`. Tools that fire several requests at once will see retries.
- **Thinking models** stream their reasoning in `reasoning_content` and the answer in `content`. Leave enough output tokens: with a small `max_tokens`, the whole budget can go to reasoning and the answer comes back empty. A lower `reasoning_effort` shortens the thinking.
- `GET /v1/capabilities` tells you what the running engine and model accept (images, reasoning levels, response formats). Query it rather than guessing.
- Speculative decoding (MTP, DFlash2) is not used through the HTTP API.

Tool calling over HTTP is the main missing piece: agent modes in coding tools rely on it.

## Your own code

**curl:**

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $MLXL3_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"YOUR-MODEL-ID","messages":[{"role":"user","content":"Explain a mutex."}],"max_tokens":1024,"stream":true}'
```

**OpenAI Python SDK:**

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.environ["MLXL3_API_KEY"])
model = client.models.list().data[0].id  # the model MLXL3 is serving

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Explain a mutex."}],
    max_tokens=1024,
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Continue

Add MLXL3 as an `openai` model in `config.yaml`, and use it in **Chat** mode:

```yaml title="config.yaml"
name: My Config
version: 0.0.1
schema: v1

models:
  - name: MLXL3
    provider: openai
    model: YOUR-MODEL-ID
    apiBase: http://127.0.0.1:8000/v1
    apiKey: YOUR-MLXL3-KEY
    maxStopWords: 0
    roles:
      - chat
      - edit
      - apply
```

- `maxStopWords: 0` makes Continue send an empty stop list, which MLXL3 accepts. Without it, a request that carries stop words is rejected.
- **Agent mode** needs tool calling, and **autocomplete** needs stop sequences, so leave them on another model for now.

## Zed

Add an OpenAI-compatible provider in `settings.json` and turn tools off for the model:

```json
{
  "language_models": {
    "openai_compatible": {
      "MLXL3": {
        "api_url": "http://127.0.0.1:8000/v1",
        "available_models": [
          {
            "name": "YOUR-MODEL-ID",
            "display_name": "MLXL3",
            "max_tokens": 32768,
            "capabilities": {
              "tools": false,
              "images": false,
              "parallel_tool_calls": false,
              "prompt_cache_key": false
            }
          }
        ]
      }
    }
  }
}
```

- Enter the API key in Zed's provider settings, not in `settings.json`.
- Set `max_tokens` to the context length the server runs with.
- With `"tools": false`, Zed sends no tool definitions, so its tool-based agent features are not available with this model. For a vision model, `"images": true` lets you attach images.

## OpenCode

Not supported yet. OpenCode always sends tool definitions, which MLXL3 rejects with `OpenAI tool calls are not supported by MLXL3`. It also sends several requests at once, which MLXL3 answers with "busy" retries. It will work once MLXL3 supports tool calling over HTTP.

## Troubleshooting

| Error | Cause and fix |
| --- | --- |
| `Invalid API key` (401) | Missing or wrong key. Copy it again from Desktop, or check the key given to `--api-key-stdin`. |
| `Model does not match this session` | The `model` field is not the served model. Use the `id` from `GET /v1/models`. |
| `OpenAI tool calls are not supported by MLXL3` | The tool sent `tools`. Use a chat mode, or turn tools off for the model. |
| `Stop sequences are not supported by MLXL3` | The tool sent `stop`. In Continue, set `maxStopWords: 0`; don't use the model for autocomplete. |
| `… is not supported by MLXL3` | The tool sent a field MLXL3 does not accept. |
| `MLXL3 is busy; retry later` (429) | Another generation is running. Wait for it, or use one client at a time. |
| Empty answer with `finish_reason: "length"` | A thinking model used the whole budget to reason. Raise `max_tokens` or lower `reasoning_effort`. |

## How this page was checked

On 2026-12-01, against `mlxl3 serve` with engine 2.0.40 and Inkling 2 Mini (EXL3 3.33 bpw) on an Apple M5:

- `curl` requests checked every status in the tables above: models with and without a key, streaming and non-streaming chat, `reasoning_effort` and the rejected fields. Each rejection returned the message quoted in Troubleshooting.
- **Continue** and **Zed** were not run. Requests with the same fields they send (built from their source code: Continue with `maxStopWords: 0`, Zed with tools off) were accepted and streamed to the end.
- **OpenCode 2.2.6** was run against the server and failed with the tool-call error described above.
- The Python example was not run.
