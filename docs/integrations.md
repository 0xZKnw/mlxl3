# Use MLXL3 with other tools

[Documentation](README.md)

MLXL3 serves the loaded model behind three APIs at once: **OpenAI Chat Completions** (`/v1/chat/completions`), **Anthropic Messages** (`/v1/messages`) and **Ollama** (`/api/chat`, `/api/generate`). An embedding model is served behind **`/v1/embeddings`** and Ollama's `/api/embed`. Any tool that lets you set a base URL and an API key can use it, within the [limits](#what-works-today) below.

| Tool | Status |
| --- | --- |
| Your own code (OpenAI or Anthropic SDKs, `curl`) | Works, including [tool calling](#tool-calling) |
| [Claude Code](#claude-code) | Works through the Anthropic Messages API (Mac engine) |
| [Ollama clients](#ollama-clients) (Open WebUI, Raycast, scripts using `ollama-python`…) | Chat, generate, model list and embeddings |
| [Embeddings](#embeddings) for RAG and search | `LFM2.5-Embedding-350M` behind `/v1/embeddings` |
| [Continue](#continue) | Chat and Edit work. Agent mode uses tool calling, not yet checked with Continue. Autocomplete does not work. |
| [Zed](#zed) | Works with tools turned off for the model. Tools on: not yet checked. |
| [OpenCode](#opencode) | Works, with tool calling (Mac engine) |

## 1. Start the server

**Desktop:** open **Server**, pick a model and start it. The app shows the address, a generated API key and ready-to-copy `curl` commands. The default port is 8000.

**Command line:**

```sh
printf %s "$MLXL3_API_KEY" | mlxl3 serve my-model --port 8000 --api-key-stdin
```

`my-model` is a name from `mlxl3 list` or a path to an EXL3 model folder. The base URL is then `http://127.0.0.1:8000/v1` (OpenAI), `http://127.0.0.1:8000` (Anthropic and Ollama clients). Binding to the local network (`--host 0.0.0.0`, or the network option in Desktop) always requires a key. Send it as `Authorization: Bearer KEY` or as `x-api-key: KEY`.

**Speculative decoding** applies to every request when you start the server with it, for a Qwen 3.6 or 3.8 model:

```sh
mlxl3 serve qwen3.6-35b-a3b --mtp-head /path/to/Qwen3.6-35B-A3B-MTP-4bit --mtp-depth 3
mlxl3 serve qwen3.6-35b-a3b --dflash-draft /path/to/Qwen3.6-35B-A3B-DFlash2
```

MTP works with every sampling setting. DFlash2 is used for greedy requests (`temperature: 0`) and skipped for the others. `GET /v1/capabilities` reports both under `api.mtp` and `api.dflash`. Choose one of the two.

## 2. Find the model ID

Any model name is accepted: MLXL3 serves one model and answers with it whatever the request names, so tools with a fixed model list work. To show the real name, ask the server:

```sh
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $MLXL3_API_KEY"
```

```json
{"data":[{"id":"Inkling-2-Mini-EXL3-3.33bpw-5d8cff98","object":"model","owned_by":"mlxl3"}],"object":"list"}
```

The configurations below use that `id`, but any name works.

## What works today

| Supported | Rejected with HTTP 400 |
| --- | --- |
| Streaming and non-streaming chat, `stream_options.include_usage` | `tool_choice` `"required"` or naming a function, legacy `function_call` |
| `system`, `user`, `assistant` and `tool` messages, text content parts | `stop` together with `response_format` |
| Function tools: `tools`, `tool_choice` `"auto"` or `"none"`, `parallel_tool_calls` | `n` other than 1, a non-empty `logit_bias` |
| Images for vision models (local data, no remote URLs) | `logprobs: true` |
| `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `min_p`, `top_k`, `frequency_penalty`, `presence_penalty`, `repetition_penalty` | Any other field MLXL3 does not know |
| `stop` (up to 16 sequences of up to 256 bytes), `seed` | |
| `reasoning_effort` | |
| `response_format`: `text`, `json_object`, `json_schema` | |
| Ignored metadata: `user`, `metadata`, `store`, `service_tier`, `safety_identifier`, `prompt_cache_key`, `modalities: ["text"]` | |

For OpenAI and Ollama requests, `frequency_penalty` and `min_p` default to zero. `frequency_penalty` (−2 to 2) subtracts its value for every previous occurrence of a generated token. `min_p` (0 to 1) keeps tokens whose probability is at least that fraction of the highest probability, after temperature and top-k, before top-p. At temperature zero the highest penalized score wins.

- **One generation at a time, in order.** Requests that arrive while one runs wait their turn (first come, first served), up to 16 waiting and 10 minutes each. Beyond that the server answers HTTP 429 with `Retry-After: 1`.
- **Stop sequences** end the answer before the first match; the match itself is never sent, also while streaming. They apply to the answer, not to the reasoning.
- **Seeds** make sampling reproducible: the same request with the same `seed` gives the same text on the same engine and model.
- **Thinking models** stream their reasoning in `reasoning_content` and the answer in `content`. Leave enough output tokens: with a small `max_tokens`, the whole budget can go to reasoning and the answer comes back empty. A lower `reasoning_effort` shortens the thinking.
- `GET /v1/capabilities` tells you what the running engine and model accept (images, reasoning levels, response formats). Query it rather than guessing.
- Speculative decoding (MTP, DFlash2) is used when the server is started with it (see [Start the server](#1-start-the-server)).

## Tool calling

On the Mac engine (the Windows app does not support it yet), send function definitions in `tools`. When the model calls them, the response carries them in `message.tool_calls` (each with an `id`, the function `name` and its `arguments` as JSON text) with `finish_reason: "tool_calls"`. Your code runs the functions and sends the results back as `tool` messages with the matching `tool_call_id`, after the assistant message that holds the calls. MLXL3 never runs these functions itself.

```python
import json, os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.environ["MLXL3_API_KEY"])
model = client.models.list().data[0].id
tools = [{"type": "function", "function": {
    "name": "get_time", "description": "Current time in a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
messages = [{"role": "user", "content": "What time is it in Paris?"}]

reply = client.chat.completions.create(model=model, messages=messages, tools=tools, max_tokens=2048)
message = reply.choices[0].message
messages.append(message.model_dump(exclude_none=True))
for call in message.tool_calls or []:
    arguments = json.loads(call.function.arguments)
    messages.append({"role": "tool", "tool_call_id": call.id, "content": f"14:05 in {arguments['city']}"})

final = client.chat.completions.create(model=model, messages=messages, tools=tools, max_tokens=2048)
print(final.choices[0].message.content)
```

- **Streaming:** text arrives in `delta.content` as usual; the calls come in one `delta.tool_calls` chunk (every call whole, with its `index`) just before the final chunk. Arguments are not streamed piece by piece.
- **Choice:** `tool_choice` `"auto"` (the default) lets the model decide; `"none"` hides the tools. MLXL3 cannot force a call, so `"required"` and a named function are rejected. `parallel_tool_calls: false` returns only the first call.
- **Formats:** the model writes calls in its own chat-template format (Qwen, LFM, Gemma, Inkling 2), which MLXL3 parses. A call is recognized when the answer starts with it; Inkling 2 may write text before its call. A call the model writes incompletely is sent back to it to retry, within the turn.
- Arguments come back with their keys sorted. Tool names are 1 to 64 letters, digits, `_`, `-`, `.` or `:`; at most 128 tools per request. `response_format` and `tools` cannot be combined.

## Claude Code

Claude Code talks to the Anthropic Messages API, which MLXL3 serves at the root URL. Start the server with a model that handles tool calls well (Qwen 3.6 or 3.8, Inkling 2) and a context of at least 32k, then:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
export ANTHROPIC_AUTH_TOKEN="$MLXL3_API_KEY"
export ANTHROPIC_MODEL=mlxl3 ANTHROPIC_SMALL_FAST_MODEL=mlxl3
claude
```

- Claude Code's system prompt and tool definitions take about 10,000 tokens: the first answer of a session waits for that prefill, which can take a minute or more on a large model. To let later turns reuse it, raise the prompt-cache budget when you start the server: `MLXL3_PROMPT_CACHE_MIB=1024 mlxl3 serve …` (the default, 256 MiB, is too small for such a prompt on Qwen 3.6 35B, and the server log says so).
- Claude Code asks for up to 32,000 output tokens and lets the model think. A thinking model can think for minutes before acting; Claude Code gives up on a request after 10 minutes. `thinking.display: "omitted"` is honoured: thinking blocks come back empty.
- `thinking` maps to the model's reasoning (`disabled` turns it off); thinking blocks come back as Anthropic `thinking` blocks. `output_config.effort` is accepted and ignored: the model thinks as its chat template does. `output_config.format` (JSON Schema) is supported.
- Anthropic server tools (web search, code execution) have no local equivalent and are left out; client tools work.
- `tool_choice` `any` or a named tool cannot be forced: the model decides, as with `auto`.

**Anthropic SDK:**

```python
import os
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8000", api_key=os.environ["MLXL3_API_KEY"])
reply = client.messages.create(model="mlxl3", max_tokens=1024,
    messages=[{"role": "user", "content": "Explain a mutex."}])
print(reply.content[-1].text)
```

## Ollama clients

Point the client at `http://127.0.0.1:8000` instead of `http://127.0.0.1:11434`. MLXL3 answers `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/embed` and `/api/embeddings`, streaming NDJSON by default as Ollama does. If the server has an API key, the client must send it (`Authorization: Bearer KEY`); start the server without a key on loopback for clients that cannot.

- Options: `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `stop`, `num_predict`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`. Hardware options (`num_ctx`, `num_gpu`, `num_thread`…) are ignored: the server keeps the context it was started with. Other options are rejected.
- `think` turns reasoning on or off; `format` takes `"json"` or a JSON schema; `images` work with vision models.
- Model management (`pull`, `push`, `create`, `copy`, `delete`) is not available: download models with `mlxl3 hub` or the Desktop app.

## Embeddings

Serve an embedding model, then call `/v1/embeddings` (OpenAI) or `/api/embed` (Ollama). The supported model is [LiquidAI/LFM2.5-Embedding-350M](https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M), served from its Hugging Face folder as is:

```sh
hf download LiquidAI/LFM2.5-Embedding-350M --local-dir ~/models/LFM2.5-Embedding-350M
mlxl3 serve ~/models/LFM2.5-Embedding-350M --port 8001
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8001/v1", api_key="KEY")
vectors = client.embeddings.create(model="lfm2.5-embedding",
    input=["query: what is a mutex?", "document: A mutex is a lock..."])
```

- Vectors have 1024 dimensions and unit length, so cosine similarity is a dot product. `encoding_format: "base64"` is supported; `dimensions` must be 1024.
- The model was trained with prefixes: start queries with `query: ` and passages with `document: `.
- Texts longer than 512 tokens are cut to their first 512 tokens. With Ollama's `truncate: false`, a longer text is rejected with HTTP 400 instead.
- Up to 2048 texts per request. A server runs either a chat model or an embedding model: start two servers on two ports for both.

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
    roles:
      - chat
      - edit
      - apply
```

- Older MLXL3 engines rejected stop words; `maxStopWords: 0` is no longer needed.
- **Agent mode** sends tools, which MLXL3 now accepts; it has not been checked with Continue yet. **Autocomplete** uses the legacy completions endpoint, which MLXL3 does not serve, so leave it on another model.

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
- With `"tools": false`, Zed sends no tool definitions, so its tool-based agent features are not available with this model. MLXL3 now accepts tools, but `"tools": true` has not been checked with Zed yet; keep `"parallel_tool_calls": false` if you try it. For a vision model, `"images": true` lets you attach images.

## OpenCode

OpenCode needs [tool calling](#tool-calling), so it works with the Mac engine only (older engines and the Windows app reject its requests with `OpenAI tool calls are not supported by MLXL3`). Add MLXL3 as a provider in `opencode.json` (in your project, or in `~/.config/opencode/`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "mlxl3/YOUR-MODEL-ID",
  "small_model": "mlxl3/YOUR-MODEL-ID",
  "provider": {
    "mlxl3": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "MLXL3",
      "options": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "YOUR-MLXL3-KEY",
        "timeout": false
      },
      "models": {
        "YOUR-MODEL-ID": {
          "name": "MLXL3",
          "tool_call": true,
          "limit": { "context": 32768, "output": 8192 }
        }
      }
    }
  }
}
```

- Set `limit.context` to the context length the server runs with. OpenCode's system prompt and tool definitions take several thousand tokens, so give it at least 32k.
- `small_model` keeps OpenCode's background requests (session titles) on MLXL3 instead of another provider. MLXL3 runs one generation at a time; requests that arrive meanwhile wait their turn.

## Open a Hugging Face model in Desktop

MLXL3 Desktop opens links of the form:

```text
mlxl3://models/download?repo=<owner>/<name>[&revision=<commit or branch>]
```

for example `mlxl3://models/download?repo=turboderp/Qwen3.8-27B-exl3`. The link opens that repository's page in **Models**, with a notice; you check the variant and its size, and nothing downloads until you click **Download**. The link may only carry `repo` (a Hugging Face `owner/name`) and `revision` (a 40-character commit or a branch name such as `4.0bpw`); anything else, and repositories without a complete EXL3 checkpoint or with an architecture MLXL3 does not run, is refused with a message. Websites and model cards can use this link for an "Open in MLXL3" button. A Hugging Face "Use this model → MLXL3" entry is prepared but not submitted yet ([notes](integrations/hf-local-app.md)).

## Troubleshooting

| Error | Cause and fix |
| --- | --- |
| `Invalid API key` (401) | Missing or wrong key. Copy it again from Desktop, or check the key given to `--api-key-stdin`. |
| `OpenAI tool calls are not supported by MLXL3` | An engine without [tool calling](#tool-calling): the Windows app, or an older Mac engine. Update the Mac engine, or turn tools off for the model. |
| `tool_choice "required" is not supported by MLXL3` | The tool asked to force a call. Use `"auto"`. |
| `Stop sequences are not supported by MLXL3`, `Model does not match this session` | An older engine. Update MLXL3. |
| `This model makes embeddings only` / `This model does not make embeddings` | Chat and embeddings need different models. Start one server for each. |
| `… is not supported by MLXL3` | The tool sent a field MLXL3 does not accept. |
| `MLXL3 is busy; retry later` (429) | 16 requests are already waiting. Wait for them, or use fewer clients at a time. |
| Empty answer with `finish_reason: "length"` | A thinking model used the whole budget to reason. Raise `max_tokens` or lower `reasoning_effort`. |

## How this page was checked

On 2026-12-01, against `mlxl3 serve` with engine 2.0.40 and Inkling 2 Mini (EXL3 3.33 bpw) on an Apple M5:

- `curl` requests checked every status in the tables above: models with and without a key, streaming and non-streaming chat, `reasoning_effort` and the rejected fields. Each rejection returned the message quoted in Troubleshooting.
- **Continue** and **Zed** were not run. Requests with the same fields they send (built from their source code: Continue with `maxStopWords: 0`, Zed with tools off) were accepted and streamed to the end.
- **OpenCode 2.2.6** was run against the server and failed with the tool-call error described above.
- The Python examples were not run.
- **Tool calling** was added afterwards. On 2026-12-02, on the same Mac, with Qwen 3.6 35B-A3B (EXL3 2.49 bpw) and Inkling 2 Mini (EXL3 3.33 bpw), served with a 32k context:
  - Raw requests checked a call (whole and streamed), the follow-up answer after a `tool` result, two calls in one reply, `parallel_tool_calls: false`, `tool_choice: "none"`, the rejected `"required"`, and plain chat afterwards. All passed on both models.
  - **OpenCode 2.2.6** (with the configuration above) read a file to answer a question, and wrote a Python file then ran it with its shell tool, on both models.
  - The prompts the Qwen 3.6, Qwen 3.8 and Inkling 2 chat templates render for a tool history were compared with Hugging Face `transformers`.
  - **Continue** Agent mode and **Zed** with tools on were not run.
- **Anthropic, Ollama, stop sequences, seeds and embeddings** were added on 2026-12-03 and checked on an Apple M5 (24 GB):
  - With Qwen 3.6 35B-A3B (EXL3 2.49 bpw, 32k context): `/v1/messages` whole, streamed and with a tool call and its result; `/api/chat`; stop sequences on the Anthropic and OpenAI APIs (the answer ends before the match); the same `seed` giving the same text twice, other seeds giving other texts.
  - With `LiquidAI/LFM2.5-Embedding-350M` served from its Hugging Face folder: vectors for 8 texts in several languages, compared with `sentence-transformers` in PyTorch: cosine similarity at least 0.99999 for each. `/api/embed` and base64 output gave the same vectors.
  - **Claude Code 2.1** connected and sent its requests, which the server now accepts. A full session was not completed: on a busy Mac, Qwen 3.6 thought for longer than Claude Code's 10-minute request limit.
  - The Ollama clients listed above, the Anthropic SDK example and speculative decoding through `mlxl3 serve` were not run.
