# Use MLXL3 with other tools

[Documentation](README.md)

MLXL3 serves the loaded model behind an **OpenAI-compatible Chat Completions API**. Any tool that lets you set a base URL, a model name and an API key can use it for chat, within the [limits](#what-works-today) below.

| Tool | Status |
| --- | --- |
| Your own code (OpenAI SDKs, `curl`) | Works, including [tool calling](#tool-calling) |
| [Continue](#continue) | Chat and Edit work. Agent mode uses tool calling, not yet checked with Continue. Autocomplete does not work. |
| [Zed](#zed) | Works with tools turned off for the model. Tools on: not yet checked. |
| [OpenCode](#opencode) | Works, with tool calling (Mac engine) |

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
| Streaming and non-streaming chat, `stream_options.include_usage` | `tool_choice` `"required"` or naming a function, legacy `function_call` |
| `system`, `user`, `assistant` and `tool` messages, text content parts | Stop sequences (`stop`, except an empty list) |
| Function tools: `tools`, `tool_choice` `"auto"` or `"none"`, `parallel_tool_calls` | |
| Images for vision models (local data, no remote URLs) | `frequency_penalty` other than 0, `n` other than 1, `seed`, `logit_bias` |
| `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `presence_penalty`, `repetition_penalty` | Any field MLXL3 does not know (for example `user`) |
| `reasoning_effort` | A `model` that is not the one being served |
| `response_format`: `text`, `json_object`, `json_schema` | |

- **One generation at a time.** A second request while one is running gets HTTP 429 with `Retry-After: 1`. Tools that fire several requests at once will see retries.
- **Thinking models** stream their reasoning in `reasoning_content` and the answer in `content`. Leave enough output tokens: with a small `max_tokens`, the whole budget can go to reasoning and the answer comes back empty. A lower `reasoning_effort` shortens the thinking.
- `GET /v1/capabilities` tells you what the running engine and model accept (images, reasoning levels, response formats). Query it rather than guessing.
- Speculative decoding (MTP, DFlash2) is not used through the HTTP API.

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
- **Agent mode** sends tools, which MLXL3 now accepts; it has not been checked with Continue yet. **Autocomplete** needs stop sequences, so leave it on another model.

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
- `small_model` keeps OpenCode's background requests (session titles) on MLXL3 instead of another provider. MLXL3 runs one generation at a time; a request that arrives while another runs gets a "busy" 429.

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
| `Model does not match this session` | The `model` field is not the served model. Use the `id` from `GET /v1/models`. |
| `OpenAI tool calls are not supported by MLXL3` | An engine without [tool calling](#tool-calling): the Windows app, or an older Mac engine. Update the Mac engine, or turn tools off for the model. |
| `tool_choice "required" is not supported by MLXL3` | The tool asked to force a call. Use `"auto"`. |
| `Stop sequences are not supported by MLXL3` | The tool sent `stop`. In Continue, set `maxStopWords: 0`; don't use the model for autocomplete. |
| `… is not supported by MLXL3` | The tool sent a field MLXL3 does not accept. |
| `MLXL3 is busy; retry later` (429) | Another generation is running. Wait for it, or use one client at a time. |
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
