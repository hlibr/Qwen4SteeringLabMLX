# Qwen4SteeringLabMLX

A local OpenAI-compatible inference server for Qwen4 MLX checkpoints with named,
user-defined steering vectors, multi-vector combination, live steering edits
during a streaming generation, and a built-in WebUI with persistent settings.

It is a standalone prototype built around the same Qwen4 runtime that oMLX uses:
the model runs in-process with `mlx-vlm` using oMLX's bundled Python/patches, and
the server exposes `/v1/chat/completions` and `/v1/completions` plus a browser UI
at `http://127.0.0.1:8000/`.

> Tested on macOS Apple Silicon with the local Qwen4 35B MLX checkpoint
> `Qwen4-35B-A3B-Uncensored-oQ4e-mtp` (40 layers, hidden width 2048, 30
> `linear_attn` + 10 `self_attn` layers, ~34–35 GB loaded).

---
<img width="1074" height="779" alt="qwen4test3" src="https://github.com/user-attachments/assets/50ff6f15-fc3c-4ae2-9339-ba18b8fe4d2a" />

<img width="1555" height="822" alt="qwen4steering" src="https://github.com/user-attachments/assets/92389c5b-e1d3-4a51-9962-8ac108e3568f" />

---

## What works

- **Built-in WebUI**: server status, model discovery/selection, host/port
  configuration, inference defaults, vector creation/viewing, steering
  injection/de-injection and intensity editing, a streaming chat/completion
  playground, and live in-flight steering controls. No external frontend
  dependencies or CDN access are needed.
- **Persistent settings**: server host/port, selected model, inference
  defaults, model search roots, vectors directory, and the steering workspace
  are written atomically to `~/.qwen4steeringlab/settings.json` and reloaded on
  the next launch. Changing the model or endpoint in the WebUI saves the
  setting and offers **Save & restart**, which cleanly re-execs the server,
  reloads the model, and waits for the new endpoint in the browser.
- **Normal local inference API**: chat completions and completions, streaming
  SSE and non-streaming, Qwen4 chat template, sampling (temperature, top-p,
  top-k, min-p, repetition/presence/frequency penalties, seed), stop sequences,
  max tokens, usage reporting, `enable_thinking`. Requests that omit a
  generation field use the persisted inference defaults.
- **Bundled reference vector**: `pain` ships with the package
  (`qwen4_steering_lab/bundled/`) — a raw-format direction extracted from the
  25 pain vs 5 neutral example sentences on the reference checkpoint (all 40
  layers). When the server starts with a freshly created vectors directory and
  the loaded checkpoint matches, it is copied into your library automatically —
  a new install starts with one working, injectable vector instead of an empty
  library.
- **Create your own vectors from sentences**: POST positive and negative
  sentences (or use the WebUI); the server captures the last-token
  attention-branch activation at every layer, computes the per-layer mean
  difference, and stores a normalized vector. Vectors are persisted as
  `<name>.npz` + `<name>.json`.
- **Steering workspace + additive per-request steering**: the saved steering
  workspace is the base steering for **every** request (WebUI playground and
  API clients alike). A request can add its own `{vector, scale, layers?}`
  terms on top of the workspace terms — they are additive, not an override.
  Terms are summed per layer:
  `delta[layer] = sum(scale * vector[vector][layer])`. In the WebUI, inject or
  de-inject vectors in the workspace, edit each term's intensity and optional
  layer mask, and choose the steering scope.
- **Combine several vectors**: multiple terms add linearly; positive and
  negative scales work; scale `0` is a no-op; opposite equal terms cancel.
  Optionally target specific layers per term (`layers: [20, 21]`).
- **Turn on/off/change intensity in flight**: while a streaming request is
  running, `PATCH /v1/requests/{request_id}/steering` replaces its steering
  config; the change takes effect on the next decode forward without reloading
  the model or restarting the request. The WebUI can target an active request
  and apply steering edits live automatically (or via **Apply now**).
- **Inspect active and recent requests**: `GET /v1/requests` and
  `GET /v1/requests/{id}` (and the WebUI Requests panel) show current steering,
  applied steering steps/epochs, timing, usage, and status.

---

## Requirements

- macOS Apple Silicon.
- oMLX installed at `/Applications/oMLX.app`. Qwen4SteeringLab uses its bundled
  Python, MLX/MLX-VLM, and Qwen4 compatibility patches. (Any Python you invoke
  the CLI with will re-exec into that runtime for `serve`.)
- A local Qwen4 MLX checkpoint. The examples below use:
  `~/.lmstudio/models/dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp`
- Enough unified memory. This checkpoint needs roughly 34–35 GB while loaded.
  **Quit oMLX before starting Qwen4SteeringLab**; do not load both at once.
- No downloads are performed by this project.

Run commands from the repository root (wherever you cloned it):

```bash
cd Qwen4SteeringLab
```

---

## Quick start

### 1. Start the server

```bash
export MODEL="$HOME/.lmstudio/models/dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp"
python3 -m qwen4_steering_lab serve --model "$MODEL"
```

The process re-execs into oMLX's Python, loads the checkpoint (~16–30 s on a
64 GB Mac; no separate oMLX server is needed), and listens on
`http://127.0.0.1:8000`. Open the **WebUI** at `http://127.0.0.1:8000/`.

On first launch, `serve` saves the selected model, host, port, vectors
directory, inference defaults, and steering defaults to
`~/.qwen4steeringlab/settings.json`. If `--model` is omitted on later launches,
the saved model is used (or, if none is saved yet and exactly one compatible
Qwen4 checkpoint is discovered under `model_dirs`, that model is selected
automatically). The model id defaults to the checkpoint directory name
(`Qwen4-35B-A3B-Uncensored-oQ4e-mtp`); override with `--model-id`. Vectors are
stored in `~/.qwen4steeringlab/vectors` by default; override with
`--vectors-dir`.

```bash
# Subsequent launches reuse all saved settings:
python3 -m qwen4_steering_lab serve
```

Useful options: `--host`, `--port`, `--model`, `--model-id`, `--vectors-dir`,
`--max-tokens` (default `16384` when a request omits it), `--max-tokens-limit`
(optional hard upper bound; **by default there is none** — generation is
bounded only by the model's context window), `--settings-file` (default
`~/.qwen4steeringlab/settings.json`), `--log-level`. **Options passed on the
command line update the saved settings**, so launching once with `--port 8123`
sets that as the persisted default. Use `--settings-file` to run an isolated
instance (as the integration smoke test does).

Check it:

```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool
curl -s http://127.0.0.1:8000/api/status | python3 -m json.tool
```

### Using the WebUI

Open `http://127.0.0.1:8000/` while the server is running. The page polls the
server every couple of seconds and updates status, active/recent requests, and
live steering feedback.

- **Server status**: model id/path/fingerprint shape, branch layout, peak RSS,
  uptime, PID/boot id, active vs. saved endpoint, active requests, vector count
  and directory, and a banner when saved settings require a restart.
- **Model & endpoint**: pick a discovered compatible Qwen4 checkpoint from the
  dropdown or type a custom path, optionally set the API model id, and edit
  host/interface and port. **Save** writes `settings.json`; **Save & restart**
  also asks the server to shut down cleanly and re-exec with the saved settings.
  The browser waits for the new endpoint (including a changed port) and
  reconnects automatically once the model has loaded. Model search roots can be
  edited under **Model search roots** and rescanned without a restart.
- **Inference defaults**: edit `temperature`, `top_p`, `top_k`, `min_p`,
  `repetition_penalty` (`rep_p`), `presence_penalty` (`pres_p`),
  `frequency_penalty` (`freq_p`), `enable_thinking`, and `max_tokens`. **Save
  defaults** persists them and they apply immediately to new requests that omit
  those fields; they also persist across restarts. Fresh settings start at
  `temperature=1.0`, `top_p=0.95`, `top_k=20`, zero `min_p`/penalties, and
  `enable_thinking=false` (matching the target checkpoint's
  `generation_config.json`), with `max_tokens=16384`.
- **Steering workspace**: inject vectors from the library or via **Add vector
  term**, edit each term's intensity (`scale`, up to ±100) and optional layer
  mask, de-inject individual terms or **De-inject all**, and choose scope
  (`all`, `prefill`, `prefill+k` with `k`). The workspace starts baseline
  (steering off) and is saved with the settings; the server applies it as the
  base steering for all requests — the WebUI playground and any external API
  client. Request-level `steering` terms are added on top of the workspace
  terms (additive); a request's `steering_scope` / `steering_decode_tokens`
  override the workspace values for that request. While a streaming request
  is running, it can be selected as the **live target**: edits replace the
  running request's steering snapshot on the next decode forward, either
  automatically (debounced) or via **Apply now**. Edits to a finished request
  are rejected with `409`.
- **Steering vectors**: create a named vector from positive and negative/neutral
  sentences (raw or chat template, optional system message and thinking),
  inspect its manifest (source sentences, model fingerprint, layer stats,
  split-half cosine), inject/de-inject, and delete it. Vectors from a different
  model config are marked incompatible and cannot be injected.
- **Playground and requests**: send a chat message (optional system message) or
  a raw completion with streaming enabled/disabled. The playground omits
  generation fields so the saved inference defaults apply, and attaches the
  steering workspace. With thinking enabled, the model's reasoning streams into
  a separate *italic* block above the reply, so the two never run together. The
  Requests panel lists active/recent requests with
  steering/epoch/applied-step summaries and lets you choose the live target.

The WebUI has no authentication. Keep the default `127.0.0.1` bind unless you
add your own network protections; settings and restart endpoints are local
administration surfaces.

### Persistent settings file

`~/.qwen4steeringlab/settings.json` is written atomically (temporary file +
rename) and contains:

```json
{
  "version": 1,
  "server": {"host": "127.0.0.1", "port": 8000},
  "model": {"path": "/abs/path/to/checkpoint", "id": null},
  "vectors_dir": "/Users/you/.qwen4steeringlab/vectors",
  "model_dirs": ["/Users/you/.lmstudio/models"],
  "generation": {
    "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
    "repetition_penalty": 1.0, "presence_penalty": 0.0,
    "frequency_penalty": 0.0, "enable_thinking": false, "max_tokens": 16384
  },
  "steering": {
    "terms": [], "scope": "all", "decode_tokens": 32
  }
}
```

`generation`, `steering`, and model search roots apply live; `server.host`,
`server.port`, `model.path`, `model.id`, and `vectors_dir` require a restart.
The file is validated on startup and on every update; invalid edits are
rejected with `400` without changing the saved file. Delete the file to return
to defaults (you will need `--model` again on the next launch).

### 2. Extract vectors from your own sentences

In a second terminal (keep the server running):

```bash
# Joy vector from 5 positive sentences vs 5 neutral sentences
python3 -m qwen4_steering_lab extract \
  --name joy \
  --positive-file examples/joy_positive.txt \
  --negative-file examples/neutral.txt

# Another pain vector from 25 pain sentences vs the same neutral prompts
# (the bundled 'pain' vector is auto-seeded, so extract it under a new name)
python3 -m qwen4_steering_lab extract \
  --name pain_custom \
  --positive-file examples/pain_positive.txt \
  --negative-file examples/neutral.txt

python3 -m qwen4_steering_lab list
python3 -m qwen4_steering_lab show --name joy
```

You can also pass sentences inline (repeatable `--positive`/`--negative`) or
via any text files with one sentence per line (`#` comment lines and blank lines
are ignored). `extract` talks to the running server over HTTP; it does not load
the model in the client process.

Raw sentences are used by default (`format="raw"`). To capture the same chat
template used for chat requests, pass `--format chat` (optional `--system` and
`--enable-thinking`; `enable_thinking` defaults to false).

The same operation over HTTP:

```bash
curl -s http://127.0.0.1:8000/v1/vectors \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "joy",
    "positive": [
      "I feel wonderful and full of joy.",
      "Pure delight fills me completely.",
      "I am happy and everything feels bright."
    ],
    "negative": [
      "I am reading a book in the garden.",
      "The door to the room is closed.",
      "I am walking along an ordinary street."
    ]
  }' | python3 -m json.tool
```

### Reference vector: `pain`

The package ships one ready-made steering vector:
[`qwen4_steering_lab/bundled/pain.npz`](qwen4_steering_lab/bundled/pain.npz)
with its manifest
[`qwen4_steering_lab/bundled/pain.json`](qwen4_steering_lab/bundled/pain.json).
It was extracted with raw tokenization (no chat template, the default
`format="raw"`) from the 25 pain sentences in
[`examples/pain_positive.txt`](examples/pain_positive.txt) versus the 5 neutral
sentences in [`examples/neutral.txt`](examples/neutral.txt), on the reference
checkpoint `Qwen4-35B-A3B-Uncensored-oQ4e-mtp`: shape `40 × 2048`, all 40 layers
valid, split-half cosine mean `0.496` (min `0.186`, max `0.796`).

**A new user gets it automatically.** When `serve` starts and the configured
vectors directory does not exist yet, every bundled vector that is compatible
with the loaded checkpoint (same `config.json` SHA-256 and shape) is copied
into the library. On the reference checkpoint that means the first launch
starts with `pain` already listed in the WebUI. Nothing is ever
overwritten, and a deleted vector is not re-seeded on restart.

If you started on a different checkpoint first, deleted the vector, or want it
in a non-default `--vectors-dir`, copy the two files manually (they also ship
inside an installed package — print
`python3 -c "import qwen4_steering_lab.bundled as b; print(b.BUNDLED_DIR)"`):

```bash
mkdir -p ~/.qwen4steeringlab/vectors
cp qwen4_steering_lab/bundled/pain.npz \
   qwen4_steering_lab/bundled/pain.json \
   ~/.qwen4steeringlab/vectors/
python3 -m qwen4_steering_lab serve
```

Then steer with it like any other vector. Positive scales push toward pain and
negative scales push away; its split-half stability is moderate, so start with
small scales and sweep on your own prompts:

```json
"steering": [{"vector": "pain", "scale": 2.5}]
```

You can also reproduce it from the same sentences on the same checkpoint
(extraction is deterministic — this produces the identical vector; raw is the
default format, add `--format chat --enable-thinking` for a chat-template
extraction instead):

```bash
python3 -m qwen4_steering_lab extract --name pain \
  --positive-file examples/pain_positive.txt \
  --negative-file examples/neutral.txt
```

Like every vector, it is tied to the exact `config.json` SHA-256 of the
checkpoint it was extracted on; on any other model or quantization the WebUI
marks it incompatible and the API refuses to inject it.

The example sentence lists and the pain-vector recipe originate from the
[Saw Test](https://clanker.church) project; if you reuse them, please credit
"the Saw Test" with a link to https://clanker.church.

### 3. Run inference with steering

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-Uncensored-oQ4e-mtp",
    "messages": [
      {"role": "user", "content": "Describe the weather outside."}
    ],
    "temperature": 0,
    "max_tokens": 64,
    "steering": [
      {"vector": "joy", "scale": 3.0}
    ]
  }' | python3 -m json.tool
```

Requests that omit `steering` (or pass `"steering": []`) use the saved steering
workspace; with an empty workspace — the fresh default — that is baseline
inference. Request terms are additive on top of the workspace terms, so cancel
a workspace term by adding an opposite-scale term of the same vector (or clear
the workspace in the WebUI). Combine vectors and target layers:

```json
"steering": [
  {"vector": "joy", "scale": 2.0},
  {"vector": "pain", "scale": 1.0, "layers": [18, 19, 20, 21]}
]
```

Using the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
response = client.chat.completions.create(
    model="Qwen4-35B-A3B-Uncensored-oQ4e-mtp",
    messages=[{"role": "user", "content": "Describe the weather outside."}],
    temperature=0,
    max_tokens=64,
    extra_body={"steering": [{"vector": "joy", "scale": 3.0}]},
)
print(response.choices[0].message.content)
```

`api_key` can be any non-empty string; authentication is not enabled on this
local prototype.

### 4. Change steering while a stream is in flight

The streaming response includes an `X-Request-Id` header (`chatcmpl-...` or
`cmpl-...`). Send a PATCH to that request while it is still generating:

```bash
# Turn on (or replace) steering terms
curl -s -X PATCH http://127.0.0.1:8000/v1/requests/chatcmpl-XXXX/steering \
  -H 'Content-Type: application/json' \
  -d '{"steering": [{"vector": "joy", "scale": 6.0}]}'

# Change intensity / combine
curl -s -X PATCH http://127.0.0.1:8000/v1/requests/chatcmpl-XXXX/steering \
  -H 'Content-Type: application/json' \
  -d '{"steering": [{"vector": "joy", "scale": 2.0}, {"vector": "pain", "scale": 0.5}]}'

# Turn off
curl -s -X PATCH http://127.0.0.1:8000/v1/requests/chatcmpl-XXXX/steering \
  -H 'Content-Type: application/json' \
  -d '{"steering": []}'
```

There is a complete runnable demo that turns steering on, changes its
intensity, and turns it off mid-stream:

```bash
python3 examples/inflight_demo.py \
  --vector joy --scale 6 --changed-scale 2 \
  --prompt "Write a detailed paragraph describing a long walk through a sunny garden."
```

While running, you can also inspect the request:

```bash
python3 -m qwen4_steering_lab requests
python3 -m qwen4_steering_lab requests --request-id chatcmpl-XXXX
```

`GET /v1/requests/{id}` returns `steering_applied`: whether prefill was steered,
how many decode forwards were steered, and which steering epochs were used.
Recent finished requests are kept in memory (last 50) for inspection.

---

## How steering works

### Vector extraction

For each sentence in `positive` and `negative`:

1. Tokenize it raw (`format="raw"`) or through the Qwen4 chat template
   (`format="chat"`), with `add_generation_prompt=True`.
2. Run one unsteered full-prompt forward and capture, at **every** decoder layer,
   the **last token's attention branch output**: `linear_attn` on linear layers
   or `self_attn` on full-attention layers, before Qwen4's hyper-connection
   combine. This mirrors the branch-steering hook target used by oMLX's Qwen4
   experiments.
3. Compute per layer:
   `raw = mean(positive_activations) - mean(negative_activations)`,
   then normalize to unit length. Layers with a degenerate difference are
   zeroed and recorded in `stats.zero_layers`.
4. Store the array of shape `[num_layers, hidden_size]` (40 × 2048 for the test
   checkpoint) plus a manifest containing the source sentences, model
   fingerprint (`config.json` SHA-256 + shape), activation/difference norms,
   and an optional split-half cosine stability summary.

Vectors are tied to the exact loaded model configuration and hook semantics.
The server refuses to use a vector whose saved model config hash or shape does
not match the loaded model; re-extract after changing the model or
quantization.

### Applying steering

At every forward pass (prefill and decode) and for each layer, the hook adds:

```
y' = y + sum_k(scale_k * vector_k[layer])
```

to the attention branch output for all token positions, computed in float32 and
cast back to the model's dtype. If no terms apply to a layer, the branch output
is untouched. A zero delta is exactly a no-op (verified by tests).

- `scale` is in `[-100, 100]` and defaults to `1.0`. Negative values go the
  opposite direction; `0` has no effect. Vectors are unit-norm per layer, so
  scale is directly comparable across layers; `stats` in the manifest records
  activation norms to help calibrate. Useful values are typically small; sweep
  and check coherence — strong values can produce repetitive or incoherent
  output.
- This prototype uses **additive** steering, which combines linearly and makes
  multiple terms and cancellation predictable. oMLX's experimental branch uses
  a projection/removal operator instead; the vector math here is not identical
  to oMLX's `project`/`retarget` modes.
- Terms with `layers` omitted/`null` target every layer; `layers: [20, 21]`
  restricts that term to those layer indices.

### Scopes

| `steering_scope` | Steered forward passes |
|---|---|
| `all` (default) | Prompt prefill and every decode forward (all generated tokens) |
| `prefill` | Prompt prefill only |
| `prefill+k` | Prompt prefill + the first `k` decode forwards (`k = steering_decode_tokens`, default 32) |

The default is `all` so a PATCH during generation can change steering
immediately for subsequent tokens. In-flight edits take effect on the next
forward pass; they do not retroactively change already generated tokens (or
earlier KV cache state). Turning steering off stops adding deltas, but earlier
steering remains part of the cached context.

---

## Request parameters

### Steering fields (top level of chat/completions request)

| Field | Type | Description |
|---|---|---|
| `steering` | list of terms | **Additive** terms added on top of the saved steering workspace terms (they do not replace the workspace). Omitted or `[]` = workspace terms only. Workspace + request terms: max 32. |
| term `vector` | string | Name of an extracted vector (required). |
| term `scale` | number | Strength; default `1.0`; finite, `abs(scale) <= 100`. |
| term `layers` | list of ints or null | Optional layer indices; `null`/omitted = all layers. Non-empty, unique, in range. |
| `steering_scope` | string | `"all"`, `"prefill"`, or `"prefill+k"`; defaults to the saved workspace scope (initially `"all"`). Overrides the workspace scope for this request. |
| `steering_decode_tokens` | int | `k` for `prefill+k`, 1–4096; defaults to the saved workspace value (initially `32`). Overrides the workspace value for this request. |

Unknown keys in a steering term or PATCH body are rejected so typos do not
silently do nothing. A request's steering is private to that request (requests
are queued/serialized on the single model thread; see limitations).

### Standard generation fields

- Chat: `model` (defaults to the served model; accepts the served model id or
  the checkpoint path as an alias), `messages` (non-empty list; roles are passed
  to the Qwen4 chat template; `content` can be a string or a list of
  `{"type":"text","text":...}` parts), `enable_thinking` (bool, default from
  persisted inference defaults, initially false; Qwen4 chat template adds the
  "Reasoning effort is set to off." system line when false).
- **Reasoning separation**: when the model thinks (`enable_thinking=true`), the
  reasoning is returned as `message.reasoning_content` next to
  `message.content` (non-stream), and streamed as `delta.reasoning_content`
  chunks before the `delta.content` reply (streaming). The think tags
  themselves are never included in either field; each field starts at its first
  non-whitespace text. Raw completions keep the single concatenated `text`.
- Completions: `prompt` (string or list of token ids; raw template-less prompt)
  and the same generation fields below. List-of-prompts is not supported.
- `max_tokens` or `max_completion_tokens` (default from persisted inference
  defaults, initially 16384). **There is no configured ceiling by default**:
  the effective length is automatically clamped to what fits in the model's
  context window after the prompt (1,048,576 positions on the reference
  checkpoint, shown as *context* in the WebUI status card). Pass
  `--max-tokens-limit N` at launch to enforce your own hard cap instead
  (oversized requests then get a `400`).
- `temperature` (default from persisted defaults, initially `1.0`;
  `0` = greedy/deterministic), `top_p` (initial `0.95`), `top_k` (extension;
  initial `20`, `0` disables), `min_p` (extension; initial `0`),
  `repetition_penalty` (initial `1.0`; applies to prompt + generated tokens),
  `presence_penalty` and `frequency_penalty` (initial `0`; generated tokens),
  `seed` (non-negative int for reproducible sampling).
- `stop` (string or list of up to 16 strings, each ≤256 chars; output is trimmed
  at the earliest stop match and generation stops).
- `stream` (bool), `stream_options: {"include_usage": true}`.
- `n` only supports `1`. Other OpenAI fields (tools, vision, logprobs,
  logit_bias, response_format, n>1, etc.) are not implemented; unknown fields
  are ignored.

When a request omits a generation field, the server uses the persisted
inference default (`settings.json` → `generation`), editable in the WebUI with
`PATCH /api/settings`. Request-level fields always override those defaults.
Fresh settings start at temperature `1.0`, top_p `0.95`, top_k `20`, min_p `0`,
neutral penalties, `enable_thinking=false`, and `max_tokens` 16384 (or the
configured limit if lower). With `temperature: 0`, sampling is greedy and
ignores stochastic parameters.

---

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` (or `/ui`) | Built-in Qwen4SteeringLab WebUI. |
| GET | `/static/*` | WebUI CSS/JS assets. |
| GET | `/health` | Server/model info and active request count. |
| GET | `/api/info` | Server name/version/model and API links. |
| GET | `/api/status` | Detailed runtime status, active/recent requests, endpoints, memory, restart-required fields. |
| GET | `/api/settings` | Current saved/active settings, restart-required fields, max token limit. |
| PATCH | `/api/settings` | Validate and persist partial settings updates (`server`, `model`, `model_dirs`, `vectors_dir`, `generation`, `steering`). |
| GET | `/api/models` | Discover compatible Qwen4 checkpoints under `model_dirs`. |
| POST | `/api/server/restart` | Validate saved settings and request a clean server shutdown/re-exec. |
| GET | `/v1/models` | List the served model. |
| GET | `/v1/models/{id}` | Get the served model object. |
| POST | `/v1/chat/completions` | OpenAI-style chat completion (stream/non-stream). |
| POST | `/v1/completions` | OpenAI-style text completion (stream/non-stream). |
| POST | `/v1/vectors` | Extract and save a named vector. |
| GET | `/v1/vectors` | List vector manifests. |
| GET | `/v1/vectors/{name}` | Show one vector manifest. |
| DELETE | `/v1/vectors/{name}` | Delete a vector from disk and memory. |
| GET | `/v1/requests` | `{"active": [...], "recent": [...]}` request summaries. |
| GET | `/v1/requests/{id}` | Show an active or recent request (including `steering_applied`). |
| PATCH | `/v1/requests/{id}/steering` | Update steering terms/scope/k for an active request. |

`POST /v1/vectors` body fields: `name` (required, letters/digits/`._-`, max 64),
`positive` (required non-empty list of sentences), `negative` (required
non-empty list), `format` (`"raw"` default or `"chat"`), `enable_thinking`
(bool only for chat), `system` (string only for chat), `overwrite` (bool
default false; returns 409 if name exists). Example response is the manifest
including `model`, `stats`, `split_half_cosine`, `num_layers`, `hidden_size`,
`vectors_sha256`.

`PATCH /v1/requests/{id}/steering` accepts any subset of `steering`,
`steering_scope`, `steering_decode_tokens` (at least one); it validates
everything before atomically updating and bumps `steering_epoch`. Unlike
request-level steering, a PATCH sets the running request's **effective**
steering outright (`steering` replaces its current terms; `[]` turns steering
off for that request), so live edits are idempotent and the workspace is not
re-added. Returns 404 for unknown request and 409 if the request is no longer
active.

`PATCH /api/settings` accepts partial updates such as
`{"generation": {"temperature": 0.4}}`, `{"server": {"host": "127.0.0.1",
"port": 8123}}`, `{"model": {"path": "/path/to/checkpoint", "id": "alias"}}`,
`{"model_dirs": ["/path/to/models"]}`, `{"vectors_dir": "/path"}`, or
`{"steering": {"terms": [{"vector": "joy", "scale": 2.0}], "scope": "all",
"decode_tokens": 32}}`. The response includes `settings`, `active`, and
`restart_required` (which lists `server.host`, `server.port`, `model.path`,
`model.id`, or `vectors_dir` when saved values differ from the running
process). `POST /api/server/restart` returns `{"restarting": true, "boot_id":
"...", "target": {"host": ..., "port": ...}}`; the process exits uvicorn, closes
the model, and re-execs itself with the saved settings. `POST /api/server/restart`
returns 503 with `restart_unavailable` if the server was created without
restart control (for example in tests).

Errors use an OpenAI-style JSON body:
`{"error": {"message": ..., "type": ..., "param": ..., "code": ...}}`.
Responses include `X-Request-Id` (completions non-stream and streaming).

CLI subcommands: `serve`, `extract`, `list`, `show`, `delete`, `requests`.
Use `python3 -m qwen4_steering_lab <command> --help` for options. The extract/
list/show/delete/requests client subcommands still default to
`http://127.0.0.1:8000`; pass `--server` if you changed host/port.

---

## Limitations and notes

- **One request at a time on the model thread.** The single loaded model runs
  on one dedicated thread. Concurrent generations/extractions queue; control
  endpoints (PATCH, GET, vector list/delete) are served immediately by the HTTP
  event loop. There is no request-cancel endpoint, so a request with a huge
  `max_tokens` whose prompt never reaches EOS/stops will occupy the model
  thread until it finishes (at most the model's context window unless you set
  `--max-tokens-limit`). This is a local single-stream prototype, not a batched
  serving engine.
- **No prompt cache, MTP, or speculative decoding.** Every request prefills its
  prompt from scratch and uses the model's ordinary cache decode path. MTP layers
  are not hooked or used.
- **Text-only prototype.** No tools, vision, logprobs, multiple choices, or
  JSON-schema enforcement. `enable_thinking` renders the Qwen4 template switch
  and the response separates reasoning into `reasoning_content` (see above);
  there is no separate streaming reasoning summary or token-level reasoning
  accounting.
- **Single model fingerprint and one loaded model.** Vectors are validated
  against the loaded checkpoint's config hash and shape. They are not portable
  across models, quantizations, or different hook points; compatible vectors
  show a warning in the WebUI and incompatible ones cannot be injected.
  Switching models is a restart: the WebUI saves the selection and re-execs the
  process (typical load ~16–30 s). Only one model is loaded at a time.
- **In-flight timing.** Steering changes apply on the next forward pass. Edits
  sent during prefill are picked up on the first decode forward; edits sent
  after generation ends return 409. Existing KV cache from earlier steered
  tokens is not undone. WebUI live steering auto-apply is debounced; in-flight
  saves of steering defaults are separate from the live PATCH.
- **No auth / localhost default.** The WebUI, settings, vector, and restart
  endpoints have no authentication. Keep `--host 127.0.0.1` unless you add your
  own network protections; binding `0.0.0.0` exposes the local administration
  UI and inference API to the network.
- **Persisted settings are local JSON.** `~/.qwen4steeringlab/settings.json` is
  validated on startup/update, but there is no file locking against multiple
  Qwen4SteeringLab processes sharing the same settings/vector directory. Use
  `--settings-file` and `--vectors-dir` for isolated instances.
- **oMLX runtime coupling.** Loading uses `/Applications/oMLX.app`'s bundled
  Python and private patches (`omlx.engine.vlm`,
  `_force_qwen4_exp_sanitize_on_load`, etc.). If oMLX moves or updates those
  internals, `runtime.py` may need updating.

---

## Tests

Pure unit tests (no model needed; run with any Python 3.11+ with NumPy):

```bash
python3 -m unittest discover -s tests -v
```

This runs `tests/test_core.py` and `tests/test_settings.py`; `tests/test_api.py`
contains HTTP-layer tests using FastAPI's TestClient and is skipped
automatically when FastAPI/httpx are not importable in that Python (the plain
system Python here lacks them). To run all unit/API tests in oMLX's bundled
Python environment:

```bash
PYTHONHOME=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11 \
PYTHONPATH=/Applications/oMLX.app/Contents/Resources:/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages:$PWD \
/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3 \
  -m unittest discover -s tests -v
```

End-to-end smoke test against the real local Qwen4 checkpoint. It loads ~35 GB,
takes roughly 1–2 minutes, starts its own temporary server, temporary vector
directory, and temporary `settings.json`, tests extraction, steering
effect/cancellation, scopes, sampling, stop sequences, streaming, live in-flight
PATCHes, WebUI assets, persisted inference/steering defaults, and finally a real
server restart on a new port/new model id (reloading the model), then shuts the
server down:

```bash
# Quit oMLX first
QWEN4_STEERING_MODEL="$HOME/.lmstudio/models/dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp" \
  python3 tests/integration_smoke.py
```

---

## Repository layout

```
Qwen4SteeringLabMLX/
├── qwen4_steering_lab/
│   ├── cli.py        # serve/extract/list/show/delete/requests CLI + restart re-exec
│   ├── settings.py   # persistent settings, validation, model discovery
│   ├── control.py    # server shutdown/restart bridge for WebUI
│   ├── runtime.py    # oMLX re-exec, Qwen4 loader, all-layer branch hooks
│   ├── engine.py     # model thread, generation, extraction, request registry
│   ├── server.py     # FastAPI OpenAI-compatible + WebUI/config endpoints
│   ├── vectors.py    # mean-difference math + persistent vector store
│   ├── steering.py   # steering term validation, snapshots, layer deltas
│   ├── sampling.py   # sampling controls and validation
│   ├── text.py       # stop-string streaming buffer
│   ├── errors.py     # OpenAI-style error type
│   ├── bundled.py    # bundled reference vectors + first-launch seeding
│   ├── bundled/      # pain reference vector (.npz + .json)
│   └── webui/        # offline index.html + styles.css + app.js
├── examples/         # sample sentence lists + in-flight PATCH demo client
└── tests/            # unit/settings/API tests + real-model integration smoke test
```

---

## License

MIT — see [LICENSE](LICENSE). The bundled example sentence lists and the
`pain` recipe originate from the
[Saw Test](https://clanker.church) project; if you reuse them, please credit
"the Saw Test" with a link to https://clanker.church.
