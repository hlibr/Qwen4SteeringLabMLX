# Qwen4SteeringLab

A local OpenAI-compatible inference server for Qwen4 MLX checkpoints with named,
user-defined steering vectors, multi-vector combination, and live steering edits
during a streaming generation.

It is a standalone prototype built around the same Qwen4 runtime that oMLX uses:
the model runs in-process with `mlx-vlm` using oMLX's bundled Python/patches, and
the server exposes `/v1/chat/completions` and `/v1/completions`.

> Tested on macOS Apple Silicon with the local Qwen4 35B MLX checkpoint
> `Qwen4-35B-A3B-Uncensored-oQ4e-mtp` (40 layers, hidden width 2048, 30
> `linear_attn` + 10 `self_attn` layers, ~34–35 GB loaded).

---

## What works

- **Normal local inference API**: chat completions and completions, streaming
  SSE and non-streaming, Qwen4 chat template, sampling (temperature, top-p,
  top-k, min-p, repetition/presence/frequency penalties, seed), stop sequences,
  max tokens, usage reporting, `enable_thinking`.
- **Create your own vectors from sentences**: POST positive and negative
  sentences; the server captures the last-token attention-branch activation at
  every layer, computes the per-layer mean difference, and stores a normalized
  vector. Vectors are persisted as `<name>.npz` + `<name>.json`.
- **Per-request steering**: include a list of `{vector, scale, layers?}` terms
  in a request. Terms are summed per layer:
  `delta[layer] = sum(scale * vector[vector][layer])`.
- **Combine several vectors**: multiple terms add linearly; positive and
  negative scales work; scale `0` is a no-op; opposite equal terms cancel.
  Optionally target specific layers per term (`layers: [20, 21]`).
- **Turn on/off/change intensity in flight**: while a streaming request is
  running, `PATCH /v1/requests/{request_id}/steering` replaces its steering
  config; the change takes effect on the next decode forward without reloading
  the model or restarting the request.
- **Inspect active and recent requests**: `GET /v1/requests` and
  `GET /v1/requests/{id}` show current steering, applied steering steps/epochs,
  timing, usage, and status.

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

Run commands from the repository root:

```bash
cd ~/Developer/Qwen4SteeringLab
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
`http://127.0.0.1:8000`. The model id defaults to the checkpoint directory name
(`Qwen4-35B-A3B-Uncensored-oQ4e-mtp`); override with `--model-id`. Vectors are
stored in `~/.qwen4steeringlab/vectors` by default; override with
`--vectors-dir`.

Useful options: `--host`, `--port`, `--max-tokens` (default `512` when a request
omits it), `--max-tokens-limit` (default `16384`), `--log-level`.

Check it:

```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool
```

### 2. Extract vectors from your own sentences

In a second terminal (keep the server running):

```bash
# Joy vector from 5 positive sentences vs 5 neutral sentences
python3 -m qwen4_steering_lab extract \
  --name joy \
  --positive-file examples/joy_positive.txt \
  --negative-file examples/neutral.txt

# Pain vector from 25 pain sentences vs the same neutral prompts
python3 -m qwen4_steering_lab extract \
  --name pain \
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

Omit `steering` (or pass `"steering": []`) for baseline inference. Combine
vectors and target layers:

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
| `steering` | list of terms | Replaces the request's active steering terms. `[]` = off. Max 32 terms. |
| term `vector` | string | Name of an extracted vector (required). |
| term `scale` | number | Strength; default `1.0`; finite, `abs(scale) <= 100`. |
| term `layers` | list of ints or null | Optional layer indices; `null`/omitted = all layers. Non-empty, unique, in range. |
| `steering_scope` | string | `"all"` (default), `"prefill"`, or `"prefill+k"`. |
| `steering_decode_tokens` | int | `k` for `prefill+k`, 1–4096, default `32`. |

Unknown keys in a steering term or PATCH body are rejected so typos do not
silently do nothing. A request's steering is private to that request (requests
are queued/serialized on the single model thread; see limitations).

### Standard generation fields

- Chat: `model` (defaults to the served model; accepts the served model id or
  the checkpoint path as an alias), `messages` (non-empty list; roles are passed
  to the Qwen4 chat template; `content` can be a string or a list of
  `{"type":"text","text":...}` parts), `enable_thinking` (bool, default false;
  Qwen4 chat template adds the "Reasoning effort is set to off." system line
  when false).
- Completions: `prompt` (string or list of token ids; raw template-less prompt)
  and the same generation fields below. List-of-prompts is not supported.
- `max_tokens` or `max_completion_tokens` (default server `--max-tokens` = 512,
  hard cap `--max-tokens-limit` = 16384).
- `temperature` (default from model `generation_config.json`, here `1.0`;
  `0` = greedy/deterministic), `top_p` (default `0.95`), `top_k` (extension;
  default `20`, `0` disables), `min_p` (extension; default `0`),
  `repetition_penalty` (default `1.0`; applies to prompt + generated tokens),
  `presence_penalty` and `frequency_penalty` (default `0`; generated tokens),
  `seed` (non-negative int for reproducible sampling).
- `stop` (string or list of up to 16 strings, each ≤256 chars; output is trimmed
  at the earliest stop match and generation stops).
- `stream` (bool), `stream_options: {"include_usage": true}`.
- `n` only supports `1`. Other OpenAI fields (tools, vision, logprobs,
  logit_bias, response_format, n>1, etc.) are not implemented; unknown fields
  are ignored.

Sampling defaults come from the checkpoint's `generation_config.json`:
temperature `1.0`, top_p `0.95`, top_k `20`. With `temperature: 0`, sampling is
greedy and ignoring stochastic parameters.

---

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Server/model info and active request count. |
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
everything before atomically updating and bumps `steering_epoch`. Returns 404
for unknown request and 409 if the request is no longer active.

Errors use an OpenAI-style JSON body:
`{"error": {"message": ..., "type": ..., "param": ..., "code": ...}}`.
Responses include `X-Request-Id` (completions non-stream and streaming).

CLI subcommands: `serve`, `extract`, `list`, `show`, `delete`, `requests`.
Use `python3 -m qwen4_steering_lab <command> --help` for options.

---

## Limitations and notes

- **One request at a time on the model thread.** The single loaded model runs
  on one dedicated thread. Concurrent generations/extractions queue; control
  endpoints (PATCH, GET, vector list/delete) are served immediately by the HTTP
  event loop. This is a local single-stream prototype, not a batched serving
  engine.
- **No prompt cache, MTP, or speculative decoding.** Every request prefills its
  prompt from scratch and uses the model's ordinary cache decode path. MTP layers
  are not hooked or used.
- **Text-only prototype.** No tools, vision, logprobs, multiple choices,
  JSON-schema enforcement, or reasoning-content separation; `enable_thinking`
  renders the Qwen4 template switch but the response returns only assistant text.
- **Single model fingerprint.** Vectors are validated against the loaded
  checkpoint's config hash and shape. They are not portable across models,
  quantizations, or different hook points.
- **In-flight timing.** Steering changes apply on the next forward pass. Edits
  sent during prefill are picked up on the first decode forward; edits sent
  after generation ends return 409. Existing KV cache from earlier steered
  tokens is not undone.
- **No auth / localhost default.** Keep `--host 127.0.0.1` unless you add your
  own network protections.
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

End-to-end smoke test against the real local Qwen4 checkpoint. It loads ~35 GB,
takes roughly 1–2 minutes, starts its own temporary server and vector directory,
tests extraction, steering effect/cancellation, scopes, sampling, stop
sequences, streaming, and live in-flight PATCHes, then shuts the server down:

```bash
# Quit oMLX first
QWEN4_STEERING_MODEL="$HOME/.lmstudio/models/dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp" \
  python3 tests/integration_smoke.py
```

---

## Repository layout

```
Qwen4SteeringLab/
├── qwen4_steering_lab/
│   ├── cli.py        # serve/extract/list/show/delete/requests CLI
│   ├── runtime.py    # oMLX re-exec, Qwen4 loader, all-layer branch hooks
│   ├── engine.py     # model thread, generation, extraction, request registry
│   ├── server.py     # FastAPI OpenAI-compatible endpoints + SSE + PATCH
│   ├── vectors.py    # mean-difference math + persistent vector store
│   ├── steering.py   # steering term validation, snapshots, layer deltas
│   ├── sampling.py   # sampling controls and validation
│   ├── text.py       # stop-string streaming buffer
│   └── errors.py     # OpenAI-style error type
├── examples/         # sample sentence lists + in-flight PATCH demo client
└── tests/            # unit tests + real-model integration smoke test
```
