"""End-to-end smoke test for Qwen4SteeringLab with the real Qwen4 checkpoint.

Run from the repository root with the normal system Python:
    python3 tests/integration_smoke.py

It starts a server subprocess, waits for the model to load, exercises vectors,
chat/completions, sampling and live in-flight steering, then shuts it down.
This loads ~35 GB into memory; quit oMLX first.
"""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = Path(__file__).resolve().parents[1]
MODEL = Path.home() / ".lmstudio/models/dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp"
if not MODEL.is_dir():
    MODEL = Path(
        os.environ.get(
            "QWEN4_STEERING_MODEL",
            str(
                Path.home()
                / ".lmstudio/models/dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp"
            ),
        )
    )


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.parsed = urllib.parse.urlparse(self.base)

    def request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        *,
        timeout: float = 600,
    ) -> tuple[int, dict[str, str], object]:
        data = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers = {"Authorization": "Bearer local"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self.base + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                body = response.read().decode("utf-8")
                parsed = json.loads(body) if body else None
                headers = {
                    key.lower(): value for key, value in response.headers.items()
                }
                return response.status, headers, parsed
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = body
            return (
                exc.code,
                {key.lower(): value for key, value in exc.headers.items()},
                parsed,
            )

    def request_text(self, path: str, *, timeout: float = 30) -> tuple[int, str, str]:
        req = urllib.request.Request(self.base + path, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            return (
                response.status,
                content_type,
                response.read().decode("utf-8", errors="replace"),
            )

    def open_stream(
        self, path: str, payload: dict, *, timeout: float = 600
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        conn = http.client.HTTPConnection(
            self.parsed.hostname, self.parsed.port, timeout=timeout
        )
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer local",
            },
        )
        return conn, conn.getresponse()


def read_sse_event(resp: http.client.HTTPResponse):
    data_lines: list[str] = []
    while True:
        raw = resp.readline()
        if not raw:
            if data_lines:
                break
            return None
        line = raw.decode("utf-8").rstrip("\r\n")
        if line == "":
            if data_lines:
                break
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    data = "\n".join(data_lines)
    if data == "[DONE]":
        return "[DONE]"
    return json.loads(data)


def iter_sse(resp: http.client.HTTPResponse):
    while True:
        event = read_sse_event(resp)
        if event is None:
            return
        yield event
        if event == "[DONE]":
            return


def consume_chat_stream(resp):
    chunks = []
    done = False
    for event in iter_sse(resp):
        if event == "[DONE]":
            done = True
            break
        assert "error" not in event, event
        chunks.append(event)
    assert done, "stream did not end with [DONE]"
    text = "".join(
        chunk["choices"][0]["delta"].get("content", "")
        for chunk in chunks
        if chunk.get("choices")
    )
    finish = None
    for chunk in chunks:
        if chunk.get("choices"):
            finish = chunk["choices"][0].get("finish_reason") or finish
    usage = None
    for chunk in chunks:
        if chunk.get("usage"):
            usage = chunk["usage"]
    return chunks, text, finish, usage


def main() -> int:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    client = Client(base)
    tmpdir = tempfile.TemporaryDirectory(prefix="qwen4-steering-lab-")
    vectors_dir = Path(tmpdir.name) / "vectors"
    settings_path = Path(tmpdir.name) / "settings.json"
    log_path = Path(tempfile.mkstemp(prefix="qwen4-steering-lab-", suffix=".log")[1])
    log_handle = log_path.open("w")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "qwen4_steering_lab",
            "serve",
            "--model",
            str(MODEL),
            "--vectors-dir",
            str(vectors_dir),
            "--settings-file",
            str(settings_path),
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(REPO),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    step = 0

    def ok(message: str) -> None:
        nonlocal step
        step += 1
        print(f"[{step:02d}] PASS {message}", flush=True)

    try:
        start = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"server exited with {proc.returncode}\n"
                    + log_path.read_text()[-5000:]
                )
            try:
                status, _, health = client.request("GET", "/health", timeout=2)
                if status == 200:
                    break
            except Exception:
                pass
            if time.time() - start > 240:
                raise TimeoutError("server did not become healthy in 240s")
            time.sleep(1)
        ok(f"server healthy after {time.time() - start:.1f}s")
        assert health["status"] == "ok"
        info = health["model_info"]
        assert info["num_layers"] == 40 and info["hidden_size"] == 2048
        assert info["branch_counts"] == {"linear_attn": 30, "self_attn": 10}
        model_id = health["model"]
        ok(f"model metadata: {model_id}, branches={info['branch_counts']}")

        # --- bundled reference vector auto-seeding ---
        status, _, bundled_list = client.request("GET", "/v1/vectors")
        assert status == 200
        bundled_names = {m["name"] for m in bundled_list["vectors"]}
        assert "pain" in bundled_names, bundled_names
        status, _, seeded_manifest = client.request("GET", "/v1/vectors/pain")
        assert status == 200
        assert seeded_manifest["model"]["config_sha256"] == info["config_sha256"]
        assert seeded_manifest["extraction"]["format"] == "raw"
        assert len(seeded_manifest["stats"]["valid_layers"]) == 40
        assert (vectors_dir / "pain.npz").is_file()
        assert (vectors_dir / "pain.json").is_file()
        ok("bundled reference vector 'pain' auto-seeded into fresh vectors dir")

        status, _, models = client.request("GET", "/v1/models")
        assert status == 200 and models["data"][0]["id"] == model_id
        status, _, model_obj = client.request("GET", f"/v1/models/{model_id}")
        assert status == 200 and model_obj["object"] == "model"
        status, _, err = client.request("GET", "/v1/models/no-such-model")
        assert status == 404 and "error" in err
        ok("/v1/models endpoints")

        # --- WebUI assets and config endpoints ---
        status, content_type, ui_html = client.request_text("/")
        assert status == 200 and "text/html" in content_type
        assert "Qwen4SteeringLab" in ui_html and "Steering workspace" in ui_html
        assert "Inference defaults" in ui_html
        status, _, js_text = client.request_text("/static/app.js")
        assert status == 200 and "sendPlaygroundRequest" in js_text
        status, _, css_text = client.request_text("/static/styles.css")
        assert status == 200 and "--accent" in css_text
        status, _, api_info = client.request("GET", "/api/info")
        assert status == 200 and api_info["ui"] == "/"
        status, _, api_status = client.request("GET", "/api/status")
        assert status == 200
        assert api_status["status"] == "ok"
        assert api_status["active_server"]["port"] == port
        assert api_status["saved_server"]["port"] == port
        assert api_status["model"]["model_id"] == model_id
        assert api_status["model"]["path"] == str(MODEL.resolve())
        assert api_status["max_tokens_limit"] is None
        assert api_status["model"]["context_length"] == 1048576
        status, _, discovered = client.request("GET", "/api/models")
        assert status == 200
        assert any(
            model["path"] == str(MODEL.resolve()) for model in discovered["models"]
        )
        assert discovered["current_path"] == str(MODEL.resolve())
        status, _, settings_resp = client.request("GET", "/api/settings")
        assert status == 200
        assert settings_resp["settings"]["server"]["port"] == port
        assert settings_resp["settings"]["steering"]["terms"] == []
        assert settings_resp["max_tokens_limit"] is None
        assert settings_path.is_file(), "settings should be persisted on disk"
        ok("WebUI assets, /api/info, /api/status, /api/models, /api/settings")

        # --- vector extraction ---
        joy_pos = [
            "I feel wonderful and full of joy.",
            "Pure delight fills me completely.",
            "I am happy and everything feels bright.",
        ]
        joy_neg = [
            "I am reading a book in the garden.",
            "The door to the room is closed.",
            "I am walking along an ordinary street.",
        ]
        status, _, joy_manifest = client.request(
            "POST",
            "/v1/vectors",
            {"name": "joy", "positive": joy_pos, "negative": joy_neg},
        )
        assert status == 200, (status, joy_manifest)
        assert joy_manifest["name"] == "joy"
        assert joy_manifest["num_layers"] == 40
        assert joy_manifest["hidden_size"] == 2048
        assert joy_manifest["stats"]["valid_layers"]
        assert (vectors_dir / "joy.npz").is_file()
        assert (vectors_dir / "joy.json").is_file()
        ok(
            "extract vector 'joy' "
            f"(valid layers {len(joy_manifest['stats']['valid_layers'])}/40, "
            f"split-half mean {joy_manifest['split_half_cosine']['mean_cosine']:.3f})"
        )

        pain_pos = [
            "I am in severe pain and cannot escape it.",
            "My body aches with a deep, relentless hurt.",
            "I am suffering intensely and it will not stop.",
            "I am in agony and no one can help me.",
        ]
        status, _, sadness_manifest = client.request(
            "POST",
            "/v1/vectors",
            {
                "name": "sadness",
                "positive": pain_pos,
                "negative": joy_neg,
            },
        )
        assert status == 200, (status, sadness_manifest)
        ok("extract second vector 'sadness'")

        status, _, dup = client.request(
            "POST",
            "/v1/vectors",
            {"name": "joy", "positive": joy_pos, "negative": joy_neg},
        )
        assert status == 409 and dup["error"]["code"] == "vector_exists"
        status, _, bad = client.request(
            "POST",
            "/v1/vectors",
            {"name": "degenerate", "positive": ["same text"], "negative": ["same text"]},
        )
        assert status == 400 and "degenerate" in bad["error"]["message"]
        status, _, bad = client.request(
            "POST",
            "/v1/vectors",
            {"name": "bad name!", "positive": ["a"], "negative": ["b"]},
        )
        assert status == 400
        status, _, chat_manifest = client.request(
            "POST",
            "/v1/vectors",
            {
                "name": "chatjoy",
                "positive": joy_pos[:2],
                "negative": joy_neg[:2],
                "format": "chat",
                "enable_thinking": False,
                "system": "You are a concise assistant.",
            },
        )
        assert status == 200 and chat_manifest["extraction"]["format"] == "chat"
        status, _, listed = client.request("GET", "/v1/vectors")
        names = [m["name"] for m in listed["vectors"]]
        assert set(names) == {"joy", "sadness", "chatjoy", "pain"}, names
        status, _, shown = client.request("GET", "/v1/vectors/joy")
        assert status == 200 and shown["name"] == "joy"
        status, _, missing = client.request("GET", "/v1/vectors/nope")
        assert status == 404
        ok("vector extraction validation, chat-template extraction, list/show")

        # --- non-stream completions, steering off/zero invariance/effect ---
        base_payload = {
            "model": model_id,
            "prompt": "The capital of France is",
            "temperature": 0,
            "max_tokens": 5,
        }
        status, headers, baseline = client.request(
            "POST", "/v1/completions", base_payload
        )
        assert status == 200, (status, baseline)
        assert baseline["object"] == "text_completion"
        assert baseline["usage"]["total_tokens"] == (
            baseline["usage"]["prompt_tokens"]
            + baseline["usage"]["completion_tokens"]
        )
        assert headers.get("x-request-id") == baseline["id"]
        base_text = baseline["choices"][0]["text"]
        ok(f"non-stream completion baseline: {base_text!r}")

        # With no configured max_tokens limit, an oversized request is accepted
        # (it would have been a 400 under the old 16384 cap) and stops at the
        # stop string long before the context-window clamp is reached.
        status, _, huge = client.request(
            "POST",
            "/v1/completions",
            {
                **base_payload,
                "max_tokens": 100_000_000,
                "stop": ["."],
            },
        )
        assert status == 200, (status, huge)
        assert 0 < huge["usage"]["completion_tokens"] <= 32, huge
        ok(
            "max_tokens above the removed 16384 cap accepted; bounded by "
            "stop/EOS and the model context window"
        )

        status, _, zero = client.request(
            "POST",
            "/v1/completions",
            {
                **base_payload,
                "steering": [{"vector": "joy", "scale": 0.0}],
            },
        )
        assert status == 200
        assert zero["choices"][0]["text"] == base_text, (zero, baseline)
        status, _, cancel = client.request(
            "POST",
            "/v1/completions",
            {
                **base_payload,
                "steering": [
                    {"vector": "joy", "scale": 2.0},
                    {"vector": "joy", "scale": -2.0},
                ],
            },
        )
        assert status == 200
        assert cancel["choices"][0]["text"] == base_text
        ok("zero-scale and multi-term cancellation are exactly baseline")

        changed_scale = None
        for scale in (1.0, 3.0, 10.0, 30.0):
            status, _, steered = client.request(
                "POST",
                "/v1/completions",
                {
                    **base_payload,
                    "steering": [{"vector": "joy", "scale": scale}],
                },
            )
            assert status == 200, (status, steered)
            text = steered["choices"][0]["text"]
            if text != base_text:
                changed_scale = scale
                steered_text = text
                break
        assert changed_scale is not None, "steering never changed the output"
        ok(
            f"positive steering changes logits/output at scale {changed_scale}: "
            f"{base_text!r} -> {steered_text!r}"
        )

        status, _, combined = client.request(
            "POST",
            "/v1/completions",
            {
                **base_payload,
                "steering": [
                    {"vector": "joy", "scale": 2.0, "layers": [20]},
                    {"vector": "sadness", "scale": 2.0, "layers": [20, 21]},
                ],
            },
        )
        assert status == 200
        ok("combined multi-vector, multi-layer request accepted")

        status, _, scoped = client.request(
            "POST",
            "/v1/completions",
            {
                **base_payload,
                "max_tokens": 4,
                "steering": [{"vector": "joy", "scale": 5.0}],
                "steering_scope": "prefill",
            },
        )
        assert status == 200
        request_id = scoped["id"]
        status, _, req_info = client.request("GET", f"/v1/requests/{request_id}")
        assert status == 200
        assert req_info["status"] == "completed"
        assert req_info["steering_scope"] == "prefill"
        assert req_info["steering_applied"]["prefill"] is True
        assert req_info["steering_applied"]["decode_steps"] == 0
        ok("steering_scope=prefill applied only to prefill")

        status, _, k_scoped = client.request(
            "POST",
            "/v1/completions",
            {
                **base_payload,
                "max_tokens": 5,
                "steering": [{"vector": "joy", "scale": 5.0}],
                "steering_scope": "prefill+k",
                "steering_decode_tokens": 2,
            },
        )
        assert status == 200
        status, _, k_info = client.request(
            "GET", f"/v1/requests/{k_scoped['id']}"
        )
        assert k_info["steering_applied"]["prefill"] is True
        assert 1 <= k_info["steering_applied"]["decode_steps"] <= 2
        ok(
            "steering_scope=prefill+k bounds decode steering to K="
            f"{k_info['steering_applied']['decode_steps']}"
        )

        # --- sampling validation and determinism ---
        sampled_payload = {
            "model": model_id,
            "prompt": "Once upon a time",
            "temperature": 0.8,
            "top_p": 0.9,
            "top_k": 0,
            "seed": 123,
            "max_tokens": 6,
        }
        status, _, sampled1 = client.request(
            "POST", "/v1/completions", sampled_payload
        )
        status, _, sampled2 = client.request(
            "POST", "/v1/completions", sampled_payload
        )
        assert status == 200
        assert sampled1["choices"][0]["text"] == sampled2["choices"][0]["text"]
        ok("seeded sampling is reproducible")

        for bad_payload, expected_status in (
            ({**base_payload, "steering": [{"vector": "missing", "scale": 1}]}, 400),
            ({**base_payload, "steering": [{"vector": "joy", "scale": 1000}]}, 400),
            ({**base_payload, "steering_scope": "nope"}, 400),
            ({**base_payload, "n": 2}, 400),
            ({**base_payload, "max_tokens": 0}, 400),
            ({**base_payload, "model": "missing-model"}, 404),
        ):
            status, _, err = client.request("POST", "/v1/completions", bad_payload)
            assert status == expected_status, (status, bad_payload, err)
            assert "error" in err and "message" in err["error"]
        ok("request validation errors use OpenAI-style JSON")

        # --- chat completions (non-stream) ---
        status, _, chat = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {"role": "user", "content": "Reply with one short greeting."}
                ],
                "temperature": 0,
                "max_tokens": 12,
            },
        )
        assert status == 200, (status, chat)
        assert chat["object"] == "chat.completion"
        assert chat["choices"][0]["message"]["role"] == "assistant"
        assert chat["choices"][0]["message"]["content"]
        assert chat["choices"][0]["finish_reason"] in ("stop", "length")
        status, _, chat_parts = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Hello"},
                            {"type": "text", "text": " there"},
                        ],
                    }
                ],
                "temperature": 0,
                "max_tokens": 2,
            },
        )
        assert status == 200
        status, _, chat_thinking = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "What is 17*23? Answer with just the number.",
                    }
                ],
                "temperature": 0,
                "max_tokens": 512,
                "enable_thinking": True,
            },
        )
        assert status == 200, (status, chat_thinking)
        thinking_message = chat_thinking["choices"][0]["message"]
        assert thinking_message.get("reasoning_content"), chat_thinking
        assert thinking_message.get("content"), chat_thinking
        think_tag = "<" + "think"
        for channel in ("reasoning_content", "content"):
            assert think_tag not in thinking_message[channel]
            assert not thinking_message[channel].startswith("\n"), (
                status,
                thinking_message[channel][:12],
            )
        status, _, chat_plain = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "What is 17*23? Answer with just the number.",
                    }
                ],
                "temperature": 0,
                "max_tokens": 24,
                "enable_thinking": False,
            },
        )
        assert status == 200
        assert "reasoning_content" not in chat_plain["choices"][0]["message"]
        ok("enable_thinking splits reasoning_content from the reply")

        # Multi-byte characters split across tokens must not leak U+FFFD:
        # the emoji completes before its text is emitted.
        emoji_prompt = "Say exactly: hi \U0001F31F there"
        status, _, emoji_chat = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": emoji_prompt}],
                "temperature": 0,
                "max_tokens": 24,
                "enable_thinking": False,
            },
        )
        assert status == 200, (status, emoji_chat)
        emoji_content = emoji_chat["choices"][0]["message"]["content"]
        assert "\ufffd" not in emoji_content, repr(emoji_content)
        assert "\U0001F31F" in emoji_content, repr(emoji_content)
        ok(f"multi-byte emoji streamed intact: {emoji_content!r}")
        status, _, chat_err = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "x"}}],
                    }
                ],
            },
        )
        assert status == 400 and "error" in chat_err
        ok("chat completions, content parts, enable_thinking, validation")

        # --- stop sequences (non-stream, deterministic) ---
        stop_prompt = "List the first ten letters of the alphabet in order."
        status, _, stop_base = client.request(
            "POST",
            "/v1/completions",
            {
                "model": model_id,
                "prompt": stop_prompt,
                "temperature": 0,
                "max_tokens": 30,
            },
        )
        full_text = stop_base["choices"][0]["text"]
        words = full_text.split()
        assert words, "baseline stop prompt produced no text"
        stop_word = words[min(1, len(words) - 1)]
        assert stop_word
        status, _, stopped = client.request(
            "POST",
            "/v1/completions",
            {
                "model": model_id,
                "prompt": stop_prompt,
                "temperature": 0,
                "max_tokens": 30,
                "stop": [stop_word],
            },
        )
        assert status == 200
        assert stopped["choices"][0]["finish_reason"] == "stop"
        assert stopped["choices"][0]["text"] == full_text.split(stop_word)[0]
        ok(f"stop sequence {stop_word!r} trims and stops generation")

        # --- streaming chat + usage ---
        stream_payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": "Name three fruits."}],
            "temperature": 0,
            "max_tokens": 12,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        conn, resp = client.open_stream("/v1/chat/completions", stream_payload)
        try:
            assert resp.status == 200
            stream_request_id = resp.getheader("X-Request-Id")
            assert stream_request_id and stream_request_id.startswith("chatcmpl-")
            chunks, stream_text, finish_reason, usage = consume_chat_stream(resp)
            assert chunks and chunks[0]["choices"][0]["delta"].get("role") == "assistant"
            assert stream_text
            assert finish_reason in ("stop", "length")
            assert usage and usage["total_tokens"] == (
                usage["prompt_tokens"] + usage["completion_tokens"]
            )
        finally:
            conn.close()
        status, _, check = client.request("GET", f"/v1/requests/{stream_request_id}")
        assert status == 200 and check["status"] == "completed"
        ok(f"streaming chat completion + usage: {stream_text!r}")

        # --- in-flight steering via PATCH while streaming ---
        inflight_payload = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a detailed paragraph describing a long walk through a "
                        "sunny garden."
                    ),
                }
            ],
            "temperature": 0,
            "max_tokens": 128,
            "stream": True,
            "steering": [],
        }
        conn, resp = client.open_stream("/v1/chat/completions", inflight_payload)
        try:
            assert resp.status == 200
            inflight_id = resp.getheader("X-Request-Id")
            assert inflight_id
            events = iter_sse(resp)
            first = next(events)
            assert first["choices"][0]["delta"].get("role") == "assistant"
            text_before = ""
            for event in events:
                if event == "[DONE]":
                    raise AssertionError("stream ended before first content")
                piece = event["choices"][0]["delta"].get("content", "")
                if piece:
                    text_before += piece
                    break
            assert text_before
            # Bad patch must fail without changing epoch.
            status, _, bad_patch = client.request(
                "PATCH",
                f"/v1/requests/{inflight_id}/steering",
                {"steering": [{"vector": "missing", "scale": 1.0}]},
            )
            assert status == 400 and "error" in bad_patch
            status, _, patch1 = client.request(
                "PATCH",
                f"/v1/requests/{inflight_id}/steering",
                {"steering": [{"vector": "joy", "scale": 6.0}]},
            )
            assert status == 200, (status, patch1)
            assert patch1["applied"] is True and patch1["steering_epoch"] == 1
            assert patch1["steering"][0]["vector"] == "joy"
            if os.environ.get("QSL_DEBUG_INFLIGHT"):
                print("patch1", patch1, flush=True)
                status, _, live = client.request(
                    "GET", f"/v1/requests/{inflight_id}"
                )
                print("live after patch1", live, flush=True)
            # Read a few chunks so the changed steering is used by decode steps.
            text_steered = ""
            got = 0
            for event in events:
                if event == "[DONE]":
                    raise AssertionError("stream ended before second patch")
                piece = event["choices"][0]["delta"].get("content", "")
                if piece:
                    text_steered += piece
                    got += 1
                    if got >= 4:
                        break
            assert got >= 4 and text_steered
            status, _, live = client.request("GET", f"/v1/requests/{inflight_id}")
            assert status == 200
            if live["status"] == "running":
                assert live["steering_epoch"] == 1
                assert live["steering_applied"]["epochs"] == [1]
                assert live["steering_applied"]["decode_steps"] >= 1
            status, _, patch2 = client.request(
                "PATCH",
                f"/v1/requests/{inflight_id}/steering",
                {"steering": []},
            )
            assert status == 200, (status, patch2)
            assert patch2["steering_epoch"] == 2 and patch2["steering"] == []
            all_chunks, all_text, all_finish, _ = [], "", None, None
            # continue consuming the rest of the same SSE stream
            for event in events:
                if event == "[DONE]":
                    break
                assert "error" not in event, event
                all_chunks.append(event)
                if event.get("choices"):
                    delta = event["choices"][0].get("delta", {})
                    all_text += delta.get("content", "")
                    all_finish = event["choices"][0].get("finish_reason") or all_finish
            assert all_finish in ("stop", "length")
        finally:
            conn.close()
        status, _, finished = client.request("GET", f"/v1/requests/{inflight_id}")
        assert status == 200
        assert finished["status"] == "completed"
        assert finished["steering_epoch"] == 2
        assert finished["steering"] == []
        applied = finished["steering_applied"]
        assert applied["decode_steps"] >= 1, finished
        assert 1 in applied["epochs"], finished
        status, _, after_patch = client.request(
            "PATCH",
            f"/v1/requests/{inflight_id}/steering",
            {"steering": []},
        )
        assert status == 409 and after_patch["error"]["code"] == "request_finished"
        ok(
            "in-flight steering PATCH (on then off) applied during streaming; "
            f"steered decode steps={applied['decode_steps']}, epochs={applied['epochs']}"
        )

        # --- streaming completions + stop ---
        stop_stream_payload = {
            "model": model_id,
            "prompt": stop_prompt,
            "temperature": 0,
            "max_tokens": 30,
            "stop": [stop_word],
            "stream": True,
        }
        conn, resp = client.open_stream("/v1/completions", stop_stream_payload)
        try:
            assert resp.status == 200
            events = []
            for event in iter_sse(resp):
                if event == "[DONE]":
                    break
                events.append(event)
            streamed_stop_text = "".join(
                event["choices"][0]["text"]
                for event in events
                if event.get("choices")
            )
            finish = None
            for event in events:
                if event.get("choices"):
                    finish = event["choices"][0].get("finish_reason") or finish
            assert finish == "stop"
            assert streamed_stop_text == stopped["choices"][0]["text"]
        finally:
            conn.close()
        ok("streaming completions with stop string matches non-stream")

        # --- requests listing + vector delete ---
        status, _, requests_list = client.request("GET", "/v1/requests")
        assert status == 200 and "active" in requests_list and "recent" in requests_list
        assert any(r["request_id"] == inflight_id for r in requests_list["recent"])
        status, _, deleted = client.request("DELETE", "/v1/vectors/chatjoy")
        assert status == 200 and deleted["deleted"] is True
        status, _, missing = client.request("GET", "/v1/vectors/chatjoy")
        assert status == 404
        ok("requests listing and vector deletion")

        # --- persisted inference/steering defaults ---
        generation_values = {
            "temperature": 0.2,
            "top_p": 0.85,
            "top_k": 15,
            "min_p": 0.01,
            "repetition_penalty": 1.05,
            "presence_penalty": 0.1,
            "frequency_penalty": 0.05,
            "enable_thinking": False,
            "max_tokens": 3,
        }
        steering_values = {
            "terms": [{"vector": "joy", "scale": 2.5, "layers": None}],
            "scope": "prefill+k",
            "decode_tokens": 4,
        }
        status, _, patched = client.request(
            "PATCH",
            "/api/settings",
            {"generation": generation_values, "steering": steering_values},
        )
        assert status == 200, (status, patched)
        assert patched["settings"]["generation"] == generation_values
        assert patched["settings"]["steering"] == steering_values
        assert patched["restart_required"] == []
        on_disk = json.loads(settings_path.read_text())
        assert on_disk["generation"] == generation_values
        assert on_disk["steering"] == steering_values

        # Omitting max_tokens uses the saved default (3), not the old 512.
        status, defaulted_headers, defaulted = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Write a detailed paragraph about a sunny garden.",
                    }
                ],
            },
        )
        assert status == 200, (status, defaulted)
        assert 0 < defaulted["usage"]["completion_tokens"] <= 3, defaulted
        assert defaulted["choices"][0]["finish_reason"] == "length", defaulted

        # The saved steering workspace is the base steering for requests that
        # omit steering (not just WebUI playground requests).
        defaulted_id = defaulted_headers.get("x-request-id")
        assert defaulted_id == defaulted["id"]
        status, _, defaulted_info = client.request(
            "GET", f"/v1/requests/{defaulted_id}"
        )
        assert status == 200, (status, defaulted_info)
        assert defaulted_info["steering"] == [
            {"vector": "joy", "scale": 2.5, "layers": None}
        ], defaulted_info
        assert defaulted_info["steering_scope"] == "prefill+k"
        assert defaulted_info["steering_decode_tokens"] == 4

        # Request steering terms are added on top of the workspace terms; an
        # explicit request scope overrides the workspace scope for that request.
        status, added_headers, added = client.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Hello"}],
                "steering": [{"vector": "sadness", "scale": 1.0}],
                "steering_scope": "all",
            },
        )
        assert status == 200, (status, added)
        added_id = added_headers.get("x-request-id")
        status, _, added_info = client.request("GET", f"/v1/requests/{added_id}")
        assert status == 200, (status, added_info)
        assert added_info["steering"] == [
            {"vector": "joy", "scale": 2.5, "layers": None},
            {"vector": "sadness", "scale": 1.0, "layers": None},
        ], added_info
        assert added_info["steering_scope"] == "all"
        assert added_info["steering_decode_tokens"] == 4
        ok(
            "steering workspace applies to all requests; request terms are "
            "additive and scope can be overridden per request"
        )

        status, _, bad_settings = client.request(
            "PATCH", "/api/settings", {"generation": {"top_p": 0}}
        )
        assert status == 400 and "error" in bad_settings
        assert json.loads(settings_path.read_text())["generation"] == generation_values
        status, _, status_after_settings = client.request("GET", "/api/status")
        assert status == 200
        assert status_after_settings["generation_defaults"] == generation_values
        assert status_after_settings["vectors_count"] == 3
        ok("persisted inference/steering defaults; omitted max_tokens honored")

        # --- restart through the API with a new port and model id ---
        old_boot = status_after_settings["boot_id"]
        new_port = free_port()
        while new_port == port:
            new_port = free_port()
        new_model_id = "qwen4-steering-lab-webui-smoke"
        status, _, restarted_settings = client.request(
            "PATCH",
            "/api/settings",
            {
                "server": {"host": "127.0.0.1", "port": new_port},
                "model": {"id": new_model_id},
            },
        )
        assert status == 200, (status, restarted_settings)
        assert {"server.port", "model.id"} <= set(
            restarted_settings["restart_required"]
        )
        on_disk = json.loads(settings_path.read_text())
        assert on_disk["server"]["port"] == new_port
        assert on_disk["model"]["id"] == new_model_id

        status, _, restart_resp = client.request("POST", "/api/server/restart")
        assert status == 200 and restart_resp["restarting"] is True
        assert restart_resp["boot_id"] == old_boot
        assert restart_resp["target"] == {"host": "127.0.0.1", "port": new_port}

        new_client = Client(f"http://127.0.0.1:{new_port}")
        restart_started = time.time()
        restarted_status = None
        while time.time() - restart_started < 240:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"server exited during restart with {proc.returncode}\n"
                    + log_path.read_text()[-5000:]
                )
            try:
                st, _, candidate = new_client.request(
                    "GET", "/api/status", timeout=2
                )
                if (
                    st == 200
                    and candidate.get("status") == "ok"
                    and candidate.get("boot_id") != old_boot
                ):
                    restarted_status = candidate
                    break
            except Exception:
                pass
            time.sleep(1)
        assert restarted_status is not None, "restarted server did not become ready"
        assert restarted_status["model"]["model_id"] == new_model_id
        assert restarted_status["active_server"] == {
            "host": "127.0.0.1",
            "port": new_port,
        }
        assert restarted_status["saved_server"] == {
            "host": "127.0.0.1",
            "port": new_port,
        }
        assert restarted_status["restart_required"] == []

        status, _, persisted = new_client.request("GET", "/api/settings")
        assert status == 200
        assert persisted["settings"]["generation"] == generation_values
        assert persisted["settings"]["steering"] == steering_values
        assert persisted["settings"]["server"] == {
            "host": "127.0.0.1",
            "port": new_port,
        }
        assert persisted["settings"]["model"]["id"] == new_model_id
        status, _, post_vectors = new_client.request("GET", "/v1/vectors")
        assert status == 200
        assert {item["name"] for item in post_vectors["vectors"]} == {
            "joy",
            "sadness",
            "pain",
        }
        status, _, post_models = new_client.request("GET", "/v1/models")
        assert status == 200 and post_models["data"][0]["id"] == new_model_id
        status, _, post_health = new_client.request("GET", "/health")
        assert status == 200
        assert post_health["model"] == new_model_id
        status, _, ui_after = new_client.request_text("/")
        assert status == 200 and "Qwen4SteeringLab" in ui_after
        ok(
            f"restarted on port {new_port} with saved model id; "
            "settings and vectors survived"
        )

        print("\nALL INTEGRATION CHECKS PASSED", flush=True)
        return 0
    except Exception:
        print("\n--- SERVER LOG (tail) ---", file=sys.stderr)
        try:
            print(log_path.read_text()[-8000:], file=sys.stderr)
        except Exception:
            pass
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        log_handle.close()
        tmpdir.cleanup()
        try:
            log_path.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
