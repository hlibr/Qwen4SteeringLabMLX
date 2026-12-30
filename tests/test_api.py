from __future__ import annotations

import concurrent.futures
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

try:
    from fastapi.testclient import TestClient

    from qwen4_steering_lab.engine import RequestRegistry, RequestState
    from qwen4_steering_lab.server import create_app
    from qwen4_steering_lab.settings import SettingsManager
    from qwen4_steering_lab.steering import ModelFingerprint, SteeringState
    from qwen4_steering_lab.vectors import VectorStore

    HAVE_API_DEPS = True
    IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - depends on local environment
    HAVE_API_DEPS = False
    IMPORT_ERROR = str(exc)


def make_checkpoint(parent: Path, name: str = "Qwen4-Stub") -> Path:
    path = parent / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "num_hidden_layers": 3,
                "hidden_size": 4,
            }
        )
    )
    return path


@unittest.skipUnless(HAVE_API_DEPS, f"FastAPI/httpx unavailable: {IMPORT_ERROR}")
class APITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model_path = make_checkpoint(self.root / "models")
        self.engine = StubEngine(self.root, self.model_path)
        self.manager = SettingsManager(
            self.root / "settings.json",
            max_tokens_limit=self.engine.max_tokens_limit,
        )
        self.manager.update(
            {
                "model": {"path": str(self.model_path), "id": self.engine.model_id},
                "model_dirs": [str(self.model_path.parent)],
            }
        )
        self.manager.mark_active()
        self.control = FakeControl()
        self._enter_app()

    def _enter_app(self, control="default"):
        if getattr(self, "client", None) is not None:
            self.client.__exit__(None, None, None)
            self.client = None
        actual_control = self.control if control == "default" else control
        self.app = create_app(
            self.engine,
            self.manager,
            control=actual_control,
            boot_id="boot-one",
            started_at=time.time() - 12.0,
        )
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        if getattr(self, "client", None) is not None:
            self.client.__exit__(None, None, None)
        self.tmp.cleanup()

    def _save_joy(self):
        rng = np.random.default_rng(7)
        vectors = rng.normal(size=(3, 4)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
        return self.engine.store.save(
            "joy",
            vectors,
            {
                "model": {
                    "config_sha256": self.engine.fingerprint.config_sha256,
                    "model_id": self.engine.model_id,
                },
                "extraction": {
                    "format": "raw",
                    "positive": ["happy"],
                    "negative": ["neutral"],
                    "positive_count": 1,
                    "negative_count": 1,
                },
            },
        )

    # -- WebUI and status --------------------------------------------------
    def test_webui_and_info_routes(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("Qwen4SteeringLab", response.text)
        self.assertIn("Steering workspace", response.text)
        response = self.client.get("/ui")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Inference defaults", response.text)

        response = self.client.get("/static/app.js")
        self.assertEqual(response.status_code, 200)
        self.assertIn("sendPlaygroundRequest", response.text)
        response = self.client.get("/static/styles.css")
        self.assertEqual(response.status_code, 200)
        self.assertIn("--accent", response.text)

        info = self.client.get("/api/info").json()
        self.assertEqual(info["name"], "Qwen4SteeringLab")
        self.assertEqual(info["model"], "stub-model")
        self.assertEqual(info["ui"], "/")

    def test_status_and_settings_expose_persistent_config(self):
        status = self.client.get("/api/status").json()
        self.assertEqual(status["status"], "ok")
        self.assertEqual(status["boot_id"], "boot-one")
        self.assertEqual(status["active_server"], {"host": "127.0.0.1", "port": 8000})
        self.assertEqual(status["saved_server"], {"host": "127.0.0.1", "port": 8000})
        self.assertEqual(status["model"]["model_id"], "stub-model")
        self.assertEqual(status["model"]["num_layers"], 3)
        self.assertEqual(status["model"]["hidden_size"], 4)
        self.assertEqual(status["max_tokens_limit"], 128)
        self.assertEqual(status["generation_defaults"]["max_tokens"], 128)
        self.assertEqual(status["restart_required"], [])
        self.assertEqual(status["vectors_count"], 0)

        data = self.client.get("/api/settings").json()
        self.assertEqual(data["settings"]["model"]["id"], "stub-model")
        self.assertEqual(data["settings"]["steering"]["scope"], "all")
        self.assertEqual(data["max_tokens_limit"], 128)

        response = self.client.patch(
            "/api/settings",
            json={"generation": {"temperature": 0.25, "max_tokens": 77}},
        )
        self.assertEqual(response.status_code, 200)
        updated = response.json()
        self.assertEqual(updated["settings"]["generation"]["temperature"], 0.25)
        self.assertEqual(updated["settings"]["generation"]["max_tokens"], 77)
        self.assertEqual(updated["restart_required"], [])
        # Persisted on disk.
        reloaded = SettingsManager(
            self.root / "settings.json", max_tokens_limit=128
        )
        self.assertEqual(reloaded.current()["generation"]["temperature"], 0.25)
        self.assertEqual(reloaded.current()["generation"]["max_tokens"], 77)

        health = self.client.get("/health").json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(
            health["model_info"]["generation_defaults"]["temperature"], 0.25
        )

        # Server/model changes require a restart; steering changes do not.
        response = self.client.patch(
            "/api/settings",
            json={
                "server": {"host": "localhost", "port": 8123},
                "model": {"id": "renamed"},
                "steering": {
                    "terms": [{"vector": "joy", "scale": 2.0, "layers": [1]}],
                    "scope": "prefill+k",
                    "decode_tokens": 5,
                },
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(
            data["restart_required"], ["server.host", "server.port", "model.id"]
        )
        self.assertEqual(data["active"]["server"]["port"], 8000)
        self.assertEqual(data["settings"]["server"]["port"], 8123)
        self.assertEqual(data["settings"]["steering"]["decode_tokens"], 5)

        status = self.client.get("/api/status").json()
        self.assertEqual(status["active_server"]["port"], 8000)
        self.assertEqual(status["saved_server"]["port"], 8123)
        self.assertEqual(status["restart_required"], ["server.host", "server.port", "model.id"])

        health = self.client.get("/health").json()
        self.assertEqual(health["model_info"]["generation_defaults"]["top_p"], 0.95)

        bad = self.client.patch(
            "/api/settings", json={"generation": {"top_p": 0}}
        )
        self.assertEqual(bad.status_code, 400)
        self.assertIn("error", bad.json())
        unchanged = self.client.get("/api/settings").json()
        self.assertEqual(unchanged["settings"]["generation"]["top_p"], 0.95)

    def test_models_discovery_endpoint(self):
        data = self.client.get("/api/models").json()
        self.assertEqual(len(data["models"]), 1)
        record = data["models"][0]
        self.assertEqual(record["path"], str(self.model_path.resolve()))
        self.assertEqual(record["model_type"], "qwen4_moe")
        self.assertEqual(record["num_layers"], 3)
        self.assertEqual(record["hidden_size"], 4)
        self.assertEqual(data["current_path"], str(self.model_path.resolve()))
        self.assertEqual(data["supported_model_types"], ["qwen4_exp", "qwen4_moe"])

        second = make_checkpoint(self.root / "models" / "org", "Qwen4-Second")
        data = self.client.get("/api/models").json()
        self.assertEqual(
            [item["model_id"] for item in data["models"]],
            ["Qwen4-Second", "Qwen4-Stub"],
        )

    # -- generation defaults ------------------------------------------------
    def test_chat_and_completion_requests_use_saved_defaults_and_overrides(self):
        self.client.patch(
            "/api/settings",
            json={
                "generation": {
                    "temperature": 0.25,
                    "top_p": 0.7,
                    "top_k": 7,
                    "min_p": 0.05,
                    "repetition_penalty": 1.2,
                    "presence_penalty": 0.3,
                    "frequency_penalty": -0.2,
                    "enable_thinking": True,
                    "max_tokens": 77,
                }
            },
        )

        response = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["choices"][0]["message"]["content"], "hi")
        self.assertEqual(response.headers["x-request-id"], body["id"])
        self.assertEqual(len(self.engine.calls), 1)
        call = self.engine.calls[-1]
        self.assertTrue(call["spec"].split_thinking)
        self.assertTrue(call["enable_thinking"])
        self.assertEqual(call["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual(call["spec"].max_tokens, 77)
        self.assertEqual(call["spec"].sampling.temperature, 0.25)
        self.assertEqual(call["spec"].sampling.top_p, 0.7)
        self.assertEqual(call["spec"].sampling.top_k, 7)
        self.assertEqual(call["spec"].sampling.min_p, 0.05)
        self.assertEqual(call["spec"].sampling.repetition_penalty, 1.2)
        self.assertEqual(call["spec"].sampling.presence_penalty, 0.3)
        self.assertEqual(call["spec"].sampling.frequency_penalty, -0.2)

        response = self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "override"}],
                "max_tokens": 5,
                "temperature": 0,
                "top_p": 1,
                "top_k": 0,
                "min_p": 0,
                "repetition_penalty": 1.0,
                "presence_penalty": 0,
                "frequency_penalty": 0,
                "enable_thinking": False,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        call = self.engine.calls[-1]
        self.assertFalse(call["enable_thinking"])
        self.assertEqual(call["spec"].max_tokens, 5)
        self.assertEqual(call["spec"].sampling.temperature, 0.0)
        self.assertEqual(call["spec"].sampling.top_k, 0)
        self.assertEqual(call["spec"].sampling.min_p, 0.0)

        response = self.client.post(
            "/v1/completions",
            json={"prompt": "raw prompt"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        call = self.engine.calls[-1]
        self.assertEqual(call["prompt"], "raw prompt")
        self.assertFalse(call["spec"].split_thinking)
        self.assertEqual(call["spec"].max_tokens, 77)
        self.assertEqual(call["spec"].sampling.temperature, 0.25)
        self.assertEqual(response.json()["object"], "text_completion")

        # Generation defaults apply immediately, without a restart flag.
        settings = self.client.get("/api/settings").json()
        self.assertEqual(settings["restart_required"], [])

    def test_streaming_chat_uses_defaults_and_returns_sse(self):
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertTrue(response.headers["x-request-id"].startswith("chatcmpl-"))
        payloads = []
        for line in response.text.splitlines():
            if line.startswith("data: "):
                raw = line[len("data: ") :]
                payloads.append(raw if raw == "[DONE]" else json.loads(raw))
        self.assertEqual(payloads[-1], "[DONE]")
        chunks = [item for item in payloads if isinstance(item, dict)]
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant"})
        text = "".join(
            choice["delta"].get("content", "")
            for chunk in chunks
            for choice in chunk.get("choices", [])
        )
        self.assertEqual(text, "hi")
        self.assertTrue(any(chunk.get("usage") for chunk in chunks))

    def test_chat_reasoning_content_split(self):
        self.engine.reasoning_text = "pondering deeply"
        response = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        message = response.json()["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "pondering deeply")
        self.assertEqual(message["content"], "hi")

        # Without thinking there is no reasoning field at all.
        self.engine.reasoning_text = None
        response = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        message = response.json()["choices"][0]["message"]
        self.assertNotIn("reasoning_content", message)
        self.assertEqual(message["content"], "hi")

    def test_streaming_chat_reasoning_deltas(self):
        self.engine.reasoning_text = "pondering"
        response = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        self.assertEqual(response.status_code, 200, response.text)
        deltas = []
        for line in response.text.splitlines():
            if line.startswith("data: "):
                raw = line[len("data: ") :]
                if raw == "[DONE]":
                    continue
                for choice in json.loads(raw).get("choices", []):
                    if choice.get("delta"):
                        deltas.append(choice["delta"])
        self.assertEqual(deltas[0], {"role": "assistant"})
        self.assertEqual(deltas[1], {"reasoning_content": "pondering"})
        self.assertEqual(deltas[2], {"content": "hi"})

    # -- vectors and request steering -------------------------------------
    def test_vector_list_show_delete_and_create_validation(self):
        record = self._save_joy()
        listing = self.client.get("/v1/vectors").json()
        self.assertEqual([item["name"] for item in listing["vectors"]], ["joy"])
        shown = self.client.get("/v1/vectors/joy").json()
        self.assertEqual(shown["name"], "joy")
        self.assertEqual(shown["num_layers"], 3)
        self.assertEqual(self.client.get("/v1/vectors/missing").status_code, 404)
        self.assertEqual(self.client.delete("/v1/vectors/missing").status_code, 404)

        # Validation happens before a model job is submitted.
        for payload in (
            {"name": "x", "positive": ["a"], "negative": ["b"], "extra": 1},
            {"name": "bad name", "positive": ["a"], "negative": ["b"]},
            {"name": "x", "positive": [], "negative": ["b"]},
            {"name": "x", "positive": ["a"], "negative": [" "]},
            {
                "name": "x",
                "positive": ["a"],
                "negative": ["b"],
                "format": "raw",
                "system": "nope",
            },
            {
                "name": "x",
                "positive": ["a"],
                "negative": ["b"],
                "format": "raw",
                "enable_thinking": True,
            },
        ):
            with self.subTest(payload=payload):
                response = self.client.post("/v1/vectors", json=payload)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIn("error", response.json())
        self.assertEqual(self.engine.extract_calls, [])

        response = self.client.post(
            "/v1/vectors",
            json={
                "name": "calm",
                "positive": ["calm one"],
                "negative": ["busy one"],
                "format": "chat",
                "enable_thinking": True,
                "system": "Be brief.",
                "overwrite": True,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["name"], "calm")
        call = self.engine.extract_calls[-1]
        self.assertEqual(
            call,
            {
                "name": "calm",
                "positive": ["calm one"],
                "negative": ["busy one"],
                "fmt": "chat",
                "enable_thinking": True,
                "system": "Be brief.",
                "overwrite": True,
            },
        )

        response = self.client.delete("/v1/vectors/joy")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"deleted": True, "name": "joy"})
        self.assertEqual(self.client.get("/v1/vectors/joy").status_code, 404)
        # Silence unused variable warning while keeping record coverage.
        self.assertEqual(record.name, "joy")

    def test_request_steering_inspection_and_live_patch(self):
        self._save_joy()
        fingerprint = self.engine.fingerprint
        steering = SteeringState(self.engine.store, fingerprint)
        state = RequestState(
            "chatcmpl-live",
            endpoint="chat.completions",
            model=self.engine.model_id,
            steering=steering,
            stream=True,
            prompt_tokens=3,
        )
        state.mark_running()
        self.engine.registry.add(state)

        listed = self.client.get("/v1/requests").json()
        self.assertEqual([item["request_id"] for item in listed["active"]], ["chatcmpl-live"])
        info = self.client.get("/v1/requests/chatcmpl-live").json()
        self.assertEqual(info["status"], "running")
        self.assertEqual(info["steering"], [])
        self.assertEqual(self.client.get("/v1/requests/unknown").status_code, 404)

        response = self.client.patch(
            "/v1/requests/chatcmpl-live/steering",
            json={
                "steering": [{"vector": "joy", "scale": 2.0}],
                "steering_scope": "prefill+k",
                "steering_decode_tokens": 4,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertTrue(data["applied"])
        self.assertEqual(data["steering_epoch"], 1)
        self.assertEqual(
            data["steering"], [{"vector": "joy", "scale": 2.0, "layers": None}]
        )
        self.assertEqual(data["steering_scope"], "prefill+k")
        self.assertEqual(data["steering_decode_tokens"], 4)

        bad = self.client.patch(
            "/v1/requests/chatcmpl-live/steering",
            json={"steering": [{"vector": "missing", "scale": 1.0}]},
        )
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(
            self.engine.registry.get("chatcmpl-live").steering.snapshot().epoch, 1
        )

        response = self.client.patch(
            "/v1/requests/chatcmpl-live/steering", json={"steering": []}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["steering_epoch"], 2)
        self.assertEqual(response.json()["steering"], [])

        state.finish("completed", "stop")
        self.engine.registry.finish(state)
        listed = self.client.get("/v1/requests").json()
        self.assertEqual(listed["active"], [])
        self.assertEqual(
            [item["request_id"] for item in listed["recent"]], ["chatcmpl-live"]
        )
        finished = self.client.patch(
            "/v1/requests/chatcmpl-live/steering", json={"steering": []}
        )
        self.assertEqual(finished.status_code, 409)
        self.assertEqual(finished.json()["error"]["code"], "request_finished")

    def test_workspace_steering_applies_to_all_requests_additively(self):
        self._save_joy()
        self.manager.update(
            {
                "steering": {
                    "terms": [{"vector": "joy", "scale": 2.0, "layers": None}],
                    "scope": "prefill+k",
                    "decode_tokens": 7,
                }
            }
        )

        # A request without steering uses the saved workspace as its base.
        response = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        config = self.engine.calls[-1]["state"].steering.config_dict()
        self.assertEqual(
            config["steering"],
            [{"vector": "joy", "scale": 2.0, "layers": None}],
        )
        self.assertEqual(config["steering_scope"], "prefill+k")
        self.assertEqual(config["steering_decode_tokens"], 7)

        # Request terms are added on top of the workspace terms.
        response = self.client.post(
            "/v1/completions",
            json={
                "prompt": "raw prompt",
                "steering": [{"vector": "joy", "scale": 0.5}],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        config = self.engine.calls[-1]["state"].steering.config_dict()
        self.assertEqual(
            config["steering"],
            [
                {"vector": "joy", "scale": 2.0, "layers": None},
                {"vector": "joy", "scale": 0.5, "layers": None},
            ],
        )
        self.assertEqual(config["steering_scope"], "prefill+k")

        # Explicit request scope/decode override the workspace for this request;
        # an empty steering list still gets the workspace base.
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "steering": [],
                "steering_scope": "prefill",
                "steering_decode_tokens": 2,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        config = self.engine.calls[-1]["state"].steering.config_dict()
        self.assertEqual(
            config["steering"],
            [{"vector": "joy", "scale": 2.0, "layers": None}],
        )
        self.assertEqual(config["steering_scope"], "prefill")
        self.assertEqual(config["steering_decode_tokens"], 2)

        # Cancelling workspace terms is additive too: an opposite-scale term
        # cancels the workspace term.
        response = self.client.post(
            "/v1/completions",
            json={
                "prompt": "raw prompt",
                "steering": [{"vector": "joy", "scale": -2.0}],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        config = self.engine.calls[-1]["state"].steering.config_dict()
        self.assertEqual(
            config["steering"],
            [
                {"vector": "joy", "scale": 2.0, "layers": None},
                {"vector": "joy", "scale": -2.0, "layers": None},
            ],
        )

        # Clearing the workspace removes the base steering again.
        self.manager.update(
            {
                "steering": {
                    "terms": [],
                    "scope": "all",
                    "decode_tokens": 32,
                }
            }
        )
        response = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        config = self.engine.calls[-1]["state"].steering.config_dict()
        self.assertEqual(config["steering"], [])

    # -- restart ------------------------------------------------------------
    def test_restart_endpoint_requests_controlled_restart(self):
        self.client.patch(
            "/api/settings", json={"server": {"host": "127.0.0.1", "port": 8124}}
        )
        response = self.client.post("/api/server/restart")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertTrue(data["restarting"])
        self.assertEqual(data["boot_id"], "boot-one")
        self.assertEqual(data["target"], {"host": "127.0.0.1", "port": 8124})
        self.assertEqual(self.control.reasons, ["webui"])

    def test_restart_endpoint_unavailable_and_validation(self):
        self._enter_app(control=None)
        response = self.client.post("/api/server/restart")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "restart_unavailable")

        self._enter_app(control=self.control)
        # If the saved checkpoint disappears, restart validation fails cleanly.
        (self.model_path / "config.json").unlink()
        response = self.client.post("/api/server/restart")
        self.assertEqual(response.status_code, 400)
        self.assertIn("model.path", response.json()["error"]["message"])
        self.assertEqual(self.control.reasons, [])

    def test_max_tokens_limit_optional(self):
        # With a configured limit, an oversized request is rejected.
        response = self.client.post(
            "/v1/completions",
            json={"prompt": "hello", "max_tokens": 10_000_000},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("max_tokens must be <=", response.json()["error"]["message"])

        # With no configured limit, oversized requests are accepted; the real
        # engine clamps them to the model's remaining context window.
        engine = StubEngine(self.root / "nolimit", self.model_path)
        engine.max_tokens_limit = None
        manager = SettingsManager(self.root / "nolimit" / "settings.json")
        manager.update(
            {"model": {"path": str(self.model_path), "id": engine.model_id}}
        )
        manager.mark_active()
        app = create_app(
            engine, manager, boot_id="boot-nolimit", started_at=time.time()
        )
        with TestClient(app) as client:
            status = client.get("/api/status").json()
            self.assertIsNone(status["max_tokens_limit"])
            self.assertEqual(
                status["generation_defaults"]["max_tokens"], 16384
            )
            response = client.post(
                "/v1/completions",
                json={"prompt": "hello", "max_tokens": 999_999_999},
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(engine.calls[-1]["spec"].max_tokens, 999_999_999)
            self.assertEqual(
                engine.calls[-1]["spec"].prompt_ids,
                tuple(engine.encode_raw("hello")),
            )


class FakeControl:
    def __init__(self, ok: bool = True):
        self.ok = ok
        self.reasons: list[str] = []

    def request_restart(self, reason: str = "webui") -> bool:
        self.reasons.append(reason)
        return self.ok


class StubEngine:
    """Minimal engine double for HTTP-layer tests; no model is loaded."""

    def __init__(self, root: Path, model_path: Path):
        self.model_path = Path(model_path).resolve()
        self.model_id = "stub-model"
        self.vectors_dir = root / "vectors"
        self.store = VectorStore(self.vectors_dir)
        self.registry = RequestRegistry()
        self.max_tokens_limit = 128
        self.default_max_tokens = 32
        self.loaded_at = time.time()
        self.generation_defaults = {
            "temperature": 0.9,
            "top_p": 0.9,
            "top_k": 10,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        }
        self.fingerprint = ModelFingerprint(
            num_layers=3,
            hidden_size=4,
            config_sha256="stubsha256",
            model_type="qwen4_moe",
        )
        self.calls: list[dict] = []
        self.extract_calls: list[dict] = []
        self.reasoning_text: str | None = None
        self.closed = False

    def model_info(self):
        return {
            "object": "qwen4_steering.model_info",
            "model_id": self.model_id,
            "created": int(self.loaded_at),
            "loaded_at": self.loaded_at,
            "default_max_tokens": self.default_max_tokens,
            "max_tokens_limit": self.max_tokens_limit,
            "eos_token_ids": [2],
            "generation_defaults": dict(self.generation_defaults),
            "path": str(self.model_path),
            "model_type": "qwen4_moe",
            "config_sha256": self.fingerprint.config_sha256,
            "num_layers": 3,
            "hidden_size": 4,
            "branch": "attention branch output",
            "branch_counts": {"linear_attn": 2, "self_attn": 1},
            "layer_branches": ["linear_attn", "linear_attn", "self_attn"],
        }

    def encode_raw(self, text: str):
        self._last_prompt = text
        return [1, 2, 3]

    def encode_chat(self, messages, *, enable_thinking=False):
        self._last_thinking = enable_thinking
        self._last_messages = [dict(message) for message in messages]
        return [1, 2, 3]

    def submit_generation(self, state, spec, emit=None):
        call = {
            "state": state,
            "spec": spec,
            "enable_thinking": getattr(self, "_last_thinking", None),
            "prompt": getattr(self, "_last_prompt", None),
            "messages": getattr(self, "_last_messages", None),
        }
        self.calls.append(call)
        future: concurrent.futures.Future = concurrent.futures.Future()
        try:
            state.mark_running()
            state.record_token()
            if emit is not None:
                if self.reasoning_text:
                    emit(
                        {
                            "type": "delta",
                            "text": self.reasoning_text,
                            "channel": "reasoning",
                        }
                    )
                emit({"type": "delta", "text": "hi"})
            state.finish("completed", "stop")
            future.set_result(
                {
                    "request_id": state.request_id,
                    "model": state.model,
                    "text": "hi",
                    "reasoning": self.reasoning_text,
                    "content": "hi",
                    "finish_reason": "stop",
                    "prompt_tokens": state.prompt_tokens,
                    "completion_tokens": 1,
                    "total_tokens": state.prompt_tokens + 1,
                    "created": int(state.created_at),
                    "steering_stats": {
                        "prefill": False,
                        "decode_steps": 0,
                        "last_decode_step": None,
                        "epochs": [],
                    },
                }
            )
        except Exception as exc:  # pragma: no cover - defensive
            future.set_exception(exc)
        finally:
            self.registry.finish(state)
        return future

    def submit_extract(
        self,
        *,
        name,
        positive,
        negative,
        fmt,
        enable_thinking,
        system,
        overwrite,
    ):
        self.extract_calls.append(
            {
                "name": name,
                "positive": positive,
                "negative": negative,
                "fmt": fmt,
                "enable_thinking": enable_thinking,
                "system": system,
                "overwrite": overwrite,
            }
        )
        future: concurrent.futures.Future = concurrent.futures.Future()
        manifest = {
            "name": name,
            "model": {"config_sha256": self.fingerprint.config_sha256},
            "extraction": {
                "format": fmt,
                "positive": positive,
                "negative": negative,
                "positive_count": len(positive),
                "negative_count": len(negative),
            },
            "num_layers": 3,
            "hidden_size": 4,
        }
        future.set_result(manifest)
        return future

    def close(self):
        self.closed = True


if __name__ == "__main__":
    unittest.main()
