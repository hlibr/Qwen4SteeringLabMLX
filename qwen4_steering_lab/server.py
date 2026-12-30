"""OpenAI-compatible HTTP API for Qwen4SteeringLab."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import resource
import time
from typing import Any
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .control import ServerControl
from .errors import APIError
from .engine import Engine, GenerationSpec, RequestState
from .sampling import parse_sampling_params
from .settings import SettingsManager, discover_qwen4_models
from .steering import SteeringState
from .vectors import validate_vector_name

logger = logging.getLogger("qwen4_steering_lab")

MAX_STOP_SEQUENCES = 16
MAX_STOP_STRING_LENGTH = 256
WEBUI_DIR = Path(__file__).resolve().parent / "webui"


async def _read_json_object(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:
        raise APIError(f"request body must be valid JSON: {exc}", 400, param="body") from exc
    if not isinstance(payload, dict):
        raise APIError("request body must be a JSON object", 400, param="body")
    return payload


def _reject_bool(value: Any, name: str) -> None:
    if isinstance(value, bool):
        raise APIError(f"{name} must not be a boolean", 400, param=name)


def _require_bool(payload: dict[str, Any], name: str, default: bool) -> bool:
    if name not in payload or payload[name] is None:
        return default
    value = payload[name]
    if not isinstance(value, bool):
        raise APIError(f"{name} must be a boolean", 400, param=name)
    return value


def _parse_model(payload: dict[str, Any], engine: Engine) -> str:
    value = payload.get("model")
    if value is None:
        return engine.model_id
    if not isinstance(value, str):
        raise APIError("model must be a string", 400, param="model")
    if value not in (engine.model_id, str(engine.model_path)):
        raise APIError(
            f"model '{value}' not found; available model: {engine.model_id}",
            404,
            param="model",
            code="model_not_found",
        )
    return engine.model_id


def _parse_max_tokens(
    payload: dict[str, Any], engine: Engine, settings: dict[str, Any]
) -> int:
    value = payload.get("max_completion_tokens")
    if value is None:
        value = payload.get("max_tokens")
    if value is None:
        return int(settings["generation"]["max_tokens"])
    if isinstance(value, bool) or not isinstance(value, int):
        raise APIError("max_tokens must be an integer", 400, param="max_tokens")
    if value < 1:
        raise APIError("max_tokens must be >= 1", 400, param="max_tokens")
    limit = getattr(engine, "max_tokens_limit", None)
    if limit is not None and value > limit:
        raise APIError(
            f"max_tokens must be <= {limit}",
            400,
            param="max_tokens",
        )
    return value


def _parse_stop(payload: dict[str, Any]) -> tuple[str, ...]:
    value = payload.get("stop")
    if value is None:
        return ()
    if isinstance(value, str):
        raw = [value]
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        raw = value
    else:
        raise APIError("stop must be a string or a list of strings", 400, param="stop")
    stops: list[str] = []
    for item in raw:
        if not item:
            continue
        if len(item) > MAX_STOP_STRING_LENGTH:
            raise APIError(
                f"each stop string must be at most {MAX_STOP_STRING_LENGTH} characters",
                400,
                param="stop",
            )
        if item not in stops:
            stops.append(item)
    if len(stops) > MAX_STOP_SEQUENCES:
        raise APIError(
            f"at most {MAX_STOP_SEQUENCES} stop sequences are supported",
            400,
            param="stop",
        )
    return tuple(stops)


def _parse_stream(payload: dict[str, Any]) -> tuple[bool, bool]:
    stream = _require_bool(payload, "stream", False)
    include_usage = False
    stream_options = payload.get("stream_options")
    if stream_options is not None:
        if not isinstance(stream_options, dict):
            raise APIError(
                "stream_options must be an object",
                400,
                param="stream_options",
            )
        include_usage = _require_bool(
            stream_options, "include_usage", False
        )
    return stream, include_usage


def _parse_n(payload: dict[str, Any]) -> None:
    n = payload.get("n")
    if n is None:
        return
    if isinstance(n, bool) or not isinstance(n, int):
        raise APIError("n must be an integer", 400, param="n")
    if n != 1:
        raise APIError("only n=1 is supported", 400, param="n")


def _parse_sampling(
    payload: dict[str, Any], engine: Engine, settings: dict[str, Any]
):
    try:
        defaults = dict(engine.generation_defaults)
        defaults.update(settings["generation"])
        return parse_sampling_params(payload, defaults)
    except ValueError as exc:
        raise APIError(str(exc), 400) from exc


def _parse_steering(
    payload: dict[str, Any],
    engine: Engine,
    settings: dict[str, Any],
) -> SteeringState:
    """Build a request's steering from the saved workspace plus request terms.

    The steering workspace from the saved settings is the base configuration
    for every request (the WebUI and API clients alike). Terms in the request's
    ``steering`` field are added on top of the workspace terms — the vectors
    combine linearly, so a request cannot override or disable workspace terms
    except by adding cancelling terms. An explicit ``steering_scope`` /
    ``steering_decode_tokens`` overrides the workspace value for that request.
    """
    workspace = settings.get("steering") or {}
    request_terms = payload.get("steering")
    if request_terms is None:
        request_terms = []
    if not isinstance(request_terms, list):
        raise APIError("steering must be a list of terms", 400, param="steering")
    combined_terms = list(workspace.get("terms") or []) + list(request_terms)
    raw_scope = payload.get("steering_scope")
    if raw_scope is None:
        raw_scope = workspace.get("scope", "all")
    raw_decode_tokens = payload.get("steering_decode_tokens")
    if raw_decode_tokens is None:
        raw_decode_tokens = workspace.get("decode_tokens", 32)
    return SteeringState(
        engine.store,
        engine.fingerprint,
        terms=combined_terms,
        scope=raw_scope,
        decode_tokens=raw_decode_tokens,
    )


def _normalize_messages(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list) or not raw:
        raise APIError("messages must be a non-empty list", 400, param="messages")
    messages: list[dict[str, str]] = []
    for index, message in enumerate(raw):
        if not isinstance(message, dict):
            raise APIError(
                f"messages[{index}] must be an object",
                400,
                param=f"messages[{index}]",
            )
        role = message.get("role")
        if not isinstance(role, str) or not role:
            raise APIError(
                f"messages[{index}].role must be a non-empty string",
                400,
                param=f"messages[{index}].role",
            )
        content = message.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            pieces: list[str] = []
            for part_index, part in enumerate(content):
                if not isinstance(part, dict):
                    raise APIError(
                        f"messages[{index}].content[{part_index}] must be an object",
                        400,
                        param=f"messages[{index}].content",
                    )
                part_type = part.get("type")
                if part_type not in (None, "text", "input_text"):
                    raise APIError(
                        f"messages[{index}].content[{part_index}] has unsupported type "
                        f"{part_type!r}; only text parts are supported",
                        400,
                        param=f"messages[{index}].content",
                    )
                part_text = part.get("text")
                if not isinstance(part_text, str):
                    raise APIError(
                        f"messages[{index}].content[{part_index}].text must be a string",
                        400,
                        param=f"messages[{index}].content",
                    )
                pieces.append(part_text)
            text = "".join(pieces)
        else:
            raise APIError(
                f"messages[{index}].content must be a string or a list of text parts",
                400,
                param=f"messages[{index}].content",
            )
        messages.append({"role": role, "content": text})
    return messages


def _parse_chat_prompt(
    payload: dict[str, Any], engine: Engine, settings: dict[str, Any]
) -> list[int]:
    messages = _normalize_messages(payload.get("messages"))
    enable_thinking = _require_bool(
        payload,
        "enable_thinking",
        bool(settings["generation"]["enable_thinking"]),
    )
    ids = engine.encode_chat(messages, enable_thinking=enable_thinking)
    if not ids:
        raise APIError("prompt tokenized to an empty prompt", 400, param="messages")
    return ids


def _parse_completion_prompt(payload: dict[str, Any], engine: Engine) -> list[int]:
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        ids = engine.encode_raw(prompt)
    elif isinstance(prompt, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in prompt
    ):
        ids = list(prompt)
        if any(item < 0 for item in ids):
            raise APIError("prompt token ids must be >= 0", 400, param="prompt")
    elif isinstance(prompt, list):
        raise APIError(
            "prompt must be a string or a list of token ids; list of prompts is not supported",
            400,
            param="prompt",
        )
    else:
        raise APIError(
            "prompt must be a string or a list of token ids",
            400,
            param="prompt",
        )
    if not ids:
        raise APIError("prompt tokenized to an empty prompt", 400, param="prompt")
    return ids


def _new_request_state(
    engine: Engine,
    *,
    endpoint: str,
    steering: SteeringState,
    stream: bool,
    prompt_tokens: int,
) -> RequestState:
    prefix = "chatcmpl-" if endpoint == "chat.completions" else "cmpl-"
    request_id = prefix + uuid.uuid4().hex[:24]
    state = RequestState(
        request_id,
        endpoint=endpoint,
        model=engine.model_id,
        steering=steering,
        stream=stream,
        prompt_tokens=prompt_tokens,
    )
    engine.registry.add(state)
    return state


async def _await_future(future):
    try:
        return await asyncio.wrap_future(future)
    except APIError:
        raise
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception("model job failed")
        raise APIError(
            f"model job failed: {type(exc).__name__}: {exc}",
            500,
            type_="server_error",
            code="model_error",
        ) from exc


def _usage(result: dict[str, Any]) -> dict[str, int]:
    return {
        "prompt_tokens": int(result["prompt_tokens"]),
        "completion_tokens": int(result["completion_tokens"]),
        "total_tokens": int(result["total_tokens"]),
    }


def _sse(data: dict[str, Any] | str) -> str:
    if isinstance(data, str):
        payload = data
    else:
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"data: {payload}\n\n"


def _chat_chunk(
    request_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None,
) -> dict[str, Any]:
    return {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "delta": delta, "finish_reason": finish_reason}
        ],
    }


def _completion_chunk(
    request_id: str,
    created: int,
    model: str,
    text: str,
    finish_reason: str | None,
) -> dict[str, Any]:
    return {
        "id": request_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "text": text,
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
    }


def _build_stream_response(
    engine: Engine,
    state: RequestState,
    spec: GenerationSpec,
    *,
    kind: str,
    include_usage: bool,
) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()

    def emit(event: dict[str, Any]) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, ("event", event, None))
        except RuntimeError:
            pass

    fut = _submit_generation(engine, state, spec, emit=emit)

    def done_callback(f):
        try:
            result = f.result()
            item = ("done", result, None)
        except BaseException as exc:  # surface worker failures as SSE errors
            item = ("done", None, exc)
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            pass

    fut.add_done_callback(done_callback)

    async def body():
        created = int(state.created_at)
        request_id = state.request_id
        model = engine.model_id
        try:
            if kind == "chat":
                yield _sse(
                    _chat_chunk(
                        request_id,
                        created,
                        model,
                        {"role": "assistant"},
                        None,
                    )
                )
            while True:
                item_kind, payload, error = await queue.get()
                if item_kind == "event":
                    piece = payload.get("text", "")
                    if not piece:
                        continue
                    if kind == "chat":
                        channel = payload.get("channel", "content")
                        key = "reasoning_content" if channel == "reasoning" else "content"
                        yield _sse(
                            _chat_chunk(
                                request_id,
                                created,
                                model,
                                {key: piece},
                                None,
                            )
                        )
                    else:
                        yield _sse(
                            _completion_chunk(
                                request_id, created, model, piece, None
                            )
                        )
                else:
                    result = payload
                    break
            if error is not None:
                logger.error(
                    "streaming request %s failed: %r", request_id, error
                )
                yield _sse(
                    {
                        "error": {
                            "message": (
                                f"generation failed: {type(error).__name__}: {error}"
                            ),
                            "type": "server_error",
                            "param": None,
                            "code": "model_error",
                        }
                    }
                )
                yield _sse("[DONE]")
                return
            finish_reason = result["finish_reason"]
            usage = _usage(result)
            if kind == "chat":
                yield _sse(
                    _chat_chunk(
                        request_id, created, model, {}, finish_reason
                    )
                )
            else:
                yield _sse(
                    _completion_chunk(
                        request_id, created, model, "", finish_reason
                    )
                )
            if include_usage:
                usage_chunk = {
                    "id": request_id,
                    "object": (
                        "chat.completion.chunk"
                        if kind == "chat"
                        else "text_completion"
                    ),
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": usage,
                }
                yield _sse(usage_chunk)
            yield _sse("[DONE]")
        finally:
            if not fut.done():
                state.request_cancel()

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Request-Id": state.request_id,
        },
    )


def _submit_generation(
    engine: Engine,
    state: RequestState,
    spec: GenerationSpec,
    emit=None,
):
    try:
        return engine.submit_generation(state, spec, emit=emit)
    except Exception as exc:
        state.finish("error", None, error=f"{type(exc).__name__}: {exc}")
        engine.registry.finish(state)
        if isinstance(exc, APIError):
            raise
        raise APIError(
            f"failed to submit generation: {type(exc).__name__}: {exc}",
            500,
            type_="server_error",
        ) from exc


def create_app(
    engine: Engine,
    settings_manager: SettingsManager,
    *,
    control: ServerControl | None = None,
    boot_id: str | None = None,
    started_at: float | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            engine.close()

    boot = boot_id or uuid.uuid4().hex
    start_time = float(started_at if started_at is not None else time.time())
    app = FastAPI(
        title="Qwen4SteeringLab",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.settings = settings_manager
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id"],
    )

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError):
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=400,
            content=APIError(str(exc), 400).to_dict(),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        logger.exception("unhandled server error")
        return JSONResponse(
            status_code=500,
            content=APIError(
                f"internal error: {type(exc).__name__}: {exc}",
                500,
                type_="server_error",
            ).to_dict(),
        )

    @app.get("/", include_in_schema=False)
    @app.get("/ui", include_in_schema=False)
    async def webui():
        index = WEBUI_DIR / "index.html"
        if not index.is_file():
            raise APIError("WebUI files are missing", 500, type_="server_error")
        return FileResponse(index)

    app.mount("/static", StaticFiles(directory=str(WEBUI_DIR)), name="static")

    @app.get("/api/info")
    async def api_info():
        return {
            "name": "Qwen4SteeringLab",
            "version": __version__,
            "model": engine.model_id,
            "docs": "/docs",
            "health": "/health",
            "ui": "/",
            "vectors": "/v1/vectors",
            "models": "/v1/models",
        }

    def _request_summary(data: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "request_id",
            "endpoint",
            "model",
            "status",
            "created_at",
            "elapsed_seconds",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "finish_reason",
            "error",
            "steering",
            "steering_scope",
            "steering_epoch",
            "steering_applied",
        )
        return {key: data.get(key) for key in keys}

    @app.get("/health")
    @app.get("/healthz")
    async def health():
        info = engine.model_info()
        settings = settings_manager.current()
        info["default_max_tokens"] = settings["generation"]["max_tokens"]
        info["generation_defaults"] = settings["generation"]
        return {
            "status": "ok",
            "model": engine.model_id,
            "active_requests": len(engine.registry.active_dicts()),
            "model_info": info,
        }

    @app.get("/api/status")
    async def api_status():
        settings = settings_manager.current()
        active = settings_manager.active()
        info = engine.model_info()
        info["default_max_tokens"] = settings["generation"]["max_tokens"]
        info["generation_defaults"] = settings["generation"]
        active_requests = [
            _request_summary(item) for item in engine.registry.active_dicts()
        ]
        recent_requests = [
            _request_summary(item) for item in engine.registry.recent_dicts()[:10]
        ]
        active_server = active["server"]
        rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # On macOS ru_maxrss is bytes; on Linux it is KiB.
        rss_mb = (
            round(rss_bytes / (1024 * 1024), 1)
            if os.uname().sysname == "Darwin"
            else round(rss_bytes / 1024, 1)
        )
        return {
            "status": "ok",
            "name": "Qwen4SteeringLab",
            "version": __version__,
            "boot_id": boot,
            "pid": os.getpid(),
            "started_at": start_time,
            "uptime_seconds": max(0.0, time.time() - start_time),
            "active_server": {
                "host": active_server["host"],
                "port": active_server["port"],
            },
            "saved_server": settings["server"],
            "model": info,
            "generation_defaults": settings["generation"],
            "max_tokens_limit": engine.max_tokens_limit,
            "vectors_count": len(engine.store.list_manifests()),
            "vectors_dir": engine.store.directory.as_posix(),
            "active_requests": active_requests,
            "recent_requests": recent_requests,
            "restart_required": settings_manager.restart_required(),
            "memory_max_rss_mb": rss_mb,
        }

    @app.get("/api/settings")
    async def get_settings():
        return {
            "settings": settings_manager.current(),
            "active": settings_manager.active(),
            "restart_required": settings_manager.restart_required(),
            "max_tokens_limit": engine.max_tokens_limit,
        }

    @app.patch("/api/settings")
    async def patch_settings(request: Request):
        payload = await _read_json_object(request)
        settings_manager.update(payload)
        return {
            "settings": settings_manager.current(),
            "active": settings_manager.active(),
            "restart_required": settings_manager.restart_required(),
            "max_tokens_limit": engine.max_tokens_limit,
        }

    @app.get("/api/models")
    async def api_models():
        settings = settings_manager.current()
        current_path = settings["model"]["path"]
        models = discover_qwen4_models(
            settings["model_dirs"], extra_paths=[current_path]
        )
        return {
            "models": models,
            "roots": settings["model_dirs"],
            "current_path": current_path,
            "supported_model_types": ["qwen4_exp", "qwen4_moe"],
        }

    @app.post("/api/server/restart")
    async def api_restart():
        if control is None:
            raise APIError(
                "server restart control is unavailable",
                503,
                type_="server_error",
                code="restart_unavailable",
            )
        # Validate that the saved settings are still usable before restarting.
        settings_manager.validate_current()
        settings = settings_manager.current()
        if not control.request_restart("webui"):
            raise APIError(
                "server restart control is unavailable",
                503,
                type_="server_error",
                code="restart_unavailable",
            )
        return {
            "restarting": True,
            "boot_id": boot,
            "target": {
                "host": settings["server"]["host"],
                "port": settings["server"]["port"],
            },
        }

    def _model_object() -> dict[str, Any]:
        return {
            "id": engine.model_id,
            "object": "model",
            "created": int(engine.loaded_at or time.time()),
            "owned_by": "local",
        }

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": [_model_object()]}

    @app.get("/v1/models/{requested_model}")
    async def get_model(requested_model: str):
        if requested_model != engine.model_id:
            raise APIError(
                f"model '{requested_model}' not found",
                404,
                param="model",
                code="model_not_found",
            )
        return _model_object()

    @app.post("/v1/vectors")
    async def create_vector(request: Request):
        payload = await _read_json_object(request)
        allowed = {
            "name",
            "positive",
            "negative",
            "format",
            "enable_thinking",
            "system",
            "overwrite",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise APIError(
                f"unknown vector field(s): {', '.join(unknown)}",
                400,
                param=unknown[0],
            )
        name = validate_vector_name(payload.get("name"), param="name")

        def sentence_list(field: str) -> list[str]:
            value = payload.get(field)
            if not isinstance(value, list) or not value:
                raise APIError(
                    f"{field} must be a non-empty list of sentences",
                    400,
                    param=field,
                )
            out: list[str] = []
            for index, item in enumerate(value):
                if not isinstance(item, str) or not item.strip():
                    raise APIError(
                        f"{field}[{index}] must be a non-empty string",
                        400,
                        param=f"{field}[{index}]",
                    )
                out.append(item)
            return out

        positive = sentence_list("positive")
        negative = sentence_list("negative")
        fmt = payload.get("format", "raw")
        if fmt not in ("raw", "chat"):
            raise APIError("format must be 'raw' or 'chat'", 400, param="format")
        enable_thinking = _require_bool(payload, "enable_thinking", False)
        system = payload.get("system")
        if system is not None and not isinstance(system, str):
            raise APIError("system must be a string", 400, param="system")
        overwrite = _require_bool(payload, "overwrite", False)
        if fmt == "raw" and system is not None:
            raise APIError(
                "system is only supported with format='chat'",
                400,
                param="system",
            )
        if fmt == "raw" and enable_thinking:
            raise APIError(
                "enable_thinking is only supported with format='chat'",
                400,
                param="enable_thinking",
            )
        future = engine.submit_extract(
            name=name,
            positive=positive,
            negative=negative,
            fmt=fmt,
            enable_thinking=enable_thinking,
            system=system,
            overwrite=overwrite,
        )
        manifest = await _await_future(future)
        return manifest

    @app.get("/v1/vectors")
    async def list_vectors():
        return {"vectors": engine.store.list_manifests()}

    @app.get("/v1/vectors/{name}")
    async def get_vector(name: str):
        validate_vector_name(name, param="name")
        try:
            record = engine.store.get(name)
        except KeyError:
            raise APIError(f"vector '{name}' not found", 404, code="vector_not_found")
        return record.copy_manifest()

    @app.delete("/v1/vectors/{name}")
    async def delete_vector(name: str):
        validate_vector_name(name, param="name")
        try:
            engine.store.delete(name)
        except KeyError:
            raise APIError(f"vector '{name}' not found", 404, code="vector_not_found")
        return {"deleted": True, "name": name}

    @app.get("/v1/requests")
    async def list_requests():
        return {
            "active": engine.registry.active_dicts(),
            "recent": engine.registry.recent_dicts(),
        }

    @app.get("/v1/requests/{request_id}")
    async def get_request(request_id: str):
        state = engine.registry.get(request_id)
        if state is None:
            raise APIError(
                f"request '{request_id}' not found",
                404,
                code="request_not_found",
            )
        return state.to_dict()

    @app.patch("/v1/requests/{request_id}/steering")
    async def patch_request_steering(request_id: str, request: Request):
        payload = await _read_json_object(request)
        allowed = {"steering", "steering_scope", "steering_decode_tokens"}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise APIError(
                f"unknown steering field(s): {', '.join(unknown)}",
                400,
                param=unknown[0],
            )
        if not payload:
            raise APIError(
                "provide at least one of steering, steering_scope, steering_decode_tokens",
                400,
                param="body",
            )
        state = engine.registry.get_active(request_id)
        if state is None:
            if engine.registry.get(request_id) is not None:
                raise APIError(
                    f"request '{request_id}' is no longer active",
                    409,
                    code="request_finished",
                )
            raise APIError(
                f"request '{request_id}' not found",
                404,
                code="request_not_found",
            )
        kwargs: dict[str, Any] = {}
        if "steering" in payload:
            kwargs["terms"] = payload["steering"]
        if "steering_scope" in payload:
            kwargs["scope"] = payload["steering_scope"]
        if "steering_decode_tokens" in payload:
            kwargs["decode_tokens"] = payload["steering_decode_tokens"]
        snapshot = state.steering.update(**kwargs)
        return {
            "request_id": request_id,
            "applied": True,
            "steering_epoch": snapshot.epoch,
            **state.steering.config_dict(),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, response: Response):
        payload = await _read_json_object(request)
        settings = settings_manager.current()
        model = _parse_model(payload, engine)
        prompt_ids = _parse_chat_prompt(payload, engine, settings)
        _parse_n(payload)
        max_tokens = _parse_max_tokens(payload, engine, settings)
        sampling = _parse_sampling(payload, engine, settings)
        stops = _parse_stop(payload)
        stream, include_usage = _parse_stream(payload)
        steering = _parse_steering(payload, engine, settings)
        spec = GenerationSpec(
            prompt_ids=tuple(prompt_ids),
            max_tokens=max_tokens,
            sampling=sampling,
            stops=stops,
            split_thinking=True,
        )
        state = _new_request_state(
            engine,
            endpoint="chat.completions",
            steering=steering,
            stream=stream,
            prompt_tokens=len(prompt_ids),
        )
        if stream:
            return _build_stream_response(
                engine,
                state,
                spec,
                kind="chat",
                include_usage=include_usage,
            )
        try:
            fut = _submit_generation(engine, state, spec)
            result = await _await_future(fut)
        except asyncio.CancelledError:
            state.request_cancel()
            raise
        response.headers["X-Request-Id"] = state.request_id
        message: dict[str, Any] = {
            "role": "assistant",
            "content": result.get("content", result["text"]),
        }
        reasoning = result.get("reasoning")
        if reasoning:
            message["reasoning_content"] = reasoning
        return {
            "id": state.request_id,
            "object": "chat.completion",
            "created": int(result["created"]),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": result["finish_reason"],
                }
            ],
            "usage": _usage(result),
        }

    @app.post("/v1/completions")
    async def completions(request: Request, response: Response):
        payload = await _read_json_object(request)
        settings = settings_manager.current()
        model = _parse_model(payload, engine)
        prompt_ids = _parse_completion_prompt(payload, engine)
        _parse_n(payload)
        max_tokens = _parse_max_tokens(payload, engine, settings)
        sampling = _parse_sampling(payload, engine, settings)
        stops = _parse_stop(payload)
        stream, include_usage = _parse_stream(payload)
        steering = _parse_steering(payload, engine, settings)
        spec = GenerationSpec(
            prompt_ids=tuple(prompt_ids),
            max_tokens=max_tokens,
            sampling=sampling,
            stops=stops,
        )
        state = _new_request_state(
            engine,
            endpoint="completions",
            steering=steering,
            stream=stream,
            prompt_tokens=len(prompt_ids),
        )
        if stream:
            return _build_stream_response(
                engine,
                state,
                spec,
                kind="completions",
                include_usage=include_usage,
            )
        try:
            fut = _submit_generation(engine, state, spec)
            result = await _await_future(fut)
        except asyncio.CancelledError:
            state.request_cancel()
            raise
        response.headers["X-Request-Id"] = state.request_id
        return {
            "id": state.request_id,
            "object": "text_completion",
            "created": int(result["created"]),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "text": result["text"],
                    "finish_reason": result["finish_reason"],
                    "logprobs": None,
                }
            ],
            "usage": _usage(result),
        }

    return app
