"""Single-model engine, request registry, generation and vector extraction jobs."""

from __future__ import annotations

from collections import Counter, OrderedDict
import concurrent.futures
from dataclasses import dataclass, replace
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable


import numpy as np

from .errors import APIError
from .runtime import Qwen4Backend
from .sampling import SamplingParams, sample_token
from .steering import (
    ModelFingerprint,
    SteeringState,
    compute_layer_deltas,
    steering_applies,
)
from .text import (
    StopTextBuffer,
    ThinkingChannelRouter,
    strip_trailing_replacement,
)
from .vectors import (
    VectorStore,
    direction_from_activations,
    split_half_cosine,
    validate_vector_name,
)

logger = logging.getLogger("qwen4_steering_lab")

DEFAULT_ENGINE_MAX_TOKENS = 16384


@dataclass(frozen=True)
class GenerationSpec:
    prompt_ids: tuple[int, ...]
    max_tokens: int
    sampling: SamplingParams
    stops: tuple[str, ...]
    # Chat requests split streamed pieces into reasoning/content channels;
    # raw completions keep the single unmodified text stream.
    split_thinking: bool = False


def _prompt_inside_think(backend: Any, prompt_ids: list[int]) -> bool:
    """Whether the prompt ends inside an open thinking block.

    Qwen4's chat template ends with an unmatched `` think-open
    token when ``enable_thinking=true`` and with an empty closed block
    (open + close) when false, so token parity of the two think tags in the
    prompt decides which phase generation starts in.
    """
    open_id = getattr(backend, "think_open_id", None)
    close_id = getattr(backend, "think_close_id", None)
    if open_id is None:
        return False
    depth = 0
    for token in prompt_ids:
        if token == open_id:
            depth += 1
        elif close_id is not None and token == close_id:
            depth = max(0, depth - 1)
    return depth > 0


def _thinking_segments(
    backend: Any,
    generated_ids: list[int],
    *,
    prompt_in_think: bool,
) -> list[tuple[str, str]]:
    """Split the visible generated text into ordered (channel, text) segments.

    Think tags are special tokens, so they decode to nothing; the segments
    therefore cover exactly the same visible text as decoding all ids at once.
    Segment boundaries are stable across tokens (the reasoning slice freezes
    once the close tag appears), which the router's cursor relies on.
    """
    ids = list(generated_ids)
    if not ids:
        return []

    open_id = getattr(backend, "think_open_id", None)
    close_id = getattr(backend, "think_close_id", None)

    if prompt_in_think:
        reasoning_start = 0
        prefix_ids: list[int] = []
    elif open_id is not None and open_id in ids:
        open_at = ids.index(open_id)
        reasoning_start = open_at + 1
        prefix_ids = ids[:open_at]
    else:
        # No thinking at all: everything is reply text.
        return [("content", backend.decode(ids))]

    close_at: int | None = None
    if close_id is not None:
        for index in range(reasoning_start, len(ids)):
            if ids[index] == close_id:
                close_at = index
                break

    if close_at is None:
        reasoning_ids = ids[reasoning_start:]
        content_ids: list[int] = []
    else:
        reasoning_ids = ids[reasoning_start:close_at]
        content_ids = ids[close_at + 1 :]

    segments: list[tuple[str, str]] = []
    if prefix_ids:
        segments.append(("content", backend.decode(prefix_ids)))
    if reasoning_ids:
        segments.append(("reasoning", backend.decode(reasoning_ids)))
    if content_ids:
        segments.append(("content", backend.decode(content_ids)))
    return segments


def clamp_max_tokens(
    requested: int,
    prompt_tokens: int,
    *,
    max_tokens_limit: int | None = None,
    context_length: int | None = None,
) -> int:
    """Bound a generation length by the optional limit and remaining context.

    ``max_tokens_limit`` is the optional configured ceiling (``None`` = no
    artificial cap). ``context_length`` is the model's position window; the
    completion must fit in what is left after the prompt. A prompt that already
    fills the window still gets one token so the request can complete.
    """
    value = int(requested)
    if value < 1:
        value = 1
    if max_tokens_limit is not None:
        value = min(value, int(max_tokens_limit))
    if context_length is not None:
        room = int(context_length) - int(prompt_tokens)
        value = min(value, max(1, room))
    return value


class RequestState:
    """Mutable status/steering for one in-flight generation request."""

    def __init__(
        self,
        request_id: str,
        *,
        endpoint: str,
        model: str,
        steering: SteeringState,
        stream: bool,
        prompt_tokens: int,
    ):
        self.request_id = request_id
        self.endpoint = endpoint
        self.model = model
        self.steering = steering
        self.stream = stream
        self.prompt_tokens = prompt_tokens
        self.created_at = time.time()
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self.status = "queued"
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.first_token_at: float | None = None
        self.completion_tokens = 0
        self.finish_reason: str | None = None
        self.error: str | None = None
        self.steered_prefill = False
        self.steered_decode_steps = 0
        self.last_steered_decode_step: int | None = None
        self.steering_epochs_applied: set[int] = set()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    @property
    def cancel_requested(self) -> bool:
        return self.cancel_event.is_set()

    def mark_running(self) -> None:
        with self._lock:
            self.status = "running"
            if self.started_at is None:
                self.started_at = time.time()

    def record_token(self) -> None:
        with self._lock:
            self.completion_tokens += 1
            if self.first_token_at is None:
                self.first_token_at = time.time()

    def record_steering(
        self, phase: str, decode_step: int | None, epoch: int
    ) -> None:
        with self._lock:
            self.steering_epochs_applied.add(epoch)
            if phase == "prefill":
                self.steered_prefill = True
            else:
                self.steered_decode_steps += 1
                self.last_steered_decode_step = decode_step

    def finish(
        self,
        status: str,
        finish_reason: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self.status = status
            self.finish_reason = finish_reason
            self.error = error
            self.finished_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            created_at = self.created_at
            started_at = self.started_at
            finished_at = self.finished_at
            if started_at is not None:
                end = finished_at if finished_at is not None else now
                elapsed = max(0.0, end - started_at)
            else:
                elapsed = 0.0
            data: dict[str, Any] = {
                "request_id": self.request_id,
                "object": "qwen4_steering.request",
                "endpoint": self.endpoint,
                "model": self.model,
                "stream": self.stream,
                "status": self.status,
                "created": int(created_at),
                "created_at": created_at,
                "started_at": started_at,
                "finished_at": finished_at,
                "first_token_at": self.first_token_at,
                "elapsed_seconds": elapsed,
                "cancel_requested": self.cancel_requested,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
                "finish_reason": self.finish_reason,
                "error": self.error,
                "steering_applied": {
                    "prefill": self.steered_prefill,
                    "decode_steps": self.steered_decode_steps,
                    "last_decode_step": self.last_steered_decode_step,
                    "epochs": sorted(self.steering_epochs_applied),
                },
            }
        data.update(self.steering.config_dict())
        return data


class RequestRegistry:
    """Tracks active requests and a bounded recent-finished history."""

    def __init__(self, max_recent: int = 50):
        self._lock = threading.RLock()
        self._active: OrderedDict[str, RequestState] = OrderedDict()
        self._recent: OrderedDict[str, RequestState] = OrderedDict()
        self._max_recent = max_recent

    def add(self, state: RequestState) -> None:
        with self._lock:
            self._active[state.request_id] = state

    def get_active(self, request_id: str) -> RequestState | None:
        with self._lock:
            return self._active.get(request_id)

    def get(self, request_id: str) -> RequestState | None:
        with self._lock:
            state = self._active.get(request_id)
            if state is not None:
                return state
            return self._recent.get(request_id)

    def finish(self, state: RequestState) -> None:
        with self._lock:
            if self._active.pop(state.request_id, None) is not None:
                self._recent[state.request_id] = state
                while len(self._recent) > self._max_recent:
                    self._recent.popitem(last=False)

    def cancel_all(self) -> None:
        with self._lock:
            states = list(self._active.values())
        for state in states:
            state.request_cancel()

    def active_dicts(self) -> list[dict[str, Any]]:
        with self._lock:
            states = list(self._active.values())
        return [state.to_dict() for state in states]

    def recent_dicts(self) -> list[dict[str, Any]]:
        with self._lock:
            states = list(reversed(self._recent.values()))
        return [state.to_dict() for state in states]


class Engine:
    """Owns the one model thread, vector store and request registry."""

    def __init__(
        self,
        model_path: str | Path,
        vectors_dir: str | Path,
        *,
        model_id: str | None = None,
        default_max_tokens: int = DEFAULT_ENGINE_MAX_TOKENS,
        max_tokens_limit: int | None = None,
        verbose: bool = True,
    ):
        self.model_path = Path(model_path).expanduser().resolve()
        self.vectors_dir = Path(vectors_dir).expanduser().resolve()
        self.model_id = model_id or self.model_path.name
        if int(default_max_tokens) < 1:
            raise ValueError("default_max_tokens must be >= 1")
        if max_tokens_limit is not None:
            if int(max_tokens_limit) < 1:
                raise ValueError("max_tokens_limit must be >= 1")
            if int(default_max_tokens) > int(max_tokens_limit):
                raise ValueError("default_max_tokens must be <= max_tokens_limit")
        self.default_max_tokens = int(default_max_tokens)
        self.max_tokens_limit = (
            None if max_tokens_limit is None else int(max_tokens_limit)
        )
        self.verbose = verbose
        self.store = VectorStore(self.vectors_dir)
        self.registry = RequestRegistry()
        self.backend: Qwen4Backend | None = None
        self.loaded_at: float | None = None
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="qwen4-model"
        )
        self._load_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> "Engine":
        with self._load_lock:
            if self.backend is not None:
                return self
            if self._closed:
                raise RuntimeError("engine is closed")
            if self.verbose:
                print(
                    f"[Qwen4SteeringLab] loading {self.model_id} from {self.model_path} ...",
                    flush=True,
                )
            future = self._executor.submit(self._load_backend)
            backend = future.result()
            self.backend = backend
            self.loaded_at = time.time()
            if self.verbose:
                print(
                    f"[Qwen4SteeringLab] model ready: {backend.num_layers} layers, "
                    f"hidden_size={backend.hidden_size}, branches={backend.branch_counts}",
                    flush=True,
                )
            return self

    def _load_backend(self) -> Qwen4Backend:
        backend = Qwen4Backend(self.model_path, self.model_id)
        warmup_ids = backend.encode_raw("Hello")
        if not warmup_ids:
            raise RuntimeError("tokenizer returned no ids for warmup prompt")
        captured = backend.capture(warmup_ids[:2])
        expected = (backend.num_layers, backend.hidden_size)
        if captured.shape != expected:
            raise RuntimeError(
                f"hook warmup captured {captured.shape}, expected {expected}"
            )
        return backend

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self.registry.cancel_all()
        try:
            future = self._executor.submit(self._close_backend)
            future.result(timeout=60)
        except Exception:
            logger.debug("backend close did not complete cleanly", exc_info=True)
        self._executor.shutdown(wait=True, cancel_futures=True)
        self.backend = None

    def _close_backend(self) -> None:
        if self.backend is not None:
            self.backend.close()

    def _require_backend(self) -> Qwen4Backend:
        if self.backend is None:
            raise APIError(
                "model is not loaded",
                status_code=503,
                type_="server_error",
                code="model_not_loaded",
            )
        return self.backend

    # -- model metadata / tokenizer helpers --------------------------------
    @property
    def fingerprint(self) -> ModelFingerprint:
        backend = self._require_backend()
        return ModelFingerprint(
            num_layers=backend.num_layers,
            hidden_size=backend.hidden_size,
            config_sha256=backend.config_sha256,
            model_type=backend.raw_model_type,
        )

    @property
    def num_layers(self) -> int:
        return self._require_backend().num_layers

    @property
    def context_length(self) -> int | None:
        backend = self.backend
        if backend is None:
            return None
        return getattr(backend, "context_length", None)

    @property
    def hidden_size(self) -> int:
        return self._require_backend().hidden_size

    @property
    def generation_defaults(self) -> dict[str, Any]:
        return dict(self._require_backend().generation_defaults)

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        return self._require_backend().eos_token_ids

    def model_info(self) -> dict[str, Any]:
        backend = self._require_backend()
        return {
            "object": "qwen4_steering.model_info",
            "model_id": backend.model_id,
            "created": int(self.loaded_at or time.time()),
            "loaded_at": self.loaded_at,
            "default_max_tokens": self.default_max_tokens,
            "max_tokens_limit": self.max_tokens_limit,
            "context_length": self.context_length,
            "eos_token_ids": list(backend.eos_token_ids),
            "generation_defaults": dict(backend.generation_defaults),
            **backend.fingerprint_dict,
        }

    def encode_raw(self, text: str) -> list[int]:
        backend = self._require_backend()
        return backend.encode_raw(text)

    def encode_chat(
        self, messages: list[dict[str, Any]], *, enable_thinking: bool = False
    ) -> list[int]:
        backend = self._require_backend()
        try:
            return backend.encode_chat(messages, enable_thinking=enable_thinking)
        except Exception as exc:
            raise APIError(
                f"failed to render chat template: {type(exc).__name__}: {exc}",
                status_code=400,
            ) from exc

    # -- submissions -------------------------------------------------------
    def submit_generation(
        self,
        state: RequestState,
        spec: GenerationSpec,
        emit: Callable[[dict[str, Any]], None] | None = None,
    ) -> concurrent.futures.Future[dict[str, Any]]:
        self._require_backend()
        if self._closed:
            raise APIError(
                "server is shutting down",
                status_code=503,
                type_="server_error",
                code="server_shutting_down",
            )
        max_tokens = clamp_max_tokens(
            spec.max_tokens,
            len(spec.prompt_ids),
            max_tokens_limit=self.max_tokens_limit,
            context_length=self.context_length,
        )
        if max_tokens != spec.max_tokens:
            spec = replace(spec, max_tokens=max_tokens)
        return self._executor.submit(self._generation_job, state, spec, emit)

    def submit_extract(
        self,
        *,
        name: str,
        positive: list[str],
        negative: list[str],
        fmt: str,
        enable_thinking: bool,
        system: str | None,
        overwrite: bool,
    ) -> concurrent.futures.Future[dict[str, Any]]:
        self._require_backend()
        if self._closed:
            raise APIError(
                "server is shutting down",
                status_code=503,
                type_="server_error",
                code="server_shutting_down",
            )
        return self._executor.submit(
            self._extract_job,
            name=name,
            positive=positive,
            negative=negative,
            fmt=fmt,
            enable_thinking=enable_thinking,
            system=system,
            overwrite=overwrite,
        )

    # -- generation --------------------------------------------------------
    def _generation_job(
        self,
        state: RequestState,
        spec: GenerationSpec,
        emit: Callable[[dict[str, Any]], None] | None,
    ) -> dict[str, Any]:
        backend = self._require_backend()
        prompt_ids = list(spec.prompt_ids)
        generated_ids: list[int] = []
        emitted_parts: list[str] = []
        finish_reason = "stop"
        prompt_counts = Counter(prompt_ids)
        generated_counts: Counter[int] = Counter()
        rng = (
            np.random.default_rng(spec.sampling.seed)
            if spec.sampling.seed is not None
            else np.random.default_rng()
        )
        stop_buffer = StopTextBuffer(spec.stops)
        router = ThinkingChannelRouter()
        prompt_in_think = _prompt_inside_think(backend, prompt_ids)
        last_full_text = ""
        steered_prefill = False
        steered_decode_steps = 0
        last_steered_decode_step: int | None = None
        epochs_applied: set[int] = set()
        cached_epoch: int | None = None
        cached_mx_deltas: dict[int, Any] = {}

        def emit_piece(piece: str) -> None:
            if not piece:
                return
            emitted_parts.append(piece)
            if not spec.split_thinking:
                if emit is not None:
                    emit({"type": "delta", "text": piece})
                return
            segments = _thinking_segments(
                backend, generated_ids, prompt_in_think=prompt_in_think
            )
            for channel, chunk in router.route(segments, piece):
                if emit is not None:
                    emit({"type": "delta", "text": chunk, "channel": channel})

        def raw_text() -> str:
            if not spec.split_thinking:
                return backend.decode(generated_ids)
            return "".join(
                text
                for _, text in _thinking_segments(
                    backend, generated_ids, prompt_in_think=prompt_in_think
                )
            )

        def visible_text() -> str:
            # Hold back trailing U+FFFD: a multi-byte character (emoji, rare
            # CJK, ...) split across tokens decodes to replacement characters
            # until its last byte-token arrives. raw_text() at flush time
            # still emits whatever is left when generation ends.
            return strip_trailing_replacement(raw_text())

        def deltas_for(snapshot: Any) -> dict[int, Any]:
            nonlocal cached_epoch, cached_mx_deltas
            if cached_epoch != snapshot.epoch:
                np_deltas = compute_layer_deltas(
                    snapshot.terms, backend.num_layers, backend.hidden_size
                )
                if np_deltas:
                    mx = backend._mx
                    arrays = {
                        layer: mx.array(value, dtype=mx.float32)
                        for layer, value in np_deltas.items()
                    }
                    mx.eval(*arrays.values())
                    cached_mx_deltas = arrays
                else:
                    cached_mx_deltas = {}
                cached_epoch = snapshot.epoch
            return cached_mx_deltas

        try:
            state.mark_running()
            if state.cancel_requested:
                finish_reason = "cancelled"
            else:
                snapshot = state.steering.snapshot()
                deltas: dict[int, Any] = {}
                if steering_applies(snapshot, "prefill"):
                    deltas = deltas_for(snapshot)
                cache = backend.make_cache()
                logits = backend.forward(prompt_ids, cache, deltas=deltas)
                if deltas:
                    steered_prefill = True
                    epochs_applied.add(snapshot.epoch)
                    state.record_steering("prefill", None, snapshot.epoch)

                decode_step = 0
                while True:
                    if state.cancel_requested:
                        finish_reason = "cancelled"
                        break
                    token = sample_token(
                        logits,
                        spec.sampling,
                        rng,
                        prompt_counts=prompt_counts,
                        generated_counts=generated_counts,
                    )
                    if token in backend.eos_token_ids:
                        finish_reason = "stop"
                        break

                    generated_ids.append(token)
                    generated_counts[token] += 1
                    state.record_token()

                    last_full_text = visible_text()
                    piece, stop_found = stop_buffer.feed(last_full_text)
                    emit_piece(piece)
                    if stop_found:
                        finish_reason = "stop"
                        break

                    if len(generated_ids) >= spec.max_tokens:
                        emit_piece(stop_buffer.flush(raw_text()))
                        finish_reason = "length"
                        break

                    snapshot = state.steering.snapshot()
                    next_deltas: dict[int, Any] = {}
                    if steering_applies(snapshot, "decode", decode_step):
                        next_deltas = deltas_for(snapshot)
                    logits = backend.forward([token], cache, deltas=next_deltas)
                    if next_deltas:
                        steered_decode_steps += 1
                        last_steered_decode_step = decode_step
                        epochs_applied.add(snapshot.epoch)
                        state.record_steering("decode", decode_step, snapshot.epoch)
                    decode_step += 1

                # Release held-back stop-string suffix on EOS/cancel/length paths.
                emit_piece(stop_buffer.flush(raw_text()))

            result = {
                "request_id": state.request_id,
                "model": state.model,
                "text": "".join(emitted_parts),
                "reasoning": router.reasoning if spec.split_thinking else None,
                "content": router.content if spec.split_thinking else None,
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(generated_ids),
                "total_tokens": len(prompt_ids) + len(generated_ids),
                "created": int(state.created_at),
                "steering_stats": {
                    "prefill": steered_prefill,
                    "decode_steps": steered_decode_steps,
                    "last_decode_step": last_steered_decode_step,
                    "epochs": sorted(epochs_applied),
                },
            }
            status = (
                "completed" if finish_reason in ("stop", "length") else "cancelled"
            )
            state.finish(status, finish_reason)
            return result
        except Exception as exc:
            state.finish("error", None, error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.registry.finish(state)

    # -- vector extraction -------------------------------------------------
    def _extract_job(
        self,
        *,
        name: str,
        positive: list[str],
        negative: list[str],
        fmt: str,
        enable_thinking: bool,
        system: str | None,
        overwrite: bool,
    ) -> dict[str, Any]:
        backend = self._require_backend()
        name = validate_vector_name(name)
        if not positive or not negative:
            raise APIError(
                "positive and negative must both contain at least one sentence",
                status_code=400,
            )
        if fmt not in ("raw", "chat"):
            raise APIError(
                "format must be 'raw' or 'chat'", status_code=400, param="format"
            )
        if fmt == "raw" and system is not None:
            raise APIError(
                "system is only supported with format='chat'",
                status_code=400,
                param="system",
            )
        if fmt == "raw" and enable_thinking:
            raise APIError(
                "enable_thinking is only supported with format='chat'",
                status_code=400,
                param="enable_thinking",
            )
        if not overwrite and self.store.exists(name):
            raise APIError(
                f"vector '{name}' already exists; pass overwrite=true to replace it",
                status_code=409,
                code="vector_exists",
                param="name",
            )

        def capture_one(sentence: str, kind: str, index: int) -> np.ndarray:
            if fmt == "raw":
                ids = backend.encode_raw(sentence)
            else:
                messages: list[dict[str, Any]] = []
                if system is not None:
                    messages.append({"role": "system", "content": system})
                messages.append({"role": "user", "content": sentence})
                try:
                    ids = backend.encode_chat(
                        messages, enable_thinking=bool(enable_thinking)
                    )
                except Exception as exc:
                    raise APIError(
                        f"failed to render chat template for {kind}[{index}]: "
                        f"{type(exc).__name__}: {exc}",
                        status_code=400,
                    ) from exc
            if not ids:
                raise APIError(
                    f"{kind}[{index}] tokenized to an empty prompt",
                    status_code=400,
                    param=f"{kind}[{index}]",
                )
            return backend.capture(ids)

        positive_activations = np.stack(
            [capture_one(s, "positive", i) for i, s in enumerate(positive)],
            axis=0,
        )
        negative_activations = np.stack(
            [capture_one(s, "negative", i) for i, s in enumerate(negative)],
            axis=0,
        )
        vectors, valid, stats = direction_from_activations(
            positive_activations, negative_activations
        )
        if not valid.any():
            raise APIError(
                "degenerate contrast: every layer has near-zero positive-minus-negative "
                "difference; choose more distinct sentences",
                status_code=400,
            )
        split = split_half_cosine(positive_activations, negative_activations)
        manifest: dict[str, Any] = {
            "name": name,
            "description": (
                f"mean-difference direction from {len(positive)} positive vs "
                f"{len(negative)} negative prompts"
            ),
            "model": backend.fingerprint_dict,
            "extraction": {
                "format": fmt,
                "system": system if fmt == "chat" else None,
                "enable_thinking": (
                    bool(enable_thinking) if fmt == "chat" else None
                ),
                "positive": list(positive),
                "negative": list(negative),
                "positive_count": len(positive),
                "negative_count": len(negative),
                "encode": (
                    "raw tokenizer encode (add_special_tokens=False)"
                    if fmt == "raw"
                    else "chat template with add_generation_prompt=True"
                ),
                "activation_position": "last token of each prompt",
                "hook": "attention branch output (linear_attn / self_attn)",
                "operation": (
                    "per-layer unit-normalized mean(positive) - mean(negative)"
                ),
            },
            "stats": stats,
            "split_half_cosine": split,
        }
        try:
            record = self.store.save(name, vectors, manifest, overwrite=overwrite)
        except FileExistsError:
            raise APIError(
                f"vector '{name}' already exists; pass overwrite=true to replace it",
                status_code=409,
                code="vector_exists",
                param="name",
            ) from None
        return record.copy_manifest()
