"""Per-request steering configuration and per-layer delta assembly."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Any, Sequence

import numpy as np

from .errors import APIError
from .vectors import VectorStore

SCOPES = ("all", "prefill", "prefill+k")
DEFAULT_SCOPE = "all"
DEFAULT_DECODE_TOKENS = 32
MAX_ABS_SCALE = 100.0
MAX_TERMS = 32
_UNSET = object()


@dataclass(frozen=True)
class ModelFingerprint:
    num_layers: int
    hidden_size: int
    config_sha256: str
    model_type: str


@dataclass(frozen=True)
class SteeringTermSpec:
    vector: str
    scale: float
    layers: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ResolvedTerm:
    spec: SteeringTermSpec
    vectors: np.ndarray  # [num_layers, hidden_size] float32; read-only


@dataclass(frozen=True)
class SteeringSnapshot:
    epoch: int
    terms: tuple[ResolvedTerm, ...]
    scope: str
    decode_tokens: int


def validate_scope(scope: Any) -> str:
    if not isinstance(scope, str) or scope not in SCOPES:
        raise APIError(
            f"steering_scope must be one of {list(SCOPES)}",
            param="steering_scope",
        )
    return scope


def validate_decode_tokens(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise APIError(
            "steering_decode_tokens must be an integer",
            param="steering_decode_tokens",
        )
    if not (1 <= value <= 4096):
        raise APIError(
            "steering_decode_tokens must satisfy 1 <= value <= 4096",
            param="steering_decode_tokens",
        )
    return value


def _parse_scale(raw: Any, index: int) -> float:
    if raw is None:
        raw = 1.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise APIError(
            f"steering[{index}].scale must be a number",
            param=f"steering[{index}].scale",
        )
    scale = float(raw)
    if not math.isfinite(scale):
        raise APIError(
            f"steering[{index}].scale must be finite",
            param=f"steering[{index}].scale",
        )
    if abs(scale) > MAX_ABS_SCALE:
        raise APIError(
            f"steering[{index}].scale must satisfy abs(scale) <= {MAX_ABS_SCALE}",
            param=f"steering[{index}].scale",
        )
    return scale


def _parse_layers(raw: Any, index: int, num_layers: int) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise APIError(
            f"steering[{index}].layers must be a list of layer indices or null",
            param=f"steering[{index}].layers",
        )
    if not raw:
        raise APIError(
            f"steering[{index}].layers must be non-empty (use null for all layers)",
            param=f"steering[{index}].layers",
        )
    layers: list[int] = []
    seen: set[int] = set()
    for pos, value in enumerate(raw):
        if isinstance(value, bool) or not isinstance(value, int):
            raise APIError(
                f"steering[{index}].layers[{pos}] must be an integer",
                param=f"steering[{index}].layers",
            )
        if not (0 <= value < num_layers):
            raise APIError(
                f"steering[{index}].layers[{pos}] must be in [0, {num_layers - 1}]",
                param=f"steering[{index}].layers",
            )
        if value in seen:
            raise APIError(
                f"steering[{index}].layers contains duplicate layer {value}",
                param=f"steering[{index}].layers",
            )
        seen.add(value)
        layers.append(value)
    return tuple(layers)


def _resolve_terms(
    raw_terms: Any,
    store: VectorStore,
    model: ModelFingerprint,
) -> tuple[ResolvedTerm, ...]:
    if raw_terms is None:
        return ()
    if not isinstance(raw_terms, list):
        raise APIError("steering must be a list of terms", param="steering")
    if len(raw_terms) > MAX_TERMS:
        raise APIError(
            f"steering supports at most {MAX_TERMS} terms",
            param="steering",
        )

    resolved: list[ResolvedTerm] = []
    for index, raw in enumerate(raw_terms):
        if not isinstance(raw, dict):
            raise APIError(
                f"steering[{index}] must be an object",
                param=f"steering[{index}]",
            )
        allowed = {"vector", "scale", "layers"}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise APIError(
                f"steering[{index}] has unknown key(s): {', '.join(unknown)}",
                param=f"steering[{index}]",
            )
        name = raw.get("vector")
        if not isinstance(name, str) or not name:
            raise APIError(
                f"steering[{index}].vector must be a non-empty string",
                param=f"steering[{index}].vector",
            )
        try:
            record = store.get(name)
        except KeyError:
            available = [m["name"] for m in store.list_manifests()]
            suffix = f"; available: {', '.join(available)}" if available else ""
            raise APIError(
                f"unknown vector '{name}'{suffix}",
                param=f"steering[{index}].vector",
            ) from None

        expected_shape = (model.num_layers, model.hidden_size)
        if record.vectors.shape != expected_shape:
            raise APIError(
                f"vector '{name}' has shape {record.vectors.shape}, "
                f"but the loaded model needs {expected_shape}",
                param=f"steering[{index}].vector",
            )
        manifest_model = record.manifest.get("model") or {}
        vector_sha = manifest_model.get("config_sha256")
        if not vector_sha:
            raise APIError(
                f"vector '{name}' has no model fingerprint; re-extract it on this model",
                param=f"steering[{index}].vector",
            )
        if vector_sha != model.config_sha256:
            raise APIError(
                f"vector '{name}' was extracted on a different model config "
                f"({str(vector_sha)[:12]} != {model.config_sha256[:12]}); "
                "re-extract it on the loaded model",
                param=f"steering[{index}].vector",
            )
        if record.vectors.shape != (model.num_layers, model.hidden_size):
            raise APIError(
                f"vector '{name}' has an incompatible shape",
                param=f"steering[{index}].vector",
            )

        scale = _parse_scale(raw.get("scale"), index)
        layers = _parse_layers(raw.get("layers"), index, model.num_layers)
        spec = SteeringTermSpec(vector=name, scale=scale, layers=layers)
        resolved.append(ResolvedTerm(spec=spec, vectors=record.vectors))
    return tuple(resolved)


def compute_layer_deltas(
    terms: Sequence[ResolvedTerm], num_layers: int, hidden_size: int
) -> dict[int, np.ndarray]:
    """Sum ``scale * vector[layer]`` for all terms and target layers.

    Returns a sparse ``{layer_idx: float32[hidden_size]}`` map containing only
    layers with a nonzero delta. Layers are additive and combine linearly.
    """
    deltas: dict[int, np.ndarray] = {}
    for term in terms:
        if term.spec.scale == 0.0:
            continue
        vectors = term.vectors
        if vectors.shape != (num_layers, hidden_size):
            raise ValueError("vector shape does not match the loaded model")
        layers = (
            range(num_layers) if term.spec.layers is None else term.spec.layers
        )
        scale = np.float32(term.spec.scale)
        for layer in layers:
            if layer not in deltas:
                deltas[layer] = np.zeros(hidden_size, dtype=np.float32)
            deltas[layer] += vectors[layer] * scale
    return {layer: delta for layer, delta in deltas.items() if np.any(delta != 0.0)}


def steering_applies(
    snapshot: SteeringSnapshot, phase: str, decode_step: int = 0
) -> bool:
    """Whether the snapshot's terms apply to this forward pass.

    ``prefill`` is the single prompt pass; decode steps are zero-based decode
    forwards (the first one consumes the first generated token). ``prefill``
    scope steers only prefill; ``prefill+k`` steers prefill plus the first k
    decode forwards; ``all`` steers every pass.
    """
    if not snapshot.terms:
        return False
    if phase == "prefill":
        return True
    if phase != "decode":
        raise ValueError(f"unknown phase {phase!r}")
    if snapshot.scope == "all":
        return True
    if snapshot.scope == "prefill":
        return False
    if snapshot.scope == "prefill+k":
        return decode_step < snapshot.decode_tokens
    raise ValueError(f"unknown scope {snapshot.scope!r}")


class SteeringState:
    """Thread-safe mutable steering config for one request."""

    def __init__(
        self,
        store: VectorStore,
        model: ModelFingerprint,
        *,
        terms: Any = None,
        scope: Any = DEFAULT_SCOPE,
        decode_tokens: Any = DEFAULT_DECODE_TOKENS,
    ):
        self._store = store
        self._model = model
        self._lock = threading.Lock()
        validated_scope = validate_scope(scope)
        validated_decode_tokens = validate_decode_tokens(decode_tokens)
        resolved = _resolve_terms(terms, store, model)
        self._terms = resolved
        self._scope = validated_scope
        self._decode_tokens = validated_decode_tokens
        self._epoch = 0

    def snapshot(self) -> SteeringSnapshot:
        with self._lock:
            return SteeringSnapshot(
                epoch=self._epoch,
                terms=self._terms,
                scope=self._scope,
                decode_tokens=self._decode_tokens,
            )

    def update(
        self,
        *,
        terms: Any = _UNSET,
        scope: Any = _UNSET,
        decode_tokens: Any = _UNSET,
    ) -> SteeringSnapshot:
        """Validate everything first, then atomically replace the config."""
        new_terms = (
            self._terms
            if terms is _UNSET
            else _resolve_terms(terms, self._store, self._model)
        )
        current = self.snapshot()
        new_scope = current.scope if scope is _UNSET else validate_scope(scope)
        new_decode_tokens = (
            current.decode_tokens
            if decode_tokens is _UNSET
            else validate_decode_tokens(decode_tokens)
        )
        with self._lock:
            self._terms = new_terms
            self._scope = new_scope
            self._decode_tokens = new_decode_tokens
            self._epoch += 1
            return SteeringSnapshot(
                epoch=self._epoch,
                terms=self._terms,
                scope=self._scope,
                decode_tokens=self._decode_tokens,
            )

    def config_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "steering": [
                    {
                        "vector": term.spec.vector,
                        "scale": term.spec.scale,
                        "layers": (
                            list(term.spec.layers)
                            if term.spec.layers is not None
                            else None
                        ),
                    }
                    for term in self._terms
                ],
                "steering_scope": self._scope,
                "steering_decode_tokens": self._decode_tokens,
                "steering_epoch": self._epoch,
            }
