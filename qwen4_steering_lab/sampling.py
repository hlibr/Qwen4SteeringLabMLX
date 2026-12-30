"""Token sampling and request parameter validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int | None = None


def _reject_bool(value: Any, name: str) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{name} must not be a boolean")


def _number(value: Any, name: str) -> float:
    _reject_bool(value, name)
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def parse_sampling_params(
    raw: Mapping[str, Any], defaults: Mapping[str, Any] | None = None
) -> SamplingParams:
    """Parse sampling fields from an OpenAI-style request body.

    ``None`` or missing fields use the model's generation-config defaults.
    Validation failures raise ``ValueError``; the HTTP layer turns this into a
    400 error with a useful message.
    """
    base = dict(defaults or {})

    def get_float(name: str, default: float) -> float:
        value = raw.get(name)
        if value is None:
            value = base.get(name, default)
        return _number(value, name)

    def get_int(name: str, default: int) -> int:
        value = raw.get(name)
        if value is None:
            value = base.get(name, default)
        _reject_bool(value, name)
        if not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        return value

    temperature = get_float("temperature", 1.0)
    if temperature < 0:
        raise ValueError("temperature must be >= 0")

    top_p = get_float("top_p", 0.95)
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must satisfy 0 < top_p <= 1")

    top_k = get_int("top_k", 20)
    if top_k < 0:
        raise ValueError("top_k must be >= 0 (0 disables top-k filtering)")

    min_p = get_float("min_p", 0.0)
    if not (0.0 <= min_p <= 1.0):
        raise ValueError("min_p must satisfy 0 <= min_p <= 1")

    repetition_penalty = get_float("repetition_penalty", 1.0)
    if repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be > 0")

    presence_penalty = get_float("presence_penalty", 0.0)
    frequency_penalty = get_float("frequency_penalty", 0.0)

    seed = raw.get("seed")
    if seed is None:
        seed_int = None
    else:
        _reject_bool(seed, "seed")
        if not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if not (0 <= seed < 2**64):
            raise ValueError("seed must satisfy 0 <= seed < 2**64")
        seed_int = seed

    return SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        seed=seed_int,
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    finite = np.isfinite(logits)
    if not finite.any():
        raise ValueError("all logits are non-finite")
    maximum = float(np.max(logits[finite]))
    shifted = np.where(finite, logits - maximum, -np.inf)
    exp = np.exp(shifted)
    total = float(exp.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("invalid logits during softmax")
    return exp / total


def sample_token(
    logits: np.ndarray,
    params: SamplingParams,
    rng: np.random.Generator,
    *,
    prompt_counts: Mapping[int, int] | None = None,
    generated_counts: Mapping[int, int] | None = None,
) -> int:
    """Sample one token from a 1D logit vector."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("logits must be a non-empty 1D array")
    values = values.copy()

    seen: set[int] = set()
    if prompt_counts:
        seen.update(prompt_counts)
    if generated_counts:
        seen.update(generated_counts)

    if params.repetition_penalty != 1.0:
        for token in seen:
            if 0 <= token < values.size:
                if values[token] > 0:
                    values[token] /= params.repetition_penalty
                elif values[token] < 0:
                    values[token] *= params.repetition_penalty

    if (params.presence_penalty != 0.0 or params.frequency_penalty != 0.0) and generated_counts:
        for token, count in generated_counts.items():
            if 0 <= token < values.size:
                values[token] -= (
                    params.presence_penalty * 1.0
                    + params.frequency_penalty * float(count)
                )

    if params.temperature == 0.0:
        return int(np.argmax(values))

    values /= params.temperature

    vocab = values.size
    if 0 < params.top_k < vocab:
        top = np.argpartition(-values, params.top_k - 1)[: params.top_k]
        mask = np.zeros(vocab, dtype=bool)
        mask[top] = True
        values = np.where(mask, values, -np.inf)

    probs = _softmax(values)

    if params.min_p > 0.0:
        threshold = params.min_p * float(probs.max())
        probs = np.where(probs >= threshold, probs, 0.0)
        total = float(probs.sum())
        if total <= 0.0:
            # Should be impossible because the max token passes any min_p <= 1.
            return int(np.argmax(values))
        probs /= total

    if params.top_p < 1.0:
        order = np.argsort(-probs, kind="stable")
        sorted_probs = probs[order]
        cumulative = np.cumsum(sorted_probs)
        keep = (cumulative - sorted_probs) < params.top_p
        # Always keep at least one token.
        keep[0] = True
        filtered = np.zeros_like(probs)
        filtered[order[keep]] = probs[order[keep]]
        total = float(filtered.sum())
        if total <= 0.0:
            return int(np.argmax(values))
        probs = filtered / total

    draw = float(rng.random())
    cumulative = np.cumsum(probs)
    token = int(np.searchsorted(cumulative, draw, side="right"))
    if token >= vocab:
        token = int(np.argmax(probs))
    return token
