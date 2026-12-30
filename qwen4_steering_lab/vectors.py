"""Direction extraction math and persistent vector storage."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import warnings

import numpy as np

from .errors import APIError

VECTOR_FORMAT = "qwen4-steering-lab-vector-v1"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_vector_name(name: Any, *, param: str = "name") -> str:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise APIError(
            "vector name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}",
            param=param,
        )
    return name


@dataclass(frozen=True)
class VectorRecord:
    name: str
    vectors: np.ndarray  # [n_layers, hidden_size], float32
    manifest: dict[str, Any]

    def copy_manifest(self) -> dict[str, Any]:
        # Manifests are plain JSON data; a deep copy through JSON keeps callers
        # from mutating the cached copy.
        return json.loads(json.dumps(self.manifest))


def direction_from_activations(
    positive: np.ndarray,
    negative: np.ndarray,
    *,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Mean-difference direction per layer, unit-normalized.

    positive/negative have shape ``(n_prompts, n_layers, hidden_size)``.
    Returns ``(vectors [n_layers, hidden_size] float32, valid_mask [n_layers],
    stats)``. Layers whose mean difference is degenerate are zeroed and
    marked invalid.
    """
    pos = np.asarray(positive, dtype=np.float64)
    neg = np.asarray(negative, dtype=np.float64)
    if pos.ndim != 3 or neg.ndim != 3:
        raise ValueError("activations must be (n_prompts, n_layers, hidden_size)")
    if pos.shape[0] < 1 or neg.shape[0] < 1:
        raise ValueError("need at least one positive and one negative prompt")
    if pos.shape[1:] != neg.shape[1:]:
        raise ValueError(
            f"activation shape mismatch: positive {pos.shape}, negative {neg.shape}"
        )
    if not np.isfinite(pos).all() or not np.isfinite(neg).all():
        raise ValueError("activations contain non-finite values")

    pos_mean = pos.mean(axis=0)
    neg_mean = neg.mean(axis=0)
    raw = pos_mean - neg_mean
    norms = np.linalg.norm(raw, axis=-1)
    valid = np.isfinite(norms) & (norms > eps)

    vectors = np.zeros_like(raw, dtype=np.float32)
    for layer in np.nonzero(valid)[0]:
        vectors[int(layer)] = (raw[int(layer)] / norms[int(layer)]).astype(np.float32)

    pos_mean_norms = np.linalg.norm(pos_mean, axis=-1)
    neg_mean_norms = np.linalg.norm(neg_mean, axis=-1)
    valid_norms = norms[valid]

    stats: dict[str, Any] = {
        "valid_layers": [int(i) for i in np.nonzero(valid)[0]],
        "zero_layers": [int(i) for i in np.nonzero(~valid)[0]],
        "positive_mean_activation_norm": float(pos_mean_norms.mean()),
        "negative_mean_activation_norm": float(neg_mean_norms.mean()),
        "difference_norm_min": float(valid_norms.min()) if valid_norms.size else None,
        "difference_norm_max": float(valid_norms.max()) if valid_norms.size else None,
        "difference_norm_mean": float(valid_norms.mean()) if valid_norms.size else None,
    }
    return vectors, valid, stats


def split_half_cosine(
    positive: np.ndarray,
    negative: np.ndarray,
    *,
    eps: float = 1e-8,
) -> dict[str, Any] | None:
    """Stability check: cosine between directions built from two halves."""
    pos = np.asarray(positive, dtype=np.float64)
    neg = np.asarray(negative, dtype=np.float64)
    if pos.shape[0] < 2 or neg.shape[0] < 2:
        return None
    v1, valid1, _ = direction_from_activations(pos[::2], neg[::2], eps=eps)
    v2, valid2, _ = direction_from_activations(pos[1::2], neg[1::2], eps=eps)
    both = valid1 & valid2
    if not both.any():
        return {
            "layers": 0,
            "mean_cosine": None,
            "min_cosine": None,
            "max_cosine": None,
        }
    cosines = np.sum(
        v1[both].astype(np.float64) * v2[both].astype(np.float64), axis=-1
    )
    return {
        "layers": int(both.sum()),
        "mean_cosine": float(cosines.mean()),
        "min_cosine": float(cosines.min()),
        "max_cosine": float(cosines.max()),
    }


class VectorStore:
    """One JSON manifest + one NPZ array per named vector."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, VectorRecord] = OrderedDict()
        self._load_existing()

    def _json_path(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def _npz_path(self, name: str) -> Path:
        return self.directory / f"{name}.npz"

    def _load_existing(self) -> None:
        for json_path in sorted(self.directory.glob("*.json")):
            if json_path.stem.endswith(".tmp"):
                continue
            try:
                manifest = json.loads(json_path.read_text())
                name = manifest.get("name", json_path.stem)
                if name != json_path.stem:
                    raise ValueError("manifest name does not match filename")
                validate_vector_name(name)
                npz_path = self._npz_path(name)
                with np.load(npz_path, allow_pickle=False) as data:
                    vectors = np.asarray(data["vectors"], dtype=np.float32)
                if vectors.ndim != 2 or vectors.size == 0:
                    raise ValueError(f"invalid vectors shape {vectors.shape}")
                if not np.isfinite(vectors).all():
                    raise ValueError("vectors contain non-finite values")
                vectors.setflags(write=False)
                self._cache[name] = VectorRecord(name, vectors, manifest)
            except Exception as exc:  # do not let one bad file block startup
                warnings.warn(
                    f"skipping unreadable vector file {json_path}: {exc}",
                    RuntimeWarning,
                )

    def exists(self, name: str) -> bool:
        with self._lock:
            return name in self._cache

    def get(self, name: str) -> VectorRecord:
        with self._lock:
            try:
                return self._cache[name]
            except KeyError:
                raise KeyError(name) from None

    def list_manifests(self) -> list[dict[str, Any]]:
        with self._lock:
            return [record.copy_manifest() for _, record in sorted(self._cache.items())]

    def save(
        self,
        name: str,
        vectors: np.ndarray,
        manifest: dict[str, Any],
        *,
        overwrite: bool = False,
    ) -> VectorRecord:
        name = validate_vector_name(name)
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2 or array.size == 0:
            raise ValueError("vectors must be a non-empty 2D array")
        if not np.isfinite(array).all():
            raise ValueError("vectors contain non-finite values")
        array = np.ascontiguousarray(array, dtype=np.float32)
        array.setflags(write=False)

        meta = dict(manifest)
        meta["format"] = VECTOR_FORMAT
        meta["name"] = name
        meta.setdefault("created_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        meta["num_layers"], meta["hidden_size"] = (int(array.shape[0]), int(array.shape[1]))
        meta["vectors_sha256"] = hashlib.sha256(array.tobytes()).hexdigest()
        meta["files"] = {"vectors": f"{name}.npz", "manifest": f"{name}.json"}

        with self._lock:
            if not overwrite and (self._json_path(name).exists() or self._npz_path(name).exists()):
                raise FileExistsError(name)

            npz_tmp = self.directory / f".{name}.npz.tmp"
            json_tmp = self.directory / f".{name}.json.tmp"
            try:
                with npz_tmp.open("wb") as handle:
                    np.savez(handle, vectors=array)
                json_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
                os.replace(npz_tmp, self._npz_path(name))
                os.replace(json_tmp, self._json_path(name))
            finally:
                for tmp in (npz_tmp, json_tmp):
                    try:
                        tmp.unlink()
                    except FileNotFoundError:
                        pass

            record = VectorRecord(name, array, meta)
            self._cache[name] = record
            return record

    def delete(self, name: str) -> None:
        name = validate_vector_name(name)
        with self._lock:
            if name not in self._cache and not (
                self._json_path(name).exists() or self._npz_path(name).exists()
            ):
                raise KeyError(name)
            for path in (self._json_path(name), self._npz_path(name)):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            self._cache.pop(name, None)
