"""Bundled reference vectors shipped inside the package.

``qwen4_steering_lab/bundled/`` holds curated example vectors that ship with
the repository and the installed package. When ``serve`` starts with a freshly
created vectors directory, every bundled vector that is compatible with the
loaded checkpoint is copied into the user's vector library, so a new install
starts with a working reference vector instead of an empty library.

Seeding never overwrites anything: existing vectors are skipped, and vectors
extracted on a different model configuration (config SHA-256 or shape mismatch)
are left out. Deleting a vector and restarting does not bring it back; copy it
from the bundled directory (or re-extract it) to restore it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator
import warnings

import numpy as np

from .steering import ModelFingerprint
from .vectors import VectorStore, validate_vector_name

BUNDLED_DIR = Path(__file__).resolve().parent / "bundled"


def iter_bundled(
    source_dir: str | Path | None = None,
) -> Iterator[tuple[str, np.ndarray, dict[str, Any]]]:
    """Yield ``(name, vectors, manifest)`` for every readable bundled vector."""
    directory = Path(source_dir) if source_dir is not None else BUNDLED_DIR
    for json_path in sorted(directory.glob("*.json")):
        try:
            manifest = json.loads(json_path.read_text())
            name = validate_vector_name(manifest.get("name", json_path.stem))
            with np.load(json_path.with_suffix(".npz"), allow_pickle=False) as data:
                vectors = np.asarray(data["vectors"], dtype=np.float32)
            if vectors.ndim != 2 or vectors.size == 0:
                raise ValueError(f"invalid bundled vectors shape {vectors.shape}")
            if not np.isfinite(vectors).all():
                raise ValueError("bundled vectors contain non-finite values")
        except Exception as exc:
            warnings.warn(
                f"skipping unreadable bundled vector {json_path.stem}: {exc}",
                RuntimeWarning,
            )
            continue
        yield name, vectors, manifest


def seed_bundled_vectors(
    store: VectorStore,
    fingerprint: ModelFingerprint,
    *,
    source_dir: str | Path | None = None,
) -> list[str]:
    """Copy missing bundled vectors compatible with ``fingerprint`` into ``store``.

    Returns the names that were added. A bundled vector is added only when its
    name is not taken, its saved model config hash equals the loaded model's,
    and its shape matches ``(num_layers, hidden_size)``.
    """
    seeded: list[str] = []
    for name, vectors, manifest in iter_bundled(source_dir):
        if store.exists(name):
            continue
        model = manifest.get("model") or {}
        if model.get("config_sha256") != fingerprint.config_sha256:
            continue
        if tuple(vectors.shape) != (fingerprint.num_layers, fingerprint.hidden_size):
            continue
        try:
            store.save(name, vectors, manifest, overwrite=False)
        except FileExistsError:
            continue
        seeded.append(name)
    return seeded
