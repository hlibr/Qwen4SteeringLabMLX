from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np

from qwen4_steering_lab.bundled import (
    BUNDLED_DIR,
    iter_bundled,
    seed_bundled_vectors,
)
from qwen4_steering_lab.steering import ModelFingerprint
from qwen4_steering_lab.vectors import VectorStore


def make_bundled(
    directory: Path,
    name: str = "tiny",
    *,
    config_sha256: str = "sha-test",
    shape: tuple[int, int] = (2, 4),
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=shape).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    manifest = {
        "name": name,
        "description": "unit-test bundled vector",
        "model": {"config_sha256": config_sha256, "model_type": "qwen4_moe"},
        "extraction": {"format": "raw"},
        "stats": {"valid_layers": list(range(shape[0])), "zero_layers": []},
    }
    np.savez(directory / f"{name}.npz", vectors=vectors)
    (directory / f"{name}.json").write_text(json.dumps(manifest))


def fingerprint(
    *, config_sha256: str = "sha-test", num_layers: int = 2, hidden_size: int = 4
) -> ModelFingerprint:
    return ModelFingerprint(
        num_layers=num_layers,
        hidden_size=hidden_size,
        config_sha256=config_sha256,
        model_type="qwen4_moe",
    )


class SeedBundledVectorsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.bundled = self.root / "bundled"
        self.library = self.root / "library"
        make_bundled(self.bundled)

    def tearDown(self):
        self.tmp.cleanup()

    def test_seeds_compatible_vector_into_new_library(self):
        store = VectorStore(self.library)
        seeded = seed_bundled_vectors(store, fingerprint(), source_dir=self.bundled)
        self.assertEqual(seeded, ["tiny"])
        record = store.get("tiny")
        self.assertEqual(record.vectors.shape, (2, 4))
        self.assertTrue((self.library / "tiny.npz").is_file())
        self.assertTrue((self.library / "tiny.json").is_file())
        self.assertEqual(record.manifest["extraction"]["format"], "raw")

    def test_seeding_is_idempotent_and_never_overwrites(self):
        store = VectorStore(self.library)
        self.assertEqual(
            seed_bundled_vectors(store, fingerprint(), source_dir=self.bundled),
            ["tiny"],
        )
        store.get("tiny").vectors  # exists
        self.assertEqual(
            seed_bundled_vectors(store, fingerprint(), source_dir=self.bundled),
            [],
        )

    def test_skips_vectors_from_a_different_model_config(self):
        make_bundled(self.bundled, "other-model", config_sha256="sha-other")
        store = VectorStore(self.library)
        seeded = seed_bundled_vectors(store, fingerprint(), source_dir=self.bundled)
        self.assertEqual(seeded, ["tiny"])
        self.assertFalse(store.exists("other-model"))

    def test_skips_vectors_with_a_different_shape(self):
        make_bundled(self.bundled, "other-shape", shape=(3, 4))
        store = VectorStore(self.library)
        seeded = seed_bundled_vectors(store, fingerprint(), source_dir=self.bundled)
        self.assertEqual(seeded, ["tiny"])
        self.assertFalse(store.exists("other-shape"))

    def test_skips_unreadable_bundled_entries(self):
        (self.bundled / "broken.json").write_text("{not json")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            names = [name for name, _, _ in iter_bundled(self.bundled)]
        self.assertEqual(names, ["tiny"])
        self.assertTrue(
            any("broken" in str(item.message) for item in caught if issubclass(item.category, RuntimeWarning))
        )

    def test_shipped_reference_vector_is_loadable(self):
        self.assertTrue((BUNDLED_DIR / "pain.npz").is_file())
        self.assertTrue((BUNDLED_DIR / "pain.json").is_file())
        entries = {name: (vectors, manifest) for name, vectors, manifest in iter_bundled()}
        self.assertIn("pain", entries)
        vectors, manifest = entries["pain"]
        self.assertEqual(manifest["name"], "pain")
        self.assertEqual(tuple(vectors.shape), (manifest["num_layers"], manifest["hidden_size"]))
        self.assertEqual(manifest["num_layers"], 40)
        self.assertEqual(manifest["hidden_size"], 2048)
        self.assertTrue(np.isfinite(vectors).all())
        self.assertEqual(manifest["extraction"]["format"], "raw")
        self.assertEqual(len(manifest["stats"]["valid_layers"]), 40)


if __name__ == "__main__":
    unittest.main()
