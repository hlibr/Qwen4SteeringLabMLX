from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from qwen4_steering_lab.errors import APIError
from qwen4_steering_lab.settings import (
    DEFAULT_DECODE_TOKENS,
    DEFAULT_HOST,
    DEFAULT_PORT,
    SettingsManager,
    default_settings,
    discover_qwen4_models,
    inspect_model_dir,
)


def make_checkpoint(
    parent: Path,
    name: str,
    *,
    model_type: str = "qwen4_moe",
    num_layers: int = 3,
    hidden_size: int = 4,
    create_config: bool = True,
) -> Path:
    path = parent / name
    path.mkdir(parents=True, exist_ok=True)
    if create_config:
        (path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": model_type,
                    "num_layers": num_layers,
                    "hidden_size": hidden_size,
                }
            )
        )
    return path


class SettingsManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model = make_checkpoint(self.root / "models", "Qwen4-Test")
        self.settings_path = self.root / "config" / "settings.json"

    def tearDown(self):
        self.tmp.cleanup()

    def _manager(self, **kwargs) -> SettingsManager:
        return SettingsManager(self.settings_path, **kwargs)

    def _configure(self, manager: SettingsManager) -> None:
        manager.update({"model": {"path": str(self.model)}})

    def test_defaults_and_persistent_round_trip(self):
        manager = self._manager()
        current = manager.current()
        self.assertEqual(
            current,
            {
                "version": 1,
                "server": {"host": DEFAULT_HOST, "port": DEFAULT_PORT},
                "model": {"path": None, "id": None},
                "vectors_dir": current["vectors_dir"],
                "model_dirs": current["model_dirs"],
                "generation": current["generation"],
                "steering": {
                    "terms": [],
                    "scope": "all",
                    "decode_tokens": DEFAULT_DECODE_TOKENS,
                },
            },
        )
        self.assertEqual(current["generation"]["temperature"], 1.0)
        self.assertEqual(current["generation"]["max_tokens"], 16384)
        self.assertFalse(self.settings_path.exists())

        manager.update(
            {
                "server": {"host": "0.0.0.0", "port": 8123},
                "model": {"path": str(self.model), "id": "qwen4-local"},
                "generation": {
                    "temperature": 0.35,
                    "top_p": 0.8,
                    "top_k": 0,
                    "min_p": 0.05,
                    "repetition_penalty": 1.15,
                    "presence_penalty": 0.25,
                    "frequency_penalty": -0.1,
                    "enable_thinking": True,
                    "max_tokens": 1024,
                },
                "steering": {
                    "terms": [
                        {"vector": "joy", "scale": 2.5, "layers": [1, 2]},
                        {"vector": "pain", "scale": -0.25, "layers": None},
                    ],
                    "scope": "prefill+k",
                    "decode_tokens": 7,
                },
            }
        )
        self.assertTrue(self.settings_path.is_file())
        self.assertFalse(
            self.settings_path.with_name(".settings.json.tmp").exists()
        )
        saved = json.loads(self.settings_path.read_text())
        self.assertEqual(saved["server"], {"host": "0.0.0.0", "port": 8123})
        self.assertEqual(
            saved["model"], {"path": str(self.model.resolve()), "id": "qwen4-local"}
        )
        self.assertEqual(saved["generation"]["temperature"], 0.35)
        self.assertIs(saved["generation"]["top_k"], 0)
        self.assertTrue(saved["generation"]["enable_thinking"])
        self.assertEqual(saved["steering"]["terms"][0]["layers"], [1, 2])
        self.assertEqual(saved["steering"]["decode_tokens"], 7)

        reloaded = self._manager()
        self.assertEqual(reloaded.current(), saved)
        self.assertEqual(reloaded.restart_required(), [])

        # Partial patches preserve untouched fields.
        reloaded.update({"generation": {"temperature": 0.0}})
        self.assertEqual(reloaded.current()["generation"]["temperature"], 0.0)
        self.assertEqual(reloaded.current()["generation"]["max_tokens"], 1024)
        reloaded.update({"steering": {"scope": "prefill"}})
        self.assertEqual(reloaded.current()["steering"]["scope"], "prefill")
        self.assertEqual(len(reloaded.current()["steering"]["terms"]), 2)

        second = self._manager()
        self.assertEqual(second.current()["generation"]["temperature"], 0.0)
        self.assertEqual(second.current()["steering"]["scope"], "prefill")

    def test_restart_required_tracks_non_live_fields(self):
        manager = self._manager()
        self._configure(manager)
        manager.mark_active()
        self.assertEqual(manager.restart_required(), [])

        manager.update({"generation": {"temperature": 0.5}})
        manager.update({"steering": {"scope": "prefill"}})
        manager.update({"model_dirs": [str(self.root)]})
        self.assertEqual(manager.restart_required(), [])

        manager.update({"server": {"port": 9001}})
        self.assertEqual(manager.restart_required(), ["server.port"])
        manager.update({"server": {"port": DEFAULT_PORT}})
        self.assertEqual(manager.restart_required(), [])

        manager.update({"server": {"host": "localhost"}})
        self.assertEqual(manager.restart_required(), ["server.host"])
        manager.update({"server": {"host": DEFAULT_HOST}})
        self.assertEqual(manager.restart_required(), [])

        manager.update({"model": {"id": "alias"}})
        self.assertEqual(manager.restart_required(), ["model.id"])
        manager.update({"model": {"id": None}})
        self.assertEqual(manager.restart_required(), [])

        manager.update({"vectors_dir": str(self.root / "other-vectors")})
        self.assertEqual(manager.restart_required(), ["vectors_dir"])
        manager.update({"vectors_dir": manager.active()["vectors_dir"]})
        self.assertEqual(manager.restart_required(), [])

        other = make_checkpoint(self.root / "models", "Qwen4-Other")
        manager.update({"model": {"path": str(other)}})
        self.assertEqual(manager.restart_required(), ["model.path"])

    def test_validation_failures_leave_saved_settings_unchanged(self):
        manager = self._manager()
        self._configure(manager)
        before = self.settings_path.read_text()

        bad_patches = [
            {"unknown": 1},
            {"server": {"host": ""}},
            {"server": {"host": "bad host"}},
            {"server": {"host": "http://localhost"}},
            {"server": {"host": 123}},
            {"server": {"port": 0}},
            {"server": {"port": 65536}},
            {"server": {"port": True}},
            {"server": {"port": "8000"}},
            {"server": {"extra": 1}},
            {"model": {"path": str(self.root / "missing")}},
            {"model": {"path": str(self.model), "id": "bad id"}},
            {"model": {"id": 123}},
            {"model": {"extra": 1}},
            {"model_dirs": "not-a-list"},
            {"model_dirs": [""]},
            {"vectors_dir": 42},
            {"generation": {"unknown": 1}},
            {"generation": {"temperature": -0.1}},
            {"generation": {"temperature": True}},
            {"generation": {"top_p": 0}},
            {"generation": {"top_p": 1.01}},
            {"generation": {"top_k": -1}},
            {"generation": {"top_k": 1.5}},
            {"generation": {"min_p": -0.01}},
            {"generation": {"min_p": 1.01}},
            {"generation": {"repetition_penalty": 0}},
            {"generation": {"presence_penalty": float("inf")}},
            {"generation": {"enable_thinking": "yes"}},
            {"generation": {"max_tokens": 0}},
            {"generation": {"max_tokens": -5}},
            {"generation": {"max_tokens": 1.5}},
            {"steering": {"terms": "nope"}},
            {"steering": {"terms": [{"vector": "bad name", "scale": 1}]}},
            {"steering": {"terms": [{"vector": "joy", "scale": 101}]}},
            {"steering": {"terms": [{"vector": "joy", "scale": True}]}},
            {"steering": {"terms": [{"vector": "joy", "scale": 1, "layers": []}]}},
            {
                "steering": {
                    "terms": [{"vector": "joy", "scale": 1, "layers": [1, 1]}]
                }
            },
            {
                "steering": {
                    "terms": [{"vector": "joy", "scale": 1, "layers": [-1]}]
                }
            },
            {
                "steering": {
                    "terms": [{"vector": "joy", "scale": 1, "layers": [4096]}]
                }
            },
            {
                "steering": {
                    "terms": [
                        {"vector": "joy", "scale": 1, "extra": "x"},
                    ]
                }
            },
            {"steering": {"scope": "decode"}},
            {"steering": {"decode_tokens": 0}},
            {"steering": {"decode_tokens": 4097}},
            {"steering": {"decode_tokens": True}},
            {"steering": {"extra": 1}},
            {
                "steering": {
                    "terms": [{"vector": "v", "scale": 1}] * 33,
                }
            },
        ]
        for patch in bad_patches:
            with self.subTest(patch=patch):
                with self.assertRaises(APIError):
                    manager.update(patch)
                self.assertEqual(self.settings_path.read_text(), before)

        # A valid patch still succeeds after all of those failures.
        manager.update({"server": {"port": 8091}})
        self.assertEqual(manager.current()["server"]["port"], 8091)

    def test_max_tokens_limit_validation_and_persisted_value(self):
        manager = self._manager(max_tokens_limit=256)
        self._configure(manager)
        manager.update({"generation": {"max_tokens": 256}})
        self.assertEqual(manager.current()["generation"]["max_tokens"], 256)
        with self.assertRaises(APIError):
            manager.update({"generation": {"max_tokens": 257}})

        smaller = SettingsManager(self.settings_path, max_tokens_limit=128)
        with self.assertRaises(APIError):
            smaller.validate_current()

    def test_no_max_tokens_limit_by_default_accepts_large_values(self):
        manager = self._manager()
        self.assertIsNone(manager.max_tokens_limit)
        self.assertEqual(
            manager.current()["generation"]["max_tokens"],
            16384,
        )
        self._configure(manager)
        manager.update({"generation": {"max_tokens": 10_000_000}})
        self.assertEqual(manager.current()["generation"]["max_tokens"], 10_000_000)

    def test_configured_limit_lowers_the_default(self):
        manager = self._manager(max_tokens_limit=256)
        self.assertEqual(
            manager.current()["generation"]["max_tokens"],
            256,
        )

    def test_corrupt_or_non_object_file_fails_clearly(self):
        self.settings_path.parent.mkdir(parents=True)
        self.settings_path.write_text("{not json")
        with self.assertRaisesRegex(RuntimeError, "failed to read settings file"):
            self._manager()
        self.settings_path.write_text("[]")
        with self.assertRaisesRegex(RuntimeError, "JSON object"):
            self._manager()

    def test_partial_legacy_file_gets_new_defaults(self):
        self.settings_path.parent.mkdir(parents=True)
        self.settings_path.write_text(
            json.dumps(
                {
                    "server": {"port": 8123},
                    "model": {"path": str(self.model)},
                }
            )
        )
        manager = self._manager()
        current = manager.current()
        self.assertEqual(current["server"], {"host": "127.0.0.1", "port": 8123})
        self.assertEqual(current["generation"], default_settings()["generation"])
        self.assertEqual(current["steering"], default_settings()["steering"])


class ModelDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_inspect_model_dir(self):
        moe = make_checkpoint(
            self.root, "Qwen4-MoE", model_type="qwen4_moe", num_layers=40, hidden_size=2048
        )
        exp = make_checkpoint(
            self.root, "Qwen4-Exp", model_type="qwen4_exp_text", num_layers=10, hidden_size=64
        )
        invalid = make_checkpoint(self.root, "Llama", model_type="llama")
        missing_config = make_checkpoint(
            self.root, "NoConfig", create_config=False
        )
        record = inspect_model_dir(moe)
        assert record is not None
        self.assertEqual(record["path"], str(moe.resolve()))
        self.assertEqual(record["model_id"], "Qwen4-MoE")
        self.assertEqual(record["model_type"], "qwen4_moe")
        self.assertEqual(record["num_layers"], 40)
        self.assertEqual(record["hidden_size"], 2048)
        record = inspect_model_dir(exp)
        assert record is not None
        self.assertEqual(record["model_type"], "qwen4_exp_text")
        self.assertIsNone(inspect_model_dir(invalid))
        self.assertIsNone(inspect_model_dir(missing_config))
        self.assertIsNone(inspect_model_dir(self.root / "missing"))

    def test_discovery_nested_dedup_and_extra_paths(self):
        root = self.root / "models"
        root.mkdir()
        first = make_checkpoint(root / "org-a", "Qwen4-B", model_type="qwen4_exp")
        second = make_checkpoint(root / "org-b", "Qwen4-A", model_type="qwen4_moe")
        make_checkpoint(root / "org-c", "NotQwen", model_type="llama")
        outside = make_checkpoint(self.root / "outside", "Qwen4-External")
        # A nested directory under a checkpoint is treated as a leaf.
        nested_invalid = make_checkpoint(first / "nested", "Ignored")
        assert nested_invalid.is_dir()

        found = discover_qwen4_models(
            [str(root), str(root)], extra_paths=[str(outside), None, str(outside)]
        )
        self.assertEqual(
            [item["model_id"] for item in found],
            ["Qwen4-A", "Qwen4-B", "Qwen4-External"],
        )
        self.assertEqual(
            {item["path"] for item in found},
            {str(first.resolve()), str(second.resolve()), str(outside.resolve())},
        )

        # Extra paths are still included when the search root is missing.
        found = discover_qwen4_models(
            [str(self.root / "absent")], extra_paths=[str(outside)]
        )
        self.assertEqual([item["path"] for item in found], [str(outside.resolve())])

        # max_depth limits traversal below the root.
        shallow = discover_qwen4_models([str(root)], max_depth=0)
        self.assertEqual(shallow, [])


if __name__ == "__main__":
    unittest.main()
