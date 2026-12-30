"""Qwen4SteeringLab: oMLX runtime bootstrap and attention-branch model wrapper."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

OMLX_RESOURCES = Path("/Applications/oMLX.app/Contents/Resources")
OMLX_PYTHONHOME = OMLX_RESOURCES / "Python/cpython-3.11"
OMLX_PYTHON = OMLX_PYTHONHOME / "bin/python3"
OMLX_SITE = OMLX_RESOURCES / "Python/framework-mlx-base/lib/python3.11/site-packages"
OMLX_REEXEC_FLAG = "QWEN4_STEERING_LAB_OMLX_REEXEC"
REPO_ROOT = Path(__file__).resolve().parents[1]


def ensure_omlx_runtime() -> None:
    """Re-exec into oMLX's bundled Python, which carries MLX/MLX-VLM/Transformers."""
    if (
        importlib.util.find_spec("omlx") is not None
        and importlib.util.find_spec("mlx_vlm") is not None
    ):
        return
    if os.environ.get(OMLX_REEXEC_FLAG) == "1":
        raise RuntimeError(
            "oMLX runtime is required (omlx + mlx-vlm), but it is not importable "
            "after re-exec"
        )
    if not OMLX_PYTHON.is_file() or not OMLX_SITE.is_dir():
        raise RuntimeError(
            "oMLX runtime not found at /Applications/oMLX.app; this prototype uses "
            "oMLX's bundled MLX/Qwen4 implementation"
        )
    env = os.environ.copy()
    env["PYTHONHOME"] = str(OMLX_PYTHONHOME)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    pythonpath = [str(OMLX_RESOURCES), str(OMLX_SITE), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pythonpath)
    env[OMLX_REEXEC_FLAG] = "1"
    os.execve(
        str(OMLX_PYTHON),
        [str(OMLX_PYTHON), "-m", "qwen4_steering_lab", *sys.argv[1:]],
        env,
    )


def _find_layers(model: Any) -> list:
    for parts in (
        ("language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("language_model", "layers"),
        ("layers",),
    ):
        obj = model
        for part in parts:
            obj = getattr(obj, part, None)
            if obj is None:
                break
        else:
            return list(obj)
    raise RuntimeError(
        "unsupported Qwen4 checkpoint layout: could not locate decoder layers"
    )


def _add_int(values: set[int], value: Any) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        values.add(value)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _add_int(values, item)


class Qwen4Backend:
    """Loaded Qwen4 model with hooks on every attention branch.

    Qwen4 decoder layers have hyper-connection residual streams. The hook
    targets each layer's attention branch output (``linear_attn`` or
    ``self_attn``), before the hyper-connection combine; this matches oMLX's
    branch-steering hook semantics. The backend does no locking itself: the
    engine runs every model call on one dedicated thread.
    """

    def __init__(self, model_path: str | Path, model_id: str | None = None):
        import mlx.core as mx
        import mlx.nn as nn
        from omlx._torch_stub import install as install_torch_stub

        install_torch_stub()
        from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
        from omlx.utils.model_loading import (
            materialize_lazy_state,
            maybe_apply_pre_load_patches,
        )
        import mlx_vlm.utils as vlm_utils
        from transformers import AutoTokenizer

        self._mx = mx
        self.model_path = Path(model_path).expanduser().resolve()
        config_path = self.model_path / "config.json"
        if not config_path.is_file():
            raise RuntimeError(f"not a model directory (no config.json): {self.model_path}")
        config_bytes = config_path.read_bytes()
        config = json.loads(config_bytes)
        raw_model_type = config.get("model_type")
        model_type = str(raw_model_type or "").removesuffix("_text")
        if model_type not in ("qwen4_exp", "qwen4_moe"):
            raise RuntimeError(
                "this server supports qwen4_exp/qwen4_moe MLX checkpoints; "
                f"got model_type={raw_model_type!r}"
            )
        self.config = config
        self.raw_model_type = raw_model_type
        self.config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        self.model_id = model_id or self.model_path.name

        maybe_apply_pre_load_patches(
            str(self.model_path), model_settings=None, for_vlm=True
        )
        with _force_qwen4_exp_sanitize_on_load(self.model_path):
            model = vlm_utils.load_model(
                self.model_path, lazy=True, trust_remote_code=True
            )
        materialize_lazy_state(model)
        self.model = model
        self.language_model = getattr(model, "language_model", model)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), trust_remote_code=True
        )

        self.layers = _find_layers(model)
        self.num_layers = len(self.layers)
        text_config = config.get("text_config")
        if not isinstance(text_config, dict):
            text_config = config
        hidden_size = text_config.get("hidden_size", config.get("hidden_size"))
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise RuntimeError("could not determine hidden_size from config.json")
        self.hidden_size = hidden_size
        context_length = text_config.get(
            "max_position_embeddings", config.get("max_position_embeddings")
        )
        if isinstance(context_length, bool) or not isinstance(context_length, int):
            context_length = None
        self.context_length = (
            int(context_length) if context_length and context_length > 0 else None
        )

        self.eos_token_ids = self._collect_eos_ids(config)
        self.think_open_id = self._optional_token_id("<think>")
        self.think_close_id = self._optional_token_id("<" + "/think>")
        self.generation_defaults = self._read_generation_defaults()

        self._deltas: dict[int, Any] = {}
        self._capture: dict[int, Any] | None = None
        self._wrappers: list[tuple[Any, str, Any, Any]] = []
        self.layer_branches: list[str] = []
        self.branch_counts = {"linear_attn": 0, "self_attn": 0}
        self._install_hooks(nn)

    def _install_hooks(self, nn: Any) -> None:
        backend = self

        class BranchWrapper(nn.Module):
            def __init__(self, core: Any, layer_idx: int, branch_name: str):
                super().__init__()
                self.core = core
                object.__setattr__(self, "_q4_layer_idx", layer_idx)
                object.__setattr__(self, "_q4_branch_name", branch_name)
                object.__setattr__(self, "_q4_backend", backend)

            def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
                idx = object.__getattribute__(self, "_q4_layer_idx")
                owner = object.__getattribute__(self, "_q4_backend")
                out = self.core(x, *args, **kwargs)
                return owner._after_branch(idx, out)

        for idx, layer in enumerate(self.layers):
            branch_name = (
                "linear_attn" if getattr(layer, "is_linear", False) else "self_attn"
            )
            if branch_name not in layer:
                raise RuntimeError(
                    f"layer {idx} is missing expected attention branch {branch_name!r}"
                )
            core = layer[branch_name]
            wrapper = BranchWrapper(core, idx, branch_name)
            setattr(layer, branch_name, wrapper)
            self._wrappers.append((layer, branch_name, wrapper, core))
            self.layer_branches.append(branch_name)
            self.branch_counts[branch_name] += 1

    def _collect_eos_ids(self, config: dict[str, Any]) -> tuple[int, ...]:
        eos: set[int] = set()
        _add_int(eos, getattr(self.tokenizer, "eos_token_id", None))
        _add_int(eos, getattr(self.tokenizer, "eos_token_ids", None))
        _add_int(eos, config.get("eos_token_id"))
        text_config = config.get("text_config")
        if isinstance(text_config, dict):
            _add_int(eos, text_config.get("eos_token_id"))
        gen_path = self.model_path / "generation_config.json"
        if gen_path.is_file():
            try:
                _add_int(eos, json.loads(gen_path.read_text()).get("eos_token_id"))
            except Exception:
                pass
        return tuple(sorted(eos))

    def _read_generation_defaults(self) -> dict[str, float | int]:
        defaults: dict[str, float | int] = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        }
        gen_path = self.model_path / "generation_config.json"
        if not gen_path.is_file():
            return defaults
        try:
            gen = json.loads(gen_path.read_text())
        except Exception:
            return defaults
        for key in ("temperature", "top_p", "repetition_penalty"):
            value = gen.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                defaults[key] = float(value)
        for key in ("top_k",):
            value = gen.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                defaults[key] = value
        for key in ("min_p", "presence_penalty", "frequency_penalty"):
            value = gen.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                defaults[key] = float(value)
        if defaults["temperature"] < 0:
            defaults["temperature"] = 1.0
        if not (0.0 < float(defaults["top_p"]) <= 1.0):
            defaults["top_p"] = 0.95
        if int(defaults["top_k"]) < 0:
            defaults["top_k"] = 20
        return defaults

    @property
    def fingerprint_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "path": str(self.model_path),
            "model_type": self.raw_model_type,
            "config_sha256": self.config_sha256,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "branch": "attention branch output (linear_attn / self_attn)",
            "branch_counts": dict(self.branch_counts),
            "layer_branches": list(self.layer_branches),
        }

    def _after_branch(self, layer_idx: int, out: Any) -> Any:
        mx = self._mx
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        if not hasattr(h, "ndim") or h.ndim < 2:
            raise RuntimeError(
                f"unexpected attention branch output at layer {layer_idx}: "
                f"{getattr(h, 'shape', None)}"
            )
        capture = self._capture
        if capture is not None:
            rows = h.reshape(-1, h.shape[-1])
            capture[layer_idx] = rows[-1].astype(mx.float32)
        delta = self._deltas.get(layer_idx)
        if delta is not None:
            if delta.size != h.shape[-1]:
                raise RuntimeError(
                    f"delta width {delta.size} does not match layer width {h.shape[-1]}"
                )
            shape = (1,) * (h.ndim - 1) + (h.shape[-1],)
            edited = (h.astype(mx.float32) + delta.reshape(shape)).astype(h.dtype)
            out = (edited,) + out[1:] if is_tuple else edited
        return out

    def make_cache(self) -> Any:
        return self.language_model.make_cache()

    def capture(self, ids: list[int]) -> np.ndarray:
        """Unsteered last-token attention-branch activations for all layers."""
        if not ids:
            raise ValueError("capture prompt is empty")
        mx = self._mx
        if self._capture is not None:
            raise RuntimeError("nested capture is not supported")
        capture: dict[int, Any] = {}
        self._capture = capture
        self._deltas = {}
        try:
            cache = self.make_cache()
            out = self.language_model(mx.array([ids]), cache=cache)
            logits = out.logits[0, -1].astype(mx.float32)
            items = sorted(capture.items())
            if len(items) != self.num_layers:
                missing = sorted(set(range(self.num_layers)) - set(capture))
                raise RuntimeError(
                    f"capture recorded {len(items)}/{self.num_layers} layers "
                    f"(missing: {missing[:10]})"
                )
            values = [value for _, value in items]
            mx.eval(logits, *values)
            result = np.stack(
                [np.asarray(value, dtype=np.float32) for value in values], axis=0
            )
            if result.shape != (self.num_layers, self.hidden_size):
                raise RuntimeError(
                    f"captured shape {result.shape} does not match "
                    f"({self.num_layers}, {self.hidden_size})"
                )
            if not np.isfinite(result).all():
                raise RuntimeError("captured activations contain non-finite values")
            return result
        finally:
            self._capture = None

    def forward(
        self,
        ids: list[int],
        cache: Any,
        deltas: dict[int, Any] | None = None,
    ) -> np.ndarray:
        """Run one prefill/decode forward and return last-position float32 logits."""
        if not ids:
            raise ValueError("forward prompt is empty")
        mx = self._mx
        self._deltas = deltas if deltas is not None else {}
        try:
            out = self.language_model(mx.array([ids]), cache=cache)
            logits = out.logits[0, -1].astype(mx.float32)
            mx.eval(logits)
            return np.asarray(logits, dtype=np.float32)
        finally:
            self._deltas = {}

    def encode_raw(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def encode_chat(
        self, messages: list[dict[str, Any]], *, enable_thinking: bool = False
    ) -> list[int]:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(enable_thinking),
        )
        if not isinstance(prompt, str):
            prompt = str(prompt)
        return list(self.tokenizer.encode(prompt, add_special_tokens=False))

    def _optional_token_id(self, token: str) -> int | None:
        try:
            token_id = self.tokenizer.convert_tokens_to_ids(token)
        except Exception:
            return None
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            return None
        # convert_tokens_to_ids returns the unknown-token id when missing.
        try:
            if self.tokenizer.convert_ids_to_tokens(token_id) != token:
                return None
        except Exception:
            return None
        return int(token_id)

    def decode(self, ids: list[int]) -> str:
        try:
            return self.tokenizer.decode(ids, skip_special_tokens=True)
        except TypeError:
            return self.tokenizer.decode(ids)

    def close(self) -> None:
        for layer, branch_name, wrapper, core in self._wrappers:
            try:
                setattr(layer, branch_name, core)
            except Exception:
                pass
        self._wrappers.clear()
        self._deltas = {}
        self._capture = None
        self.language_model = None
        self.model = None
        self.layers = []
