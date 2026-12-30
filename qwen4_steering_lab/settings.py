"""Persistent server, model, and generation settings for Qwen4SteeringLab."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any

from .errors import APIError
from .vectors import validate_vector_name

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MAX_TOKENS = 16384
DEFAULT_SCOPE = "all"
DEFAULT_DECODE_TOKENS = 32
SUPPORTED_MODEL_TYPES = ("qwen4_exp", "qwen4_moe")
GENERATION_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "enable_thinking",
    "max_tokens",
)
STEERING_FIELDS = ("terms", "scope", "decode_tokens")
STEERING_SCOPES = ("all", "prefill", "prefill+k")
MAX_STEERING_TERMS = 32
MAX_ABS_STEERING_SCALE = 100.0
MAX_STEERING_DECODE_TOKENS = 4096
MAX_STEERING_LAYER = 4095
HOST_RE = re.compile(r"^[A-Za-z0-9._:\[\]-]+$")
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def default_settings_path() -> Path:
    return Path.home() / ".qwen4steeringlab" / "settings.json"


def default_vectors_dir() -> str:
    return str(Path.home() / ".qwen4steeringlab" / "vectors")


def default_model_dirs() -> list[str]:
    return [str(Path.home() / ".lmstudio" / "models")]


def default_generation(max_tokens_limit: int | None = None) -> dict[str, Any]:
    limit = (
        max(1, int(max_tokens_limit)) if max_tokens_limit is not None else None
    )
    return {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "enable_thinking": False,
        "max_tokens": (
            min(DEFAULT_MAX_TOKENS, limit) if limit is not None else DEFAULT_MAX_TOKENS
        ),
    }


def default_steering() -> dict[str, Any]:
    return {
        "terms": [],
        "scope": DEFAULT_SCOPE,
        "decode_tokens": DEFAULT_DECODE_TOKENS,
    }


def default_settings(max_tokens_limit: int | None = None) -> dict[str, Any]:
    return {
        "version": 1,
        "server": {"host": DEFAULT_HOST, "port": DEFAULT_PORT},
        "model": {"path": None, "id": None},
        "vectors_dir": default_vectors_dir(),
        "model_dirs": default_model_dirs(),
        "generation": default_generation(max_tokens_limit),
        "steering": default_steering(),
    }


def _expand_path(value: str) -> str:
    return str(Path(value).expanduser().resolve(strict=False))


def inspect_model_dir(path: str | Path) -> dict[str, Any] | None:
    """Return metadata if path is a compatible Qwen4 MLX checkpoint, else None."""
    try:
        resolved = Path(path).expanduser().resolve(strict=False)
    except OSError:
        return None
    if not resolved.is_dir():
        return None
    config_path = resolved / "config.json"
    if not config_path.is_file():
        return None
    try:
        config = json.loads(config_path.read_text())
    except Exception:
        return None
    if not isinstance(config, dict):
        return None
    raw_type = config.get("model_type")
    normalized = str(raw_type or "").removesuffix("_text")
    if normalized not in SUPPORTED_MODEL_TYPES:
        return None
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = config
    num_layers = text_config.get(
        "num_hidden_layers",
        text_config.get(
            "num_layers",
            config.get("num_hidden_layers", config.get("num_layers")),
        ),
    )
    hidden_size = text_config.get("hidden_size", config.get("hidden_size"))
    return {
        "path": str(resolved),
        "model_id": resolved.name,
        "model_type": raw_type,
        "num_layers": num_layers if isinstance(num_layers, int) else None,
        "hidden_size": hidden_size if isinstance(hidden_size, int) else None,
    }


def discover_qwen4_models(
    roots: list[str] | tuple[str, ...],
    *,
    extra_paths: list[str | None] | tuple[str | None, ...] = (),
    max_depth: int = 5,
) -> list[dict[str, Any]]:
    """Find compatible Qwen4 MLX model directories under search roots."""
    found: dict[str, dict[str, Any]] = {}

    for extra in extra_paths:
        if not extra:
            continue
        record = inspect_model_dir(extra)
        if record is not None:
            found[record["path"]] = record

    for root_value in roots:
        if not isinstance(root_value, str) or not root_value.strip():
            continue
        try:
            root = Path(root_value).expanduser().resolve(strict=False)
        except OSError:
            continue
        if not root.is_dir():
            continue
        stack: list[tuple[Path, int]] = [(root, 0)]
        while stack:
            directory, depth = stack.pop()
            record = inspect_model_dir(directory)
            if record is not None:
                found[record["path"]] = record
                # A checkpoint directory is a leaf for discovery purposes.
                continue
            if depth >= max_depth:
                continue
            try:
                children = sorted(directory.iterdir(), key=lambda item: item.name)
            except OSError:
                continue
            for child in reversed(children):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                stack.append((child, depth + 1))

    return sorted(
        found.values(),
        key=lambda item: (item["model_id"].lower(), item["path"].lower()),
    )


def _reject_bool(value: Any, param: str) -> None:
    if isinstance(value, bool):
        raise APIError(f"{param} must not be a boolean", param=param)


def _number(value: Any, param: str) -> float:
    _reject_bool(value, param)
    if not isinstance(value, (int, float)):
        raise APIError(f"{param} must be a number", param=param)
    number = float(value)
    if not math.isfinite(number):
        raise APIError(f"{param} must be finite", param=param)
    return number


def _integer(value: Any, param: str) -> int:
    _reject_bool(value, param)
    if not isinstance(value, int):
        raise APIError(f"{param} must be an integer", param=param)
    return value


def _validate_host(value: Any) -> str:
    if not isinstance(value, str):
        raise APIError("server.host must be a string", param="server.host")
    host = value.strip()
    if not host or not HOST_RE.fullmatch(host):
        raise APIError(
            "server.host must be a hostname/IP address without spaces or slashes",
            param="server.host",
        )
    return host


def _validate_port(value: Any) -> int:
    port = _integer(value, "server.port")
    if not (1 <= port <= 65535):
        raise APIError("server.port must satisfy 1 <= port <= 65535", param="server.port")
    return port


def _validate_model_id(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise APIError("model.id must be a string or null", param="model.id")
    text = value.strip()
    if not text:
        return None
    if not MODEL_ID_RE.fullmatch(text):
        raise APIError(
            "model.id must start with a letter/digit and contain only letters, "
            "digits, '.', '_', or '-' (max 128 characters)",
            param="model.id",
        )
    return text


def _validate_model_path(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise APIError("model.path must be a non-empty directory path", param="model.path")
    path = _expand_path(value.strip())
    record = inspect_model_dir(path)
    if record is None:
        raise APIError(
            "model.path is not a compatible Qwen4 MLX checkpoint "
            "(needs config.json with model_type qwen4_exp or qwen4_moe): "
            f"{path}",
            param="model.path",
        )
    return record["path"]


def _validate_vectors_dir(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise APIError("vectors_dir must be a non-empty directory path", param="vectors_dir")
    path = Path(value.strip()).expanduser().resolve(strict=False)
    if path.exists() and not path.is_dir():
        raise APIError("vectors_dir exists but is not a directory", param="vectors_dir")
    return str(path)


def _validate_model_dirs(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise APIError("model_dirs must be a list of directory paths", param="model_dirs")
    result: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise APIError(
                f"model_dirs[{index}] must be a non-empty path string",
                param="model_dirs",
            )
        path = _expand_path(item.strip())
        if path not in seen:
            seen.add(path)
            result.append(path)
    return result


def _validate_generation(
    value: Any, max_tokens_limit: int | None
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise APIError("generation must be an object", param="generation")
    unknown = sorted(set(value) - set(GENERATION_FIELDS))
    if unknown:
        raise APIError(
            f"unknown generation field(s): {', '.join(unknown)}",
            param=f"generation.{unknown[0]}",
        )
    missing = [field for field in GENERATION_FIELDS if field not in value]
    if missing:
        raise APIError(
            f"missing generation field(s): {', '.join(missing)}",
            param=f"generation.{missing[0]}",
        )

    temperature = _number(value["temperature"], "generation.temperature")
    if temperature < 0:
        raise APIError("temperature must be >= 0", param="generation.temperature")
    top_p = _number(value["top_p"], "generation.top_p")
    if not (0.0 < top_p <= 1.0):
        raise APIError("top_p must satisfy 0 < top_p <= 1", param="generation.top_p")
    top_k = _integer(value["top_k"], "generation.top_k")
    if top_k < 0:
        raise APIError("top_k must be >= 0", param="generation.top_k")
    min_p = _number(value["min_p"], "generation.min_p")
    if not (0.0 <= min_p <= 1.0):
        raise APIError("min_p must satisfy 0 <= min_p <= 1", param="generation.min_p")
    repetition_penalty = _number(
        value["repetition_penalty"], "generation.repetition_penalty"
    )
    if repetition_penalty <= 0:
        raise APIError(
            "repetition_penalty must be > 0", param="generation.repetition_penalty"
        )
    presence_penalty = _number(
        value["presence_penalty"], "generation.presence_penalty"
    )
    frequency_penalty = _number(
        value["frequency_penalty"], "generation.frequency_penalty"
    )
    enable_thinking = value["enable_thinking"]
    if not isinstance(enable_thinking, bool):
        raise APIError(
            "enable_thinking must be a boolean", param="generation.enable_thinking"
        )
    max_tokens = _integer(value["max_tokens"], "generation.max_tokens")
    if max_tokens_limit is not None:
        if not (1 <= max_tokens <= max_tokens_limit):
            raise APIError(
                f"max_tokens must satisfy 1 <= max_tokens <= {max_tokens_limit}",
                param="generation.max_tokens",
            )
    elif max_tokens < 1:
        raise APIError(
            "max_tokens must be >= 1 (no max_tokens limit is configured; "
            "generation is bounded by the model's context window)",
            param="generation.max_tokens",
        )
    return {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "repetition_penalty": repetition_penalty,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "enable_thinking": enable_thinking,
        "max_tokens": max_tokens,
    }


def _validate_steering_layers(value: Any, param: str) -> list[int] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise APIError(f"{param} must be a list of layer indices or null", param=param)
    if not value:
        raise APIError(
            f"{param} must be non-empty (use null for all layers)", param=param
        )
    layers: list[int] = []
    seen: set[int] = set()
    for index, item in enumerate(value):
        _reject_bool(item, f"{param}[{index}]")
        if not isinstance(item, int):
            raise APIError(f"{param}[{index}] must be an integer", param=param)
        if not (0 <= item <= MAX_STEERING_LAYER):
            raise APIError(
                f"{param}[{index}] must satisfy 0 <= layer <= {MAX_STEERING_LAYER}",
                param=param,
            )
        if item in seen:
            raise APIError(f"{param} contains duplicate layer {item}", param=param)
        seen.add(item)
        layers.append(item)
    return layers


def _validate_steering(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise APIError("steering must be an object", param="steering")
    unknown = sorted(set(value) - set(STEERING_FIELDS))
    if unknown:
        raise APIError(
            f"unknown steering field(s): {', '.join(unknown)}",
            param=f"steering.{unknown[0]}",
        )
    raw_terms = value.get("terms", [])
    if not isinstance(raw_terms, list):
        raise APIError("steering.terms must be a list", param="steering.terms")
    if len(raw_terms) > MAX_STEERING_TERMS:
        raise APIError(
            f"steering.terms supports at most {MAX_STEERING_TERMS} terms",
            param="steering.terms",
        )
    terms: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_terms):
        prefix = f"steering.terms[{index}]"
        if not isinstance(raw, dict):
            raise APIError(f"{prefix} must be an object", param=prefix)
        unknown_term = sorted(set(raw) - {"vector", "scale", "layers"})
        if unknown_term:
            raise APIError(
                f"{prefix} has unknown key(s): {', '.join(unknown_term)}",
                param=prefix,
            )
        raw_name = raw.get("vector")
        if not isinstance(raw_name, str):
            raise APIError(f"{prefix}.vector must be a string", param=f"{prefix}.vector")
        try:
            vector_name = validate_vector_name(raw_name, param=f"{prefix}.vector")
        except APIError as exc:
            raise APIError(exc.message, param=f"{prefix}.vector") from None
        raw_scale = raw.get("scale", 1.0)
        if raw_scale is None:
            raw_scale = 1.0
        scale = _number(raw_scale, f"{prefix}.scale")
        if abs(scale) > MAX_ABS_STEERING_SCALE:
            raise APIError(
                f"{prefix}.scale must satisfy abs(scale) <= {MAX_ABS_STEERING_SCALE}",
                param=f"{prefix}.scale",
            )
        layers = _validate_steering_layers(raw.get("layers"), f"{prefix}.layers")
        terms.append({"vector": vector_name, "scale": scale, "layers": layers})

    scope = value.get("scope", DEFAULT_SCOPE)
    if not isinstance(scope, str) or scope not in STEERING_SCOPES:
        raise APIError(
            f"steering.scope must be one of {list(STEERING_SCOPES)}",
            param="steering.scope",
        )
    decode_tokens = _integer(
        value.get("decode_tokens", DEFAULT_DECODE_TOKENS),
        "steering.decode_tokens",
    )
    if not (1 <= decode_tokens <= MAX_STEERING_DECODE_TOKENS):
        raise APIError(
            "steering.decode_tokens must satisfy "
            f"1 <= value <= {MAX_STEERING_DECODE_TOKENS}",
            param="steering.decode_tokens",
        )
    return {"terms": terms, "scope": scope, "decode_tokens": decode_tokens}


def _merge_defaults(defaults: dict[str, Any], loaded: Any) -> dict[str, Any]:
    merged = copy.deepcopy(defaults)
    if not isinstance(loaded, dict):
        return merged
    for key, value in loaded.items():
        if key not in merged:
            continue
        if key == "version":
            continue
        if isinstance(merged[key], dict):
            if isinstance(value, dict):
                merged[key] = _merge_defaults(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _merge_patch_section(
    patch_value: Any, section_name: str, allowed_keys: set[str]
) -> dict[str, Any]:
    if not isinstance(patch_value, dict):
        raise APIError(f"{section_name} must be an object", param=section_name)
    unknown = sorted(set(patch_value) - allowed_keys)
    if unknown:
        raise APIError(
            f"unknown {section_name} field(s): {', '.join(unknown)}",
            param=f"{section_name}.{unknown[0]}",
        )
    return patch_value


class SettingsManager:
    """Load, validate, persist, and compare settings with the active server config."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_tokens_limit: int | None = None,
    ):
        self.path = Path(path).expanduser() if path else default_settings_path()
        self.max_tokens_limit = (
            None if max_tokens_limit is None else int(max_tokens_limit)
        )
        self._lock = threading.RLock()
        self._defaults = default_settings(self.max_tokens_limit)
        self._settings = self._load()
        self._active = copy.deepcopy(self._settings)

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return copy.deepcopy(self._defaults)
        try:
            loaded = json.loads(self.path.read_text())
        except Exception as exc:
            raise RuntimeError(f"failed to read settings file {self.path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise RuntimeError(f"settings file {self.path} must contain a JSON object")
        merged = _merge_defaults(self._defaults, loaded)
        # Light normalization of path-like fields; full validation happens on
        # update/startup so a stale model path does not prevent opening the file.
        try:
            if isinstance(merged.get("vectors_dir"), str) and merged["vectors_dir"].strip():
                merged["vectors_dir"] = _expand_path(merged["vectors_dir"])
            if isinstance(merged.get("model"), dict):
                path_value = merged["model"].get("path")
                if isinstance(path_value, str) and path_value.strip():
                    merged["model"]["path"] = _expand_path(path_value)
            if isinstance(merged.get("model_dirs"), list):
                merged["model_dirs"] = [
                    _expand_path(item) if isinstance(item, str) and item.strip() else item
                    for item in merged["model_dirs"]
                ]
        except OSError:
            pass
        return merged

    def _validate_candidate(
        self, candidate: dict[str, Any], *, require_model: bool = True
    ) -> dict[str, Any]:
        merged = _merge_defaults(self._defaults, candidate)
        server = merged.get("server")
        if not isinstance(server, dict):
            raise APIError("server must be an object", param="server")
        host = _validate_host(server.get("host"))
        port = _validate_port(server.get("port"))

        model = merged.get("model")
        if not isinstance(model, dict):
            raise APIError("model must be an object", param="model")
        raw_model_path = model.get("path")
        if raw_model_path is None or (
            isinstance(raw_model_path, str) and not raw_model_path.strip()
        ):
            if require_model:
                raise APIError(
                    "model.path is required; choose a Qwen4 model directory",
                    param="model.path",
                )
            model_path = None
        else:
            model_path = _validate_model_path(raw_model_path)
        model_id = _validate_model_id(model.get("id"))

        vectors_dir = _validate_vectors_dir(merged.get("vectors_dir"))
        model_dirs = _validate_model_dirs(merged.get("model_dirs"))
        generation = _validate_generation(
            merged.get("generation"), self.max_tokens_limit
        )
        steering = _validate_steering(merged.get("steering"))
        return {
            "version": 1,
            "server": {"host": host, "port": port},
            "model": {"path": model_path, "id": model_id},
            "vectors_dir": vectors_dir,
            "model_dirs": model_dirs,
            "generation": generation,
            "steering": steering,
        }

    def _write(self, settings: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        try:
            tmp.write_text(
                json.dumps(settings, indent=2, ensure_ascii=False) + "\n"
            )
            os.replace(tmp, self.path)
        finally:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass

    def current(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._settings)

    def active(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._active)

    def mark_active(self) -> None:
        with self._lock:
            self._active = copy.deepcopy(self._settings)

    def validate_current(self, *, require_model: bool = True) -> dict[str, Any]:
        with self._lock:
            return self._validate_candidate(
                self._settings, require_model=require_model
            )

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise APIError("settings patch must be a JSON object", param="body")
        allowed_top = {
            "server",
            "model",
            "vectors_dir",
            "model_dirs",
            "generation",
            "steering",
        }
        unknown_top = sorted(set(patch) - allowed_top)
        if unknown_top:
            raise APIError(
                f"unknown settings field(s): {', '.join(unknown_top)}",
                param=unknown_top[0],
            )
        with self._lock:
            candidate = copy.deepcopy(self._settings)
            if "server" in patch:
                section = _merge_patch_section(
                    patch["server"], "server", {"host", "port"}
                )
                candidate["server"].update(copy.deepcopy(section))
            if "model" in patch:
                section = _merge_patch_section(
                    patch["model"], "model", {"path", "id"}
                )
                old_path = candidate["model"].get("path")
                candidate["model"].update(copy.deepcopy(section))
                if "id" not in section and candidate["model"].get("path") != old_path:
                    candidate["model"]["id"] = None
            if "vectors_dir" in patch:
                candidate["vectors_dir"] = patch["vectors_dir"]
            if "model_dirs" in patch:
                candidate["model_dirs"] = patch["model_dirs"]
            if "generation" in patch:
                section = _merge_patch_section(
                    patch["generation"], "generation", set(GENERATION_FIELDS)
                )
                candidate["generation"].update(copy.deepcopy(section))
            if "steering" in patch:
                section = _merge_patch_section(
                    patch["steering"], "steering", set(STEERING_FIELDS)
                )
                candidate["steering"].update(copy.deepcopy(section))
            validated = self._validate_candidate(candidate, require_model=True)
            self._write(validated)
            self._settings = validated
            return copy.deepcopy(validated)

    def restart_required(self) -> list[str]:
        fields = (
            ("server.host", ("server", "host")),
            ("server.port", ("server", "port")),
            ("model.path", ("model", "path")),
            ("model.id", ("model", "id")),
            ("vectors_dir", ("vectors_dir",)),
        )
        changed: list[str] = []
        with self._lock:
            for label, path in fields:
                current_value: Any = self._settings
                active_value: Any = self._active
                for key in path:
                    current_value = current_value.get(key) if isinstance(current_value, dict) else None
                    active_value = active_value.get(key) if isinstance(active_value, dict) else None
                if current_value != active_value:
                    changed.append(label)
        return changed
