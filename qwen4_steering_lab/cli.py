"""Command line entry point for Qwen4SteeringLab."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import uuid
from urllib.parse import quote
import urllib.error
import urllib.request


def _read_sentence_file(path: str) -> list[str]:
    lines = Path(path).expanduser().read_text().splitlines()
    return [
        line.strip()
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _http_json(
    server: str, method: str, path: str, payload: dict[str, Any] | None = None
) -> Any:
    url = server.rstrip("/") + path
    data = None
    headers = {"Authorization": "Bearer local"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            body = response.read().decode("utf-8")
            return json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
            print(json.dumps(parsed, indent=2, ensure_ascii=False), file=sys.stderr)
        except Exception:
            print(body or f"HTTP {exc.code}", file=sys.stderr)
        raise SystemExit(1)
    except urllib.error.URLError as exc:
        print(f"request failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


def _cmd_serve(args: argparse.Namespace) -> int:
    from .runtime import REPO_ROOT, ensure_omlx_runtime

    ensure_omlx_runtime()
    import uvicorn

    from .control import ServerControl
    from .engine import Engine
    from .errors import APIError
    from .server import create_app
    from .settings import SettingsManager, discover_qwen4_models

    if args.max_tokens_limit is not None and args.max_tokens_limit < 1:
        print("--max-tokens-limit must be >= 1", file=sys.stderr)
        return 2
    if args.max_tokens is not None:
        if args.max_tokens < 1:
            print("--max-tokens must be >= 1", file=sys.stderr)
            return 2
        if (
            args.max_tokens_limit is not None
            and args.max_tokens > args.max_tokens_limit
        ):
            print(
                "--max-tokens must be <= "
                f"{args.max_tokens_limit} (--max-tokens-limit)",
                file=sys.stderr,
            )
            return 2

    settings_path = Path(args.settings_file).expanduser().resolve(strict=False)
    try:
        manager = SettingsManager(
            settings_path, max_tokens_limit=args.max_tokens_limit
        )
    except Exception as exc:
        print(f"[Qwen4SteeringLab] settings error: {exc}", file=sys.stderr)
        return 2

    raw = manager.current()
    patch: dict[str, Any] = {}
    server_patch: dict[str, Any] = {}
    if args.host is not None:
        server_patch["host"] = args.host
    if args.port is not None:
        server_patch["port"] = args.port
    if server_patch:
        patch["server"] = server_patch

    model_patch: dict[str, Any] = {}
    if args.model is not None:
        model_patch["path"] = str(Path(args.model).expanduser())
    if args.model_id is not None:
        model_patch["id"] = args.model_id or None
    effective_model_path = model_patch.get("path", raw["model"]["path"])
    if not effective_model_path:
        discovered = discover_qwen4_models(raw.get("model_dirs") or [])
        if len(discovered) == 1:
            model_patch["path"] = discovered[0]["path"]
            print(
                "[Qwen4SteeringLab] no model configured; selected discovered "
                f"{discovered[0]['path']}",
                flush=True,
            )
        elif not discovered:
            print(
                "No model configured and no compatible Qwen4 checkpoints were found "
                "in model_dirs. Pass --model PATH or configure a model in the WebUI "
                "settings.",
                file=sys.stderr,
            )
            return 2
        else:
            print(
                "No model configured and multiple compatible checkpoints were found; "
                "pass --model PATH or choose one in the WebUI settings:",
                file=sys.stderr,
            )
            for record in discovered:
                print(f"  {record['path']}", file=sys.stderr)
            return 2
    if model_patch:
        patch["model"] = model_patch
    if args.vectors_dir is not None:
        patch["vectors_dir"] = args.vectors_dir
    if args.max_tokens is not None:
        patch["generation"] = {"max_tokens": args.max_tokens}

    try:
        manager.update(patch)
    except APIError as exc:
        print(f"[Qwen4SteeringLab] settings error: {exc.message}", file=sys.stderr)
        return 2

    settings = manager.current()
    manager.mark_active()
    vectors_dir = Path(settings["vectors_dir"])
    vectors_dir_is_new = not vectors_dir.exists()
    model_path = Path(settings["model"]["path"])
    model_id = settings["model"]["id"] or model_path.name
    host = settings["server"]["host"]
    port = settings["server"]["port"]
    started_at = time.time()
    boot_id = uuid.uuid4().hex
    engine = Engine(
        model_path,
        vectors_dir,
        model_id=model_id,
        default_max_tokens=settings["generation"]["max_tokens"],
        max_tokens_limit=args.max_tokens_limit,
        verbose=True,
    )
    control = ServerControl()
    try:
        engine.load()
        if vectors_dir_is_new:
            from .bundled import seed_bundled_vectors

            seeded = seed_bundled_vectors(engine.store, engine.fingerprint)
            if seeded:
                print(
                    "[Qwen4SteeringLab] seeded bundled reference vector(s) "
                    f"into {engine.vectors_dir}: {', '.join(seeded)}",
                    flush=True,
                )
        app = create_app(
            engine,
            manager,
            control=control,
            boot_id=boot_id,
            started_at=started_at,
        )
        display_host = (
            "127.0.0.1" if host in ("0.0.0.0", "::", "[::]") else host
        )
        print(
            f"[Qwen4SteeringLab] serving {engine.model_id} at "
            f"http://{host}:{port} "
            f"(WebUI: http://{display_host}:{port}/, vectors: {engine.vectors_dir})",
            flush=True,
        )
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level=args.log_level,
        )
        server = uvicorn.Server(config)
        control.attach_server(server)
        try:
            server.run()
        except KeyboardInterrupt:
            pass
    finally:
        engine.close()

    if control.restart_requested:
        print(
            "[Qwen4SteeringLab] restarting server with saved settings...",
            flush=True,
        )
        env = os.environ.copy()
        current_path = env.get("PYTHONPATH", "")
        entries = [p for p in current_path.split(os.pathsep) if p]
        if str(REPO_ROOT) not in entries:
            entries.insert(0, str(REPO_ROOT))
        env["PYTHONPATH"] = os.pathsep.join(entries)
        exec_args = [
            sys.executable,
            "-m",
            "qwen4_steering_lab",
            "serve",
            "--settings-file",
            str(settings_path),
        ]
        if args.max_tokens_limit is not None:
            exec_args += ["--max-tokens-limit", str(args.max_tokens_limit)]
        exec_args += ["--log-level", args.log_level]
        os.execve(sys.executable, exec_args, env)
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    positive = list(args.positive or [])
    for path in args.positive_file or []:
        positive.extend(_read_sentence_file(path))
    negative = list(args.negative or [])
    for path in args.negative_file or []:
        negative.extend(_read_sentence_file(path))
    if not positive:
        print("provide positive sentences via --positive or --positive-file", file=sys.stderr)
        return 2
    if not negative:
        print("provide negative sentences via --negative or --negative-file", file=sys.stderr)
        return 2
    if args.format == "raw" and (args.system is not None or args.enable_thinking):
        print(
            "--system and --enable-thinking only apply with --format chat",
            file=sys.stderr,
        )
        return 2
    payload: dict[str, Any] = {
        "name": args.name,
        "positive": positive,
        "negative": negative,
        "format": args.format,
        "overwrite": bool(args.overwrite),
    }
    if args.format == "chat":
        payload["enable_thinking"] = bool(args.enable_thinking)
        if args.system is not None:
            payload["system"] = args.system
    result = _http_json(args.server, "POST", "/v1/vectors", payload)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    result = _http_json(args.server, "GET", "/v1/vectors")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    result = _http_json(
        args.server, "GET", f"/v1/vectors/{quote(args.name, safe='')}"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_delete(args: argparse.Namespace) -> int:
    result = _http_json(
        args.server, "DELETE", f"/v1/vectors/{quote(args.name, safe='')}"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_requests(args: argparse.Namespace) -> int:
    path = "/v1/requests"
    if args.request_id:
        path += f"/{quote(args.request_id, safe='')}"
    result = _http_json(args.server, "GET", path)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="Qwen4SteeringLab",
        description=(
            "Local OpenAI-compatible Qwen4 inference server with named activation "
            "vectors and live per-request steering."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser(
        "serve",
        help="load the model and serve the API + WebUI (settings persist between launches)",
    )
    serve.add_argument(
        "--model",
        default=None,
        help=(
            "local Qwen4 MLX checkpoint directory; if omitted, uses the saved "
            "settings (or auto-selects the only discovered compatible model)"
        ),
    )
    serve.add_argument(
        "--vectors-dir",
        default=None,
        help="directory for extracted vectors (default: saved setting, initially ~/.qwen4steeringlab/vectors)",
    )
    serve.add_argument(
        "--model-id",
        default=None,
        help="model id exposed by /v1/models (default: saved setting or checkpoint directory name)",
    )
    serve.add_argument(
        "--host",
        default=None,
        help="host/interface to bind (default: saved setting, initially 127.0.0.1)",
    )
    serve.add_argument(
        "--port",
        type=int,
        default=None,
        help="port to bind (default: saved setting, initially 8000)",
    )
    serve.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="default max_tokens when a request omits it (default: saved setting, initially 16384)",
    )
    serve.add_argument(
        "--max-tokens-limit",
        type=int,
        default=None,
        help=(
            "optional hard upper bound accepted for max_tokens (default: none; "
            "generation is still bounded by the model's context window)"
        ),
    )
    serve.add_argument(
        "--settings-file",
        default="~/.qwen4steeringlab/settings.json",
        help="persistent settings JSON (default: ~/.qwen4steeringlab/settings.json)",
    )
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(func=_cmd_serve)

    extract = sub.add_parser(
        "extract", help="extract a named vector through a running server"
    )
    extract.add_argument("--server", default="http://127.0.0.1:8000")
    extract.add_argument("--name", required=True)
    extract.add_argument(
        "--positive",
        action="append",
        default=[],
        help="positive sentence (repeatable)",
    )
    extract.add_argument(
        "--negative",
        action="append",
        default=[],
        help="negative/neutral sentence (repeatable)",
    )
    extract.add_argument(
        "--positive-file",
        action="append",
        default=[],
        help="file with one positive sentence per line (repeatable)",
    )
    extract.add_argument(
        "--negative-file",
        action="append",
        default=[],
        help="file with one negative/neutral sentence per line (repeatable)",
    )
    extract.add_argument(
        "--format",
        choices=("raw", "chat"),
        default="raw",
        help="tokenize sentences raw, or wrap them in the chat template",
    )
    extract.add_argument(
        "--enable-thinking",
        action="store_true",
        help="for --format chat, enable thinking mode",
    )
    extract.add_argument(
        "--system",
        default=None,
        help="optional system message for --format chat",
    )
    extract.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing vector with the same name",
    )
    extract.set_defaults(func=_cmd_extract)

    list_cmd = sub.add_parser("list", help="list vectors on a running server")
    list_cmd.add_argument("--server", default="http://127.0.0.1:8000")
    list_cmd.set_defaults(func=_cmd_list)

    show = sub.add_parser("show", help="show one vector manifest")
    show.add_argument("--server", default="http://127.0.0.1:8000")
    show.add_argument("--name", required=True)
    show.set_defaults(func=_cmd_show)

    delete = sub.add_parser("delete", help="delete one vector")
    delete.add_argument("--server", default="http://127.0.0.1:8000")
    delete.add_argument("--name", required=True)
    delete.set_defaults(func=_cmd_delete)

    requests_cmd = sub.add_parser(
        "requests", help="list active/recent requests or show one"
    )
    requests_cmd.add_argument("--server", default="http://127.0.0.1:8000")
    requests_cmd.add_argument("--request-id", default=None)
    requests_cmd.set_defaults(func=_cmd_requests)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
