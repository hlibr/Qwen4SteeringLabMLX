"""Command line entry point for Qwen4SteeringLab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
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
    from .runtime import ensure_omlx_runtime

    ensure_omlx_runtime()
    import uvicorn

    from .engine import Engine
    from .server import create_app

    if args.max_tokens < 1 or args.max_tokens_limit < 1:
        print("--max-tokens and --max-tokens-limit must be >= 1", file=sys.stderr)
        return 2
    if args.max_tokens > args.max_tokens_limit:
        print("--max-tokens must be <= --max-tokens-limit", file=sys.stderr)
        return 2
    vectors_dir = Path(args.vectors_dir).expanduser()
    engine = Engine(
        args.model,
        vectors_dir,
        model_id=args.model_id,
        default_max_tokens=args.max_tokens,
        max_tokens_limit=args.max_tokens_limit,
        verbose=True,
    )
    try:
        engine.load()
        app = create_app(engine)
        print(
            f"[Qwen4SteeringLab] serving {engine.model_id} at "
            f"http://{args.host}:{args.port} (vectors: {engine.vectors_dir})",
            flush=True,
        )
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level=args.log_level,
        )
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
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

    serve = sub.add_parser("serve", help="load the model and serve the HTTP API")
    serve.add_argument(
        "--model",
        required=True,
        help="local Qwen4 MLX checkpoint directory",
    )
    serve.add_argument(
        "--vectors-dir",
        default="~/.qwen4steeringlab/vectors",
        help="directory for extracted vectors (default: ~/.qwen4steeringlab/vectors)",
    )
    serve.add_argument(
        "--model-id",
        default=None,
        help="model id exposed by /v1/models (default: checkpoint directory name)",
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="default max_tokens when a request omits it (default: 512)",
    )
    serve.add_argument(
        "--max-tokens-limit",
        type=int,
        default=16384,
        help="hard upper bound accepted for max_tokens (default: 16384)",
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
