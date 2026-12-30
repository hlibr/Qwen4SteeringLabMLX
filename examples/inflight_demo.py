#!/usr/bin/env python3
"""Demonstrate live in-flight steering changes during a streaming chat.

Standard-library only. Run while Qwen4SteeringLab is serving on --server:

    python3 examples/inflight_demo.py --vector joy --scale 6 --changed-scale 2

The script starts with steering off, turns it on after a few content chunks,
changes its intensity, then turns it off again, all while the same stream is
being generated. It prints generated text to stdout and control notes to stderr.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_PROMPT = (
    "Write a detailed paragraph describing a long walk through a sunny garden."
)


def get_model(base: str, conn_parsed) -> str:
    url = base.rstrip("/") + "/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data["data"][0]["id"]
    except Exception as exc:
        raise SystemExit(f"could not query {url}: {exc}")


def patch_steering(
    base: str, request_id: str, steering: list[dict]
) -> dict:
    url = base.rstrip("/") + f"/v1/requests/{request_id}/steering"
    body = json.dumps({"steering": steering}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="PATCH",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"PATCH failed ({exc.code}): {detail}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default=None)
    parser.add_argument("--vector", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--scale", type=float, default=6.0)
    parser.add_argument("--changed-scale", type=float, default=2.0)
    parser.add_argument("--on-at", type=int, default=1,
                        help="enable steering after this many content chunks (0 skips)")
    parser.add_argument("--change-at", type=int, default=4,
                        help="change intensity after this many chunks (0 skips)")
    parser.add_argument("--off-at", type=int, default=7,
                        help="turn steering off after this many chunks (0 skips)")
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    base = args.server.rstrip("/")
    parsed = urllib.parse.urlparse(base)
    model = args.model or get_model(base, parsed)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": args.prompt}],
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "steering": [],
    }

    conn = http.client.HTTPConnection(
        parsed.hostname, parsed.port or 80, timeout=600
    )
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer local",
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            detail = response.read().decode("utf-8", errors="replace")
            raise SystemExit(f"chat request failed ({response.status}): {detail}")
        request_id = response.getheader("X-Request-Id")
        print(f"[request] {request_id} (model={model})", file=sys.stderr)
        print(f"[prompt] {args.prompt}\n", file=sys.stderr)

        chunk_count = 0
        did_on = did_change = did_off = False
        finish_reason = None
        usage = None

        while True:
            raw = response.readline()
            if not raw:
                break
            line = raw.decode("utf-8").rstrip("\r\n")
            if not line.startswith("data:"):
                continue
            data = line[5:].lstrip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                print(f"\n[stream error] {event['error']}", file=sys.stderr)
                return 1
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            piece = choice.get("delta", {}).get("content", "")
            if not piece:
                continue
            sys.stdout.write(piece)
            sys.stdout.flush()
            chunk_count += 1

            if args.on_at and not did_on and chunk_count >= args.on_at:
                result = patch_steering(
                    base,
                    request_id,
                    [{"vector": args.vector, "scale": args.scale}],
                )
                print(
                    f"\n[steering ON: {args.vector} x {args.scale}, "
                    f"epoch={result['steering_epoch']}]\n",
                    file=sys.stderr,
                    flush=True,
                )
                did_on = True
            if args.change_at and not did_change and chunk_count >= args.change_at:
                result = patch_steering(
                    base,
                    request_id,
                    [{"vector": args.vector, "scale": args.changed_scale}],
                )
                print(
                    f"\n[steering CHANGED: {args.vector} x {args.changed_scale}, "
                    f"epoch={result['steering_epoch']}]\n",
                    file=sys.stderr,
                    flush=True,
                )
                did_change = True
            if args.off_at and not did_off and chunk_count >= args.off_at:
                result = patch_steering(base, request_id, [])
                print(
                    f"\n[steering OFF, epoch={result['steering_epoch']}]\n",
                    file=sys.stderr,
                    flush=True,
                )
                did_off = True

        print()
        print(
            f"[finish_reason] {finish_reason}; [usage] {usage}",
            file=sys.stderr,
        )
        try:
            with urllib.request.urlopen(
                base + f"/v1/requests/{request_id}", timeout=30
            ) as info_response:
                info = json.loads(info_response.read().decode("utf-8"))
            print(
                "[steering_applied] "
                + json.dumps(info.get("steering_applied", {}), separators=(",", ":")),
                file=sys.stderr,
            )
        except Exception as exc:
            print(f"[request info unavailable] {exc}", file=sys.stderr)
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
