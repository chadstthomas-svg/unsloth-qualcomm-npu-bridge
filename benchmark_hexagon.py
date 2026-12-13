# SPDX-License-Identifier: AGPL-3.0-only
"""Compare warm GGUF chat on GenieX and a local HTP0 server through the same bridge."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import statistics
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx

import geniex_host as gh


def sample(client: httpx.Client, model: str, index: int) -> dict:
    prompt = (
        f"{index:04d} Summarize the following in detail. "
        + "The quick brown fox jumps over the lazy dog. " * 60
        + "Write at least 200 words."
    )
    start = time.perf_counter()
    first = None
    text = ""
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "think": False,
            "temperature": 0,
            "max_tokens": 64,
            "cache_prompt": False,
        },
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            content = line[5:].strip()
            if content == "[DONE]":
                break
            chunk = json.loads(content)
            choices = chunk.get("choices") or [{}]
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                if first is None:
                    first = time.perf_counter()
                text += delta["content"]
    if not text.strip() or first is None:
        raise RuntimeError("The server did not return visible text")
    return {
        "ttft_ms": round((first - start) * 1000, 1),
        "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
        "characters": len(text),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--checkpoint", default="unsloth/Qwen3-0.6B-GGUF:Q4_0")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if not args.server.is_file() or args.runs < 1:
        parser.error("Supply a built llama-server and a positive run count")
    geniex = gh.GenieX(Path.home())
    serving = gh.Serving()
    key = secrets.token_urlsafe(32)
    server = ThreadingHTTPServer(("127.0.0.1", 0), gh.make_handler(geniex, serving, key))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{server.server_port}",
            headers={"Authorization": f"Bearer {key}"},
            trust_env=False,
            timeout=300,
        ) as client:
            results = {}
            for transport, binary in (("geniex", ""), ("llama-server", str(args.server.resolve()))):
                with patch.dict(os.environ, UNSLOTH_HEXAGON_SERVER=binary, UNSLOTH_COMPUTE="npu"):
                    response = client.post(
                        "/v1/load",
                        json={"model_name": args.checkpoint, "ctx_size": 4096, "flm_args": "--pmode turbo"},
                    )
                    info = response.json()
                    if info.get("device") != "npu" or info.get("transport") != transport:
                        raise RuntimeError(f"Expected {transport} on NPU, got {info}")
                    sample(client, args.checkpoint, 0)
                    runs = [sample(client, args.checkpoint, i + 1) for i in range(args.runs)]
                    results[transport] = {
                        "samples": runs,
                        "median_ttft_ms": statistics.median(row["ttft_ms"] for row in runs),
                        "median_elapsed_ms": statistics.median(row["elapsed_ms"] for row in runs),
                    }
                    client.post("/v1/unload", json={}).raise_for_status()
            print(json.dumps(results, indent=2))
    finally:
        serving.stop()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
