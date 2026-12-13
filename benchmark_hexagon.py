# SPDX-License-Identifier: AGPL-3.0-only
"""Compare warm GGUF chat on GenieX and a local HTP0 server through the same bridge."""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import statistics
import sys
import threading
import time
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx

import geniex_host as gh


def inventory_prompt(index: int) -> str:
    entries = (
        f"Entry {i:03d} lists {i % 47 + 1} green markers.\n"
        if i != 247 else "Entry 247 lists 31 markers. The project code is WILLOW.\n"
        for i in range(430)
    )
    return (
        f"{index} Look up the following inventory.\n" + "".join(entries)
        + "What is the project code in entry 247? Start with the code and explain it in at least 60 words."
    )


def sampling(model: str) -> dict:
    # Moon-Beam 2 can loop on greedy decoding. Keep Studio's user settings separate.
    name = model.lower()
    if name.startswith("tablinum/moon-beam-2-"):
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42}
    if name.startswith("tablinum/moon-beam-3-"):
        return {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                "presence_penalty": 1.5, "seed": 42}
    return {"temperature": 0}


def sample(client: httpx.Client, model: str, index: int, inventory: bool = False) -> dict:
    prompt = inventory_prompt(index) if inventory else (
        f"{index:04d} Summarize the following in detail. "
        + "The quick brown fox jumps over the lazy dog. " * 60
        + "Write at least 200 words."
    )
    start = time.perf_counter()
    first = None
    text = ""
    decode = {}
    finished = False
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "think": False,
            **sampling(model),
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
            if chunk.get("error"):
                raise RuntimeError(f"Chat failed: {chunk['error']}")
            # GenieX can emit one chunk for several tokens. Only include native
            # llama.cpp timing records, never the bridge's chunk-rate estimate.
            timings = chunk.get("timings") or {}
            if timings.get("prompt_n") and timings.get("predicted_n") and timings.get("predicted_per_second"):
                decode = {key: timings[key] for key in ("prompt_n", "predicted_n", "predicted_per_second")}
            choices = chunk.get("choices") or [{}]
            if choices[0].get("finish_reason"):
                finished = True
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                if first is None:
                    first = time.perf_counter()
                text += delta["content"]
    if not finished:
        raise RuntimeError("Chat stream ended before the final response")
    if not text.strip() or first is None:
        raise RuntimeError("The server did not return visible text")
    if inventory:
        decode["found_code"] = bool(re.search(r"\bWILLOW\b", text, re.IGNORECASE))
    return {
        "ttft_ms": round((first - start) * 1000, 1),
        "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
        "characters": len(text),
        **decode,
    }


def verify_placement(client: httpx.Client, model: str, ctx: int, transport: str, ngl: int) -> None:
    loaded = client.get("/v1/health").raise_for_status().json()["all_models_loaded"]
    if len(loaded) != 1 or (
        loaded[0]["device"] != "npu"
        or loaded[0]["checkpoint"].lower() != model.lower()
        or loaded[0]["transport"] != transport
        or loaded[0]["recipe_options"]["ctx_size"] != ctx
        or loaded[0]["ngl"] != ngl
    ):
        raise RuntimeError(f"Unexpected model, context or placement: {loaded}")


def benchmark(client: httpx.Client, model: str, ctx: int, runs: int, transport: str,
              inventory: bool = False) -> dict:
    response = client.post(
        "/v1/load",
        json={"model_name": model, "ctx_size": ctx, "flm_args": "--pmode turbo"},
    )
    if not response.is_success:
        raise RuntimeError(f"Load failed ({response.status_code}): {response.text[:500]}")
    info = response.json()
    if info.get("device") != "npu" or info.get("transport") != transport:
        raise RuntimeError(f"Expected {transport} on NPU, got {info}")
    verify_placement(client, model, ctx, transport, info["ngl"])
    warmup = sample(client, model, 0, inventory)
    samples = [sample(client, model, i + 1, inventory) for i in range(runs)]
    verify_placement(client, model, ctx, transport, info["ngl"])
    result = {
        "checkpoint": model,
        "workload": "inventory" if inventory else "summary",
        "ctx": ctx,
        "ngl": info["ngl"],
        **{key: info[key] for key in ("kv", "ubatch_size") if key in info},
        "samples": samples,
        "median_ttft_ms": statistics.median(row["ttft_ms"] for row in samples),
        "median_elapsed_ms": statistics.median(row["elapsed_ms"] for row in samples),
    }
    if all("predicted_per_second" in row for row in samples):
        result["median_decode_tps"] = statistics.median(row["predicted_per_second"] for row in samples)
    if inventory:
        hits = sum(row["found_code"] for row in samples)
        result["warmup_found_code"] = warmup["found_code"]
        result["retrieval_hits"] = hits
        if hits != runs or not warmup["found_code"]:
            result["error"] = "At least one reply missed the inventory project code"
    return result


def profiles(direct_only: bool, kv_sweep: bool) -> list[tuple[str, str]]:
    baseline = [] if direct_only else [("geniex", "")]
    modes = ("q8_0", "f16") if kv_sweep else ("auto",)
    return baseline + [("llama-server", mode) for mode in modes]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--checkpoint", default="unsloth/Qwen3-0.6B-GGUF:Q4_0")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--inventory", action="store_true", help="Check retrieval in a 430-entry inventory")
    parser.add_argument("--kv-sweep", action="store_true", help="Run Q8_0 and FP16 on the pinned server")
    parser.add_argument("--direct-only", action="store_true", help="Skip the GenieX baseline")
    args = parser.parse_args()
    if args.inventory and args.ctx < 8192:
        parser.error("Use --ctx 8192 or larger for the inventory")
    if not args.server.is_file() or args.runs < 1 or args.ctx < 1024:
        parser.error("Supply a built llama-server and a positive run count and context of at least 1024")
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
            with redirect_stdout(sys.stderr):
                for transport, kv in profiles(args.direct_only, args.kv_sweep):
                    label = f"{transport}-{kv}" if args.kv_sweep and kv else transport
                    binary = str(args.server.resolve()) if transport == "llama-server" else ""
                    env = {"UNSLOTH_HEXAGON_SERVER": binary, "UNSLOTH_COMPUTE": "npu"}
                    if kv:
                        env["UNSLOTH_HEXAGON_KV"] = kv
                    with patch.dict(os.environ, env):
                        try:
                            results[label] = benchmark(
                                client, args.checkpoint, args.ctx, args.runs, transport, args.inventory
                            )
                        except (RuntimeError, httpx.HTTPError, json.JSONDecodeError) as exc:
                            results[label] = {"error": str(exc)}
                        finally:
                            client.post("/v1/unload", json={}).raise_for_status()
            print(json.dumps(results, indent=2))
            if any("error" in row for row in results.values()):
                raise SystemExit(1)
    finally:
        serving.stop()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
