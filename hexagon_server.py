# SPDX-License-Identifier: AGPL-3.0-only
"""Opt-in local llama-server transport for cached, single-file Hexagon GGUFs."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path


# Each context tier maps to (minimum free GiB, physical prompt batch) for FP16 KV.
# Keep 2B at 512 for longer prompts after retrieval misses with 1024.
_FP16_PROFILES = {
    "unsloth/qwen3-0.6b-gguf:q4_0": {4096: (1.25, 512)},
    "unsloth/qwen3.5-2b-gguf:q4_0": {4096: (2.5, 1024), 8192: (2.75, 512)},
    "unsloth/qwen3.5-4b-gguf:q4_0": {4096: (4.0, 1024), 8192: (4.25, 1024)},
    "google/gemma-4-e2b-it-qat-q4_0-gguf:q4_0": {4096: (4.5, 512), 8192: (4.75, 512)},
}


def cached_gguf(cache: Path, checkpoint: str) -> Path:
    repo, _, precision = checkpoint.partition(":")
    parts = repo.replace("\\", "/").split("/")
    if len(parts) != 2 or not precision or any(
        not re.fullmatch(r"[\w.-]+", p) or p in (".", "..") for p in parts
    ):
        raise ValueError("Expected a cached owner/model:precision checkpoint")
    root = (cache / "models").resolve()
    folder = root.joinpath(*parts).resolve()
    if not folder.is_relative_to(root):
        raise ValueError("Model directory is outside the GenieX cache")
    manifest = (folder / "geniex.json").resolve()
    if manifest.parent != folder:
        raise ValueError("Invalid GenieX manifest location")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    try:
        entry = data["ModelFile"][precision]
        name = entry["Name"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing cached precision {precision}") from exc
    if not isinstance(name, str) or any(c in name for c in "/\\:"):
        raise ValueError("Invalid GGUF filename")
    path = (folder / name).resolve()
    if path.parent != folder or path.suffix.lower() != ".gguf" or not path.is_file():
        raise ValueError("Expected a local GGUF file inside its model directory")
    if entry.get("Downloaded") is False or not path.stat().st_size:
        raise ValueError("Incomplete GenieX download")
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", name, re.I):
        raise ValueError("Split GGUFs require the default GenieX runtime")
    return path


def profile_batch(checkpoint: str, ctx: int, available_gb: float, ngl: int) -> int | None:
    if ngl != -1 or not 0 < ctx <= 8192:
        return None
    tier = 4096 if ctx <= 4096 else 8192
    profile = _FP16_PROFILES.get(checkpoint.lower(), {}).get(tier)
    return profile[1] if profile and available_gb >= profile[0] else None


def cache_flags(checkpoint: str, ctx: int, available_gb: float, ngl: int = -1) -> list[str]:
    """Keep generic llama.cpp settings unless this opt-in server has a measured profile."""
    mode = os.environ.get("UNSLOTH_HEXAGON_KV", "auto").strip().lower() or "auto"
    if mode == "auto":
        if profile_batch(checkpoint, ctx, available_gb, ngl) is None:
            return []
        mode = "f16"
    if mode == "inherit":
        return []
    if mode not in ("f16", "q8_0"):
        raise ValueError("UNSLOTH_HEXAGON_KV must be auto, inherit, f16 or q8_0")
    return ["--cache-type-k", mode, "--cache-type-v", mode]


def command(server: str, model: Path, checkpoint: str, port: int, ctx: int, ngl: int,
            available_gb: float = 0.0) -> list[str]:
    binary = Path(server)
    if not binary.is_absolute() or not binary.is_file():
        raise ValueError("UNSLOTH_HEXAGON_SERVER must point to a local llama-server executable")
    if ngl == 0:
        raise ValueError("No NPU layers fit. Free memory or choose a smaller model.")
    batch = profile_batch(checkpoint, ctx, available_gb, ngl) or 512
    return [
        str(binary), "--host", "127.0.0.1", "--port", str(port), "--no-webui", "--verbosity", "4",
        "--model", str(model), "--alias", checkpoint, "--device", "HTP0",
        "--gpu-layers", "all" if ngl < 0 else str(ngl), "--fit", "off",
        "--ctx-size", str(ctx), "--parallel", "1", "--threads", "2",
        "--flash-attn", "on", "--ubatch-size", str(batch), "--no-mmproj",
        *cache_flags(checkpoint, ctx, available_gb, ngl),
    ]


def htp_buffer(line: str) -> bool:
    """A device listing or a host staging buffer alone does not demonstrate offload."""
    match = re.search(r"\bHTP0\s+model buffer size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s+MiB", line)
    return bool(match and float(match[1]) > 0)
