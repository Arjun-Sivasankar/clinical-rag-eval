"""Speed and memory of a model server on RAG prompts, one request at a time.

Works with any OpenAI-compatible server that streams chat completions and reports token usage
(`stream_options.include_usage`), such as MLX-LM and vLLM.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Callable, Sequence

import httpx

from .metrics import percentiles

_UNITS_MB = {"KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}


def stream_chat(
    http: httpx.Client,
    model: str,
    messages: list[dict],
    max_tokens: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """One streamed completion at temperature 0: time to first token, total time and tokens."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    first, usage = None, None
    start = clock()
    with http.stream("POST", "/chat/completions", json=body) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue  # blank lines and keep-alive comments
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            usage = event.get("usage") or usage
            choices = event.get("choices") or []
            if first is None and choices and (choices[0].get("delta") or {}).get("content"):
                first = clock()
    end = clock()
    if first is None:
        raise ValueError("the server returned no text")
    if not usage:
        raise ValueError("the server returned no token usage")
    return {
        "ttft_ms": (first - start) * 1000.0,
        "total_ms": (end - start) * 1000.0,
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
        "completion_tokens": usage["completion_tokens"],
    }


def summarise(rows: Sequence[dict]) -> dict:
    """Rates are totals over all requests: prompt tokens the server had to process (without
    cached ones) per second up to the first token, and the tokens after the first per second."""
    prompt = sum(r["prompt_tokens"] - r["cached_tokens"] for r in rows)
    decoded = sum(r["completion_tokens"] - 1 for r in rows)
    prompt_s = sum(r["ttft_ms"] for r in rows) / 1000.0
    decode_s = sum(r["total_ms"] - r["ttft_ms"] for r in rows) / 1000.0
    return {
        "n_requests": len(rows),
        "prompt_tokens": percentiles([r["prompt_tokens"] for r in rows]),
        "cached_tokens_total": sum(r["cached_tokens"] for r in rows),
        "completion_tokens": percentiles([r["completion_tokens"] for r in rows]),
        "ttft_ms": percentiles([r["ttft_ms"] for r in rows]),
        "total_ms": percentiles([r["total_ms"] for r in rows]),
        "prompt_tokens_per_s": prompt / prompt_s if prompt_s else None,
        "decode_tokens_per_s": decoded / decode_s if decode_s and decoded else None,
    }


def parse_footprint(text: str) -> dict:
    """Current and peak memory (MB) from the output of macOS `footprint`."""
    out = {}
    for key in ("phys_footprint", "phys_footprint_peak"):
        m = re.search(rf"^\s*{key}:\s*([\d.]+)\s*(KB|MB|GB)\s*$", text, re.M)
        if m:
            out[f"{key}_mb"] = round(float(m.group(1)) * _UNITS_MB[m.group(2)], 1)
    return out


def memory_mb(pid: int) -> dict:
    """Memory of a process on macOS, including its GPU (Metal) memory. The peak covers the whole
    life of the process, so also loading the model."""
    out = subprocess.run(
        ["footprint", "-p", str(pid)], capture_output=True, text=True, check=True, timeout=60
    )
    memory = parse_footprint(out.stdout)
    if "phys_footprint_peak_mb" not in memory:
        raise ValueError("no peak memory in the output of `footprint`")
    return memory
