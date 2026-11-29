"""Speed and memory of a model server on RAG prompts, one request at a time.

Works with any OpenAI-compatible server that streams chat completions and reports token usage
(`stream_options.include_usage`), such as MLX-LM and vLLM.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence

import httpx

from .generate import REQUEST_DEFAULTS, has_special_token
from .metrics import percentiles

_UNITS_MB = {"KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}


def sse_data(chunks: Iterable[str]) -> Iterator[str]:
    """The payloads of the `data:` lines in an event stream. Splits on newlines only: httpx's
    `iter_lines` also splits on characters such as U+2028, which JSON strings may contain."""
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        *lines, buffer = buffer.split("\n")
        for line in lines:
            if line.startswith("data:"):  # skips blank lines and keep-alive comments
                yield line[5:].strip()
    if buffer.startswith("data:"):
        yield buffer[5:].strip()


def stream_chat(
    http: httpx.Client,
    model: str,
    messages: list[dict],
    max_tokens: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """One streamed completion at temperature 0, with thinking off: time to first token, total
    time, tokens and why it stopped. Any reasoning in the reply is an error, because it would
    change what the times measure. `cached_tokens` is None if the server doesn't report it."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        **REQUEST_DEFAULTS,
    }
    first, usage, finish, text = None, None, None, ""
    start = clock()
    with http.stream("POST", "/chat/completions", json=body) as r:
        r.raise_for_status()
        for data in sse_data(r.iter_text()):
            if data == "[DONE]":
                break
            event = json.loads(data)
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("reasoning") or delta.get("reasoning_content"):
                    raise ValueError("the server returned reasoning; turn thinking off")
                if delta.get("content"):
                    first = clock() if first is None else first
                    text += delta["content"]
                finish = choice.get("finish_reason") or finish
    end = clock()
    if first is None:
        raise ValueError("the server returned no text")
    if "<think>" in text.lower():
        raise ValueError("the server returned reasoning; turn thinking off")
    if not usage:
        raise ValueError("the server returned no token usage")
    return {
        "ttft_ms": (first - start) * 1000.0,
        "total_ms": (end - start) * 1000.0,
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": usage["completion_tokens"],
        "finish_reason": finish,
        "special_token": has_special_token(text),
    }


def summarise(rows: Sequence[dict]) -> dict:
    """Rates are totals over all requests. The prompt rate is uncached prompt tokens divided by
    the time to first token, and None if the server doesn't report cached tokens. The decode
    rate covers the tokens after the first."""
    cached = [r["cached_tokens"] for r in rows]
    cached_total = None if None in cached else sum(cached)
    prompt_s = sum(r["ttft_ms"] for r in rows) / 1000.0
    decoded = sum(r["completion_tokens"] - 1 for r in rows)
    decode_s = sum(r["total_ms"] - r["ttft_ms"] for r in rows) / 1000.0
    prompt_rate = None
    if cached_total is not None and prompt_s:
        prompt_rate = (sum(r["prompt_tokens"] for r in rows) - cached_total) / prompt_s
    return {
        "n_requests": len(rows),
        "special_token_replies": sum(r["special_token"] for r in rows),
        "finish_reasons": dict(Counter(str(r["finish_reason"]) for r in rows)),
        "prompt_tokens": percentiles([r["prompt_tokens"] for r in rows]),
        "cached_tokens_total": cached_total,
        "completion_tokens": percentiles([r["completion_tokens"] for r in rows]),
        "ttft_ms": percentiles([r["ttft_ms"] for r in rows]),
        "total_ms": percentiles([r["total_ms"] for r in rows]),
        "uncached_prompt_tokens_per_s": prompt_rate,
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
