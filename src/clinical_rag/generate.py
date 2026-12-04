"""Answer generation and query rewriting against any OpenAI-compatible chat endpoint.

The same code talks to vLLM (`vllm serve`, laptop GPU or Kaggle) and MLX-LM (`mlx_lm.server`,
Mac mini): both expose `POST {base_url}/chat/completions`. Qwen3 models think before answering by
default; prompts end with `/no_think` and any `<think>...</think>` block is stripped before
parsing, so the output format is the same whichever server runs the model.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from uuid import uuid4

import httpx

from .prompts import ANSWER, REWRITE, Prompt

LABELS = ("yes", "no", "maybe")

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
# "Answer: yes", "**Answer**: no", "Answer - maybe", "The answer is no"; not the echoed template
# "Answer: yes | no | maybe".
_ANSWER = re.compile(r"answer\**\s*(?:[:\-]|is\b)\s*\**\s*(yes|no|maybe)\b(?!\s*[|/])", re.I)
_FIRST_WORD = re.compile(r"^\W*(yes|no|maybe)\b(?!\s*[|/])", re.I)
RETRY_STATUS = {429, 500, 502, 503, 504}

# Sent with every request, by the generator, the server benchmark and the RAGAS evaluator.
# - Thinking off (Qwen3). vLLM and MLX-LM honour this. Servers that don't know the field ignore
#   it; the prompt's `/no_think` and `strip_think` cover the rest.
# - Qwen3 stops on <|im_end|> and <|endoftext|>, but the MLX conversion used here lacks the
#   generation_config.json that lists both. On MLX-LM, without this stop string, some replies
#   run on into unrelated text. Other servers must know both tokens themselves: they may drop
#   special tokens from the text, and then the string can't match (not tested here).
STOP = ("<|endoftext|>",)
REQUEST_DEFAULTS = {
    "chat_template_kwargs": {"enable_thinking": False},
    "stop": list(STOP),
}
_SPECIAL_TOKEN = re.compile(r"<\|\w+\|>")


class LLMError(RuntimeError):
    """The generator server failed or could not be reached (after retries)."""


class BudgetExceeded(LLMError):
    """The run's spending cap is reached, so no further call is made."""


@dataclass
class Completion:
    text: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    # what a hosted provider reports for the call, in US dollars: `allowance` is what it took
    # from the plan's allowance (OpenCode Go), `list_cost` the provider's list price
    allowance: float | None = None
    list_cost: float | None = None

    def usage(self) -> dict:
        """Token counts and cost for a saved row, without the ones the server didn't report."""
        counts = {
            "input": self.prompt_tokens,
            "output": self.completion_tokens,
            "reasoning": self.reasoning_tokens,
            "allowance": self.allowance,
            "list_cost": self.list_cost,
        }
        return {k: v for k, v in counts.items() if v is not None}


def token_usage(c: Completion) -> dict[str, int]:
    """Token counts for a trace, without the ones the server didn't report."""
    counts = {"input": c.prompt_tokens, "output": c.completion_tokens}
    return {k: v for k, v in counts.items() if v is not None}


@dataclass
class LLMClient:
    """Minimal client for an OpenAI-compatible `/chat/completions` endpoint."""

    base_url: str
    model: str
    api_key: str = field(default="EMPTY", repr=False)
    timeout: float = 120.0
    retries: int = 3
    backoff_s: float = 2.0
    extra_body: dict = field(default_factory=lambda: dict(REQUEST_DEFAULTS))
    transport: httpx.BaseTransport | None = field(default=None, repr=False)
    headers: dict = field(default_factory=dict)
    # a fresh id in this header for every request (hosted providers that ask for one)
    session_header: str | None = None
    # stop before a call once `spent` (the provider's reported allowance, in US dollars) reaches
    # this; `spent` starts at what a resumed run has already used
    max_allowance: float | None = None
    spent: float = 0.0
    # why the next call is refused, when a capped call's cost can't be counted
    _unmetered: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._http = httpx.Client(
            base_url=self.base_url.rstrip("/"),
            timeout=self.timeout,
            transport=self.transport,
            headers={**self.headers, "Authorization": f"Bearer {self.api_key}"},
        )

    def __repr__(self) -> str:  # never shows the key
        return f"LLMClient(base_url={self.base_url!r}, model={self.model!r})"

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def chat(
        self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.0
    ) -> Completion:
        """One completion. Retries network errors, timeouts and 429/5xx with exponential
        backoff; gives up with `LLMError` (carrying the server's message). Latency covers the
        successful attempt only."""
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **self.extra_body,
        }
        if self.max_allowance is not None and self._unmetered:
            raise BudgetExceeded(f"stopped: {self._unmetered}")
        if self.max_allowance is not None and self.spent >= self.max_allowance:
            raise BudgetExceeded(
                f"spending cap reached: {self.spent:.4f} of {self.max_allowance:.4f} USD"
            )
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            headers = {self.session_header: str(uuid4())} if self.session_header else None
            try:
                r = self._http.post("/chat/completions", json=body, headers=headers)
            except httpx.TransportError as e:  # connection refused, timeout, ...
                if attempt == self.retries:
                    raise LLMError(f"LLM server unreachable: {e!r}") from e
            else:
                if r.status_code < 400:
                    break
                if r.status_code not in RETRY_STATUS or attempt == self.retries:
                    text = r.text[:500].replace(self.api_key, "***") if self.api_key else r.text
                    raise LLMError(f"LLM server returned {r.status_code}: {text[:500]}")
            time.sleep(self.backoff_s * 2**attempt)
        data = r.json()
        usage = data.get("usage") or {}
        billed = usage.get("opencode") or {}
        c = Completion(
            text=data["choices"][0]["message"].get("content") or "",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            allowance=billed.get("allowance"),
            list_cost=billed.get("list_cost"),
        )
        self.spent += c.allowance or 0.0
        # a cap only works if every call's cost is reported and comes from the plan: otherwise
        # this call is kept, and the next one is refused
        paid = billed.get("billing_source", "go") != "go" or (usage.get("cost") or 0) > 0
        if not isinstance(c.allowance, int | float):
            self._unmetered = "the API didn't report what the last call cost"
        elif paid:
            self._unmetered = "the last call was billed outside the plan's allowance"
        return c


def usage_totals(rows: Sequence[dict]) -> dict:
    """Calls and summed token use and cost over saved rows that have a `usage` record."""
    used = [r["usage"] for r in rows if r.get("usage")]
    # a row is one call, unless it says how many it made (a RAGAS row makes several)
    totals: dict = {"calls": sum(u.get("calls", 1) for u in used)}
    for key in ("input", "output", "reasoning", "allowance", "list_cost"):
        values = [u[key] for u in used if key in u]
        if values:
            costs = key in ("allowance", "list_cost")
            totals[key] = round(float(sum(values)), 6) if costs else int(sum(values))
    return totals


def has_special_token(text: str) -> bool:
    """True if the reply contains a token such as <|endoftext|>, so it didn't stop there."""
    return bool(_SPECIAL_TOKEN.search(text))


def strip_think(text: str) -> str:
    """Remove Qwen3-style reasoning blocks, including an unterminated one at the end."""
    text = _THINK.sub("", text)
    if "<think>" in text.lower():
        text = text[: text.lower().index("<think>")]
    return text.strip()


def answer_messages(
    question: str, contexts: Sequence[tuple[str, str]], prompt: Prompt = ANSWER
) -> list[dict]:
    """Chat messages for a yes/no/maybe answer from (pmid, abstract text) contexts."""
    blocks = "\n\n".join(f"[{pmid}]\n{text}" for pmid, text in contexts)
    return prompt.render(abstracts=blocks, question=question)


def rewrite_messages(question: str, prompt: Prompt = REWRITE) -> list[dict]:
    return prompt.render(question=question)


def parse_label(text: str) -> str | None:
    """yes/no/maybe from a model reply: the `Answer:` line, else a leading label; else None."""
    text = strip_think(text)
    m = _ANSWER.search(text) or _FIRST_WORD.search(text)
    return m.group(1).lower() if m else None


def parse_explanation(text: str) -> str:
    text = strip_think(text)
    m = re.search(r"explanation\s*[:\-]\s*(.*)", text, re.I | re.S)
    return (m.group(1) if m else text).strip()


def parse_rewrite(text: str, fallback: str) -> str:
    """First non-empty line of the reply, unquoted; the original question if empty."""
    for line in strip_think(text).splitlines():
        line = line.strip()
        if line.lower().startswith("query:"):
            line = line[6:].strip()
        line = line.strip('"').strip("'").strip()
        if line:
            return line
    return fallback


def cited_pmids(text: str) -> list[str]:
    """PMIDs cited as [12345678]; PMIDs are 1-9 digits."""
    return re.findall(r"\[(\d{1,9})\]", text)
