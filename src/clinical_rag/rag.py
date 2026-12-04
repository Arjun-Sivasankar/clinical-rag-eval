"""End-to-end RAG: (optional) query rewrite -> retrieve + rerank -> answer, with per-stage timings.

Answers are scored against PubMedQA's gold yes/no/maybe labels (accuracy and macro-F1, the
dataset's standard metrics); retrieval for the rewritten query is scored like M1/M2.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .generate import (
    LABELS,
    LLMClient,
    answer_messages,
    cited_pmids,
    has_special_token,
    parse_explanation,
    parse_label,
    parse_rewrite,
    rewrite_messages,
    token_usage,
    usage_totals,
)
from .metrics import mrr_at_k, ndcg_at_k, percentiles, recall_at_k
from .prompts import ANSWER, LOCAL, Prompt
from .retrieve import Retriever
from .tracing import NullTracer, Tracer


def answer(
    llm: LLMClient,
    question: str,
    contexts: Sequence[tuple[str, str]],
    max_tokens: int,
    prompt: Prompt = ANSWER,
    tracer: Tracer | None = None,
) -> tuple[dict, float]:
    """Generate an answer from (pmid, abstract) contexts: (parsed answer, latency in ms)."""
    messages = answer_messages(question, contexts, prompt)
    with (tracer or NullTracer()).span(
        "generate", "generation", input=messages, model=llm.model, prompt=prompt.source
    ) as span:
        c = llm.chat(messages, max_tokens=max_tokens)
        label = parse_label(c.text)
        span.update(
            output=c.text,
            usage_details=token_usage(c),
            metadata={"label": label, "prompt": prompt.name, "prompt_version": prompt.version},
        )
    out = {
        "raw": c.text,
        "label": label,
        "explanation": parse_explanation(c.text),
        "cited": cited_pmids(c.text),
        "completion_tokens": c.completion_tokens,
    }
    # a capped (hosted) call saves its tokens and cost, even when the cost is missing
    if llm.max_allowance is not None and (usage := c.usage()):
        out["usage"] = usage
    return out, c.latency_ms


def answer_saved(
    llm: LLMClient,
    question: str,
    top10: Sequence[str],
    parents: Mapping[str, str],
    top_k: int,
    max_tokens: int,
) -> dict:
    """Answer from a saved retrieval run (its `top10` PMIDs), so Qdrant need not be running. Only
    the generation is timed here; the retrieval times are in the retrieval run."""
    if not 1 <= top_k <= 10:
        raise ValueError(f"a saved run has 10 abstracts per question, so top_k can't be {top_k}")
    contexts = [(pmid, parents[pmid]) for pmid in top10[:top_k]]
    out, ms = answer(llm, question, contexts, max_tokens)
    return {
        "ranked": list(top10),
        "contexts": [p for p, _ in contexts],
        **out,
        "timings_ms": {"generate": ms},
    }


@dataclass
class RAGPipeline:
    retriever: Retriever
    llm: LLMClient
    parents: Mapping[str, str]
    system: str = "hybrid_dbsf+rerank_parent"
    top_k: int = 3
    rewrite: bool = False
    max_tokens: int = 256
    tracer: Tracer = field(default_factory=NullTracer)
    prompts: Mapping[str, Prompt] = field(default_factory=lambda: LOCAL)

    def run(self, question: str) -> dict:
        """Answer one question. With tracing on, this is one trace with a span per stage."""
        settings = {"system": self.system, "top_k": self.top_k, "rewrite": self.rewrite}
        with self.tracer.span("rag", "chain", input=question, metadata=settings) as span:
            out = self._run(question)
            span.update(output={"label": out["label"], "explanation": out["explanation"]})
        return out

    def _run(self, question: str) -> dict:
        t_all = time.perf_counter()
        timings: dict[str, float] = {}
        query, rewrite_leaked = question, False
        if self.rewrite:
            prompt = self.prompts["crag-rewrite"]
            messages = rewrite_messages(question, prompt)
            with self.tracer.span(
                "rewrite", "generation", input=messages, model=self.llm.model, prompt=prompt.source
            ) as span:
                c = self.llm.chat(messages, max_tokens=64)
                rewrite_leaked = has_special_token(c.text)
                query = parse_rewrite(c.text, fallback=question)
                span.update(
                    output=query,
                    usage_details=token_usage(c),
                    metadata={"prompt": prompt.name, "prompt_version": prompt.version},
                )
            timings["rewrite"] = c.latency_ms
        with self.tracer.span("retrieve", "retriever", input=query) as span:
            res = self.retriever.search(self.system, query, limit=100, tracer=self.tracer)
            span.update(output=res.ranked_pmids()[:10], metadata={"timings_ms": res.timings_ms})
        for stage, ms in res.timings_ms.items():
            timings[f"retrieve_{stage}"] = ms
        ranked = res.ranked_pmids()
        contexts = [(pmid, self.parents[pmid]) for pmid in ranked[: self.top_k]]
        out, timings["generate"] = answer(
            self.llm,
            question,
            contexts,
            self.max_tokens,
            self.prompts["crag-answer"],
            self.tracer,
        )
        timings["total"] = (time.perf_counter() - t_all) * 1000.0
        return {
            "query": query,
            "rewrite_special_token": rewrite_leaked,
            "ranked": ranked[:20],
            "contexts": [p for p, _ in contexts],
            **out,
            "timings_ms": timings,
        }


def macro_f1(gold: list[str], pred: list[str | None], labels=LABELS) -> float:
    f1s = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred, strict=True))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred, strict=True))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred, strict=True))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


def summarise(rows: list[dict]) -> dict:
    """Answer accuracy/macro-F1 vs gold labels, retrieval of the (rewritten) query, latency."""
    gold = [r["gold_label"] for r in rows]
    pred = [r["label"] for r in rows]
    out = {
        "n": len(rows),
        "accuracy": float(np.mean([g == p for g, p in zip(gold, pred, strict=True)])),
        "macro_f1": macro_f1(gold, pred),
        "unparsed": sum(p is None for p in pred),
        "empty_replies": sum(not r["raw"].strip() for r in rows),
        "special_token_replies": sum(has_special_token(r["raw"]) for r in rows),
        "special_token_rewrites": sum(r.get("rewrite_special_token", False) for r in rows),
        "pred_counts": {lab: pred.count(lab) for lab in LABELS},
        "gold_in_context": float(np.mean([r["gold_pmid"] in r["contexts"] for r in rows])),
        "cites_gold": float(np.mean([r["gold_pmid"] in r["cited"] for r in rows])),
    }
    for k in (1, 5, 10):
        out[f"recall@{k}"] = float(
            np.mean([recall_at_k(r["ranked"], [r["gold_pmid"]], k) for r in rows])
        )
    out["mrr@10"] = float(np.mean([mrr_at_k(r["ranked"], [r["gold_pmid"]], 10) for r in rows]))
    out["ndcg@10"] = float(np.mean([ndcg_at_k(r["ranked"], [r["gold_pmid"]], 10) for r in rows]))
    if any("usage" in r for r in rows):  # a hosted run: what it used
        out["usage"] = usage_totals(rows)
    stages = sorted({s for r in rows for s in r["timings_ms"]})
    out["latency_ms"] = {
        s: percentiles([r["timings_ms"][s] for r in rows if s in r["timings_ms"]]) for s in stages
    }
    return out


def open_run(rows_path: Path, config: dict) -> dict[str, dict]:
    """Prepare a resumable run; return the rows already done, keyed by qid.

    The run's config is stored next to the rows (`<name>.config.json`); resuming with a different
    config is refused, so rows from different settings never mix. A partial last line (a run cut
    off mid-write) is dropped and the file rewritten, so the next append starts on a clean line.
    """
    cfg_path = rows_path.with_suffix(".config.json")
    if not cfg_path.exists() and rows_path.with_suffix(".json").exists():
        raise SystemExit(f"{rows_path.stem} is the name of another kind of run; use a new --name")
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if old != config:
            diff = {
                k: (old.get(k), config.get(k))
                for k in config.keys() | old.keys()
                if old.get(k) != config.get(k)
            }
            raise SystemExit(
                f"{rows_path.name} was made with other settings {diff}; use a new --name"
            )
    else:
        cfg_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    done: dict[str, dict] = {}
    if not rows_path.exists():
        return done
    lines = rows_path.read_text(encoding="utf-8").splitlines()
    good = []
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break  # cut off mid-write: drop it
            raise
        good.append(line)
        done[row["qid"]] = row
    rows_path.write_text("".join(g + "\n" for g in good), encoding="utf-8", newline="\n")
    return done
