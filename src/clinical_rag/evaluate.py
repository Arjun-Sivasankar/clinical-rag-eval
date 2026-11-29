"""Retrieval ablation: run each system over the labelled questions one query at a time (online
setting, batch size 1), score at abstract (PMID) level, and record per-stage latency."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .hardware import describe, hardware_info
from .metrics import mrr_at_k, ndcg_at_k, percentiles, recall_at_k
from .retrieve import Retriever

log = logging.getLogger(__name__)

KS = (1, 5, 10, 20)
# A system name with this ending searches with the rewritten query instead of the question.
REWRITE = "@rewrite"


def evaluate_systems(
    retriever: Retriever,
    systems: list[str],
    queries: pd.DataFrame,
    chunk_limit: int = 100,
    warmup: int = 10,
    rewrites: Mapping[str, dict] | None = None,
) -> list[tuple[dict, list[dict]]]:
    """Evaluate several systems interleaved query by query, so they share the same machine state.

    `rewrites` (qid -> {"query", "ms"}, from `crag rewrite`) is needed for systems that end in
    `@rewrite`. Their end-to-end time is the search plus the rewrite time saved earlier, because
    the model and Qdrant don't have to run at the same time.

    On a laptop GPU the clock and power state drift during a run; running systems one after the
    other would bias latency against whichever runs first. Every system is warmed up first, then
    for each query the systems run in an order rotated by one per query.
    """
    if len(set(systems)) != len(systems):
        raise ValueError(f"duplicate systems in {systems}")
    if any(s.endswith(REWRITE) for s in systems):
        missing = [q for q in queries["qid"] if q not in (rewrites or {})]
        if missing:
            raise ValueError(f"{len(missing)} questions have no rewritten query, e.g. {missing[0]}")

    def search(system: str, row):
        if not system.endswith(REWRITE):
            return retriever.search(system, row.question, limit=chunk_limit)
        rewrite = rewrites[row.qid]
        res = retriever.search(system.removesuffix(REWRITE), rewrite["query"], limit=chunk_limit)
        res.timings_ms["rewrite"] = rewrite["ms"]
        res.timings_ms["total"] += rewrite["ms"]
        return res

    rows = list(queries.itertuples(index=False))
    # Warm-up queries (model load, CUDA kernels, Qdrant caches) are not timed or scored.
    for row in rows[:warmup]:
        for system in systems:
            search(system, row)

    scores = {s: defaultdict(list) for s in systems}
    timings = {s: defaultdict(list) for s in systems}
    per_query: dict[str, list[dict]] = {s: [] for s in systems}
    for i, row in enumerate(tqdm(rows, desc="+".join(systems))):
        gold = [row.gold_pmid]
        order = systems[i % len(systems) :] + systems[: i % len(systems)]
        for system in order:
            res = search(system, row)
            ranked = res.ranked_pmids()
            sc = scores[system]
            for k in KS:
                sc[f"recall@{k}"].append(recall_at_k(ranked, gold, k))
            sc["mrr@10"].append(mrr_at_k(ranked, gold, 10))
            sc["ndcg@10"].append(ndcg_at_k(ranked, gold, 10))
            for stage, ms in res.timings_ms.items():
                timings[system][stage].append(ms)
            rank = ranked.index(row.gold_pmid) + 1 if row.gold_pmid in ranked else None
            per_query[system].append({"qid": row.qid, "gold_rank": rank, "top10": ranked[:10]})

    out = []
    for system in systems:
        summary = {"system": system, "n_queries": len(rows)}
        summary.update({m: float(np.mean(v)) for m, v in scores[system].items()})
        summary["latency_ms"] = {st: percentiles(v) for st, v in timings[system].items()}
        out.append((summary, per_query[system]))
    return out


def evaluate_system(
    retriever: Retriever,
    system: str,
    queries: pd.DataFrame,
    chunk_limit: int = 100,
    warmup: int = 10,
) -> tuple[dict, list[dict]]:
    return evaluate_systems(retriever, [system], queries, chunk_limit, warmup)[0]


def format_table(summaries: list[dict]) -> str:
    has_rerank = any("rerank" in s["latency_ms"] for s in summaries)
    cols = [
        "System",
        "Recall@1",
        "Recall@5",
        "Recall@10",
        "Recall@20",
        "MRR@10",
        "nDCG@10",
        "Search p50 / p95 (ms)",
    ]
    if has_rerank:
        cols.append("Rerank p50 / p95 (ms)")
    cols.append("End-to-end p50 / p95 (ms)")
    head = "| " + " | ".join(cols) + " |\n" + "|---" * len(cols) + "|\n"

    def pair(lat: dict, stage: str) -> str:
        return f"{lat[stage]['p50']:.1f} / {lat[stage]['p95']:.1f}" if stage in lat else "-"

    rows = []
    for s in summaries:
        lat = s["latency_ms"]
        cells = [s["system"]] + [
            f"{s[m]:.3f}"
            for m in ("recall@1", "recall@5", "recall@10", "recall@20", "mrr@10", "ndcg@10")
        ]
        cells.append(pair(lat, "search"))
        if has_rerank:
            cells.append(pair(lat, "rerank"))
        cells.append(pair(lat, "total"))
        rows.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def write_results(
    out_dir: Path, name: str, summaries: list[dict], per_query: dict[str, list[dict]], meta: dict
) -> Path:
    runs = out_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for system, rows in per_query.items():
        data = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (runs / f"{name}_{system}.jsonl").write_bytes(data)
        checksums[system] = hashlib.sha256(data).hexdigest()[:16]
    meta = {
        **meta,
        "runs_sha256": checksums,  # so a later stage knows the rows belong to this file
        "hardware": hardware_info(),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out_dir / f"{name}.json").write_text(
        json.dumps({"meta": meta, "summaries": summaries}, indent=2) + "\n", encoding="utf-8"
    )
    path = out_dir / f"{name}.md"
    path.write_text(render_markdown(name, summaries, meta), encoding="utf-8", newline="\n")
    return path


def render_markdown(name: str, summaries: list[dict], meta: dict) -> str:
    """Markdown report for one results file; `python -m clinical_rag.evaluate <json>` re-renders
    it from the JSON."""
    rerank = bool(meta.get("reranker"))
    rewrites = meta.get("rewrites")
    return (
        f"# {name}\n\n"
        f"Corpus: {meta.get('n_docs')} abstracts, {meta.get('n_chunks')} chunks. "
        f"Queries: {summaries[0]['n_queries']} PubMedQA expert-labelled questions. "
        f"Dense model: `{meta.get('dense_model')}`; sparse: `{meta.get('sparse_model')}`"
        + (
            f" (BM25 avg_len {meta['bm25_avg_len']:.1f} = corpus mean)"
            if meta.get("bm25_avg_len")
            else " (BM25 avg_len not recorded)"
        )
        + (
            f"; reranker: `{meta['reranker']}` (`+rerank`: top {meta.get('rerank_depth')} chunks; "
            f"`+rerank_parent`: top {meta.get('rerank_parents')} parent abstracts)"
            if rerank
            else ""
        )
        + ". "
        f"Hardware: {describe(meta)}; "
        f"Qdrant {meta.get('qdrant_server', '')} at `{meta.get('qdrant_location')}`.\n\n"
        "Scored at abstract level (best chunk per PMID) over the top "
        f"{meta.get('chunk_limit')} retrieved chunks; one gold abstract per question, so "
        "Recall@k = Hit@k. Latency: one query at a time; *search* is the Qdrant call"
        + ("; *rerank* is the batched cross-encoder pass" if rerank else "")
        + "; *end-to-end* adds query encoding.\n\n"
        + (
            f"Systems ending in `{REWRITE}` search with a query rewritten by "
            f"`{rewrites['model']}` ({rewrites['backend']}; {rewrites['generator_hardware']}). "
            "The rewriting ran earlier, on its own. Its saved time is added to their end-to-end "
            "time, so that total wasn't measured in one go.\n\n"
            if rewrites
            else ""
        )
        + format_table(summaries)
        + f"\nGenerated {meta['finished_utc']} by `crag eval-retrieval`.\n"
    )


def _rerender(json_path: Path) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    md = render_markdown(json_path.stem, data["summaries"], data["meta"])
    json_path.with_suffix(".md").write_text(md, encoding="utf-8", newline="\n")


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        _rerender(Path(arg))
