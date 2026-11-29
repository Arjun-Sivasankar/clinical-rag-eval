"""Build the combined ablation table (results/summary.md) from the result JSON files, so the README
table is generated from runs, never typed by hand."""

from __future__ import annotations

import json
from pathlib import Path

from . import final
from .config import get_settings
from .hardware import describe

# (label, result file stem, system name inside that file)
ROWS = [
    ("BM25 (Qdrant sparse, IDF)", "m1_retrieval", "bm25"),
    ("Dense (bge-small-en-v1.5)", "m1_retrieval", "dense"),
    ("Hybrid, RRF fusion", "m1_retrieval", "hybrid_rrf"),
    ("Hybrid, DBSF fusion", "m1_retrieval", "hybrid_dbsf"),
    (
        "Hybrid DBSF + bge-reranker-base, chunks",
        "m2_rerank_bge-reranker-base",
        "hybrid_dbsf+rerank",
    ),
    (
        "Hybrid DBSF + bge-reranker-base, abstracts",
        "m2_rerank_bge-reranker-base",
        "hybrid_dbsf+rerank_parent",
    ),
    (
        "Hybrid DBSF + MiniLM-L6 (ms-marco), chunks",
        "m2_rerank_ms-marco-MiniLM-L6-v2",
        "hybrid_dbsf+rerank",
    ),
    (
        "Hybrid DBSF + MiniLM-L6 (ms-marco), abstracts",
        "m2_rerank_ms-marco-MiniLM-L6-v2",
        "hybrid_dbsf+rerank_parent",
    ),
    (
        "Hybrid DBSF + MedCPT cross-encoder, chunks",
        "m2_rerank_MedCPT-Cross-Encoder",
        "hybrid_dbsf+rerank",
    ),
    (
        "Hybrid DBSF + MedCPT cross-encoder, abstracts",
        "m2_rerank_MedCPT-Cross-Encoder",
        "hybrid_dbsf+rerank_parent",
    ),
    # M3: the five rows of the final ablation, measured again on one Mac
    ("BM25 (Qdrant sparse, IDF)", "m3_retrieval_mac", "bm25"),
    ("Dense (bge-small-en-v1.5)", "m3_retrieval_mac", "dense"),
    ("Hybrid, DBSF fusion", "m3_retrieval_mac", "hybrid_dbsf"),
    (
        "Hybrid DBSF + MedCPT cross-encoder, abstracts",
        "m3_retrieval_mac",
        "hybrid_dbsf+rerank_parent",
    ),
    (
        "Query rewriting (Qwen3-1.7B) + hybrid DBSF + MedCPT, abstracts",
        "m3_retrieval_mac",
        "hybrid_dbsf+rerank_parent@rewrite",
    ),
]


def _pair(lat: dict, stage: str) -> str:
    return f"{lat[stage]['p50']:.0f} / {lat[stage]['p95']:.0f}" if stage in lat else "-"


def collect(results_dir: Path) -> list[dict]:
    """One dict per table row: label, source file, the hardware, device and precision it ran on,
    the Qdrant version, and that system's summary."""
    cache: dict[str, dict] = {}
    rows = []
    for label, stem, system in ROWS:
        path = results_dir / f"{stem}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run the evaluation that writes it")
        if stem not in cache:
            cache[stem] = json.loads(path.read_text(encoding="utf-8"))
        data = cache[stem]
        meta = data["meta"]
        s = next(x for x in data["summaries"] if x["system"] == system)
        rows.append(
            {
                "label": label,
                "source": stem,
                "hardware": describe(meta),
                "qdrant": meta.get("qdrant_server"),
                "rewrites": meta.get("rewrites") if system.endswith("@rewrite") else None,
                **s,
            }
        )
    return rows


def by_hardware(rows: list[dict]) -> dict[str, list[dict]]:
    """Rows grouped by hardware, device and precision, in the order they first appear. Latencies
    are only comparable inside a group, so each group gets its own table."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["hardware"], []).append(r)
    return groups


def _table(rows: list[dict]) -> str:
    lines = [
        "| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 "
        "| Rerank p50 / p95 (ms) | End-to-end p50 / p95 (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in rows:
        lat = s["latency_ms"]
        lines.append(
            f"| {s['label']} | {s['recall@1']:.3f} | {s['recall@5']:.3f} | {s['recall@10']:.3f} "
            f"| {s['mrr@10']:.3f} | {s['ndcg@10']:.3f} | {_pair(lat, 'rerank')} "
            f"| {_pair(lat, 'total')} |"
        )
    return "\n".join(lines)


def rewrite_note(rows: list[dict]) -> str:
    """How the query-rewriting rows were measured; empty if there are none."""
    rewrites = next((r["rewrites"] for r in rows if r["rewrites"]), None)
    if not rewrites:
        return ""
    return (
        f"Queries were rewritten by {rewrites['model']} ({rewrites['backend']}; "
        f"{rewrites['generator_hardware']}) in an earlier run. Its saved time is added to the "
        "end-to-end time, so that total wasn't measured in one go. The rewriting may not "
        "reproduce exactly (see the README's caveats)."
    )


def build(results_dir: Path) -> str:
    parts = []
    for hw, rows in by_hardware(collect(results_dir)).items():
        note = rewrite_note(rows)
        parts.append(f"{_table(rows)}\n\nHardware: {hw}.{' ' + note if note else ''}\n")
    return "\n".join(parts)


START, END = "<!-- results:start -->", "<!-- results:end -->"
ANSWERS = ("<!-- answers:start -->", "<!-- answers:end -->")
NO_ANSWERS = "No answer runs have finished yet."


def splice(readme: str, table: str, markers: tuple[str, str] = (START, END)) -> str:
    """Replace the block between two markers in the README with `table`."""
    start, end = markers
    a, b = readme.index(start) + len(start), readme.index(end)
    return readme[:a] + "\n" + table.rstrip("\n") + "\n" + readme[b:]


def main() -> None:
    from .config import REPO_ROOT

    s = get_settings()
    text, answers = build(s.results_dir), final.build(s.results_dir)
    summary = text + (f"\n{answers}" if answers else "")
    (s.results_dir / "summary.md").write_text(summary, encoding="utf-8", newline="\n")
    readme = REPO_ROOT / "README.md"
    if readme.exists() and START in (content := readme.read_text(encoding="utf-8")):
        if not all(marker in content for marker in ANSWERS):
            raise SystemExit(f"README.md has no {ANSWERS[0]} and {ANSWERS[1]} markers")
        content = splice(content, text)
        content = splice(content, answers or NO_ANSWERS, ANSWERS)
        readme.write_text(content, encoding="utf-8", newline="\n")
    print(summary)


if __name__ == "__main__":
    main()
