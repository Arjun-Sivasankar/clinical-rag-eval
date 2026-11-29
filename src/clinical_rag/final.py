"""Answer quality and the final five-row ablation, built from result files (standard library
only, so the results page builds without the models).

- `answers()`: the generated answers for all questions, with the best pipeline
- `ablation()`: one row per pipeline, with retrieval scores over all questions and RAGAS scores
  over the same first N questions for every row
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .hardware import describe

RETRIEVAL = "m3_retrieval_mac"
ANSWERS = "m3_generate_rerank"
# (label, system in the retrieval run, name of its `crag ragas` run)
ROWS = [
    ("BM25", "bm25", "m3_ragas_bm25"),
    ("Dense", "dense", "m3_ragas_dense"),
    ("Hybrid DBSF", "hybrid_dbsf", "m3_ragas_hybrid"),
    ("Hybrid + MedCPT reranking", "hybrid_dbsf+rerank_parent", "m3_ragas_rerank"),
    (
        "Hybrid + reranking + query rewriting",
        "hybrid_dbsf+rerank_parent@rewrite",
        "m3_ragas_rewrite",
    ),
]
METRICS = ("faithfulness", "context_recall", "answer_correctness")
# Settings that must be the same in every RAGAS run, so the rows can be compared.
SHARED = (
    "evaluator",
    "evaluator_revision",
    "evaluator_backend",
    "evaluator_hardware",
    "evaluator_thinking",
    "evaluator_stop",
    "evaluator_max_tokens",
    "concurrency",
    "embeddings",
    "embeddings_device",
    "ragas",
    "packages",
    "queries_sha256",
    "docs_sha256",
)


def _load(results_dir: Path, name: str) -> dict:
    return json.loads((results_dir / f"{name}.json").read_text(encoding="utf-8"))


def answers(results_dir: Path) -> dict | None:
    """The full answer run with the share of its most common gold label, or None if there is no
    run yet. Always giving that label would score the same accuracy."""
    if not (results_dir / f"{ANSWERS}.json").exists():
        return None
    run = _load(results_dir, ANSWERS)
    counts = _load(results_dir, "m1_corpus_and_indexing")["corpus"]["label_counts"]
    if sum(counts.values()) != run["summary"]["n"]:
        raise ValueError("the label counts and the answer run cover different questions")
    label = max(counts, key=counts.get)
    share = counts[label] / sum(counts.values())
    return {**run, "majority_label": label, "majority_accuracy": share}


def ablation(results_dir: Path) -> dict | None:
    """The five rows and the settings they share, or None until every run exists. Raises if the
    RAGAS runs differ in settings or question count, because then they can't share a table."""
    names = [name for _, _, name in ROWS]
    if not all((results_dir / f"{name}.json").exists() for name in (RETRIEVAL, *names)):
        return None
    retrieval = _load(results_dir, RETRIEVAL)
    systems = {s["system"]: s for s in retrieval["summaries"]}
    runs = {name: _load(results_dir, name) for name in names}
    first = runs[names[0]]
    for name, run in runs.items():
        for key in SHARED:
            if key not in run["meta"] or run["meta"][key] != first["meta"].get(key):
                raise ValueError(f"{name} and {names[0]} differ in {key}")
        if run["summary"]["n"] != first["summary"]["n"]:
            raise ValueError(f"{name} and {names[0]} have a different number of questions")
    rows = [
        {"label": label, "retrieval": systems[system], "ragas": runs[name]["summary"]}
        for label, system, name in ROWS
    ]
    return {
        "rows": rows,
        "n_retrieval": systems[ROWS[0][1]]["n_queries"],
        "n_ragas": first["summary"]["n"],
        "evaluation": first["meta"],
        "hardware": describe(retrieval["meta"]),
    }


def score(summary: dict, metric: str) -> str:
    """Mean score, with the number of scored answers if some couldn't be scored."""
    value, failed = summary[metric], summary[f"{metric}_failed"]
    if math.isnan(value):
        return "-"
    return f"{value:.3f}" + (f" (n={summary['n'] - failed})" if failed else "")


def answers_text(run: dict) -> str:
    s, m = run["summary"], run["meta"]
    lat = s["latency_ms"]["generate"]
    return (
        f"Pipeline: `{m['system']}` ({m['reranker']}), top {m['top_k']} abstracts. "
        f"Generator: `{m['model']}` ({m['backend']}; {m['generator_hardware']}). Retrieval was "
        f"run earlier ({m['retrieval_hardware']}).\n\n"
        "| Questions | Accuracy | Macro-F1 | Always "
        f'"{run["majority_label"]}" | Gold abstract in the context | Cites the gold abstract '
        "| No label found | Generation p50 / p95 (s) |\n"
        "|---|---|---|---|---|---|---|---|\n"
        f"| {s['n']:,} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} "
        f"| {run['majority_accuracy']:.3f} | {s['gold_in_context']:.3f} | {s['cites_gold']:.3f} "
        f"| {s['unparsed']} | {lat['p50'] / 1000:.1f} / {lat['p95'] / 1000:.1f} |\n"
    )


def ablation_text(table: dict) -> str:
    m = table["evaluation"]
    lines = [
        "| Pipeline | Recall@5 | nDCG@10 | Faithfulness | Context recall | Answer correctness "
        "| Retrieval p95 (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table["rows"]:
        ret, rag = r["retrieval"], r["ragas"]
        scores = " | ".join(score(rag, metric) for metric in METRICS)
        lines.append(
            f"| {r['label']} | {ret['recall@5']:.3f} | {ret['ndcg@10']:.3f} | {scores} "
            f"| {ret['latency_ms']['total']['p95']:.0f} |"
        )
    return "\n".join(lines) + (
        f"\n\nRecall@5, nDCG@10 and the retrieval p95 cover {table['n_retrieval']:,} questions "
        f"({table['hardware']}). The p95 doesn't include generating the answer. For the last "
        "row, it includes the rewriting time, which was measured separately and then added.\n\n"
        f"The RAGAS scores cover the first {table['n_ragas']} questions in dataset order, the "
        f"same ones in every row. RAGAS {m['ragas']}; evaluator `{m['evaluator']}` "
        f"({m['evaluator_backend']}; {m['evaluator_hardware']}); embeddings `{m['embeddings']}`. "
        "(n=...) is the number of answers scored, where some couldn't be.\n"
    )


def build(results_dir: Path) -> str:
    """Markdown for the README: the answer run and the ablation, as far as they exist."""
    parts = []
    if run := answers(results_dir):
        parts.append("### Answers to all questions\n\n" + answers_text(run))
    if table := ablation(results_dir):
        parts.append("### Final ablation with RAGAS\n\n" + ablation_text(table))
    return "\n".join(parts)
