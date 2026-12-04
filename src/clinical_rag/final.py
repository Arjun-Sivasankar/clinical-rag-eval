"""Answer quality and the final five-row ablation, built from result files (standard library
only, so the results page builds without the models).

- `answers()`: the generated answers for all questions, with the best pipeline
- `ablation()`: one row per pipeline, with retrieval scores over all questions and RAGAS scores
  over the same first N questions for every row
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .hardware import describe

RETRIEVAL = "m3_retrieval_mac"
ANSWERS = "m3_generate_rerank"
JUDGE = "m3_judge_validate_qwen3-4b-4bit"
LABELS = ("yes", "no", "maybe")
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
# Planned questions per row: the first ones in dataset order. Chosen from a timing sample
# (results/m3_ragas_timing.json), not from any scores.
RAGAS_N = 30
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


# The same, for the runs that generated the answers.
GENERATOR = (
    "model",
    "model_revision",
    "backend",
    "generator_hardware",
    "top_k",
    "max_tokens",
    "stop",
    "prompt_sha256",
)


def _load(results_dir: Path, name: str) -> dict:
    return json.loads((results_dir / f"{name}.json").read_text(encoding="utf-8"))


def answers(results_dir: Path) -> dict | None:
    """The full answer run, plus the accuracy and macro-F1 of always giving the most common gold
    label, or None if there is no run yet."""
    if not (results_dir / f"{ANSWERS}.json").exists():
        return None
    run = _load(results_dir, ANSWERS)
    counts = _load(results_dir, "m1_corpus_and_indexing")["corpus"]["label_counts"]
    if sum(counts.values()) != run["summary"]["n"]:
        raise ValueError("the label counts and the answer run cover different questions")
    label = max(counts, key=counts.get)
    share = counts[label] / sum(counts.values())
    # That label's F1 has precision = its share and recall = 1. The other labels' F1 is 0.
    macro_f1 = 2 * share / (1 + share) / len(counts)
    return {
        **run,
        "majority_label": label,
        "majority_accuracy": share,
        "majority_macro_f1": macro_f1,
    }


def _same(name: str, meta: dict, first_name: str, first: dict, keys: tuple[str, ...]) -> None:
    for key in keys:
        if key not in meta or meta[key] != first.get(key):
            raise ValueError(f"{name} and {first_name} differ in {key}")


def _check_row(
    results_dir: Path, retrieval: dict, system: str, name: str, ragas: dict
) -> tuple[str, dict]:
    """Follow one row from its RAGAS run to the exact answers and retrieval rows it used.
    Returns the name and the settings of its answer run."""
    generations = ragas["generations"]
    data = (results_dir / f"{generations}.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest()[:16] != ragas["generations_sha256"]:
        raise ValueError(f"{name} scored another version of {generations}.jsonl")
    gen = _load(results_dir, generations)["meta"]
    if gen["system"] != system:
        raise ValueError(f"{name} scored answers for {gen['system']}, not {system}")
    if gen.get("retrieval_sha256") != retrieval["runs_sha256"][system]:
        raise ValueError(f"{generations} didn't use the {system} rows of {RETRIEVAL}")
    for key in ("queries_sha256", "docs_sha256"):
        if not ragas[key] == gen[key] == retrieval[key]:
            raise ValueError(f"{name}, {generations} and {RETRIEVAL} differ in {key}")
    qids = [json.loads(line)["qid"] for line in data.decode("utf-8").splitlines()[:RAGAS_N]]
    if len(qids) != RAGAS_N or ragas["question_ids"] != qids:
        raise ValueError(f"{name} doesn't cover the first {RAGAS_N} questions")
    return generations, gen


def ablation(results_dir: Path) -> dict | None:
    """The five rows and the settings they share, or None until every run exists. Raises if a
    row's runs don't belong together, or if two rows can't be compared."""
    names = [name for _, _, name in ROWS]
    if not all((results_dir / f"{name}.json").exists() for name in (RETRIEVAL, *names)):
        return None
    retrieval = _load(results_dir, RETRIEVAL)
    systems = {s["system"]: s for s in retrieval["summaries"]}
    runs = {name: _load(results_dir, name) for name in names}
    first = runs[names[0]]["meta"]
    first_gen: tuple[str, dict] | None = None
    rows = []
    for label, system, name in ROWS:
        meta, summary = runs[name]["meta"], runs[name]["summary"]
        _same(name, meta, names[0], first, SHARED)
        gen_name, gen = _check_row(results_dir, retrieval["meta"], system, name, meta)
        first_gen = first_gen or (gen_name, gen)
        _same(gen_name, gen, *first_gen, GENERATOR)
        if meta["question_ids"] != first["question_ids"] or summary["n"] != RAGAS_N:
            raise ValueError(f"{name} and {names[0]} cover different questions")
        if systems[system]["n_queries"] != systems[ROWS[0][1]]["n_queries"]:
            raise ValueError(f"{system} covers another number of questions")
        rows.append({"label": label, "retrieval": systems[system], "ragas": summary})
    return {
        "rows": rows,
        "n_retrieval": systems[ROWS[0][1]]["n_queries"],
        "evaluation": first,
        "generator": first_gen[1],
        "hardware": describe(retrieval["meta"]),
    }


def score(summary: dict, metric: str) -> str:
    """Mean score. If some planned answers couldn't be scored, also how many were."""
    value, failed = summary[metric], summary[f"{metric}_failed"]
    mean = "-" if math.isnan(value) else f"{value:.3f}"
    return mean + (f" ({summary['n'] - failed}/{summary['n']})" if failed else "")


def answers_text(run: dict) -> str:
    s, m = run["summary"], run["meta"]
    lat = s["latency_ms"]["generate"]
    return (
        f"Pipeline: `{m['system']}` ({m['reranker']}), top {m['top_k']} abstracts. "
        f"Generator: `{m['model']}` ({m['backend']}; {m['generator_hardware']}). Retrieval was "
        f"run earlier ({m['retrieval_hardware']}).\n\n"
        "| Questions | Accuracy | Macro-F1 | Accuracy / macro-F1 of always saying "
        f'"{run["majority_label"]}" | Gold abstract in the context | Cites the gold abstract '
        "| No label found | Generation p50 / p95 (s) |\n"
        "|---|---|---|---|---|---|---|---|\n"
        f"| {s['n']:,} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} "
        f"| {run['majority_accuracy']:.3f} / {run['majority_macro_f1']:.3f} "
        f"| {s['gold_in_context']:.3f} | {s['cites_gold']:.3f} "
        f"| {s['unparsed']} | {lat['p50'] / 1000:.1f} / {lat['p95'] / 1000:.1f} |\n"
    )


def ablation_text(table: dict) -> str:
    m, g = table["evaluation"], table["generator"]
    failed = any(r["ragas"][f"{metric}_failed"] for r in table["rows"] for metric in METRICS)
    scored = (
        f"A score followed by (k/{RAGAS_N}) is the mean of the k answers that could be scored. "
        "Such means can cover different answers, so compare them with care."
        if failed
        else "Every answer could be scored on all three."
    )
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
        f"The RAGAS scores cover the first {RAGAS_N} questions in dataset order, the same ones "
        f"in every row. Answers come from `{g['model']}` ({g['backend']}; "
        f"{g['generator_hardware']}), with the top {g['top_k']} abstracts. RAGAS {m['ragas']}; "
        f"evaluator `{m['evaluator']}` ({m['evaluator_backend']}; {m['evaluator_hardware']}); "
        f"embeddings `{m['embeddings']}`. The evaluator hasn't been checked against experts. "
        f"{scored} With {RAGAS_N} questions, small differences can be chance.\n"
    )


def judge_text(results_dir: Path) -> str:
    """The judge's agreement with the experts' labels, or "" if the check hasn't run."""
    if not (results_dir / f"{JUDGE}.json").exists():
        return ""
    data = _load(results_dir, JUDGE)
    a, m, table = data["agreement"], data["meta"], data["agreement"]["confusion"]
    if sum(sum(row.values()) for row in table.values()) != a["n"]:
        raise ValueError(f"{JUDGE}'s table and its number of questions differ")
    said = {label: sum(table[gold][label] for gold in LABELS) for label in LABELS}
    committed = said["yes"] + said["no"]
    agreed = table["yes"]["yes"] + table["no"]["no"]
    experts = sum(table["maybe"].values())
    lines = [
        "| Experts' label | Judge: yes | Judge: no | Judge: maybe | No label found |",
        "|---|---|---|---|---|",
        *(
            f"| {gold} | {table[gold]['yes']} | {table[gold]['no']} | {table[gold]['maybe']} "
            f"| {table[gold]['none']} |"
            for gold in LABELS
        ),
    ]
    return (
        f"Judge: `{m['model']}` ({m['backend']}; {m['judge_hardware']}). For each of "
        f"{a['n']:,} questions, it read the question and the article's own conclusion, and said "
        "whether that conclusion answers yes, no or maybe. This checks the judge, not the "
        "pipeline's answers.\n\n"
        "| Questions | Agrees with the experts | Cohen's kappa | Says maybe | p50 / p95 (ms) |\n"
        "|---|---|---|---|---|\n"
        f"| {a['n']:,} | {a['accuracy']:.3f} | {a['cohen_kappa']:.3f} | {said['maybe']} "
        f"| {a['latency_ms']['p50']:.0f} / {a['latency_ms']['p95']:.0f} |\n\n"
        + "\n".join(lines)
        + f"\n\nThe judge says maybe {said['maybe']} times, and the experts {experts} times. When "
        f"it says yes or no ({committed} times), it agrees with the experts {agreed} times. "
        "Cohen's kappa is agreement beyond chance: 0 is chance, and 1 is full agreement.\n"
    )


def build(results_dir: Path) -> str:
    """Markdown for the README: the answer run, the ablation and the judge check, as far as they
    exist."""
    parts = []
    if run := answers(results_dir):
        parts.append("### Answers to all questions\n\n" + answers_text(run))
    if table := ablation(results_dir):
        parts.append("### Final ablation with RAGAS\n\n" + ablation_text(table))
    if judge := judge_text(results_dir):
        parts.append("### Checking the LLM judge against the experts\n\n" + judge)
    return "\n".join(parts)
