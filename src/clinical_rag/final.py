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
# the same questions and abstracts, answered by a hosted model, and the paired comparison
HOSTED_ANSWERS = "m3_generate_rerank_deepseek-v4.1-flash"
ANSWER_COMPARISON = "m3_significance_answers"
# what must match for the two answer runs to be compared
SAME_INPUT = (
    "system",
    "top_k",
    "retrieval_sha256",
    "prompt_sha256",
    "queries_sha256",
    "docs_sha256",
)
JUDGE = "m3_judge_validate_qwen3-4b-4bit"
# every judge check, in the order the README shows them
JUDGES = (JUDGE, "m3_judge_validate_glm-5.3", "m3_judge_validate_glm-5.3-flash")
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
# every pipeline answered by the hosted model, in the order of ROWS, and the comparison of each
# with the reranking row (HOSTED_ANSWERS)
HOSTED_ROWS = [
    (label, system, f"m3_generate_{short}_deepseek-v4.1-flash")
    for (label, system, _), short in zip(
        ROWS, ("bm25", "dense", "hybrid", "rerank", "rewrite"), strict=True
    )
]
HOSTED_BASE = 3
HOSTED_PIPELINES = "m3_significance_answers_pipelines"
# the same answers as ROWS, scored again with a hosted evaluator, and each row compared with the
# reranking row
EVALUATOR = "glm-5.3-flash"
EVALUATOR_JUDGE = f"m3_judge_validate_{EVALUATOR}"
EVALUATOR_ROWS = [(label, system, f"{name}_{EVALUATOR}") for label, system, name in ROWS]
EVALUATOR_COMPARISON = f"m3_ragas_significance_{EVALUATOR}"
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


def ablation(results_dir: Path, rows_spec: list[tuple[str, str, str]] = ROWS) -> dict | None:
    """The five rows and the settings they share, or None until every run exists. Raises if a
    row's runs don't belong together, or if two rows can't be compared."""
    names = [name for _, _, name in rows_spec]
    if not all((results_dir / f"{name}.json").exists() for name in (RETRIEVAL, *names)):
        return None
    retrieval = _load(results_dir, RETRIEVAL)
    systems = {s["system"]: s for s in retrieval["summaries"]}
    runs = {name: _load(results_dir, name) for name in names}
    first = runs[names[0]]["meta"]
    first_gen: tuple[str, dict] | None = None
    rows = []
    for label, system, name in rows_spec:
        meta, summary = runs[name]["meta"], runs[name]["summary"]
        _same(name, meta, names[0], first, SHARED)
        gen_name, gen = _check_row(results_dir, retrieval["meta"], system, name, meta)
        first_gen = first_gen or (gen_name, gen)
        _same(gen_name, gen, *first_gen, GENERATOR)
        if meta["question_ids"] != first["question_ids"] or summary["n"] != RAGAS_N:
            raise ValueError(f"{name} and {names[0]} cover different questions")
        if systems[system]["n_queries"] != systems[rows_spec[0][1]]["n_queries"]:
            raise ValueError(f"{system} covers another number of questions")
        rows.append(
            {
                "label": label,
                "retrieval": systems[system],
                "ragas": summary,
                "generations": gen_name,
            }
        )
    return {
        "rows": rows,
        "n_retrieval": systems[rows_spec[0][1]]["n_queries"],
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


def _cut_off(results_dir: Path, name: str, max_tokens: int | None) -> tuple[int, int] | None:
    """(replies with no label that used the whole reply limit, those of them that spent it
    all on reasoning), or None without the rows."""
    path = results_dir / f"{name}.jsonl"
    if max_tokens is None or not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    cut = [
        r.get("usage", {})
        for r in rows
        if r["judge"] is None and r.get("usage", {}).get("output", 0) >= max_tokens
    ]
    return len(cut), sum(u.get("reasoning", 0) >= max_tokens for u in cut)


def _reasoning(meta: dict, usage: dict) -> str:
    """Local runs always send enable_thinking=False; hosted ones keep the API's default, so
    how much they reason is shown as the reported reasoning tokens per call."""
    if "provider" not in meta:
        return "off"
    if not usage.get("reasoning"):
        return "none"
    return f"on ({usage['reasoning'] / usage['calls']:,.0f} tokens per call)"


def judge_text(results_dir: Path) -> str:
    """Each judge's agreement with the experts' labels, or "" if no check has run."""
    names = [name for name in JUDGES if (results_dir / f"{name}.json").exists()]
    if not names:
        return ""
    rows, tables, notes, baselines, prompts = [], [], [], set(), set()
    for name in names:
        data = _load(results_dir, name)
        a, m, table = data["agreement"], data["meta"], data["agreement"]["confusion"]
        if sum(sum(row.values()) for row in table.values()) != a["n"]:
            raise ValueError(f"{name}'s table and its number of questions differ")
        said = {label: sum(table[gold][label] for gold in LABELS) for label in LABELS}
        committed = said["yes"] + said["no"]
        agreed = table["yes"]["yes"] + table["no"]["no"]
        experts = {gold: sum(table[gold].values()) for gold in LABELS}
        baselines.add((a["n"], experts["yes"]))
        # runs before PR #52 didn't save the prompt's checksum
        prompts.add(m.get("prompt_sha256"))
        usage = m.get("usage", {})
        # local runs always send enable_thinking=False; hosted ones keep the API's default
        reasoning = _reasoning(m, usage)
        cost = f"${usage['list_cost']:.2f}" if "list_cost" in usage else "none (local)"
        rows.append(
            f"| `{m['model']}` | {m['backend']}; {m['judge_hardware']} | {reasoning} "
            f"| {m.get('max_tokens', 32):,} | {a['n']:,} "  # runs before PR #52: fixed 32
            f"| {a['accuracy']:.3f} | {a['cohen_kappa']:.3f} | {said['maybe']} "
            f"| {a.get('unparsed', 0)} "
            f"| {a['latency_ms']['p50']:.0f} / {a['latency_ms']['p95']:.0f} | {cost} |"
        )
        tables.append(
            "\n".join(
                [
                    f"`{m['model']}`:\n",
                    "| Experts' label | Judge: yes | Judge: no | Judge: maybe | No label found |",
                    "|---|---|---|---|---|",
                    *(
                        f"| {gold} | {table[gold]['yes']} | {table[gold]['no']} "
                        f"| {table[gold]['maybe']} | {table[gold]['none']} |"
                        for gold in LABELS
                    ),
                ]
            )
        )
        note = (
            f"`{m['model']}` says maybe {said['maybe']} times, and the experts "
            f"{experts['maybe']} times. When it says yes or no ({committed} times), it agrees "
            f"with the experts {agreed} times."
        )
        cut = _cut_off(results_dir, name, m.get("max_tokens"))
        if a.get("unparsed") and cut is not None:
            whole, reasoning_only = cut
            note += (
                f" {a['unparsed']} replies had no label, and {whole} of them used the whole "
                f"limit of {m['max_tokens']:,} tokens"
                + (" while still reasoning." if whole and reasoning_only == whole else ".")
            )
        if {"calls", "input", "output", "list_cost", "allowance"} <= usage.keys():
            note += (
                f" Its {usage['calls']:,} calls used {usage['input']:,} input and "
                f"{usage['output']:,} output tokens ({usage.get('reasoning', 0):,} of them "
                f"reasoning), as the API reported them: ${usage['list_cost']:.2f} at the "
                f"provider's list price, and ${usage['allowance']:.2f} of the plan's allowance "
                f"({m['backend']})."
            )
        notes.append(note)
    if len(prompts - {None}) > 1:
        raise ValueError("the judges got different prompts: the table would need to say so")
    if None in prompts and len(names) > 1:
        same_prompt = (
            " Not every run saved its prompt's checksum, so these results alone don't show that"
            " the judges got the same prompt."
        )
    elif len(names) > 1:
        same_prompt = " Every judge got the same prompt, by its saved checksum."
    else:
        same_prompt = ""
    if len(baselines) == 1:
        ((n, yes),) = baselines
        baseline = (
            f' Always saying "yes" would agree with the experts on {yes:,} of {n:,} questions '
            f"({yes / n:.3f}), with a kappa of 0."
        )
    else:
        baseline = ""
    return (
        "For each question, a judge read the question and the article's own conclusion, and "
        "said whether that conclusion answers yes, no or maybe. This checks the judges, not the "
        "pipeline's answers." + same_prompt + baseline + "\n\n"
        "| Judge | Where it ran | Reasoning | Reply limit (tokens) | Questions "
        "| Agrees with the experts | Cohen's kappa | Says maybe | No label found "
        "| p50 / p95 (ms) | API cost (list price) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(rows)
        + "\n\n"
        + "\n\n".join(tables)
        + "\n\n"
        + " ".join(notes)
        + " Cohen's kappa is agreement beyond chance: 0 is chance, and 1 is full agreement.\n"
    )


def hosted_text(results_dir: Path) -> str:
    """The local and the hosted model on the same questions and abstracts, or "" before the
    hosted run exists."""
    if not (results_dir / f"{HOSTED_ANSWERS}.json").exists():
        return ""
    runs = [_load(results_dir, ANSWERS), _load(results_dir, HOSTED_ANSWERS)]
    _same(HOSTED_ANSWERS, runs[1]["meta"], ANSWERS, runs[0]["meta"], SAME_INPUT)
    (cmp,) = _load(results_dir, ANSWER_COMPARISON)
    if (cmp["base"], cmp["new"]) != (ANSWERS, HOSTED_ANSWERS):
        raise ValueError(f"{ANSWER_COMPARISON} compares other runs")
    lines = [
        "| Generator | Where it ran | Reasoning | Reply limit | Accuracy | Macro-F1 | Says maybe "
        "| Cites the gold abstract | No label found | Generation p50 / p95 (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        s, m = run["summary"], run["meta"]
        lat = s["latency_ms"]["generate"]
        reasoning = _reasoning(m, s.get("usage", {}))
        lines.append(
            f"| `{m['model']}` | {m['generator_hardware']} | {reasoning} | {m['max_tokens']:,} "
            f"| {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {s['pred_counts']['maybe']} "
            f"| {s['cites_gold']:.3f} | {s['unparsed']} "
            f"| {lat['p50'] / 1000:.1f} / {lat['p95'] / 1000:.1f} |"
        )
    hosted, acc, f1 = runs[1], cmp["accuracy"], cmp["macro_f1"]
    u, mc = hosted["summary"]["usage"], cmp["mcnemar_accuracy"]
    return (
        f"Both models got the same {cmp['n_queries']:,} questions, the same top "
        f"{hosted['meta']['top_k']} abstracts for each (`{hosted['meta']['system']}`, from the "
        "saved search) and the same prompt.\n\n"
        + "\n".join(lines)
        + f"\n\nGoing from the local model to `{hosted['meta']['model']}` changes accuracy by "
        f"{acc['diff'] * 100:+.1f} points (95% interval {acc['ci95'][0] * 100:+.1f} to "
        f"{acc['ci95'][1] * 100:+.1f}) and macro-F1 by {f1['diff']:+.3f} ({f1['ci95'][0]:+.3f} "
        f"to {f1['ci95'][1]:+.3f}). "
        f"The hosted model answers {mc['gained']} questions correctly that the local model "
        f"gets wrong, and {mc['lost']} the other way round "
        f"(exact McNemar p = {mc['p_value']:.0e}). Its "
        f"{u['calls']:,} calls used {u['input']:,} input and {u['output']:,} output tokens "
        f"({u['reasoning']:,} of them reasoning), as the API reported them: "
        f"${u['list_cost']:.2f} at the provider's list price, and ${u['allowance']:.2f} of the "
        f"plan's allowance ({hosted['meta']['backend']}). Its times include the network and an "
        "unknown server, so they can't be compared with the Mac's.\n"
    )


def _points(diff: float, ci: list[float]) -> str:
    return f"{diff * 100:+.1f} ({ci[0] * 100:+.1f} to {ci[1] * 100:+.1f})"


def hosted_pipelines_text(results_dir: Path) -> str:
    """The hosted model's answers for every pipeline, each compared with hybrid + reranking, or ""
    until every run exists."""
    names = [name for _, _, name in HOSTED_ROWS]
    if not all((results_dir / f"{name}.json").exists() for name in names):
        return ""
    retrieval = _load(results_dir, RETRIEVAL)
    systems = {s["system"]: s for s in retrieval["summaries"]}
    runs = {name: _load(results_dir, name) for name in names}
    base = names[HOSTED_BASE]
    first = runs[base]["meta"]
    for _, system, name in HOSTED_ROWS:
        meta = runs[name]["meta"]
        if meta["system"] != system:
            raise ValueError(f"{name} answered for {meta['system']}, not {system}")
        if meta.get("retrieval_sha256") != retrieval["meta"]["runs_sha256"][system]:
            raise ValueError(f"{name} didn't use the {system} rows of {RETRIEVAL}")
        _same(name, meta, RETRIEVAL, retrieval["meta"], ("queries_sha256", "docs_sha256"))
        _same(name, meta, base, first, (*GENERATOR, "provider"))
    comparisons = _load(results_dir, HOSTED_PIPELINES)
    others = [name for name in names if name != base]
    if [(c["base"], c["new"]) for c in comparisons] != [(base, name) for name in others]:
        raise ValueError(f"{HOSTED_PIPELINES} compares other runs")
    against = {c["new"]: c for c in comparisons}
    lines = [
        "| Pipeline | Recall@1 (search) | Gold abstract in the context | Accuracy | Macro-F1 "
        "| Cites the gold abstract | No label found | Accuracy vs hybrid + reranking, points "
        "(95% interval) | McNemar p (Holm) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, system, name in HOSTED_ROWS:
        s = runs[name]["summary"]
        c = against.get(name)
        diff = _points(c["accuracy"]["diff"], c["accuracy"]["ci95"]) if c else "(baseline)"
        p = f"{c['mcnemar_accuracy']['p_holm']:.3f}" if c else "-"
        lines.append(
            f"| {label} | {systems[system]['recall@1']:.3f} | {s['gold_in_context']:.3f} "
            f"| {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {s['cites_gold']:.3f} "
            f"| {s['unparsed']} | {diff} | {p} |"
        )
    allowance = sum(runs[n]["summary"]["usage"]["allowance"] for n in names)
    list_cost = sum(runs[n]["summary"]["usage"]["list_cost"] for n in names)
    rewrites = retrieval["meta"].get("rewrites")
    if not rewrites or runs[names[-1]]["meta"].get("rewrites") != rewrites:
        raise ValueError(f"{names[-1]} doesn't name the rewrites {RETRIEVAL} searched with")
    return (
        f"`{first['model']}` ({first['generator_hardware']}) answered all "
        f"{runs[base]['summary']['n']:,} questions for each pipeline, from the top "
        f"{first['top_k']} abstracts its search saved, with the same prompt. Recall@1 is the "
        f"search's own score ({describe(retrieval['meta'])}). Each pipeline is compared with "
        "hybrid + reranking on the same questions: the difference in accuracy with a paired "
        "bootstrap 95% interval, and an exact McNemar test, Holm-adjusted across the "
        f"{len(comparisons)} comparisons (the intervals aren't adjusted).\n\n"
        + "\n".join(lines)
        + f"\n\nThe rewriting row searched with the queries of `{rewrites['run']}`. The "
        f"{len(names)} runs used ${list_cost:.2f} at the provider's list price, and "
        f"${allowance:.2f} of the plan's allowance. Their times aren't shown.\n"
    )


def _rows(results_dir: Path, name: str) -> list[dict]:
    text = (results_dir / f"{name}.jsonl").read_text("utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    vx, vy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy) if vx and vy else float("nan")


def _diff(c: dict) -> str:
    return f"{c['diff']:+.3f} ({c['ci95'][0]:+.2f} to {c['ci95'][1]:+.2f})"


def evaluator_text(results_dir: Path) -> str:
    """The same answers scored by the hosted evaluator, next to the local evaluator's scores,
    each row compared with hybrid + reranking, or "" until every run exists."""
    table = ablation(results_dir, EVALUATOR_ROWS)
    local = ablation(results_dir)
    if table is None or local is None:
        return ""
    for new, old in zip(table["rows"], local["rows"], strict=True):
        if new["generations"] != old["generations"]:
            raise ValueError(f"{new['label']}: the two evaluators scored different answers")
    names = [name for _, _, name in EVALUATOR_ROWS]
    base = names[HOSTED_BASE]
    comparisons = _load(results_dir, EVALUATOR_COMPARISON)
    others = [name for name in names if name != base]
    if [(c["base"], c["new"]) for c in comparisons] != [(base, name) for name in others]:
        raise ValueError(f"{EVALUATOR_COMPARISON} compares other runs")
    against = {c["new"]: c for c in comparisons}
    m = table["evaluation"]
    lines = [
        "| Pipeline | Faithfulness | Context recall | Answer correctness "
        "| Faithfulness, 4B | Context recall, 4B | Answer correctness, 4B |",
        "|---|---|---|---|---|---|---|",
    ]
    diffs = [
        "| Pipeline | Faithfulness | Context recall | Answer correctness |",
        "|---|---|---|---|",
    ]
    for (label, _, name), new, old in zip(
        EVALUATOR_ROWS, table["rows"], local["rows"], strict=True
    ):
        flash = " | ".join(score(new["ragas"], metric) for metric in METRICS)
        small = " | ".join(score(old["ragas"], metric) for metric in METRICS)
        lines.append(f"| {label} | {flash} | {small} |")
        if c := against.get(name):
            diffs.append(
                f"| {label} | " + " | ".join(_diff(c[metric]) for metric in METRICS) + " |"
            )
    pairs = []
    for metric in METRICS:
        xs, ys = [], []
        for (_, _, new_name), (_, _, old_name) in zip(EVALUATOR_ROWS, ROWS, strict=True):
            new_rows = {r["qid"]: r for r in _rows(results_dir, new_name)}
            for r in _rows(results_dir, old_name):
                a, b = r.get(metric), new_rows.get(r["qid"], {}).get(metric)
                if a is not None and b is not None and not (math.isnan(a) or math.isnan(b)):
                    xs.append(a)
                    ys.append(b)
        pairs.append(f"{metric.replace('_', ' ')} r = {_pearson(xs, ys):.2f} ({len(xs)} answers)")
    usage = {
        key: sum(_load(results_dir, n)["summary"].get("usage", {}).get(key, 0) for n in names)
        for key in ("calls", "allowance", "list_cost")
    }
    judge = ""
    if (results_dir / f"{EVALUATOR_JUDGE}.json").exists():
        a = _load(results_dir, EVALUATOR_JUDGE)["agreement"]
        judge = (
            f"As a yes/no/maybe judge, the same model agrees with the experts on "
            f"{a['accuracy']:.3f} of {a['n']:,} questions (kappa {a['cohen_kappa']:.3f}; see "
            "below). That checks it on a related task, not on RAGAS's own steps. "
        )
    return (
        f"The same {RAGAS_N} answers per pipeline as above, scored again by `{m['evaluator']}` "
        f"({m['evaluator_hardware']}; reply limit {m['evaluator_max_tokens']:,} tokens), with "
        f"the same RAGAS {m['ragas']} metrics and embeddings `{m['embeddings']}`. The last three "
        "columns repeat the 4B evaluator's scores from the table above.\n\n"
        + "\n".join(lines)
        + "\n\nEach pipeline compared with hybrid + reranking under this evaluator: the difference "
        "and a paired bootstrap 95% interval (not adjusted for the 12 comparisons).\n\n"
        + "\n".join(diffs)
        + "\n\nHow closely the two evaluators agree on the same answers (Pearson correlation of "
        f"their scores): {'; '.join(pairs)}. {judge}Its {usage['calls']:,} calls used "
        f"${usage['list_cost']:.2f} at the provider's list price, and ${usage['allowance']:.2f} "
        f"of the plan's allowance. With {RAGAS_N} questions, small differences can be chance.\n"
    )


def build(results_dir: Path) -> str:
    """Markdown for the README: the answer run, the ablation and the judge check, as far as they
    exist."""
    parts = []
    if run := answers(results_dir):
        parts.append("### Answers to all questions\n\n" + answers_text(run))
    if hosted := hosted_text(results_dir):
        parts.append("### A hosted model on the same abstracts\n\n" + hosted)
    if pipelines := hosted_pipelines_text(results_dir):
        parts.append("### Every pipeline with the hosted model\n\n" + pipelines)
    if table := ablation(results_dir):
        parts.append("### Final ablation with RAGAS\n\n" + ablation_text(table))
    if evaluator := evaluator_text(results_dir):
        parts.append(f"### RAGAS with `{EVALUATOR}` as the evaluator\n\n" + evaluator)
    if judge := judge_text(results_dir):
        parts.append("### Checking the LLM judge against the experts\n\n" + judge)
    return "\n".join(parts)
