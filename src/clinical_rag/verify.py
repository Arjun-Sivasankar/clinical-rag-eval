"""Check the saved results that the README figures use: `python -m clinical_rag.verify`.

Scores are worked out again from the saved rows. Comparisons, intervals, p-values and seed checks
are worked out again with the same code that made them. Any difference is an error. This can't
check the rows themselves, because that would mean running the models again, or the search
latencies, because the time for each question isn't saved. The judge's times are saved, so
those are checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path

from . import final
from .config import REPO_ROOT
from .generate import has_special_token, usage_totals
from .judge import agreement
from .metrics import percentiles
from .rag import summarise
from .ragas_eval import summarise_scores
from .report import ROWS
from .significance import (
    compare,
    compare_answer_runs,
    compare_ragas,
    holm_family,
    per_query,
    seed_checks,
)

# (files with the comparisons, file with their Holm-adjusted p-values)
FAMILIES = (
    (
        ("m1_significance_vs_bm25", "m1_significance_vs_dense", "m1_significance_dbsf_vs_rrf"),
        "m1_significance_holm",
    ),
    (("m2_significance_vs_hybrid_dbsf",), "m2_significance_holm"),
    (("m3_significance_rewrite",), "m3_significance_holm"),
)
# Compared too, but not adjusted for multiple testing.
UNADJUSTED = ("m2_significance_parent_vs_chunks",)
RAGAS = "m3_ragas_significance"
SEEDS = "m3_ragas_bootstrap_seeds"


def same(a, b) -> bool:
    """Equal, apart from tiny rounding differences between computers."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) or isinstance(b, float):
        if not all(isinstance(v, int | float) for v in (a, b)):
            return False
        return math.isclose(a, b, abs_tol=1e-9) or (math.isnan(a) and math.isnan(b))
    return a == b


def _json(results: Path, name: str):
    return json.loads((results / f"{name}.json").read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict]:
    """The rows of a JSON Lines file. Each question may only appear once."""
    # not splitlines(), which also splits on characters that JSON allows in text
    lines = path.read_text(encoding="utf-8").split("\n")
    rows = [json.loads(line) for line in lines if line]
    if len({r["qid"] for r in rows}) != len(rows):
        raise ValueError(f"{path.name} has the same question more than once")
    return rows


def check_retrieval(results: Path, files: Iterable[str]) -> None:
    """Every system's search scores, from the rank of the right abstract for each question."""
    questions = None
    for stem in files:
        data = _json(results, stem)
        for saved in data["summaries"]:
            path = results / "runs" / f"{stem}_{saved['system']}.jsonl"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            checksums = data["meta"].get("runs_sha256")  # older runs didn't save them
            if checksums is not None and checksums.get(saved["system"]) != digest:
                raise ValueError(f"{path.name} has changed since the run")
            rows = read_rows(path)
            for r in rows:
                top, rank = r["top10"], r["gold_rank"]
                place = top.index(r["qid"]) + 1 if r["qid"] in top else None
                if place != (rank if rank is not None and rank <= len(top) else None):
                    raise ValueError(f"{path.name}: {r['qid']}'s rank doesn't match its top 10")
            ranks = {r["qid"]: r["gold_rank"] for r in rows}
            if questions is not None and ranks.keys() != questions:
                raise ValueError(f"{path.name} covers different questions")
            questions = ranks.keys()
            scores = {k: float(v.mean()) for k, v in per_query(ranks, sorted(ranks)).items()}
            for k in (5, 10, 20):
                hits = sum(r is not None and r <= k for r in ranks.values())
                scores[f"recall@{k}"] = hits / len(ranks)
            scores["n_queries"] = len(ranks)
            for name, value in scores.items():
                if not same(value, saved[name]):
                    raise ValueError(f"{path.name} doesn't add up to its {name}")


def check_comparisons(results: Path) -> None:
    """Every Recall@1 comparison, from the runs, and the Holm-adjusted p-values."""
    for name in [n for files, _ in FAMILIES for n in files] + list(UNADJUSTED):
        for saved in _json(results, name):
            base, new = (results / "runs" / f"{saved[k]}.jsonl" for k in ("base", "new"))
            if not same(compare(base, new), saved):
                raise ValueError(f"{name}: {saved['new']} doesn't get its saved comparison")
    for files, adjusted in FAMILIES:
        again = holm_family([results / f"{n}.json" for n in files])
        if not same(again, _json(results, adjusted)):
            raise ValueError(f"{adjusted} doesn't match its comparisons")


def check_answers(results: Path, names: Iterable[str]) -> None:
    for name in names:
        rows = read_rows(results / f"{name}.jsonl")
        if not same(summarise(rows), _json(results, name)["summary"]):
            raise ValueError(f"{name}'s rows don't add up to its saved scores")


def check_ragas(
    results: Path, names: Iterable[str], comparison: str = RAGAS, seeds: str | None = SEEDS
) -> None:
    """The RAGAS means, comparisons and seed checks, from the score of each answer."""
    for name in names:
        data = _json(results, name)
        again = summarise_scores(
            read_rows(results / f"{name}.jsonl"), planned=len(data["meta"]["question_ids"])
        )
        if not same(again, {k: data["summary"].get(k) for k in again}):
            raise ValueError(f"{name}'s rows don't add up to its saved scores")
    comparisons = _json(results, comparison)
    for saved in comparisons:
        base, new = (results / f"{saved[k]}.jsonl" for k in ("base", "new"))
        if not same(compare_ragas(base, new), saved):
            raise ValueError(f"{comparison}: {saved['new']} doesn't get its saved comparison")
    if seeds is None:
        return
    pairs = [(results / f"{r['base']}.jsonl", results / f"{r['new']}.jsonl") for r in comparisons]
    if not same(seed_checks(pairs), _json(results, SEEDS)):
        raise ValueError(f"{SEEDS} is out of date: run `significance seeds` again")


def check_evaluator(results: Path) -> None:
    """The hosted evaluator's RAGAS runs: their means and comparisons from the rows, what they
    used, and that they scored the same answers as the local evaluator."""
    names = [name for _, _, name in final.EVALUATOR_ROWS]
    if not all((results / f"{name}.json").exists() for name in names):
        if (results / f"{final.EVALUATOR_COMPARISON}.json").exists():
            raise ValueError(f"{final.EVALUATOR_COMPARISON} is missing some of its runs")
        return
    check_ragas(results, names, final.EVALUATOR_COMPARISON, None)
    for name in names:
        rows, summary = read_rows(results / f"{name}.jsonl"), _json(results, name)["summary"]
        if any(r.get("stopped") or not r.get("usage", {}).get("calls") for r in rows):
            raise ValueError(f"{name} has rows without their calls' use, or cut short")
        if not same(usage_totals(rows), summary.get("usage")):
            raise ValueError(f"{name}'s rows don't add up to its saved use")
    final.evaluator_text(results)  # the runs belong together and scored the same answers


def check_judge(results: Path, name: str = final.JUDGE) -> None:
    """The judge's agreement with the experts, from its saved labels."""
    if not (results / f"{name}.json").exists():
        return
    rows = read_rows(results / f"{name}.jsonl")
    again = agreement([r["gold"] for r in rows], [r["judge"] for r in rows])
    again["latency_ms"] = percentiles([r["ms"] for r in rows])
    again["special_token_replies"] = sum(has_special_token(r["raw"]) for r in rows)
    saved = _json(results, name)["agreement"]
    if not same(again, {k: saved.get(k) for k in again}):
        raise ValueError(f"{name}'s rows don't add up to its saved agreement")
    usage = _json(results, name)["meta"].get("usage")
    if usage is not None and not same(usage_totals(rows), usage):
        raise ValueError(f"{name}'s rows don't add up to its saved usage")


def check_hosted_answers(results: Path) -> None:
    """The hosted model's answers and their comparison with the local model's."""
    if not (results / f"{final.HOSTED_ANSWERS}.json").exists():
        if (results / f"{final.ANSWER_COMPARISON}.json").exists():
            raise ValueError(f"{final.ANSWER_COMPARISON} has no {final.HOSTED_ANSWERS} run")
        return
    runs = [results / f"{name}.jsonl" for name in (final.ANSWERS, final.HOSTED_ANSWERS)]
    base, hosted = ({r["qid"]: r["contexts"] for r in read_rows(path)} for path in runs)
    if base != hosted:
        raise ValueError(f"{final.HOSTED_ANSWERS} didn't get the same abstracts")
    check_answers(results, [final.HOSTED_ANSWERS])
    final.hosted_text(results)  # the same settings, and the comparison is of these two runs
    if not same(compare_answer_runs(runs[0], runs[1:]), _json(results, final.ANSWER_COMPARISON)):
        raise ValueError(f"{final.ANSWER_COMPARISON} doesn't match its answer runs")


def check_hosted_pipelines(results: Path) -> None:
    """The hosted model's answers for every pipeline and their comparisons."""
    names = [name for _, _, name in final.HOSTED_ROWS]
    if not all((results / f"{name}.json").exists() for name in names):
        if (results / f"{final.HOSTED_PIPELINES}.json").exists():
            raise ValueError(f"{final.HOSTED_PIPELINES} is missing some of its answer runs")
        return
    check_answers(results, names)
    base = results / f"{names[final.HOSTED_BASE]}.jsonl"
    others = [results / f"{n}.jsonl" for i, n in enumerate(names) if i != final.HOSTED_BASE]
    if not same(compare_answer_runs(base, others), _json(results, final.HOSTED_PIPELINES)):
        raise ValueError(f"{final.HOSTED_PIPELINES} doesn't match its answer runs")
    final.hosted_pipelines_text(results)  # each run used its own search and the same settings


def verify(results: Path) -> None:
    check_retrieval(results, dict.fromkeys(stem for _, stem, _ in ROWS))
    check_comparisons(results)
    ragas = [name for _, _, name in final.ROWS]
    generations = [_json(results, name)["meta"]["generations"] for name in ragas]
    check_answers(results, dict.fromkeys([final.ANSWERS, *generations]))
    check_hosted_answers(results)
    check_hosted_pipelines(results)
    check_ragas(results, ragas)
    check_evaluator(results)
    for name in final.JUDGES:
        check_judge(results, name)
    final.ablation(results)  # the runs behind each row belong together


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    verify(ap.parse_args(argv).results_dir)
    print("the saved results match their rows")


if __name__ == "__main__":
    main()
