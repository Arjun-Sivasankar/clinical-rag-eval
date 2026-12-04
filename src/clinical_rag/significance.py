"""Paired significance for retrieval differences, computed from the per-query run files.

Paired bootstrap over queries (95% CI of the difference) for Recall@1, MRR@10 and nDCG@10, plus
an exact McNemar test on Recall@1 (which questions each system gets right at rank 1). Answer runs
are compared the same way, on accuracy and macro-F1.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_ranks(path: Path) -> dict[str, int | None]:
    with open(path, encoding="utf-8") as f:
        return {r["qid"]: r["gold_rank"] for r in map(json.loads, f)}


def per_query(ranks: dict[str, int | None], qids: list[str]) -> dict[str, np.ndarray]:
    r = np.array([ranks[q] if ranks[q] is not None else 10**9 for q in qids], dtype=float)
    return {
        "recall@1": (r <= 1).astype(float),
        "mrr@10": np.where(r <= 10, 1.0 / r, 0.0),
        "ndcg@10": np.where(r <= 10, 1.0 / np.log2(r + 1), 0.0),
    }


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Two-sided exact McNemar p-value on binary outcomes. Returns (b_only, a_only, p)."""
    a_only = int(np.sum((a == 1) & (b == 0)))
    b_only = int(np.sum((a == 0) & (b == 1)))
    n, k = a_only + b_only, min(a_only, b_only)
    if n == 0:
        return b_only, a_only, 1.0
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return b_only, a_only, min(1.0, 2 * p)


def compare(base_run: Path, new_run: Path, n_boot: int = 10_000, seed: int = 0) -> dict:
    base, new = load_ranks(base_run), load_ranks(new_run)
    qids = sorted(base)
    assert set(qids) == set(new), "runs must cover the same queries"
    mb, mn = per_query(base, qids), per_query(new, qids)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(qids), size=(n_boot, len(qids)))
    out = {"base": base_run.stem, "new": new_run.stem, "n_queries": len(qids)}
    for m in mb:
        diff = mn[m] - mb[m]
        boots = diff[idx].mean(axis=1)
        out[m] = {
            "base": float(mb[m].mean()),
            "new": float(mn[m].mean()),
            "diff": float(diff.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        }
    gained, lost, p = mcnemar_exact(mb["recall@1"], mn["recall@1"])
    out["mcnemar_recall@1"] = {"gained": gained, "lost": lost, "p_value": p}
    return out


ANSWER_LABELS = ("yes", "no", "maybe")


def _answer_rows(path: Path) -> dict[str, tuple[str, str | None]]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len({r["qid"] for r in rows}) != len(rows):
        raise ValueError(f"{path.name} has the same question more than once")
    return {r["qid"]: (r["gold_label"], r["label"]) for r in rows}


def _macro_f1(gold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Macro-F1 over the last axis, for label codes 0..2 (-1: no label, always wrong)."""
    f1s = []
    for lab in range(len(ANSWER_LABELS)):
        tp = np.sum((gold == lab) & (pred == lab), axis=-1)
        fp = np.sum((gold != lab) & (pred == lab), axis=-1)
        fn = np.sum((gold == lab) & (pred != lab), axis=-1)
        denom = 2 * tp + fp + fn
        f1s.append(np.divide(2 * tp, denom, out=np.zeros(denom.shape), where=denom > 0))
    return np.mean(f1s, axis=0)


def compare_answers(base: Path, new: Path, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Two answer runs on the same questions: accuracy and macro-F1 with paired bootstrap 95%
    intervals of the difference, and an exact McNemar test on which answers are correct."""
    rb, rn = _answer_rows(base), _answer_rows(new)
    qids = sorted(rb)
    if set(qids) != set(rn) or any(rb[q][0] != rn[q][0] for q in qids):
        raise ValueError("answer runs must cover the same questions with the same gold labels")
    code = {lab: i for i, lab in enumerate(ANSWER_LABELS)}
    gold = np.array([code[rb[q][0]] for q in qids])
    pb = np.array([code.get(rb[q][1], -1) for q in qids])
    pn = np.array([code.get(rn[q][1], -1) for q in qids])
    idx = np.random.default_rng(seed).integers(0, len(qids), size=(n_boot, len(qids)))
    out = {"base": base.stem, "new": new.stem, "n_queries": len(qids)}
    cb, cn = (pb == gold).astype(float), (pn == gold).astype(float)
    for metric, b, n, boots in (
        ("accuracy", cb.mean(), cn.mean(), (cn - cb)[idx].mean(axis=1)),
        (
            "macro_f1",
            _macro_f1(gold, pb),
            _macro_f1(gold, pn),
            _macro_f1(gold[idx], pn[idx]) - _macro_f1(gold[idx], pb[idx]),
        ),
    ):
        out[metric] = {
            "base": float(b),
            "new": float(n),
            "diff": float(n - b),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        }
    gained, lost, p = mcnemar_exact(cb, cn)
    out["mcnemar_accuracy"] = {"gained": gained, "lost": lost, "p_value": p}
    return out


def compare_answer_runs(base: Path, news: list[Path]) -> list[dict]:
    """Each answer run against `base`, with the McNemar p-values Holm-adjusted across them."""
    out = [compare_answers(base, new) for new in news]
    adjusted = holm([r["mcnemar_accuracy"]["p_value"] for r in out])
    for r, p in zip(out, adjusted, strict=True):
        r["mcnemar_accuracy"]["p_holm"] = p
    return out


RAGAS_METRICS = ("faithfulness", "context_recall", "answer_correctness")


def compare_ragas(base: Path, new: Path, n_boot: int = 200_000, seed: int = 0) -> dict:
    """Paired percentile bootstrap over questions: the mean difference (new - base) of each
    RAGAS score, with its 95% CI. Both runs must have planned the same questions (the
    `question_ids` in their .json file). Only questions that both could score count, and `n`
    says how many of the `planned` ones those are. A question that failed on every score has no
    row, so it counts as not scored."""

    def load(path: Path) -> tuple[dict[str, dict], list[str]]:
        rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["meta"]
        return {r["qid"]: r for r in rows}, meta["question_ids"]

    (a, planned), (b, planned_new) = load(base), load(new)
    if planned != planned_new:
        raise ValueError(f"{base.stem} and {new.stem} cover different questions")
    if extra := (a.keys() | b.keys()) - set(planned):
        raise ValueError(f"{len(extra)} scored questions weren't planned, e.g. {min(extra)}")
    out: dict = {"base": base.stem, "new": new.stem, "planned": len(planned)}
    out |= {"n_boot": n_boot, "seed": seed}
    for metric in RAGAS_METRICS:
        pairs = [
            (a.get(q, {}).get(metric, math.nan), b.get(q, {}).get(metric, math.nan))
            for q in planned
        ]
        scored = np.array([p for p in pairs if not any(map(math.isnan, p))])
        if not len(scored):
            raise ValueError(f"no question has {metric} in both runs")
        diff = scored[:, 1] - scored[:, 0]
        idx = np.random.default_rng(seed).integers(0, len(diff), size=(n_boot, len(diff)))
        low, high = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
        out[metric] = {
            "n": len(diff),
            "base": float(scored[:, 0].mean()),
            "new": float(scored[:, 1].mean()),
            "diff": float(diff.mean()),
            "ci95": [float(low), float(high)],
        }
    return out


def seed_checks(
    pairs: list[tuple[Path, Path]], n_boot: int = 200_000, seeds: tuple[int, ...] = tuple(range(10))
) -> dict:
    """The 95% interval of every RAGAS difference, for each random seed. An interval that's close
    to zero can exclude it with one seed and include it with another."""
    checks = []
    for base, new in pairs:
        runs = [compare_ragas(base, new, n_boot, seed) for seed in seeds]
        for metric in RAGAS_METRICS:
            intervals = [run[metric]["ci95"] for run in runs]
            checks.append(
                {
                    "new": new.stem,
                    "base": base.stem,
                    "metric": metric,
                    "ci95_by_seed": intervals,
                    "seeds_excluding_zero": sum(lo > 0 or hi < 0 for lo, hi in intervals),
                }
            )
    return {
        "what": "Every RAGAS difference, with its 95% interval for each random seed of the paired "
        "bootstrap (clinical_rag.significance.compare_ragas).",
        "n_boot": n_boot,
        "seeds": list(seeds),
        "checks": checks,
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone), in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    m, running, adjusted = len(p_values), 0.0, [0.0] * len(p_values)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def holm_family(paths: list[Path]) -> list[dict]:
    """Treat every comparison in the given significance files as one family and add Holm-adjusted
    McNemar p-values."""
    rows = [r for p in paths for r in json.loads(p.read_text(encoding="utf-8"))]
    adj = holm([r["mcnemar_recall@1"]["p_value"] for r in rows])
    return [
        {
            "base": r["base"],
            "new": r["new"],
            "recall@1_diff": r["recall@1"]["diff"],
            "p_value": r["mcnemar_recall@1"]["p_value"],
            "p_holm": a,
        }
        for r, a in zip(rows, adj, strict=True)
    ]


def main(argv: list[str] | None = None) -> None:
    """`significance <base> <new>...` compares runs; `significance holm <files>...` adjusts a family
    of saved comparisons for multiple testing; `significance ragas <base> <new>...` compares
    RAGAS runs, and `significance seeds <base> <new>...` does so with ten random seeds.
    `significance answers <base> <new>...` compares answer runs."""
    import sys

    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__)
    if argv and argv[0] == "holm":
        ap.add_argument("files", nargs="+", type=Path)
        ap.add_argument("--out", type=Path)
        args = ap.parse_args(argv[1:])
        results = holm_family(args.files)
    elif argv and argv[0] in ("ragas", "seeds", "answers"):
        ap.add_argument("base", type=Path)
        ap.add_argument("new", nargs="+", type=Path)
        ap.add_argument("--out", type=Path)
        args = ap.parse_args(argv[1:])
        if argv[0] == "ragas":
            results = [compare_ragas(args.base, n) for n in args.new]
        elif argv[0] == "answers":
            results = compare_answer_runs(args.base, args.new)
        else:
            results = seed_checks([(args.base, n) for n in args.new])
    else:
        ap.add_argument("base", type=Path)
        ap.add_argument("new", nargs="+", type=Path)
        ap.add_argument("--out", type=Path)
        args = ap.parse_args(argv)
        results = [compare(args.base, n) for n in args.new]
    text = json.dumps(results, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
