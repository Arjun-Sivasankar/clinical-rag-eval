"""Figures for the README: `python -m clinical_rag.figures`.

Draws three illustrations and six graphs as SVG files, each in a light and a dark version, and
writes the README's findings. Every result number comes from `results/`. Only the example
question's text is saved separately, in `docs/figures/example.json`. First, `clinical_rag.verify`
works out the scores and comparisons again from their rows. If anything is different, or the
example no longer shows what the README says, nothing is written. It doesn't need the models.
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap
from collections import Counter
from html import escape
from pathlib import Path

from . import final
from .config import REPO_ROOT
from .hardware import describe
from .report import by_hardware, collect, splice
from .site import _run_hardware, pretty_run
from .verify import FAMILIES, RAGAS, SEEDS, read_rows, same, verify

RETRIEVAL = ("<!-- retrieval-figures:start -->", "<!-- retrieval-figures:end -->")
ANSWERS = ("<!-- answer-figures:start -->", "<!-- answer-figures:end -->")
W = 820
FONT = "system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "panel": "#f1f1ee",
        "card": "#ffffff",
        "line": "#c9c8c2",
        "grid": "#e4e3df",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#8a8983",
        "track": "#dddcd6",
        "accent": "#2a78d6",
        "wash": "#e3effc",
        "good": "#0ca30c",
        "bad": "#d03b3b",
        "steps": ("#86b6ef", "#3987e5", "#184f95"),  # close to first -> far from it
        "ramp": ("#fcfcfb", "#256abf"),  # none -> all
    },
    "dark": {
        "surface": "#1a1a19",
        "panel": "#242423",
        "card": "#2e2e2c",
        "line": "#55554f",
        "grid": "#383835",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#8f8e87",
        "track": "#45453f",
        "accent": "#3987e5",
        "wash": "#1d3350",
        "good": "#0ca30c",
        "bad": "#d03b3b",
        "steps": ("#1c5cab", "#3987e5", "#9ec5f4"),
        "ramp": ("#1a1a19", "#3987e5"),
    },
}
# The right abstract's rank, when it isn't first: (name, lowest rank, highest rank).
BANDS = (("Rank 2-5", 2, 5), ("Rank 6-10", 6, 10), ("Below rank 10, or not found", 11, math.inf))
# One heading and machine for each group in verify.FAMILIES, in the same order.
HEADINGS = (("Search", "laptop"), ("Reranking", "laptop"), ("Query rewriting", "Mac mini"))
LABELS = ("yes", "no", "maybe")
RAGAS_NAMES = {
    "faithfulness": "Faithfulness",
    "context_recall": "Context recall",
    "answer_correctness": "Answer correctness",
}


# ------------------------------------------------------------------ data


def _json(root: Path, name: str):
    return json.loads((root / "results" / f"{name}.json").read_text(encoding="utf-8"))


def machines(root: Path) -> dict[str, tuple[str, list[dict]]]:
    """'laptop' and 'Mac mini' -> the hardware, and the rows of its results table."""
    groups = by_hardware(collect(root / "results"))
    names = {"m1_retrieval": "laptop", final.RETRIEVAL: "Mac mini"}
    found = {}
    for source, name in names.items():
        hardware = describe(_json(root, source)["meta"])
        found[name] = (hardware, groups.get(hardware, []))
    if len(groups) != 2 or {h for h, _ in found.values()} != set(groups):
        raise ValueError(f"expected one laptop and one Mac mini, not {list(groups)}")
    if "cuda" not in found["laptop"][0] or "mps" not in found["Mac mini"][0]:
        raise ValueError("the laptop should use CUDA, and the Mac mini MPS")
    return found


def load_ranks(root: Path) -> tuple[str, dict[str, dict[str, int | None]]]:
    """The Mac run's hardware, and the right abstract's rank for each system and question."""
    data = _json(root, final.RETRIEVAL)
    saved = {s["system"]: s for s in data["summaries"]}
    ranks = {}
    for _, system, _ in final.ROWS:
        path = root / "results" / "runs" / f"{final.RETRIEVAL}_{system}.jsonl"
        ranks[system] = {r["qid"]: r["gold_rank"] for r in read_rows(path)}
        n = saved[system]["n_queries"]
        for k in (1, 5, 10):
            hits = sum(r is not None and r <= k for r in ranks[system].values())
            if len(ranks[system]) != n or not math.isclose(hits / n, saved[system][f"recall@{k}"]):
                raise ValueError(f"{path.name} doesn't add up to its recall@{k}")
    if len({frozenset(r) for r in ranks.values()}) != 1:
        raise ValueError("the runs cover different questions")
    return describe(data["meta"]), ranks


def load_answers(root: Path) -> tuple[dict, dict[str, dict], Counter]:
    """The full answer run, its rows by question, and counts of (expert label, model label)."""
    run = final.answers(root / "results")
    rows = {r["qid"]: r for r in read_rows(root / "results" / f"{final.ANSWERS}.jsonl")}
    counts = Counter((r["gold_label"], r["label"]) for r in rows.values())
    s = run["summary"]
    correct = sum(counts[label, label] for label in LABELS)
    if len(rows) != s["n"] or not math.isclose(correct / s["n"], s["accuracy"]):
        raise ValueError(f"{final.ANSWERS}'s rows don't add up to its accuracy")
    return run, rows, counts


def load_differences(root: Path) -> list[tuple[str, list[dict]]]:
    """The Recall@1 differences in the three Holm families, each with its interval and adjusted
    p-value. The three tests of chunks against abstracts aren't adjusted, so they're left out."""
    families = []
    hardware, runs = machines(root), _run_hardware(root / "results")
    for (heading, machine), (files, holm) in zip(HEADINGS, FAMILIES, strict=True):
        adjusted = {(r["base"], r["new"]): r["p_holm"] for r in _json(root, holm)}
        rows = [r for name in files for r in _json(root, name)]
        if {(r["base"], r["new"]) for r in rows} != set(adjusted) or len(rows) != len(adjusted):
            raise ValueError(f"{holm} and its comparisons don't match")
        for row in rows:
            row["p_holm"] = adjusted[row["base"], row["new"]]
            if {runs[row["base"]], runs[row["new"]]} != {hardware[machine][0]}:
                raise ValueError(f"{row['new']} wasn't compared on the {machine}")
        families.append((f"{heading} ({machine})", rows))
    return families


def clear(row: dict) -> bool:
    return row["p_holm"] < 0.05


def comparison(row: dict) -> str:
    if row["new"] == row["base"] + "@rewrite":
        return f"{pretty_run(row['base'])}: rewriting vs none"
    return f"{pretty_run(row['new'])} vs {pretty_run(row['base'])}"


def load_example(root: Path) -> tuple[dict, dict[str, int], dict]:
    """The example question, its right abstract's rank in each pipeline, and its answer, after
    checking that they show what the README says."""
    example = json.loads((root / "docs" / "figures" / "example.json").read_text("utf-8"))
    _, ranks = load_ranks(root)
    run, rows, _ = load_answers(root)
    row = rows[example["qid"]]
    found = {system: r[example["qid"]] for system, r in ranks.items()}
    if any(r is None or r > 10 for r in found.values()):
        raise ValueError("the example needs a top 10 rank in every pipeline")
    top = run["meta"]["top_k"]
    shown = (
        found["bm25"] > top
        and found["hybrid_dbsf"] > top
        and found["dense"] == top == 3
        and found["hybrid_dbsf+rerank_parent"] == 1
        and found["hybrid_dbsf+rerank_parent@rewrite"] == 1
        and row["label"] == row["gold_label"]
        and row["gold_pmid"] in row["contexts"]
        and set(row["cited"]) == set(row["contexts"])
    )
    if not shown:
        raise ValueError("the example no longer shows what the README says")
    return example, found, row


# ------------------------------------------------------------------ drawing


class Svg:
    """A small SVG writer: shapes and text in one theme."""

    def __init__(self, theme: str, height: int, label: str):
        self.c, self.height, self.label = THEMES[theme], height, label
        self.parts: list[str] = []

    def rect(self, x, y, w, h, fill, stroke="none", r=8):
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:.1f}" height="{h:g}" rx="{r}" '
            f'fill="{fill}" stroke="{stroke}"/>'
        )

    def bar(self, x, y, w, h, fill):
        """A bar that is square at the baseline and rounded at its end."""
        r = min(4, w / 2)
        self.parts.append(
            f'<path d="M{x:g} {y:g}h{w - r:.1f}q{r:g} 0 {r:g} {r:g}v{h - 2 * r:g}'
            f'q0 {r:g} -{r:g} {r:g}h-{w - r:.1f}z" fill="{fill}"/>'
        )

    def text(self, x, y, value, size=14, fill="", weight=400, anchor="start"):
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:g}" font-size="{size}" font-weight="{weight}" '
            f'font-family="{FONT}" text-anchor="{anchor}" '
            f'fill="{fill or self.c["ink"]}">{escape(str(value))}</text>'
        )

    def lines(self, x, y, value, width, size=14.0, fill="") -> float:
        """Wrapped text, at most `width` characters per line. Returns the y after it."""
        for line in textwrap.wrap(value, width):
            self.text(x, y, line, size, fill or self.c["ink2"])
            y += size + 5
        return y

    def value(self, x, y, text, size=13.0, weight=400):
        """A number on a graph, with an outline so that lines behind it don't cross it."""
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:g}" font-size="{size}" font-weight="{weight}" '
            f'font-family="{FONT}" fill="{self.c["ink"]}" stroke="{self.c["surface"]}" '
            f'stroke-width="5" stroke-linejoin="round" paint-order="stroke">'
            f"{escape(str(text))}</text>"
        )

    def line(self, x1, y1, x2, y2, stroke, width=1.0, cap="round"):
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:g}" x2="{x2:.1f}" y2="{y2:g}" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linecap="{cap}"/>'
        )

    def dot(self, x, y, fill, stroke="", r=5.0):
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:g}" r="{r}" fill="{fill}" '
            f'stroke="{stroke or self.c["surface"]}" stroke-width="2"/>'
        )

    def arrow(self, x1, y1, x2, y2, both=False):
        """A horizontal or vertical arrow, with a head at one end or both."""
        c = self.c["ink2"]
        self.line(x1, y1, x2, y2, c, 2)
        dx, dy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1)
        ends = [(x2, y2, dx, dy)] + ([(x1, y1, -dx, -dy)] if both else [])
        for x, y, i, j in ends:
            self.parts.append(
                f'<path d="M{x:g} {y:g}L{x - 8 * i - 5 * j:g} {y - 8 * j - 5 * i:g}'
                f'L{x - 8 * i + 5 * j:g} {y - 8 * j + 5 * i:g}z" fill="{c}"/>'
            )

    def mark(self, x, y, good: bool):
        """A round tick or cross, centred on (x, y)."""
        self.dot(x, y, self.c["good" if good else "bad"], "none", 10)
        d = f"M{x - 5:g} {y:g}l3.5 4l6.5 -8" if good else f"M{x - 4:g} {y - 4:g}l8 8m0 -8l-8 8"
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="#ffffff" stroke-width="2.2" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
        )

    def heading(self, title, subtitle) -> float:
        self.text(24, 38, title, 20, weight=650)
        return self.lines(24, 62, subtitle, 112)

    def grid(self, x0, width, top, bottom, ticks):
        """Vertical grid lines: (label, position from 0 to 1)."""
        for label, share in ticks:
            x = x0 + width * share
            self.line(x, top, x, bottom, self.c["grid"])
            self.text(x, bottom + 18, label, 12, self.c["ink2"], anchor="middle")

    def finish(self, y, note) -> Svg:
        """Small print at the bottom. The figure ends below it."""
        self.height = round(self.lines(24, y, note, 126, 12) + 6)
        return self

    def __str__(self):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.height}" '
            f'width="{W}" height="{self.height}" role="img" aria-label="{escape(self.label)}">\n'
            f'<rect width="{W}" height="{self.height}" rx="12" fill="{self.c["surface"]}"/>\n'
            + "\n".join(self.parts)
            + "\n</svg>\n"
        )


def _mix(a: str, b: str, share: float) -> str:
    pairs = zip(bytes.fromhex(a[1:]), bytes.fromhex(b[1:]), strict=True)
    return "#" + "".join(f"{round(x + (y - x) * share):02x}" for x, y in pairs)


def _text_on(fill: str) -> str:
    r, g, b = bytes.fromhex(fill[1:])
    return "#ffffff" if 0.299 * r + 0.587 * g + 0.114 * b < 140 else "#0b0b0b"


# ------------------------------------------------------------------ illustrations


def how_it_works(theme: str, root: Path) -> Svg:
    corpus = _json(root, "m1_corpus_and_indexing")["corpus"]
    meta = final.answers(root / "results")["meta"]
    parents = _json(root, final.RETRIEVAL)["meta"]["rerank_parents"]
    svg = Svg(theme, 622, "How the parts of clinical-rag-eval fit together")
    svg.heading(
        "How it fits together",
        "Prepare the abstracts once, answer each question in stages, and measure each stage.",
    )
    c, w, xs = svg.c, 170, (36, 228, 420, 612)

    def band(y, label):
        svg.rect(16, y, W - 32, 158, c["panel"], r=10)
        svg.text(36, y + 25, label, 14, c["ink2"], 600)

    def box(col, y, title, *lines, accent=False, width=w):
        stroke = c["accent"] if accent else c["line"]
        svg.rect(xs[col], y, width, 104, c["wash"] if accent else c["card"], stroke)
        svg.text(xs[col] + 12, y + 25, title, 15, weight=650)
        for i, line in enumerate(lines):
            svg.text(xs[col] + 12, y + 46 + 17 * i, line, 12.5, c["ink2"])

    band(82, "1  Prepare once")
    band(256, "2  Answer each question")
    band(430, "3  Measure each stage")
    docs, chunks = f"{corpus['n_docs']:,} abstracts,", f"into {corpus['n_chunks']:,} chunks"
    box(0, 124, "PubMedQA", docs, "split by section", chunks)
    box(1, 124, "Qdrant", "stores each chunk as", "words (BM25) and as", "meaning (dense)")
    box(0, 298, "Question", "can first be rewritten", "by the model", "(tested separately)")
    box(
        1,
        298,
        "Hybrid search",
        "searches both ways",
        "and combines the",
        "two result lists",
        accent=True,
    )
    box(
        2,
        298,
        "Reranker",
        "MedCPT reads the",
        "question with each of",
        f"the top {parents} abstracts",
        accent=True,
    )
    box(
        3,
        298,
        "Language model",
        f"reads the top {meta['top_k']}, answers",
        "yes, no or maybe, and",
        "is asked to cite them",
        accent=True,
    )
    box(
        1,
        472,
        "Search scores",
        "Is the right abstract near the top? Recall, MRR and",
        "nDCG, with tests of whether a difference could be",
        "chance, and the time each stage takes",
        width=362,
    )
    box(3, 472, "Answer scores", "accuracy against the", "experts' labels, and", "RAGAS scores")
    svg.arrow(xs[0] + w + 2, 176, xs[1] - 2, 176)
    for col in (0, 1, 2):
        svg.arrow(xs[col] + w + 2, 350, xs[col + 1] - 2, 350)
    svg.arrow(xs[1] + w / 2, 230, xs[1] + w / 2, 296)
    for col in (1, 2, 3):
        svg.arrow(xs[col] + w / 2, 404, xs[col] + w / 2, 470)
    svg.lines(
        xs[2] + 4,
        158,
        f"{corpus['n_queries']:,} questions have an expert's label. For each one, exactly one "
        "abstract counts as right: the one from its own article. Others may be relevant too, but "
        "they count as wrong.",
        48,
        13,
    )
    svg.lines(xs[0], 510, "Search and answers are scored separately", 22, 13)
    svg.text(
        24, 608, "Optional: an API that runs these stages, and Langfuse tracing.", 12.5, c["ink2"]
    )
    return svg


def one_question(theme: str, root: Path) -> Svg:
    """The right abstract's rank in each pipeline, for one question."""
    example, found, row = load_example(root)
    hardware, ranks = load_ranks(root)
    run, rows, _ = load_answers(root)
    svg = Svg(theme, 0, "One question in each pipeline")
    svg.text(24, 38, "One real question in each pipeline", 20, weight=650)
    c = svg.c
    y = svg.lines(24, 64, f"“{example['question']}”", 104, 15, c["ink"]) + 18
    svg.text(24, y, "Where the right abstract ranked (1 is the top):", 14, c["ink2"])
    y += 16
    for label, system, _ in final.ROWS:
        rank = found[system]
        svg.text(24, y + 19, label, 13.5)
        for i in range(1, 11):
            x = 288 + 34 * (i - 1)
            here = i == rank
            svg.rect(x, y, 28, 28, c["accent"] if here else c["panel"], r=6)
            svg.text(
                x + 14,
                y + 19,
                i,
                13,
                "#ffffff" if here else c["muted"],
                650 if here else 400,
                "middle",
            )
        svg.text(640, y + 19, "found first" if rank == 1 else f"found at rank {rank}", 13)
        y += 38
    y += 10
    svg.rect(24, y, W - 48, 72, c["wash"], c["accent"])
    model = run["meta"]["model"].split("/")[-1]
    svg.text(40, y + 28, f"{model}'s answer, with reranking: “{row['label']}”", 14.5, weight=650)
    svg.mark(50, y + 50, row["label"] == row["gold_label"])
    svg.text(68, y + 55, f"the experts' label is “{row['gold_label']}”", 13.5)
    svg.mark(300, y + 50, row["gold_pmid"] in row["cited"])
    cited = (
        f"cites all {len(row['contexts'])} abstracts it got, including the right one "
        f"(PMID {row['gold_pmid']})"
    )
    svg.text(318, y + 55, cited, 13.5)
    first = sum(r == 1 for r in ranks["hybrid_dbsf"].values())
    right = sum(r["label"] == r["gold_label"] for r in rows.values())
    return svg.finish(
        y + 98,
        "Chosen because reranking helps here and the answer is right, so it isn't typical. Only "
        f"{right:,} of the {len(rows):,} answers are right. Hybrid search alone already ranks the "
        f"right abstract first for {first:,} questions. Search: "
        f"{hardware}. Answer: {run['meta']['generator_hardware']}. Question from PubMedQA (MIT "
        "licence).",
    )


def rank_scores(theme: str) -> Svg:
    """What one question scores, for a few ranks of its one right abstract."""
    svg = Svg(theme, 0, "How a rank becomes a score")
    svg.heading(
        "How a rank becomes a score",
        "For each question, one abstract counts as right. These are the question's scores when "
        "it's at different ranks. The results tables show the average over all the questions.",
    )
    c, columns = svg.c, ("Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10")
    for i, name in enumerate(columns):
        svg.text(276 + 116 * i, 118, name, 13.5, weight=650, anchor="middle")
    for j, rank in enumerate((1, 2, 5, 10, 11)):
        y = 132 + 44 * j
        found = rank <= 10
        svg.text(24, y + 23, f"Right abstract at rank {rank}", 13.5)
        values = [float(rank <= k) for k in (1, 5, 10)]
        values += [1 / rank if found else 0.0, 1 / math.log2(rank + 1) if found else 0.0]
        for i, value in enumerate(values):
            fill = _mix(*c["ramp"], value)
            x = 276 + 116 * i
            svg.rect(x - 52, y, 104, 36, fill, c["grid"], 6)
            text = f"{value:g}" if value in (0, 1) else f"{value:.2f}"
            svg.text(x, y + 23, text, 14, _text_on(fill), 650, "middle")
    return svg.finish(
        372,
        "Recall@k only asks if the right abstract is in the top k. MRR (1 / rank) and nDCG "
        "(1 / log2(rank + 1)) also reward a higher rank, and nDCG drops more slowly. Both count "
        "as 0 below rank 10. These values are calculated from the formulas, not from a run.",
    )


# ------------------------------------------------------------------ graphs


def quality_speed(theme: str, hardware: str, rows: list[dict]) -> Svg:
    """Recall@1 next to the end-to-end latency, for the pipelines measured on one machine."""
    n = rows[0]["n_queries"]
    svg = Svg(theme, 0, f"Quality and speed on {hardware}")
    top = (
        svg.heading(
            "Quality and speed of each pipeline",
            f"{n:,} questions. Left: how often the right abstract is first. Right: time per "
            "question, without generating an answer.",
        )
        + 28
    )
    c, best = svg.c, max(r["recall@1"] for r in rows)
    bottom = top + 32 * len(rows) + 4
    low = max(0.0, math.floor(min(r["recall@1"] for r in rows) * 20) / 20 - 0.05)
    high = math.ceil(best * 20) / 20 or 1.0
    slowest = max(r["latency_ms"]["total"]["p95"] for r in rows)
    x1, w1, x2, w2 = 354, 150, 574, 130
    svg.text(x1, top - 12, "Recall@1 (higher is better)", 13, weight=650)
    svg.text(x2, top - 12, "Median to p95, ms (lower is better)", 13, weight=650)
    svg.grid(x1, w1, top, bottom, [(f"{low:.2f}", 0), (f"{high:.2f}", 1)])
    step = 50
    while slowest / step > 3:  # 50, 100, 500, 1000, ...
        step *= 2 if str(step).startswith("5") else 5
    ticks = range(0, math.floor(slowest) + 1, step)
    svg.grid(x2, w2, top, bottom, [(f"{t:,}", t / slowest) for t in ticks])
    for i, row in enumerate(rows):
        y = top + 20 + 32 * i
        first = row["recall@1"] == best
        colour = c["accent"] if first else c["muted"]
        svg.text(24, y + 5, row["label"], 13, weight=650 if first else 400)
        x = x1 + w1 * (row["recall@1"] - low) / (high - low)
        svg.dot(x, y, colour, r=6)
        svg.value(x + 11, y + 5, f"{row['recall@1']:.3f}", 13, 650 if first else 400)
        p50, p95 = (row["latency_ms"]["total"][k] for k in ("p50", "p95"))
        a, b = x2 + w2 * p50 / slowest, x2 + w2 * p95 / slowest
        svg.line(a, y, b, y, colour, 4)
        svg.dot(a, y, colour, "none", 4)
        svg.dot(b, y, colour, "none", 4)
        svg.text(796, y + 5, f"{p50:.0f} / {p95:.0f}", 12.5, c["ink2"], anchor="end")
    note = (
        f"Runs on: {hardware}. Blue marks the highest Recall@1. The Recall@1 axis starts at "
        f"{low:.2f}, so compare the numbers, not how far apart the dots are. Blue doesn't mean "
        "a clear win: the graph of Recall@1 differences shows which of the tested ones are clear. "
        "Latency isn't comparable between machines."
    )
    if len({r["source"] for r in rows}) > 1:
        note += (
            " These rows come from several results files. Latency in different files can differ by "
            "10-20 ms."
        )
    if any(r["rewrites"] for r in rows):
        note += (
            " For query rewriting, the rewriting time was measured in an earlier run and then "
            "added, and the rewriting may not reproduce exactly."
        )
    return svg.finish(bottom + 44, note)


def _bands(ranks: dict[str, int | None]) -> list[int]:
    values = [math.inf if r is None else r for r in ranks.values()]
    return [sum(low <= r <= high for r in values) for _, low, high in BANDS]


def not_first(theme: str, root: Path) -> Svg:
    hardware, ranks = load_ranks(root)
    counts = {system: _bands(r) for system, r in ranks.items()}
    n = len(next(iter(ranks.values())))
    svg = Svg(theme, 0, "How often the right abstract isn't first")
    y = svg.heading(
        "How often the right abstract isn't first",
        f"Out of {n:,} questions. Shorter bars are better. The colours show where the right "
        "abstract ranked instead.",
    )
    c, x = svg.c, 24.0
    for (name, _, _), fill in zip(BANDS, c["steps"], strict=True):
        svg.rect(x, y, 12, 12, fill, r=3)
        svg.text(x + 18, y + 11, name, 13, c["ink2"])
        x += 48 + 7.2 * len(name)
    x0, width, top = 290, 450, y + 30
    bottom = top + 38 * len(counts) + 4
    most = max(sum(v) for v in counts.values()) or 1
    svg.grid(x0, width, top, bottom, [(str(t), t / most) for t in range(0, most + 1, 50)])
    for i, (label, system, _) in enumerate(final.ROWS):
        y = top + 10 + 38 * i
        svg.text(x0 - 12, y + 16, label, 13.5, anchor="end")
        x = float(x0)
        for value, fill in zip(counts[system], c["steps"], strict=True):
            if value:
                size = width * value / most
                svg.rect(x, y, max(size - 2, 1), 22, fill, r=2)  # a 2 px gap between parts
                if size > 36:
                    svg.text(x + size / 2, y + 16, value, 12, _text_on(fill), 650, "middle")
                x += size
        svg.text(x + 8, y + 16, sum(counts[system]), 13.5, weight=650)
    return svg.finish(bottom + 44, f"Runs on: {hardware}. The table below has the exact counts.")


def _interval(svg: Svg, y, x, low, value, high, strong: bool):
    """A dot with its 95% interval: filled blue if `strong`, or else a hollow grey dot."""
    c = svg.c
    colour = c["accent"] if strong else c["muted"]
    svg.line(x(low), y, x(high), y, colour, 2.5, "butt")  # exactly as long as the interval
    svg.dot(x(value), y, colour if strong else c["surface"], "" if strong else colour, 5.5)


def differences(theme: str, root: Path) -> Svg:
    families = load_differences(root)
    rows = [r for _, family in families for r in family]
    sizes = {r["n_queries"] for r in rows}
    if len(sizes) != 1:
        raise ValueError("the comparisons cover different numbers of questions")
    svg = Svg(theme, 0, "Recall@1 differences with 95% intervals")
    y = svg.heading(
        "Which Recall@1 differences are clear?",
        f"Change in Recall@1, in points out of 100, with its 95% interval. Both pipelines got "
        f"the same {sizes.pop():,} questions. Right of 0 means the first pipeline is better.",
    )
    c = svg.c
    svg.dot(30, y + 6, c["accent"], r=5.5)
    svg.text(42, y + 11, "clear: Holm-adjusted p below 0.05", 13, c["ink2"])
    svg.dot(292, y + 6, c["surface"], c["muted"], 5.5)
    svg.text(304, y + 11, "not clear", 13, c["ink2"])
    x0, width, top = 432, 290, y + 28
    low = min(0, math.floor(min(r["recall@1"]["ci95"][0] for r in rows) * 20) * 5)
    high = max(0, math.ceil(max(r["recall@1"]["ci95"][1] for r in rows) * 20) * 5)
    bottom = top + 30 * len(families) + 27 * len(rows)

    def x(value):
        return x0 + width * (100 * value - low) / (high - low)

    ticks = [(f"{t:+d}" if t else "0", (t - low) / (high - low)) for t in range(low, high + 1, 5)]
    svg.grid(x0, width, top, bottom, ticks)
    svg.line(x(0), top, x(0), bottom, c["ink2"], 1.5)
    y = top
    for heading, family in families:
        svg.text(24, y + 20, heading, 13.5, weight=650)
        y += 30
        for row in family:
            d = row["recall@1"]
            label = comparison(row)
            svg.text(24, y + 14, label, 12)
            _interval(svg, y + 10, x, d["ci95"][0], d["diff"], d["ci95"][1], clear(row))
            svg.text(796, y + 14, f"{100 * d['diff']:+.1f}", 12.5, anchor="end")
            y += 27
    used = " ".join(
        f"{name[0].upper()}{name[1:]}: {hw}." for name, (hw, _) in machines(root).items()
    )
    return svg.finish(
        bottom + 44,
        f"{used} The intervals come from a paired bootstrap and aren't "
        "adjusted for the number of comparisons. The p-values come from exact McNemar tests, "
        "Holm-adjusted within each group. That's why an interval can miss 0 and still not be "
        "clear. Unclear doesn't mean there's no difference. The three tests of chunks against "
        "abstracts aren't Holm-adjusted, so they aren't shown.",
    )


def answers(theme: str, root: Path) -> Svg:
    run, _, counts = load_answers(root)
    s, m = run["summary"], run["meta"]
    n = s["n"]
    svg = Svg(theme, 0, "The model's answers against the experts' labels")
    y = svg.heading(
        "The model's answers against the experts' labels",
        f"{n:,} questions. Each row is an expert label, and each square shows how many of its "
        "questions got that answer. A stronger blue means a larger share of the row.",
    )
    c, columns = svg.c, (*LABELS, None)
    svg.text(380, y + 14, "The model's answer", 13.5, c["ink2"], 600, "middle")
    for i, label in enumerate(columns):
        svg.text(206 + 116 * i, y + 36, label or "no label", 13.5, weight=650, anchor="middle")
    for j, gold in enumerate(LABELS):
        yy = y + 46 + 52 * j
        total = sum(counts[gold, label] for label in columns)
        svg.text(24, yy + 21, f"Expert: {gold}", 13.5, weight=650)
        svg.text(24, yy + 38, f"{total} questions", 12, c["ink2"])
        for i, label in enumerate(columns):
            fill = _mix(*c["ramp"], counts[gold, label] / total)
            svg.rect(150 + 116 * i, yy, 112, 46, fill, c["grid"], 6)
            text = counts[gold, label]
            svg.text(206 + 116 * i, yy + 29, text, 15, _text_on(fill), 650, "middle")
            if gold == label:
                svg.mark(244 + 116 * i, yy + 23, True)
        right = counts[gold, gold]
        svg.text(628, yy + 28, f"{right} of {total} right ({right / total:.0%})", 13.5)
    y += 226
    always = f"Always saying “{run['majority_label']}”"
    svg.text(24, y, "Compared with always giving the most common answer", 14.5, weight=650)
    for title, model, baseline in (
        ("Accuracy", s["accuracy"], run["majority_accuracy"]),
        ("Macro-F1", s["macro_f1"], run["majority_macro_f1"]),
    ):
        y += 14
        svg.text(24, y + 26, title, 13.5, weight=650)
        for label, value, fill in (
            ("The model", model, c["accent"]),
            (always, baseline, c["muted"]),
        ):
            svg.text(290, y + 15, label, 13, anchor="end")
            svg.bar(302, y, 420 * value, 18, fill)
            svg.text(302 + 420 * value + 8, y + 14, f"{value:.3f}", 13)
            y += 20
    svg.line(302, y - 94, 302, y, c["line"])
    return svg.finish(
        y + 26,
        "The bars start at 0, and the best score is 1. Accuracy is the share of right answers. "
        "Macro-F1 weighs the three labels equally. “No label” means the answer had no usable "
        f"label, so it counts as wrong. Model: {m['model']}, {m['generator_hardware']} "
        f"({m['backend']}). It got the top {m['top_k']} abstracts after reranking. Search: "
        f"{m['retrieval_hardware']}.",
    )


def _ragas(root: Path) -> tuple[dict, list[tuple[str, dict]]]:
    """The RAGAS settings, and each pipeline's differences from hybrid search + reranking."""
    table = final.ablation(root / "results")
    labels = {name: label for label, _, name in final.ROWS}
    rows = _json(root, RAGAS)
    if {r["base"] for r in rows} != {"m3_ragas_rerank"} or len(rows) != len(labels) - 1:
        raise ValueError("expected every other pipeline compared with m3_ragas_rerank")
    for row in rows:
        for metric in final.METRICS:
            means = [_json(root, row[side])["summary"][metric] for side in ("base", "new")]
            saved = [row[metric]["base"], row[metric]["new"]]
            if not all(map(math.isclose, means, saved)):
                raise ValueError(f"{row['new']}'s differences don't match its {metric} score")
    return table, [(labels[r["new"]], r) for r in rows]


def excludes_zero(result: dict) -> bool:
    low, high = result["ci95"]
    return low > 0 or high < 0


def count_seeds(saved: dict, row: dict, metric: str) -> tuple[int, int]:
    """For how many random seeds the interval excludes 0, and of how many. The seed checks must
    be for this comparison, and include its saved interval."""
    found = [
        c["ci95_by_seed"]
        for c in saved["checks"]
        if (c["base"], c["new"], c["metric"]) == (row["base"], row["new"], metric)
    ]
    if (
        len(found) != 1
        or len(found[0]) != len(saved["seeds"])
        or saved["n_boot"] != row["n_boot"]
        or row["seed"] not in saved["seeds"]
        or not same(found[0][saved["seeds"].index(row["seed"])], row[metric]["ci95"])
    ):
        raise ValueError(f"{row['new']}, {metric}: run `significance seeds` again")
    return sum(excludes_zero({"ci95": ci}) for ci in found[0]), len(found[0])


def ragas(theme: str, root: Path) -> Svg:
    table, rows = _ragas(root)
    seeds = _json(root, SEEDS)
    results = [(r[m], m) for _, r in rows for m in final.METRICS]
    sizes = {result["n"] for result, _ in results}
    n = " to ".join(str(k) for k in sorted({min(sizes), max(sizes)}))
    svg = Svg(theme, 0, "RAGAS differences with 95% intervals")
    y = svg.heading(
        "RAGAS differences from hybrid search + reranking",
        f"Each pipeline compared with hybrid search + MedCPT reranking on the same {n} questions, "
        "with 95% intervals. Right of 0 means a higher score than hybrid + reranking.",
    )
    c = svg.c
    svg.dot(30, y + 6, c["accent"], r=5.5)
    total = len(seeds["seeds"])
    svg.text(42, y + 11, f"the interval misses 0 for all {total} random seeds", 13, c["ink2"])
    svg.dot(400, y + 6, c["surface"], c["muted"], 5.5)
    svg.text(412, y + 11, "it includes 0 for at least one seed", 13, c["ink2"])
    x0, width, top = 290, 440, y + 28
    most = math.ceil(max(abs(v) for r, _ in results for v in r["ci95"]) * 10) / 10
    bottom = top + (30 + 26 * len(rows)) * len(final.METRICS)

    def x(value):
        return x0 + width * (value + most) / (2 * most)

    tenths = round(most * 10)
    ticks = [(t / 10, (t + tenths) / (2 * tenths)) for t in range(-tenths, tenths + 1)]
    svg.grid(x0, width, top, bottom, [(f"{t:+.1f}" if t else "0", p) for t, p in ticks])
    svg.line(x(0), top, x(0), bottom, c["ink2"], 1.5)
    y = top
    for metric in final.METRICS:
        svg.text(24, y + 20, RAGAS_NAMES[metric], 13.5, weight=650)
        y += 30
        for label, row in rows:
            d = row[metric]
            svg.text(x0 - 12, y + 14, label, 12.5, anchor="end")
            count, total = count_seeds(seeds, row, metric)
            strong = count == total
            _interval(svg, y + 10, x, d["ci95"][0], d["diff"], d["ci95"][1], strong)
            svg.text(796, y + 14, f"{d['diff']:+.3f}", 12.5, anchor="end")
            y += 26
    e, g = table["evaluation"], table["generator"]
    return svg.finish(
        bottom + 44,
        f"The intervals aren't adjusted for making {len(results)} comparisons, so even a blue dot "
        f"isn't proof. An interval that includes 0 doesn't rule out a difference: {n} questions "
        f"are too few to show small ones. Answers: {g['model']} ({g['generator_hardware']}). "
        f"Evaluator: {e['evaluator']} ({e['evaluator_hardware']}), not checked against experts. "
        f"Search: {table['hardware']}.",
    )


# ------------------------------------------------------------------ output


def build_figures(root: Path) -> dict[str, str]:
    """File name -> SVG text, for every figure in both themes."""
    (laptop, laptop_rows), (mac, mac_rows) = machines(root).values()
    out = {}
    for theme in THEMES:
        for name, svg in {
            "how-it-works": how_it_works(theme, root),
            "one-question": one_question(theme, root),
            "rank-scores": rank_scores(theme),
            "quality-speed-laptop": quality_speed(theme, laptop, laptop_rows),
            "quality-speed-mac": quality_speed(theme, mac, mac_rows),
            "not-first": not_first(theme, root),
            "differences": differences(theme, root),
            "answers": answers(theme, root),
            "ragas": ragas(theme, root),
        }.items():
            out[f"{name}-{theme}.svg"] = str(svg)
    return out


def picture(name: str, alt: str) -> str:
    """Markdown for a figure that follows the reader's light or dark mode on GitHub."""
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/{name}-dark.svg">\n'
        f'  <img alt="{escape(alt)}" src="docs/figures/{name}-light.svg">\n'
        "</picture>"
    )


def _score_and_time(row: dict) -> str:
    p95 = row["latency_ms"]["total"]["p95"]
    return f"{row['label']}, {row['recall@1']:.3f}, at {p95:.0f} ms p95"


def highest(rows: list[dict]) -> str:
    """The pipeline with the highest Recall@1, or all of them if there's a tie."""
    best = max(r["recall@1"] for r in rows)
    return " and ".join(_score_and_time(r) for r in rows if r["recall@1"] == best)


def _bound(value: float) -> str:
    """An end of an interval. Two decimals would turn a tiny number into 0."""
    return f"{value:+.4f}" if 0 < abs(value) < 0.005 else f"{value:+.2f}"


def retrieval_findings(root: Path) -> str:
    """The retrieval graphs, with what they show in words."""
    parts = []
    names = ("quality-speed-laptop", "quality-speed-mac")
    for name, (hardware, rows) in zip(names, machines(root).values(), strict=True):
        baseline = next(r for r in rows if r["system"] == "bm25")
        text = f"highest Recall@1: {highest(rows)}. Baseline: {_score_and_time(baseline)}"
        parts += [
            picture(name, f"Quality and speed on {hardware}: {text}"),
            f"- **{hardware}:** {text}.",
        ]
    hardware, ranks = load_ranks(root)
    n = len(next(iter(ranks.values())))
    table = [
        "| Pipeline (Mac) | First | " + " | ".join(name for name, _, _ in BANDS) + " |",
        "|---|---|---|---|---|",
    ]
    short = []
    for label, system, _ in final.ROWS:
        counts = _bands(ranks[system])
        first = len(ranks[system]) - sum(counts)
        table.append(f"| {label} | {first} | " + " | ".join(map(str, counts)) + " |")
        short.append(f"{label}: {sum(counts)}")
    parts += [
        picture(
            "not-first",
            f"How often the right abstract isn't first, out of {n:,} questions on {hardware}. "
            + "; ".join(short),
        ),
        "\n".join(table),
    ]
    rows = [r for _, family in load_differences(root) for r in family]
    points = [f"{comparison(r)}: {100 * r['recall@1']['diff']:+.1f}" for r in rows if clear(r)]
    parts += [
        picture(
            "differences",
            f"Recall@1 differences with 95% intervals. {len(points)} of {len(rows)} are clear. "
            "In points: " + "; ".join(points),
        ),
        f"- **{len(points)} of the {len(rows)} differences are clear** (Holm-adjusted p below "
        f"0.05). The graph shows every comparison that's part of a Holm adjustment. In "
        "points of Recall@1:\n"
        + "\n".join(f"  - {p}" for p in points)
        + "\n- **The rest aren't clear:** they could be chance. That doesn't prove there's no "
        "difference.",
    ]
    return "\n\n".join(parts)


def answer_findings(root: Path) -> str:
    """The answer graphs, with what they show in words."""
    run, _, counts = load_answers(root)
    s = run["summary"]
    maybe = sum(counts[gold, "maybe"] for gold in LABELS)
    gold_maybe = sum(v for (gold, _), v in counts.items() if gold == "maybe")
    text = (
        f"accuracy {s['accuracy']:.3f}, against {run['majority_accuracy']:.3f} for always saying "
        f'"{run["majority_label"]}". Macro-F1 {s["macro_f1"]:.3f}, against '
        f"{run['majority_macro_f1']:.3f}. The model says maybe {maybe} times, and the experts "
        f"{gold_maybe} times. Both agree on maybe {counts['maybe', 'maybe']} times"
    )
    _, rows = _ragas(root)
    seeds = _json(root, SEEDS)
    results = [(label, r, m, r[m]) for label, r in rows for m in final.METRICS]
    sizes = sorted({d["n"] for *_, d in results})
    questions = f"{sizes[0]} to {sizes[-1]}" if len(sizes) > 1 else str(sizes[0])
    found, depends, includes = [], [], []
    for label, row, metric, d in results:
        low, high = map(_bound, d["ci95"])
        line = (
            f"{label}, {RAGAS_NAMES[metric].lower()}: {d['diff']:+.3f} "
            f"(95% interval {low} to {high})"
        )
        count, total = count_seeds(seeds, row, metric)
        if count == total:
            found.append(line)
        elif count:
            depends.append(f"{line}. It misses 0 for {count} of {total} random seeds")
        else:
            includes.append(line)
    summary = (
        f"{len(includes)} of the {len(results)} intervals include 0 for all "
        f"{len(seeds['seeds'])} random seeds ({questions} questions)"
    )
    limit = "That doesn't rule out a difference: with so few questions, small ones can't be shown"
    return "\n\n".join(
        [
            picture("answers", f"The model's answers against the experts' labels: {text}"),
            f"- **Answers to all {s['n']:,} questions:** {text}.",
            picture(
                "ragas",
                f"RAGAS differences from hybrid search with reranking. {summary}. {limit}. "
                + "; ".join(found + depends),
            ),
            f"- **RAGAS differences from hybrid search + reranking:** {summary}. {limit}.\n"
            + "".join(f"- **Misses 0 for every seed:** {line}.\n" for line in found)
            + "".join(f"- **Depends on the random seed:** {line}.\n" for line in depends)
            + f"- The intervals aren't adjusted for making {len(results)} comparisons, so missing "
            "0 isn't proof of a difference either.",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="the repository folder")
    root = ap.parse_args(argv).root
    verify(root / "results")
    figures = build_figures(root)
    readme = root / "README.md"
    text = splice(readme.read_text(encoding="utf-8"), retrieval_findings(root), RETRIEVAL)
    text = splice(text, answer_findings(root), ANSWERS)
    out = root / "docs" / "figures"
    for name, svg in figures.items():
        (out / name).write_text(svg, encoding="utf-8", newline="\n")
    readme.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
