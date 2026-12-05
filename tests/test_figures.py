"""README figures: checks on the saved data, and that the committed files are up to date."""

import copy
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pytest

from clinical_rag import figures as module
from clinical_rag import final, report
from clinical_rag.figures import (
    ANSWERS,
    BANDS,
    LABELS,
    RETRIEVAL,
    THEMES,
    _bands,
    answer_findings,
    build_figures,
    clear,
    comparison,
    count_seeds,
    differences,
    excludes_zero,
    highest,
    load_answers,
    load_differences,
    load_example,
    load_ranks,
    machines,
    main,
    not_first,
    one_question,
    quality_speed,
    ragas,
    rank_scores,
    retrieval_findings,
)
from clinical_rag.figures import answers as draw_answers
from clinical_rag.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from clinical_rag.report import collect, splice
from clinical_rag.significance import holm_family
from clinical_rag.verify import (
    check_answers,
    check_comparisons,
    check_judge,
    check_ragas,
    check_retrieval,
    same,
    verify,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def drawn():
    return build_figures(ROOT)


def _copy(tmp_path):
    ignore = shutil.ignore_patterns("._*")
    shutil.copytree(ROOT / "results", tmp_path / "results", ignore=ignore)
    (tmp_path / "docs" / "figures").mkdir(parents=True)
    example = Path("docs") / "figures" / "example.json"
    shutil.copy(ROOT / example, tmp_path / example)
    shutil.copy(ROOT / "README.md", tmp_path / "README.md")
    return tmp_path


def _edit_json(path, edit):
    data = json.loads(path.read_text("utf-8"))
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _edit_rows(path, edit):
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    edit(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_bands_cover_every_rank_except_first():
    ranks = dict(enumerate([1, 2, 5, 6, 10, 11, 100, None]))
    assert _bands(ranks) == [2, 2, 3]
    assert BANDS[0][1] == 2 and all(
        a[2] + 1 == b[1] for a, b in zip(BANDS, BANDS[1:], strict=False)
    )


def test_rank_scores_match_the_metrics_code():
    svg = str(rank_scores("light"))
    shown = re.findall(r'font-weight="650"[^>]*text-anchor="middle"[^>]*>([\d.]+)</text>', svg)
    expected = []
    for rank in (1, 2, 5, 10, 11):
        ranked = [str(i) for i in range(1, 21)]
        gold = [str(rank)]
        values = [recall_at_k(ranked, gold, k) for k in (1, 5, 10)]
        values += [mrr_at_k(ranked, gold, 10), ndcg_at_k(ranked, gold, 10)]
        expected += [f"{v:g}" if v in (0, 1) else f"{v:.2f}" for v in values]
    assert shown == expected


def test_ranks_agree_with_the_saved_scores():
    hardware, ranks = load_ranks(ROOT)
    rows = {r["system"]: r for r in collect(ROOT / "results") if r["hardware"] == hardware}
    assert set(ranks) == set(rows) == {system for _, system, _ in final.ROWS}
    for system, values in ranks.items():
        first = len(values) - sum(_bands(values))
        assert first / len(values) == pytest.approx(rows[system]["recall@1"])


def test_answers_agree_with_the_saved_scores():
    run, rows, counts = load_answers(ROOT)
    s = run["summary"]
    assert sum(counts.values()) == len(rows) == s["n"]
    predicted = Counter()
    for (_, label), count in counts.items():
        predicted[label] += count
    assert {label: predicted[label] for label in LABELS} == s["pred_counts"]
    assert predicted[None] == s["unparsed"]


def test_every_difference_has_its_own_adjusted_p_value():
    rows = [r for _, family in load_differences(ROOT) for r in family]
    assert all(r["p_holm"] >= r["mcnemar_recall@1"]["p_value"] for r in rows)
    # the interval and the adjusted test can disagree, and the test decides
    assert any(excludes_zero(r["recall@1"]) and not clear(r) for r in rows)
    svg = build_figures(ROOT)["differences-light.svg"]
    for row in rows:
        assert f">{comparison(row)}</text>" in svg
        assert f">{100 * row['recall@1']['diff']:+.1f}</text>" in svg
    # one filled dot per clear difference, and one in the legend
    accent = THEMES["light"]["accent"]
    assert svg.count(f'r="5.5" fill="{accent}"') == sum(map(clear, rows)) + 1


def test_clear_needs_a_holm_adjusted_p_below_5_percent():
    assert clear({"p_holm": 0.049}) and not clear({"p_holm": 0.05})


@pytest.mark.parametrize(
    ("interval", "expected"),
    [([0.01, 0.1], True), ([-0.2, -0.01], True), ([-0.0002, 0.1], False), ([0, 0.1], False)],
)
def test_excludes_zero(interval, expected):
    assert excludes_zero({"ci95": interval}) is expected


def test_ranks_must_add_up_to_the_saved_recall(tmp_path):
    root = _copy(tmp_path)
    path = root / "results" / "runs" / f"{final.RETRIEVAL}_bm25.jsonl"
    _edit_rows(path, lambda rows: rows[0].update(gold_rank=2))
    with pytest.raises(ValueError, match="add up to its recall@1"):
        load_ranks(root)


def test_answers_must_add_up_to_the_saved_accuracy(tmp_path):
    root = _copy(tmp_path)
    path = root / "results" / f"{final.ANSWERS}.jsonl"
    _edit_rows(path, lambda rows: rows[0].update(label=None))
    with pytest.raises(ValueError, match="add up to its accuracy"):
        load_answers(root)


def test_a_comparison_without_an_adjusted_p_value_is_refused(tmp_path):
    root = _copy(tmp_path)
    _edit_json(root / "results" / "m2_significance_holm.json", lambda rows: rows.pop())
    with pytest.raises(ValueError, match="don't match"):
        load_differences(root)


def test_ragas_differences_must_match_the_saved_scores(tmp_path):
    root = _copy(tmp_path)
    path = root / "results" / "m3_ragas_significance.json"
    _edit_json(path, lambda rows: rows[0]["faithfulness"].update(new=0.5))
    with pytest.raises(ValueError, match="don't match its faithfulness score"):
        answer_findings(root)


def test_figures_are_valid_and_name_their_hardware():
    figures = build_figures(ROOT)
    assert {name.rsplit("-", 1)[1] for name in figures} == {f"{t}.svg" for t in THEMES}
    for text in figures.values():
        ET.fromstring(text)
    # wrapped lines are joined again
    plain = {
        name: " ".join(re.findall(r">([^<>]+)</text>", text)) for name, text in figures.items()
    }
    for theme in THEMES:
        for name in ("quality-speed-laptop", "differences"):
            assert "device cuda, fp16" in plain[f"{name}-{theme}.svg"]
        for name in ("quality-speed-mac", "not-first", "differences", "answers", "ragas"):
            assert "device mps, fp32" in plain[f"{name}-{theme}.svg"]
        assert "not checked against experts" in plain[f"ragas-{theme}.svg"]


def test_main_writes_the_figures_and_findings(tmp_path):
    root = _copy(tmp_path)
    main(["--root", str(root)])
    folder = root / "docs" / "figures"
    written = {p.name: p.read_text("utf-8") for p in folder.glob("[!.]*.svg")}
    assert written == build_figures(root)
    readme = (root / "README.md").read_text("utf-8")
    assert retrieval_findings(root) in readme and answer_findings(root) in readme


def test_the_repo_figures_and_findings_are_up_to_date():
    figures = build_figures(ROOT)
    folder = ROOT / "docs" / "figures"
    hint = "run python -m clinical_rag.figures"
    assert {p.name for p in folder.glob("[!.]*.svg")} == set(figures), hint
    for name, svg in figures.items():
        assert (folder / name).read_text(encoding="utf-8") == svg, f"{name}: {hint}"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert splice(readme, retrieval_findings(ROOT), RETRIEVAL) == readme, hint
    assert splice(readme, answer_findings(ROOT), ANSWERS) == readme, hint


def test_every_figure_in_the_readme_exists_in_both_themes():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    used = re.findall(r'(?:src|srcset)="(docs/figures/[^"]+)"', readme)
    assert set(used) == {f"docs/figures/{name}" for name in build_figures(ROOT)}
    assert all((ROOT / path).exists() for path in used)


# ------------------------------------------------------------------ saved results


def test_all_saved_results_can_be_worked_out_again():
    verify(ROOT / "results")


def test_main_writes_nothing_if_the_results_do_not_match(tmp_path):
    root = _copy(tmp_path)
    before = (root / "README.md").read_text("utf-8")
    _edit_json(
        root / "results" / "m3_generate_rerank.json",
        lambda data: data["summary"].update(macro_f1=0.6),
    )
    with pytest.raises(ValueError, match="saved scores"):
        main(["--root", str(root)])
    assert (root / "README.md").read_text("utf-8") == before
    assert not list((root / "docs" / "figures").glob("*.svg"))


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (0.1 + 0.2, 0.3, True),
        (1, 1.0, True),
        ({"x": [1.0, None]}, {"x": [1.0, None]}, True),
        (float("nan"), float("nan"), True),
        (0.892, 0.893, False),
        (0.5, None, False),
        ({"x": 1}, {"x": 1, "y": 2}, False),
        ([1], [1, 2], False),
    ],
)
def test_same(a, b, expected):
    assert same(a, b) is expected and same(b, a) is expected


def _set(*path, value):
    """An edit that changes one value inside a saved file."""

    def edit(data):
        for key in path[:-1]:
            data = data[key]
        data[path[-1]] = value

    return edit


@pytest.mark.parametrize(
    "key", ["recall@1", "recall@5", "recall@10", "recall@20", "mrr@10", "ndcg@10", "n_queries"]
)
@pytest.mark.parametrize("name", ["m2_rerank_MedCPT-Cross-Encoder", "m3_retrieval_mac"])
def test_every_search_score_is_checked(tmp_path, name, key):
    root = _copy(tmp_path)
    _edit_json(root / "results" / f"{name}.json", _set("summaries", 0, key, value=0.95))
    with pytest.raises(ValueError, match=f"doesn't add up to its {key}"):
        check_retrieval(root / "results", [name])


def test_changed_and_repeated_rows_are_found(tmp_path):
    root = _copy(tmp_path)
    runs = root / "results" / "runs"
    _edit_rows(runs / "m1_retrieval_bm25.jsonl", lambda rows: rows.append(rows[0]))
    with pytest.raises(ValueError, match="more than once"):
        check_retrieval(root / "results", ["m1_retrieval"])
    # the recall stays the same, but the Mac run's checksum doesn't
    path = runs / "m3_retrieval_mac_bm25.jsonl"
    _edit_rows(path, lambda rows: next(r for r in rows if r["gold_rank"] == 8).update(gold_rank=7))
    with pytest.raises(ValueError, match="has changed since the run"):
        check_retrieval(root / "results", ["m3_retrieval_mac"])


def test_ranks_must_match_the_top_10(tmp_path):
    root = _copy(tmp_path)
    path = root / "results" / "runs" / "m1_retrieval_bm25.jsonl"
    _edit_rows(path, lambda rows: next(r for r in rows if r["gold_rank"] == 8).update(gold_rank=7))
    with pytest.raises(ValueError, match="doesn't match its top 10"):
        check_retrieval(root / "results", ["m1_retrieval"])


def test_runs_must_cover_the_same_questions(tmp_path):
    root = _copy(tmp_path)
    path = root / "results" / "runs" / "m1_retrieval_dense.jsonl"

    def rename(rows):
        row = next(r for r in rows if r["gold_rank"] is None)
        row["qid"] = "another"

    _edit_rows(path, rename)
    with pytest.raises(ValueError, match="different questions"):
        check_retrieval(root / "results", ["m1_retrieval"])


@pytest.mark.parametrize(
    ("name", "edit"),
    [
        ("m3_significance_rewrite", _set(0, "recall@1", value={"diff": 0.025, "ci95": [0.01, 1]})),
        ("m1_significance_vs_bm25", _set(0, "recall@1", "ci95", value=[0.02, 0.04])),
        ("m1_significance_vs_dense", _set(0, "mcnemar_recall@1", "gained", value=1)),
        ("m2_significance_vs_hybrid_dbsf", _set(0, "n_queries", value=900)),
        ("m2_significance_parent_vs_chunks", _set(0, "recall@1", "diff", value=0.5)),
        ("m1_significance_holm", _set(0, "p_holm", value=0.001)),
        ("m1_significance_holm", _set(0, "p_value", value=0.5)),
        ("m2_significance_holm", _set(0, "recall@1_diff", value=0.5)),
    ],
)
def test_every_comparison_and_p_value_is_checked(tmp_path, name, edit):
    root = _copy(tmp_path)
    _edit_json(root / "results" / f"{name}.json", edit)
    with pytest.raises(ValueError, match="saved comparison|doesn't match its comparisons"):
        check_comparisons(root / "results")


@pytest.mark.parametrize("key", ["macro_f1", "unparsed", "gold_in_context", "cites_gold"])
def test_every_answer_score_is_checked(tmp_path, key):
    root = _copy(tmp_path)
    path = root / "results" / f"{final.ANSWERS}.json"
    _edit_json(path, _set("summary", key, value=0.6))
    with pytest.raises(ValueError, match="don't add up to its saved scores"):
        check_answers(root / "results", [final.ANSWERS])


def test_ragas_rows_comparisons_and_seeds_are_checked(tmp_path):
    root = _copy(tmp_path)
    results = root / "results"
    seeds = results / "m3_ragas_bootstrap_seeds.json"
    _edit_json(seeds, _set("checks", 0, "seeds_excluding_zero", value=3))
    with pytest.raises(ValueError, match="out of date"):
        check_ragas(results, [])
    path = results / "m3_ragas_significance.json"
    _edit_json(path, _set(0, "faithfulness", "diff", value=0.3))
    with pytest.raises(ValueError, match="saved comparison"):
        check_ragas(results, [])
    _edit_rows(results / "m3_ragas_bm25.jsonl", lambda rows: rows[0].update(faithfulness=0.0))
    with pytest.raises(ValueError, match="saved scores"):
        check_ragas(results, ["m3_ragas_bm25"])


# ------------------------------------------------------------------ seeds


def _seeds(**changes):
    row = {"base": "b", "new": "n", "n_boot": 100, "seed": 1, "m": {"ci95": [0.01, 0.2]}}
    saved = {
        "n_boot": 100,
        "seeds": [0, 1, 2],
        "checks": [
            {
                "base": "b",
                "new": "n",
                "metric": "m",
                "ci95_by_seed": [[-0.01, 0.2], [0.01, 0.2], [0.02, 0.2]],
            }
        ],
    }
    return saved | changes, row


def test_seeds_that_exclude_zero_are_counted():
    assert count_seeds(*_seeds(), "m") == (2, 3)


@pytest.mark.parametrize("key", ["base", "new", "metric"])
def test_seed_checks_must_be_for_this_comparison(key):
    saved, row = _seeds()
    saved["checks"][0][key] = "other"
    with pytest.raises(ValueError, match="significance seeds"):
        count_seeds(saved, row, "m")


@pytest.mark.parametrize("changes", [{"n_boot": 5}, {"seeds": [0, 2, 3]}, {"seeds": [0, 1]}])
def test_seed_checks_must_use_the_same_settings(changes):
    with pytest.raises(ValueError, match="significance seeds"):
        count_seeds(*_seeds(**changes), "m")


def test_old_seed_checks_are_refused():
    saved, row = _seeds()
    row["m"]["ci95"] = [-0.2, 0.2]
    with pytest.raises(ValueError, match="significance seeds"):
        count_seeds(saved, row, "m")


# ------------------------------------------------------------------ what's drawn

LIGHT = THEMES["light"]


def _texts(svg):
    """(x, y, text) of every text in the figure."""
    found = ET.fromstring(str(svg)).iter("{http://www.w3.org/2000/svg}text")
    return [(float(e.get("x")), float(e.get("y")), e.text) for e in found]


def _scale(svg, first, last):
    """Turns an x position into a value, using the positions of two axis labels."""
    xs = {text: x for x, _, text in _texts(svg) if text in (first, last)}
    a, b = (float(text.replace(",", "")) for text in (first, last))
    return lambda x: a + (b - a) * (x - xs[first]) / (xs[last] - xs[first])


def _intervals(svg, to_value):
    """(low, value, high, filled) of every interval, from top to bottom."""
    lines = re.findall(
        r'<line x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" [^>]*stroke-width="2.5" [^>]*"butt"',
        svg,
    )
    dots = re.findall(r'<circle cx="([\d.]+)" cy="([\d.]+)" r="5.5" fill="([^"]+)"', svg)
    dots = {float(y): (float(x), fill) for x, y, fill in dots}
    found = []
    for x1, y, x2 in lines:
        x, fill = dots[float(y)]
        filled = fill == LIGHT["accent"]
        found.append((to_value(float(x1)), to_value(x), to_value(float(x2)), filled))
    return found


def _difference(base, new, low, diff, high, p, p_holm):
    return {
        "base": base,
        "new": new,
        "n_queries": 40,
        "recall@1": {"base": 0.5, "new": 0.5 + diff, "diff": diff, "ci95": [low, high]},
        "mcnemar_recall@1": {"gained": 1, "lost": 1, "p_value": p},
        "p_holm": p_holm,
    }


DIFFERENCES = [
    _difference("m1_retrieval_bm25", "m1_retrieval_dense", 0.02, 0.06, 0.09, 0.001, 0.004),
    # the raw p-value is below 0.05, but the adjusted one isn't
    _difference("m1_retrieval_bm25", "m1_retrieval_hybrid_rrf", 0.01, 0.03, 0.12, 0.03, 0.09),
    _difference("m1_retrieval_dense", "m1_retrieval_hybrid_rrf", -0.14, -0.08, -0.01, 0.01, 0.02),
]


def test_comparisons_name_the_new_pipeline_first():
    assert [comparison(r) for r in DIFFERENCES] == [
        "Dense vs BM25",
        "Hybrid RRF vs BM25",
        "Hybrid RRF vs Dense",
    ]
    base = "m3_retrieval_mac_hybrid_dbsf+rerank_parent"
    row = {"base": base, "new": base + "@rewrite"}
    assert comparison(row) == "Hybrid DBSF + MedCPT (abstracts): rewriting vs none"


def test_differences_are_drawn_at_their_values(monkeypatch):
    monkeypatch.setattr(module, "load_differences", lambda root: [("Search", DIFFERENCES)])
    svg = str(differences("light", ROOT))
    found = _intervals(svg, _scale(svg, "-15", "+10"))
    expected = [(2, 6, 9, True), (1, 3, 12, False), (-14, -8, -1, True)]
    for (*values, filled), (*points, strong) in zip(found, expected, strict=True):
        assert values == pytest.approx(points, abs=0.05) and filled is strong
    shown = [text for _, _, text in _texts(svg)]
    for row, text in zip(DIFFERENCES, ("+6.0", "+3.0", "-8.0"), strict=True):
        assert shown.index(comparison(row)) + 1 == shown.index(text)
    text = retrieval_findings(ROOT)
    assert "**2 of the 3 differences are clear**" in text
    assert "- Dense vs BM25: +6.0" in text and "- Hybrid RRF vs Dense: -8.0" in text
    assert "- Hybrid RRF vs BM25" not in text


def test_zero_is_on_the_axis_even_if_every_difference_is_far_from_it(monkeypatch):
    rows = [_difference("m1_retrieval_bm25", "m1_retrieval_dense", 0.11, 0.12, 0.13, 0.01, 0.01)]
    monkeypatch.setattr(module, "load_differences", lambda root: [("Search", rows)])
    svg = str(differences("light", ROOT))
    line = re.search(rf'<line x1="([\d.]+)"[^>]*stroke="{LIGHT["ink2"]}" stroke-width="1.5"', svg)
    assert _scale(svg, "0", "+15")(float(line[1])) == pytest.approx(0, abs=0.05)


def test_comparisons_on_another_machine_are_refused(monkeypatch):
    monkeypatch.setattr(module, "HEADINGS", (("A", "laptop"), ("B", "Mac mini"), ("C", "Mac mini")))
    with pytest.raises(ValueError, match="wasn't compared on the Mac mini"):
        load_differences(ROOT)


def _pipeline(label, recall, p50, p95, source="a"):
    return {
        "label": label,
        "n_queries": 40,
        "recall@1": recall,
        "latency_ms": {"total": {"p50": p50, "p95": p95}},
        "rewrites": None,
        "source": source,
    }


def test_quality_and_speed_are_drawn_at_their_values():
    rows = [_pipeline("A", 0.62, 20, 60), _pipeline("B", 0.81, 100, 140), _pipeline("C", 0.7, 5, 9)]
    svg = str(quality_speed("light", "a laptop", rows))
    quality, speed = _scale(svg, "0.55", "0.85"), _scale(svg, "0", "100")
    dots = re.findall(r'<circle cx="([\d.]+)" cy="([\d.]+)" r="(6|4)" fill="([^"]+)"', svg)
    big = [(quality(float(x)), fill) for x, _, r, fill in dots if r == "6"]
    assert [v for v, _ in big] == pytest.approx([0.62, 0.81, 0.7], abs=0.001)
    assert [fill == LIGHT["accent"] for _, fill in big] == [False, True, False]
    small = [speed(float(x)) for x, _, r, _ in dots if r == "4"]
    assert small == pytest.approx([20, 60, 100, 140, 5, 9], abs=0.1)
    shown = [text for _, _, text in _texts(svg)]
    assert [s for s in shown if " / " in s] == ["20 / 60", "100 / 140", "5 / 9"]
    assert "several results files" not in " ".join(shown)
    rows[0]["source"] = "b"
    shown = " ".join(text for _, _, text in _texts(quality_speed("light", "a laptop", rows)))
    assert "several results files" in shown


@pytest.mark.parametrize("p95", [0.5, 151, 15_001, 400_000])
def test_any_latency_and_recall_can_be_drawn(p95):
    svg = str(quality_speed("light", "x", [_pipeline("A", 0.0, 0.1, p95)]))
    assert "-0.0" not in svg
    ET.fromstring(svg)


def test_every_pipeline_with_the_highest_recall_is_named():
    rows = [_pipeline("A", 0.8, 1, 2), _pipeline("B", 0.7, 1, 3), _pipeline("C", 0.8, 1, 4)]
    assert highest(rows) == "A, 0.800, at 2 ms p95 and C, 0.800, at 4 ms p95"


def test_each_machine_has_its_own_rows_and_figure(drawn):
    used = machines(ROOT)
    assert "cuda" in used["laptop"][0] and "mps" in used["Mac mini"][0]
    for name, machine in (("laptop", "laptop"), ("mac", "Mac mini")):
        hardware, rows = used[machine]
        assert rows == [r for r in collect(ROOT / "results") if r["hardware"] == hardware]
        assert drawn[f"quality-speed-{name}-light.svg"] == str(
            quality_speed("light", hardware, rows)
        )
        text = retrieval_findings(ROOT)
        assert f"- **{hardware}:** highest Recall@1: {highest(rows)}. Baseline: BM25" in text


def test_bars_for_not_first_match_their_counts(monkeypatch):
    ranks = {
        system: dict(enumerate([1] * 10 + [3] * (40 + i) + [8] * 20 + [None] * 30))
        for i, (_, system, _) in enumerate(final.ROWS)
    }
    monkeypatch.setattr(module, "load_ranks", lambda root: ("a Mac", ranks))
    svg = str(not_first("light", ROOT))
    to_value = _scale(svg, "0", "50")
    start = to_value(0)
    found = {
        fill: [
            to_value(float(w) + 2) - start
            for w in re.findall(rf'width="([\d.]+)" height="22" rx="2" fill="{fill}"', svg)
        ]
        for fill in LIGHT["steps"]
    }
    expected = [[40, 41, 42, 43, 44], [20] * 5, [30] * 5]
    for fill, values in zip(LIGHT["steps"], expected, strict=True):
        assert found[fill] == pytest.approx(values, abs=0.1)
    totals = [text for x, _, text in _texts(svg) if text in {"90", "91", "92", "93", "94"}]
    assert totals == ["90", "91", "92", "93", "94"]
    text = retrieval_findings(ROOT)
    assert "| BM25 | 10 | 40 | 20 | 30 |" in text
    assert "out of 100 questions on a Mac" in text


def test_the_findings_agree_with_the_first_place_counts():
    _, ranks = load_ranks(ROOT)
    for label, system, _ in final.ROWS:
        first = sum(r == 1 for r in ranks[system].values())
        assert f"| {label} | {first} | " in retrieval_findings(ROOT)


ANSWER_COUNTS = {
    ("yes", "yes"): 11, ("yes", "no"): 2, ("yes", "maybe"): 23, ("yes", None): 4,
    ("no", "yes"): 5, ("no", "no"): 16, ("no", "maybe"): 7, ("no", None): 8,
    ("maybe", "yes"): 9, ("maybe", "no"): 10, ("maybe", "maybe"): 31, ("maybe", None): 12,
}  # fmt: skip


def _answers(monkeypatch):
    run, rows, _ = load_answers(ROOT)
    run = copy.deepcopy(run)
    run["summary"] |= {"n": 138, "accuracy": 0.42, "macro_f1": 0.37}
    run |= {"majority_accuracy": 0.63, "majority_macro_f1": 0.21}
    counts = Counter(ANSWER_COUNTS)
    monkeypatch.setattr(module, "load_answers", lambda root: (run, rows, counts))


def test_the_answer_table_has_expert_rows_and_model_columns(monkeypatch):
    _answers(monkeypatch)
    svg = draw_answers("light", ROOT)
    texts = _texts(svg)
    columns = {text: x for x, _, text in texts if text in ("yes", "no", "maybe", "no label")}
    rows = {text[8:]: y for _, y, text in texts if text.startswith("Expert: ")}
    for (gold, label), count in ANSWER_COUNTS.items():
        cell = [
            text
            for x, y, text in texts
            if x == columns[label or "no label"] and 0 < y - rows[gold] < 20
        ]
        assert cell == [str(count)]
    shown = [text for _, _, text in texts]
    for text in ("11 of 40 right (28%)", "16 of 36 right (44%)", "31 of 62 right (50%)"):
        assert text in shown
    assert str(svg).count(f'r="10" fill="{LIGHT["good"]}"') == 3  # one per expert label


def test_the_answer_bars_match_their_scores(monkeypatch):
    _answers(monkeypatch)
    svg = str(draw_answers("light", ROOT))
    bars = re.findall(r'<path d="M302 [\d.]+h([\d.]+)q[^"]*" fill="([^"]+)"', svg)
    assert [(float(w) + 4) / 420 for w, _ in bars] == pytest.approx(
        [0.42, 0.63, 0.37, 0.21], abs=0.001
    )
    assert [fill for _, fill in bars] == [LIGHT["accent"], LIGHT["muted"]] * 2
    text = answer_findings(ROOT)
    assert "accuracy 0.420, against 0.630" in text and "Macro-F1 0.370, against 0.210" in text
    assert "The model says maybe 61 times, and the experts 62 times" in text
    assert "Both agree on maybe 31 times" in text


def _ragas_rows():
    def row(new, *values):
        metrics = {
            m: {"n": 30, "diff": diff, "ci95": [low, high]}
            for m, (low, diff, high) in zip(final.METRICS, values, strict=True)
        }
        return {"base": "m3_ragas_rerank", "new": new, "n_boot": 100, "seed": 0, **metrics}

    return [
        # misses 0 for every seed, includes it, and misses 0 only for seed 0
        ("First", row("a", (-0.25, -0.2, -0.05), (-0.1, 0.03, 0.15), (0.0001, 0.08, 0.17))),
        ("Second", row("b", (0.02, 0.07, 0.12), (-0.22, -0.11, 0.01), (-0.03, 0.04, 0.09))),
    ]


def _fake_ragas(monkeypatch):
    rows = _ragas_rows()
    checks = [
        {
            "base": row["base"],
            "new": row["new"],
            "metric": m,
            "ci95_by_seed": [
                row[m]["ci95"],
                [-0.0001, 0.17] if row[m]["ci95"][0] == 0.0001 else row[m]["ci95"],
            ],
        }
        for _, row in rows
        for m in final.METRICS
    ]
    seeds = {"n_boot": 100, "seeds": [0, 1], "checks": checks}
    table, _ = module._ragas(ROOT)
    load = module._json
    monkeypatch.setattr(module, "_ragas", lambda root: (table, rows))
    monkeypatch.setattr(
        module, "_json", lambda root, name: seeds if name == module.SEEDS else load(root, name)
    )


def test_ragas_differences_are_drawn_at_their_values(monkeypatch):
    _fake_ragas(monkeypatch)
    svg = str(ragas("light", ROOT))
    found = _intervals(svg, _scale(svg, "-0.3", "+0.3"))
    expected = [
        (-0.25, -0.2, -0.05, True),
        (0.02, 0.07, 0.12, True),
        (-0.1, 0.03, 0.15, False),
        (-0.22, -0.11, 0.01, False),
        (0.0001, 0.08, 0.17, False),  # misses 0 for the saved seed, but not for the other one
        (-0.03, 0.04, 0.09, False),
    ]
    for (*values, filled), (*points, strong) in zip(found, expected, strict=True):
        assert values == pytest.approx(points, abs=0.001) and filled is strong


def test_ragas_findings_use_three_separate_groups(monkeypatch):
    _fake_ragas(monkeypatch)
    text = answer_findings(ROOT)
    assert "3 of the 6 intervals include 0 for all 2 random seeds (30 questions)" in text
    assert "That doesn't rule out a difference" in text
    assert "**Misses 0 for every seed:** First, faithfulness: -0.200" in text
    assert "**Misses 0 for every seed:** Second, faithfulness: +0.070" in text
    line = "First, answer correctness: +0.080 (95% interval +0.0001 to +0.17)"
    assert f"**Depends on the random seed:** {line}. It misses 0 for 1 of 2" in text


def test_real_ragas_findings():
    text = answer_findings(ROOT)
    assert "10 of the 12 intervals include 0 for all 10 random seeds (30 questions)" in text
    assert "**Depends on the random seed:** Dense, answer correctness" in text


# ------------------------------------------------------------------ the example


def test_the_example_question_is_the_one_from_pubmedqa():
    example, _, _ = load_example(ROOT)
    assert example["qid"] == "24748473" and "PubMedQA" in example["source"]
    digest = hashlib.sha256(example["question"].encode("utf-8")).hexdigest()
    assert digest == "8000b567f149883a2db82525a164fca9ad53b97e25cf8623194cdd29b87d4363"


def _change_example(monkeypatch, system=None, rank=None, **answer):
    hardware, ranks = load_ranks(ROOT)
    run, rows, counts = load_answers(ROOT)
    ranks, rows = copy.deepcopy(ranks), copy.deepcopy(rows)
    if system:
        ranks[system]["24748473"] = rank
    rows["24748473"].update(answer)
    monkeypatch.setattr(module, "load_ranks", lambda root: (hardware, ranks))
    monkeypatch.setattr(module, "load_answers", lambda root: (run, rows, counts))


@pytest.mark.parametrize(
    "changes",
    [
        {"system": "bm25", "rank": 3},
        {"system": "dense", "rank": 2},
        {"system": "hybrid_dbsf", "rank": 2},
        {"system": "hybrid_dbsf+rerank_parent", "rank": 2},
        {"system": "hybrid_dbsf+rerank_parent@rewrite", "rank": 2},
        {"label": "no"},
        {"cited": ["24748473"]},
        {"cited": []},
        {"contexts": ["1", "2", "3"], "cited": ["1", "2", "3"]},
    ],
)
def test_the_example_must_show_what_the_readme_says(monkeypatch, changes):
    _change_example(monkeypatch, **changes)
    with pytest.raises(ValueError, match="no longer shows"):
        load_example(ROOT)


@pytest.mark.parametrize("rank", [None, 11])
def test_the_example_needs_a_top_10_rank(monkeypatch, rank):
    _change_example(monkeypatch, "bm25", rank)
    with pytest.raises(ValueError, match="top 10 rank"):
        load_example(ROOT)


def test_the_example_figure_shows_the_ranks_and_how_untypical_it_is():
    svg = str(one_question("light", ROOT))
    _, found, _ = load_example(ROOT)
    marked = re.findall(r'font-weight="650"[^>]*text-anchor="middle" fill="#ffffff">(\d+)<', svg)
    assert marked == [str(found[system]) for _, system, _ in final.ROWS]
    boxes = [
        (float(x) - 288) / 34 + 1
        for x in re.findall(rf'<rect x="(\d+)"[^>]*height="28"[^>]*fill="{LIGHT["accent"]}"', svg)
    ]
    assert boxes == [found[system] for _, system, _ in final.ROWS]
    text = " ".join(text for _, _, text in _texts(svg))
    _, rows, _ = load_answers(ROOT)
    right = sum(r["label"] == r["gold_label"] for r in rows.values())
    assert f"Only {right:,} of the {len(rows):,} answers are right" in text
    assert "cites all 3 abstracts it got, including the right one" in text


def test_the_example_ticks_follow_the_answer(monkeypatch):
    example, found, row = load_example(ROOT)
    for changes, marks in (
        ({}, ["good", "good"]),
        ({"label": "no"}, ["bad", "good"]),
        ({"cited": []}, ["good", "bad"]),
    ):
        changed = row | changes
        monkeypatch.setattr(module, "load_example", lambda root, r=changed: (example, found, r))
        svg = str(one_question("light", ROOT))
        fills = re.findall(r'r="10" fill="([^"]+)"', svg)
        assert fills == [LIGHT[m] for m in marks]


def test_text_is_escaped():
    svg = module.Svg("light", 10, 'a "label" <b>')
    svg.text(0, 0, "x < y & z")
    svg.value(0, 0, "<i>")
    assert "x &lt; y &amp; z" in str(svg) and "&lt;i&gt;" in str(svg)
    ET.fromstring(str(svg))
    assert 'alt="a &quot;b&quot; &lt;c&gt;"' in module.picture("x", 'a "b" <c>')


def test_holm_is_not_the_raw_p_value():
    rows = holm_family([ROOT / "results" / "m1_significance_vs_bm25.json"])
    assert any(r["p_holm"] > r["p_value"] for r in rows)


@pytest.mark.parametrize(
    "path",
    [
        ("n",),
        ("accuracy",),
        ("cohen_kappa",),
        ("unparsed",),
        ("confusion", "yes", "maybe"),
        ("latency_ms", "p95"),
        ("special_token_replies",),
    ],
)
def test_every_saved_judge_number_is_checked(tmp_path, path):
    root = _copy(tmp_path)
    check_judge(root / "results")
    _edit_json(root / "results" / f"{final.JUDGE}.json", _set("agreement", *path, value=7))
    with pytest.raises(ValueError, match="saved agreement"):
        check_judge(root / "results")
    with pytest.raises(ValueError, match="saved agreement"):  # and it's part of the full check
        verify(root / "results")


@pytest.mark.parametrize("key", ["calls", "input", "output", "reasoning", "allowance", "list_cost"])
def test_a_hosted_judge_s_saved_use_is_checked(tmp_path, key):
    root = _copy(tmp_path)
    name = final.JUDGES[1]
    check_judge(root / "results", name)
    _edit_json(root / "results" / f"{name}.json", _set("meta", "usage", key, value=7))
    with pytest.raises(ValueError, match="saved usage"):
        verify(root / "results")


def test_the_readme_tables_and_the_summary_are_up_to_date():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    results, answers = report.build(ROOT / "results"), final.build(ROOT / "results")
    hint = "run python -m clinical_rag.report"
    assert splice(readme, results) == readme, hint
    assert splice(readme, answers, report.ANSWERS) == readme, hint
    summary = (ROOT / "results" / "summary.md").read_text(encoding="utf-8")
    assert summary == f"{results}\n{answers}", hint


def test_repeated_judge_rows_are_refused(tmp_path):
    root = _copy(tmp_path)
    path = root / "results" / f"{final.JUDGE}.json"
    _edit_rows(path.with_suffix(".jsonl"), lambda rows: rows.append(rows[0]))
    with pytest.raises(ValueError, match="more than once"):
        check_judge(root / "results")
    check_judge(root / "results", "no_such_run")  # nothing to check yet


def test_the_hosted_answers_and_their_comparison_are_checked(tmp_path):
    from clinical_rag.verify import check_hosted_answers

    root = _copy(tmp_path)
    check_hosted_answers(root / "results")
    path = root / "results" / f"{final.ANSWER_COMPARISON}.json"
    _edit_json(path, lambda data: data[0]["mcnemar_accuracy"].update(gained=1))
    with pytest.raises(ValueError, match="doesn't match its answer runs"):
        check_hosted_answers(root / "results")


def test_the_hosted_answers_need_the_same_abstracts_and_prompt(tmp_path):
    root = _copy(tmp_path)
    assert "Going from the local model" in final.hosted_text(root / "results")
    path = root / "results" / f"{final.HOSTED_ANSWERS}.json"
    _edit_json(path, _set("meta", "top_k", value=5))
    with pytest.raises(ValueError, match="differ in top_k"):
        final.hosted_text(root / "results")
    path.unlink()  # before the hosted run, there's no section
    assert final.hosted_text(root / "results") == ""


def test_the_hosted_answers_need_the_same_abstracts_per_question(tmp_path):
    from clinical_rag.verify import check_hosted_answers

    root = _copy(tmp_path)
    path = root / "results" / f"{final.HOSTED_ANSWERS}.jsonl"
    _edit_rows(path, lambda rows: rows[0].update(contexts=["1", "2", "3"]))
    with pytest.raises(ValueError, match="same abstracts"):
        check_hosted_answers(root / "results")


def test_a_comparison_without_its_hosted_run_is_refused(tmp_path):
    from clinical_rag.verify import check_hosted_answers

    root = _copy(tmp_path)
    (root / "results" / f"{final.HOSTED_ANSWERS}.json").unlink()
    with pytest.raises(ValueError, match="has no"):
        check_hosted_answers(root / "results")


def test_every_hosted_pipeline_and_its_comparison_are_checked(tmp_path):
    from clinical_rag.verify import check_hosted_pipelines

    root = _copy(tmp_path)
    check_hosted_pipelines(root / "results")
    assert "McNemar p (Holm)" in final.hosted_pipelines_text(root / "results")
    path = root / "results" / f"{final.HOSTED_PIPELINES}.json"
    _edit_json(path, lambda data: data[0]["mcnemar_accuracy"].update(p_holm=0.5))
    with pytest.raises(ValueError, match="doesn't match its answer runs"):
        check_hosted_pipelines(root / "results")
    _edit_json(path, lambda data: data.reverse())
    with pytest.raises(ValueError, match="compares other runs"):
        final.hosted_pipelines_text(root / "results")


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("system", "dense", "answered for dense"),
        ("retrieval_sha256", "0" * 64, "didn't use the bm25 rows"),
        ("top_k", 5, "differ in top_k"),
        ("provider", "elsewhere", "differ in provider"),
        ("queries_sha256", "0", f"and {final.RETRIEVAL} differ in queries_sha256"),
        ("docs_sha256", "0", f"and {final.RETRIEVAL} differ in docs_sha256"),
        ("rewrites", None, "doesn't name the rewrites"),
    ],
)
def test_each_hosted_pipeline_run_needs_its_own_search_and_the_same_settings(
    tmp_path, key, value, error
):
    root = _copy(tmp_path)
    name = final.HOSTED_ROWS[-1 if key == "rewrites" else 0][2]
    _edit_json(root / "results" / f"{name}.json", _set("meta", key, value=value))
    with pytest.raises(ValueError, match=error):
        final.hosted_pipelines_text(root / "results")


def test_the_hosted_pipelines_wait_for_every_run(tmp_path):
    from clinical_rag.verify import check_hosted_pipelines

    root = _copy(tmp_path)
    (root / "results" / f"{final.HOSTED_ROWS[0][2]}.json").unlink()
    assert final.hosted_pipelines_text(root / "results") == ""
    with pytest.raises(ValueError, match="missing some of its answer runs"):
        check_hosted_pipelines(root / "results")
    (root / "results" / f"{final.HOSTED_PIPELINES}.json").unlink()
    check_hosted_pipelines(root / "results")  # nothing to check yet


def test_the_hosted_evaluator_s_runs_and_comparison_are_checked(tmp_path):
    from clinical_rag.verify import check_evaluator

    root = _copy(tmp_path)
    check_evaluator(root / "results")
    assert "Pearson correlation" in final.evaluator_text(root / "results")
    path = root / "results" / f"{final.EVALUATOR_COMPARISON}.json"
    _edit_json(path, lambda data: data[0]["faithfulness"].update(diff=0.5))
    with pytest.raises(ValueError, match="doesn't get its saved comparison"):
        check_evaluator(root / "results")
    _edit_json(path, lambda data: data.reverse())
    with pytest.raises(ValueError, match="compares other runs"):
        final.evaluator_text(root / "results")


def test_the_hosted_evaluator_s_saved_use_is_checked(tmp_path):
    from clinical_rag.verify import check_evaluator

    root = _copy(tmp_path)
    path = root / "results" / f"{final.EVALUATOR_ROWS[0][2]}.json"
    _edit_json(path, _set("summary", "usage", "allowance", value=9.0))
    with pytest.raises(ValueError, match="saved use"):
        check_evaluator(root / "results")


def test_the_hosted_evaluator_must_score_the_same_answers(tmp_path):
    root = _copy(tmp_path)
    name = final.EVALUATOR_ROWS[0][2]
    _edit_json(root / "results" / f"{name}.json", _set("meta", "generations_sha256", value="0"))
    with pytest.raises(ValueError, match="scored another version"):
        final.evaluator_text(root / "results")


def test_the_hosted_evaluator_section_waits_for_every_run(tmp_path):
    from clinical_rag.verify import check_evaluator

    root = _copy(tmp_path)
    (root / "results" / f"{final.EVALUATOR_ROWS[0][2]}.json").unlink()
    assert final.evaluator_text(root / "results") == ""
    with pytest.raises(ValueError, match="missing some of its runs"):
        check_evaluator(root / "results")
    (root / "results" / f"{final.EVALUATOR_COMPARISON}.json").unlink()
    check_evaluator(root / "results")  # nothing to check yet
