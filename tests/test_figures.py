"""README figures: checks on the saved data, and that the committed files are up to date."""

import json
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pytest

from clinical_rag import final
from clinical_rag.figures import (
    ANSWERS,
    BANDS,
    LABELS,
    RETRIEVAL,
    THEMES,
    _bands,
    _robust,
    answer_findings,
    build_figures,
    clear,
    comparison,
    excludes_zero,
    load_answers,
    load_differences,
    load_ranks,
    main,
    rank_scores,
    retrieval_findings,
)
from clinical_rag.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from clinical_rag.report import collect, splice

ROOT = Path(__file__).resolve().parents[1]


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


def test_an_interval_that_depends_on_the_seed_is_not_robust(tmp_path):
    root = _copy(tmp_path)
    above = {"ci95": [0.0001, 0.1]}
    assert not _robust(root, "m3_ragas_dense", "answer_correctness", above)
    assert _robust(root, "m3_ragas_bm25", "answer_correctness", above)  # no seeds to check
    text = answer_findings(root)
    assert "**Depends on the random seed:** Dense, answer correctness" in text
    assert "10 of the 12 intervals clearly include 0" in text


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
