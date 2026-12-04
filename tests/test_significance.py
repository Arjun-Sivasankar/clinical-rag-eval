import json

import numpy as np
import pytest

from clinical_rag.significance import compare, mcnemar_exact, per_query


def test_per_query_matches_metric_definitions():
    m = per_query({"a": 1, "b": 3, "c": None}, ["a", "b", "c"])
    assert m["recall@1"].tolist() == [1, 0, 0]
    assert m["mrr@10"].tolist() == pytest.approx([1, 1 / 3, 0])
    assert m["ndcg@10"].tolist() == pytest.approx([1, 0.5, 0])


def test_mcnemar_exact():
    a = np.array([1, 1, 1, 0, 0])
    b = np.array([1, 0, 0, 0, 1])
    gained, lost, p = mcnemar_exact(a, b)
    assert (gained, lost) == (1, 2)
    assert p == pytest.approx(1.0)  # 2 * P(X <= 1 | n=3) = 2 * 4/8, capped at 1
    assert mcnemar_exact(np.ones(3), np.ones(3))[2] == 1.0


def test_compare(tmp_path):
    def run(path, ranks):
        path.write_text(
            "".join(json.dumps({"qid": str(i), "gold_rank": r}) + "\n" for i, r in enumerate(ranks))
        )
        return path

    base = run(tmp_path / "base.jsonl", [2, 2, 1, None])
    new = run(tmp_path / "new.jsonl", [1, 1, 1, 1])
    out = compare(base, new, n_boot=200)
    assert out["recall@1"]["diff"] == pytest.approx(0.75)
    assert out["mcnemar_recall@1"]["gained"] == 3
    for m in ("recall@1", "mrr@10", "ndcg@10"):
        lo, hi = out[m]["ci95"]
        assert lo <= out[m]["diff"] <= hi
    assert compare(base, new, n_boot=200) == out  # fixed seed -> identical output


def test_holm_matches_hand_computed():
    from clinical_rag.significance import holm

    # sorted p: 0.01*3=0.03, 0.02*2=0.04, 0.04*1 -> max(0.04, 0.04)=0.04; input order restored
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])  # capped at 1, monotone


def test_report_splice_replaces_only_the_marked_block():
    from clinical_rag.report import END, START, splice

    readme = f"# T\n\nintro\n{START}\nold table\n{END}\n\nrest\n"
    out = splice(readme, "| new |\n")
    assert out == f"# T\n\nintro\n{START}\n| new |\n{END}\n\nrest\n"
    assert splice(out, "| new |\n") == out  # idempotent


def _ragas_run(folder, name, scores, planned):
    """scores: qid -> (faithfulness, context recall, answer correctness)"""
    from clinical_rag.significance import RAGAS_METRICS

    rows = [{"qid": q, **dict(zip(RAGAS_METRICS, s, strict=True))} for q, s in scores.items()]
    path = folder / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    path.with_suffix(".json").write_text(json.dumps({"meta": {"question_ids": planned}}))
    return path


NAN = float("nan")
BASE = {"1": (0.0, 0.5, NAN), "2": (0.5, 0.5, 0.2), "3": (1.0, 0.5, 0.4)}


def test_compare_ragas_pairs_questions_by_id(tmp_path):
    from clinical_rag.significance import compare_ragas

    # the same questions in another order: each faithfulness score is exactly 0.5 higher
    new = {"3": (1.5, 1.0, 0.8), "1": (0.5, 0.5, 0.3), "2": (1.0, 0.0, 0.6)}
    out = compare_ragas(
        _ragas_run(tmp_path, "a", BASE, ["1", "2", "3"]),
        _ragas_run(tmp_path, "b", new, ["1", "2", "3"]),
    )
    assert out["planned"] == 3 and out["faithfulness"]["n"] == 3
    assert out["faithfulness"]["diff"] == pytest.approx(0.5)
    assert out["faithfulness"]["ci95"] == pytest.approx([0.5, 0.5])  # not just a mean of 0.5
    assert out["context_recall"]["diff"] == pytest.approx(0.0)
    low, high = out["context_recall"]["ci95"]
    assert low < 0 < high
    correct = out["answer_correctness"]  # question 1 has no score in the first run
    assert correct["n"] == 2
    assert (correct["base"], correct["new"]) == (pytest.approx(0.3), pytest.approx(0.7))


def test_compare_ragas_counts_a_missing_row_as_not_scored(tmp_path):
    """A question that failed on every score isn't saved, but it was still planned."""
    from clinical_rag.significance import compare_ragas

    planned = ["1", "2", "3"]
    new = {"1": (0.5, 0.5, 0.3), "3": (1.5, 1.0, 0.8)}
    out = compare_ragas(
        _ragas_run(tmp_path, "a", BASE, planned), _ragas_run(tmp_path, "b", new, planned)
    )
    assert out["planned"] == 3
    assert out["faithfulness"]["n"] == 2 and out["answer_correctness"]["n"] == 1
    assert out["faithfulness"]["diff"] == pytest.approx(0.5)


def test_compare_ragas_refuses_mismatched_runs(tmp_path):
    from clinical_rag.significance import compare_ragas

    one = _ragas_run(tmp_path, "a", {"1": (0.1, 0.1, 0.1)}, ["1", "2"])
    # the rows overlap, but the runs planned different questions
    other = _ragas_run(tmp_path, "b", {"1": (0.1, 0.1, 0.1)}, ["1", "3"])
    with pytest.raises(ValueError, match="different questions"):
        compare_ragas(one, other)
    extra = _ragas_run(tmp_path, "c", {"9": (0.1, 0.1, 0.1)}, ["1", "2"])
    with pytest.raises(ValueError, match="weren't planned, e.g. 9"):
        compare_ragas(one, extra)
    unscored = _ragas_run(tmp_path, "d", {"1": (0.1, NAN, 0.1)}, ["1", "2"])
    with pytest.raises(ValueError, match="no question has context_recall"):
        compare_ragas(one, unscored)


def _answers(path, labels, gold):
    rows = [
        {"qid": str(i), "gold_label": g, "label": p}
        for i, (g, p) in enumerate(zip(gold, labels, strict=True))
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_answer_runs_are_compared_on_accuracy_and_macro_f1(tmp_path):
    from clinical_rag.rag import macro_f1
    from clinical_rag.significance import compare_answers

    gold = ["yes", "no", "maybe", "yes", "no", "yes"]
    base_labels = ["yes", "yes", None, "maybe", "no", "no"]
    new_labels = ["yes", "no", "maybe", "yes", "maybe", "no"]
    base = _answers(tmp_path / "base.jsonl", base_labels, gold)
    new = _answers(tmp_path / "new.jsonl", new_labels, gold)
    out = compare_answers(base, new, n_boot=500)
    assert out["accuracy"]["base"] == pytest.approx(2 / 6)
    assert out["accuracy"]["new"] == pytest.approx(4 / 6)
    assert out["macro_f1"]["base"] == pytest.approx(macro_f1(gold, base_labels))
    assert out["macro_f1"]["new"] == pytest.approx(macro_f1(gold, new_labels))
    # right only in the new run: questions 1, 2, 3; only in the base run: question 4
    assert out["mcnemar_accuracy"]["gained"] == 3 and out["mcnemar_accuracy"]["lost"] == 1
    lo, hi = out["accuracy"]["ci95"]
    assert lo <= out["accuracy"]["diff"] <= hi
    assert out == compare_answers(base, new, n_boot=500)  # the same seed gives the same result


def test_answer_runs_must_cover_the_same_questions(tmp_path):
    from clinical_rag.significance import compare_answers

    base = _answers(tmp_path / "base.jsonl", ["yes", "no"], ["yes", "no"])
    other = _answers(tmp_path / "other.jsonl", ["yes", "no"], ["yes", "yes"])
    fewer = _answers(tmp_path / "fewer.jsonl", ["yes"], ["yes"])
    for new in (other, fewer):
        with pytest.raises(ValueError, match="same questions"):
            compare_answers(base, new)


def test_an_answer_run_with_a_repeated_question_is_refused(tmp_path):
    from clinical_rag.significance import compare_answers

    base = _answers(tmp_path / "base.jsonl", ["yes", "no"], ["yes", "no"])
    twice = tmp_path / "twice.jsonl"
    twice.write_text(base.read_text() + base.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="more than once"):
        compare_answers(base, twice)


def test_several_answer_runs_are_holm_adjusted_together(tmp_path):
    from clinical_rag.significance import compare_answer_runs, compare_answers

    gold = ["yes"] * 8
    base = _answers(tmp_path / "base.jsonl", ["no"] * 8, gold)
    # each run is right on k questions the base gets wrong, and on nothing else: p = 2 * 0.5**k
    news = [
        _answers(tmp_path / f"{k}.jsonl", ["yes"] * k + ["no"] * (8 - k), gold) for k in (6, 8, 5)
    ]
    out = compare_answer_runs(base, news)
    alone = [compare_answers(base, new) for new in news]
    assert [r["mcnemar_accuracy"]["p_value"] for r in alone] == pytest.approx(
        [1 / 32, 1 / 128, 1 / 16]
    )
    # Holm: 3 * 1/128, then max(that, 2 * 1/32), then max(that, 1/16); Bonferroni would differ
    assert [r["mcnemar_accuracy"].pop("p_holm") for r in out] == pytest.approx(
        [1 / 16, 3 / 128, 1 / 16]
    )
    assert out == alone  # apart from the adjusted p, each comparison is the same as alone
