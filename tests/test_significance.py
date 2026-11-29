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


def _ragas_run(path, scores):
    """scores: qid -> (faithfulness, context recall, answer correctness)"""
    from clinical_rag.significance import RAGAS_METRICS

    rows = [{"qid": q, **dict(zip(RAGAS_METRICS, s, strict=True))} for q, s in scores.items()]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_compare_ragas_pairs_questions_by_id(tmp_path):
    from clinical_rag.significance import compare_ragas

    nan = float("nan")
    base = {"1": (0.0, 0.5, nan), "2": (0.5, 0.5, 0.2), "3": (1.0, 0.5, 0.4)}
    # the same questions in another order: each faithfulness score is exactly 0.5 higher
    new = {"3": (1.5, 1.0, 0.8), "1": (0.5, 0.5, 0.3), "2": (1.0, 0.0, 0.6)}
    out = compare_ragas(_ragas_run(tmp_path / "a", base), _ragas_run(tmp_path / "b", new))
    assert out["faithfulness"]["n"] == 3
    assert out["faithfulness"]["diff"] == pytest.approx(0.5)
    assert out["faithfulness"]["ci95"] == pytest.approx([0.5, 0.5])  # not just a mean of 0.5
    assert out["context_recall"]["diff"] == pytest.approx(0.0)
    low, high = out["context_recall"]["ci95"]
    assert low < 0 < high
    correct = out["answer_correctness"]  # question 1 has no score in the first run
    assert correct["n"] == 2
    assert (correct["base"], correct["new"]) == (pytest.approx(0.3), pytest.approx(0.7))


def test_compare_ragas_needs_the_same_questions_and_some_scores(tmp_path):
    from clinical_rag.significance import compare_ragas

    nan = float("nan")
    one = _ragas_run(tmp_path / "a", {"1": (0.1, 0.1, 0.1)})
    with pytest.raises(ValueError, match="different questions"):
        compare_ragas(one, _ragas_run(tmp_path / "b", {"2": (0.1, 0.1, 0.1)}))
    with pytest.raises(ValueError, match="no question has context_recall"):
        compare_ragas(one, _ragas_run(tmp_path / "c", {"1": (0.1, nan, 0.1)}))
