"""The answer and RAGAS tables, built from small result files."""

import hashlib
import json
import math

import pytest

from clinical_rag import final
from clinical_rag.final import GENERATOR, RAGAS_N, ROWS, SHARED, ablation, answers, build, score

HW = {"chip": "Apple M4", "memory_gb": 16, "platform": "macOS"}
INPUTS = {"queries_sha256": "q", "docs_sha256": "d"}
QIDS = [str(i) for i in range(RAGAS_N)]


def _write(folder, name, data):
    (folder / f"{name}.json").write_text(json.dumps(data))


@pytest.fixture
def results(tmp_path):
    _write(
        tmp_path,
        "m1_corpus_and_indexing",
        {"corpus": {"label_counts": {"yes": 6, "no": 3, "maybe": 1}}},
    )
    _write(
        tmp_path,
        "m3_generate_rerank",
        {
            "meta": {
                "system": "hybrid_dbsf+rerank_parent",
                "reranker": "MedCPT",
                "top_k": 3,
                "model": "Qwen",
                "backend": "mlx",
                "generator_hardware": "M4 bf16",
                "retrieval_hardware": "Apple M4; mps",
            },
            "summary": {
                "n": 10,
                "accuracy": 0.5,
                "macro_f1": 0.4,
                "gold_in_context": 0.9,
                "cites_gold": 0.7,
                "unparsed": 2,
                "latency_ms": {"generate": {"p50": 6260.0, "p95": 8430.0}},
            },
        },
    )
    summaries = [
        {
            "system": system,
            "n_queries": 1000,
            "recall@5": 0.9 + i / 100,
            "ndcg@10": 0.8 + i / 100,
            "latency_ms": {"total": {"p50": 1.0, "p95": 100.0 * (i + 1)}},
        }
        for i, (_, system, _) in enumerate(ROWS)
    ]
    meta = {"hardware": HW, "device": "mps", "dense_dtype": "fp32", **INPUTS}
    meta["runs_sha256"] = {system: f"rows of {system}" for _, system, _ in ROWS}
    _write(tmp_path, "m3_retrieval_mac", {"meta": meta, "summaries": summaries})
    for i, (_, system, name) in enumerate(ROWS):
        generations = name.replace("ragas", "answers")
        answers_file = tmp_path / f"{generations}.jsonl"
        answers_file.write_text("".join(json.dumps({"qid": q}) + "\n" for q in [*QIDS, "later"]))
        gen = {k: f"{k}!" for k in GENERATOR} | INPUTS
        gen |= {"system": system, "retrieval_sha256": f"rows of {system}"}
        _write(tmp_path, generations, {"meta": gen})
        ragas = {k: f"{k}!" for k in SHARED} | INPUTS
        ragas |= {
            "generations": generations,
            "generations_sha256": hashlib.sha256(answers_file.read_bytes()).hexdigest()[:16],
            "question_ids": QIDS,
        }
        summary = {
            "n": RAGAS_N,
            "faithfulness": 0.5 + i / 10,
            "faithfulness_failed": 0,
            "context_recall": 0.6,
            "context_recall_failed": 3,
            "answer_correctness": 0.7,
            "answer_correctness_failed": 0,
        }
        _write(tmp_path, name, {"meta": ragas, "summary": summary})
    return tmp_path


def _change(results, name, part="meta", **changes):
    data = json.loads((results / f"{name}.json").read_text())
    data[part].update(changes)
    _write(results, name, data)


def test_answers_include_the_majority_label_accuracy(results):
    run = answers(results)
    assert (run["majority_label"], run["majority_accuracy"]) == ("yes", 0.6)
    # "yes": precision 0.6, recall 1, F1 0.75; "no" and "maybe": F1 0; mean 0.25
    assert run["majority_macro_f1"] == pytest.approx(0.25)
    text = build(results)
    assert "| 10 | 0.500 | 0.400 | 0.600 / 0.250 | 0.900 | 0.700 | 2 | 6.3 / 8.4 |" in text
    assert 'always saying "yes"' in text


def test_answer_run_over_other_questions_is_refused(results):
    data = json.loads((results / "m3_generate_rerank.json").read_text())
    data["summary"]["n"] = 9
    _write(results, "m3_generate_rerank", data)
    with pytest.raises(ValueError, match="different questions"):
        answers(results)


def test_ablation_joins_each_row_with_its_own_runs(results):
    text = build(results)
    rows = [ln for ln in text.splitlines() if ln.startswith(("| BM25", "| Hybrid + reranking"))]
    assert rows == [
        "| BM25 | 0.900 | 0.800 | 0.500 | 0.600 (27/30) | 0.700 | 100 |",
        "| Hybrid + reranking + query rewriting | 0.940 | 0.840 | 0.900 | 0.600 (27/30) | 0.700 "
        "| 500 |",
    ]
    assert "1,000 questions (Apple M4 (16 GB), macOS; device mps, fp32)" in text
    assert "first 30 questions" in text and "evaluator `evaluator!`" in text
    assert "Answers come from `model!`" in text
    assert "(k/30)" in text and "Every answer could be scored" not in text


@pytest.mark.parametrize("key", SHARED)
def test_ragas_runs_with_other_settings_are_refused(results, key):
    name = ROWS[-1][2]
    original = json.loads((results / f"{name}.json").read_text())
    _write(results, name, {**original, "meta": {**original["meta"], key: "other"}})
    with pytest.raises(ValueError, match=f"differ in {key}"):
        ablation(results)
    meta = {k: v for k, v in original["meta"].items() if k != key}
    for _, _, each in ROWS:  # missing from every run, so the runs agree
        _write(results, each, {**original, "meta": meta})
    with pytest.raises(ValueError, match=f"differ in {key}"):
        ablation(results)


@pytest.mark.parametrize("key", GENERATOR)
def test_answers_from_another_generator_or_settings_are_refused(results, key):
    _change(results, "m3_answers_dense", **{key: "other"})
    with pytest.raises(ValueError, match=f"differ in {key}"):
        ablation(results)


@pytest.mark.parametrize(
    ("name", "changes", "message"),
    [
        # the Dense row's scores are for the BM25 answers
        ("m3_answers_dense", {"system": "bm25"}, "scored answers for bm25, not dense"),
        ("m3_answers_dense", {"retrieval_sha256": "old"}, "didn't use the dense rows"),
        ("m3_answers_dense", {"docs_sha256": "old"}, "differ in docs_sha256"),
        ("m3_ragas_dense", {"generations_sha256": "old"}, "another version"),
        ("m3_ragas_dense", {"question_ids": QIDS[::-1]}, "first 30 questions"),
        ("m3_ragas_dense", {"question_ids": [*QIDS[1:], "later"]}, "first 30 questions"),
        ("m3_ragas_dense", {"question_ids": QIDS[:5]}, "first 30 questions"),  # a pilot run
    ],
)
def test_rows_whose_runs_dont_belong_together_are_refused(results, name, changes, message):
    _change(results, name, **changes)
    with pytest.raises(ValueError, match=message):
        ablation(results)


def test_rows_over_other_questions_are_refused(results):
    """Both runs cover the first 30 questions of their own files, but the files differ."""
    path = results / "m3_answers_dense.jsonl"
    qids = [*QIDS[:-1], "other"]
    path.write_text("".join(json.dumps({"qid": q}) + "\n" for q in qids))
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    _change(results, "m3_ragas_dense", generations_sha256=sha256, question_ids=qids)
    with pytest.raises(ValueError, match="cover different questions"):
        ablation(results)


def test_summary_with_another_total_is_refused(results):
    _change(results, "m3_ragas_dense", part="summary", n=29)
    with pytest.raises(ValueError, match="cover different questions"):
        ablation(results)


def test_retrieval_over_another_number_of_questions_is_refused(results):
    data = json.loads((results / "m3_retrieval_mac.json").read_text())
    data["summaries"][2]["n_queries"] = 999
    _write(results, "m3_retrieval_mac", data)
    with pytest.raises(ValueError, match="hybrid_dbsf covers another number"):
        ablation(results)


def test_missing_runs_leave_their_part_out(results):
    (results / f"{ROWS[2][2]}.json").unlink()
    text = build(results)
    assert "Answers to all questions" in text and "Final ablation" not in text
    (results / "m3_generate_rerank.json").unlink()
    assert build(results) == ""


def test_score_shows_how_many_answers_were_scored():
    assert score({"n": 5, "x": 0.25, "x_failed": 0}, "x") == "0.250"
    assert score({"n": 5, "x": 0.25, "x_failed": 1}, "x") == "0.250 (4/5)"
    assert score({"n": 5, "x": math.nan, "x_failed": 5}, "x") == "- (0/5)"


def test_report_needs_both_markers(results, tmp_path, monkeypatch):
    from clinical_rag import config, report

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(report, "build", lambda folder: "table")
    monkeypatch.setenv("CRAG_RESULTS_DIR", str(results))
    readme = tmp_path / "README.md"
    block = f"{report.START}\n{report.END}\n"
    readme.write_text(block)
    with pytest.raises(SystemExit, match="answers:start"):
        report.main()
    readme.write_text(block + "\n".join(report.ANSWERS))
    report.main()
    assert "### Final ablation with RAGAS" in readme.read_text()
    for _, _, name in ROWS:
        (results / f"{name}.json").unlink()
    (results / "m3_generate_rerank.json").unlink()
    report.main()
    assert report.NO_ANSWERS in readme.read_text()


def test_page_shows_the_same_tables_as_the_readme(results):
    from clinical_rag.site import _answers

    page = _answers(results)
    assert page.startswith("<h2>Answer quality</h2><h3>Answers to all questions</h3>")
    assert page.count("<table>") == 2
    assert "<td>Hybrid + reranking + query rewriting</td><td>0.940</td>" in page
    assert "<code>evaluator!</code>" in page and "|" not in page
    for name in ("m3_generate_rerank", ROWS[0][2]):
        (results / f"{name}.json").unlink()
    assert _answers(results) == ""


def test_result_text_is_escaped_on_the_page(results):
    from clinical_rag.site import _answers

    data = json.loads((results / "m3_generate_rerank.json").read_text())
    data["meta"]["backend"] = "<script>x</script>"
    _write(results, "m3_generate_rerank", data)
    page = _answers(results)
    assert "<script>" not in page and "&lt;script&gt;x&lt;/script&gt;" in page


def test_only_the_marked_block_is_replaced():
    from clinical_rag.report import ANSWERS, END, START, splice

    readme = f"a\n{START}\nold\n{END}\nb\n{ANSWERS[0]}\nold\n{ANSWERS[1]}\nc\n"
    out = splice(readme, "new\n", ANSWERS)
    assert out == f"a\n{START}\nold\n{END}\nb\n{ANSWERS[0]}\nnew\n{ANSWERS[1]}\nc\n"


def test_caption_when_every_answer_was_scored(results):
    for _, _, name in ROWS:
        _change(results, name, part="summary", context_recall_failed=0)
    text = build(results)
    assert "Every answer could be scored on all three." in text and "(k/30)" not in text
    assert "(27/30)" not in text


def _judge(results, name=final.JUDGE, meta=None, rows=None, **changes):
    table = {
        "yes": {"yes": 5, "no": 1, "maybe": 6, "none": 0},
        "no": {"yes": 0, "no": 4, "maybe": 3, "none": 1},
        "maybe": {"yes": 2, "no": 0, "maybe": 2, "none": 1},
    }
    agreement = {"n": 25, "accuracy": 0.458, "cohen_kappa": 0.25, "confusion": table}
    agreement |= {"unparsed": 2, "latency_ms": {"p50": 400.4, "p95": 510.6}} | changes
    meta = meta or {"model": "judge <m>", "backend": "b", "judge_hardware": "a Mac"}
    _write(results, name, {"meta": meta, "agreement": agreement})
    if rows is not None:
        (results / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


HOSTED = {
    "model": "api <m>",
    "backend": "Some API",
    "judge_hardware": "hosted API; hardware and precision unknown",
    "provider": "p",
    "max_tokens": 100,
    "usage": {
        "calls": 25,
        "input": 1000,
        "output": 2500,
        "reasoning": 2000,
        "allowance": 0.0123,
        "list_cost": 0.0456,
    },
}


def test_judge_check_is_reported_with_its_table(results):
    assert "LLM judge" not in build(results)  # no run yet
    _judge(results)
    text = build(results)
    assert "### Checking the LLM judge against the experts" in text
    assert 'Always saying "yes" would agree with the experts on 12 of 25 questions (0.480)' in text
    assert "| `judge <m>` | b; a Mac | off | 32 | 25 | 0.458 | 0.250 | 11 | 2 | 400 / 511 " in text
    assert "| none (local) |" in text
    assert "| maybe | 2 | 0 | 2 | 1 |" in text
    assert "| no | 0 | 4 | 3 | 1 |" in text
    assert "says maybe 11 times, and the experts 5 times" in text
    assert "says yes or no (12 times), it agrees with the experts 9 times" in text
    assert "allowance" not in text and "used the whole limit" not in text


def test_a_hosted_judge_is_reported_next_to_the_local_one(results):
    _judge(results)
    cut = [{"judge": None, "usage": {"output": 100}}, {"judge": None, "usage": {"output": 40}}]
    _judge(results, final.JUDGES[1], dict(HOSTED), rows=[*cut, {"judge": "yes"}])
    text = build(results)
    local, hosted = text.index("| `judge <m>` |"), text.index("| `api <m>` |")
    assert local < hosted  # in the order of JUDGES
    assert (
        "| Some API; hosted API; hardware and precision unknown "
        "| on (80 tokens per call) | 100 | 25 |" in text
    )
    assert "| $0.05 |" in text
    assert "2 replies had no label, and 1 of them used the whole limit of 100 tokens." in text
    assert "Its 25 calls used 1,000 input and 2,500 output tokens (2,000 of them reasoning)" in text
    assert (
        "$0.05 at the provider's list price, and $0.01 of the plan's allowance (Some API)" in text
    )
    assert "Not every run saved its prompt's checksum" in text
    assert text.count("Always saying") == 1


def test_reasoning_cut_offs_and_matching_prompts_are_reported(results):
    used_up = {"output": 100, "reasoning": 100}
    rows = [{"judge": None, "usage": used_up}, {"judge": None, "usage": {"output": 3}}]
    _judge(results, meta=dict(HOSTED, prompt_sha256="a"))
    _judge(results, final.JUDGES[1], dict(HOSTED, prompt_sha256="a"), rows=rows)
    text = build(results)
    assert "1 of them used the whole limit of 100 tokens while still reasoning." in text
    assert "Every judge got the same prompt, by its saved checksum." in text


def test_judges_with_different_prompts_are_refused(results):
    _judge(results, meta=dict(HOSTED, prompt_sha256="a"))
    _judge(results, final.JUDGES[1], dict(HOSTED, prompt_sha256="b"))
    with pytest.raises(ValueError, match="different prompts"):
        build(results)


def test_judges_on_different_questions_get_no_shared_baseline(results):
    _judge(results)
    table = {
        "yes": {"yes": 5, "no": 1, "maybe": 6, "none": 0},
        "no": {"yes": 0, "no": 4, "maybe": 3, "none": 1},
        "maybe": {"yes": 2, "no": 0, "maybe": 2, "none": 0},
    }
    _judge(results, final.JUDGES[1], dict(HOSTED), n=24, confusion=table)
    assert "Always saying" not in build(results)


def test_judge_table_must_cover_every_question(results):
    _judge(results, n=26)
    with pytest.raises(ValueError, match="number of questions differ"):
        build(results)
