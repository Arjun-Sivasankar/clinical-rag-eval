"""Staged runs: rewrite -> retrieval with rewritten queries -> answers from saved retrieval.
No model and no Qdrant server: an in-memory index and a fake chat endpoint."""

import json

import httpx
import pandas as pd
import pytest
from test_retrieval import DOCS, QUERIES, retriever  # noqa: F401  (shared fixtures)

from clinical_rag import generate
from clinical_rag.cli import _input_hashes, _load_rewrites, main
from clinical_rag.config import Settings
from clinical_rag.evaluate import evaluate_systems, write_results
from clinical_rag.generate import LLMClient
from clinical_rag.rag import answer_saved

QIDS = QUERIES["qid"].tolist()
SCORES = dict.fromkeys(
    ("recall@1", "recall@5", "recall@10", "recall@20", "mrr@10", "ndcg@10"), 1.0
) | {"latency_ms": {"total": {"p50": 1.0, "p95": 2.0}}}
SERVER = ["--base-url", "http://test/v1", "--model", "m", "--model-revision", "r1"]
SERVER += ["--backend", "fake", "--generator-hardware", "none"]


def fake_llm(reply, seen=None):
    def handler(request):
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        message = {"message": {"content": reply(body)}}
        usage = {"prompt_tokens": 9, "completion_tokens": 7}
        return httpx.Response(200, json={"choices": [message], "usage": usage})

    return LLMClient("http://test/v1", "m", transport=httpx.MockTransport(handler))


def test_rewritten_query_is_searched_and_its_time_is_added(retriever, monkeypatch):  # noqa: F811
    searched, totals = [], []
    search = retriever.search

    def spy(system, query, limit=50, with_text=False):
        res = search(system, query, limit=limit, with_text=with_text)
        searched.append((system, query))
        totals.append(res.timings_ms["total"])
        return res

    monkeypatch.setattr(retriever, "search", spy)
    rewrites = {q: {"query": f"rewritten {q}", "ms": 1000.0} for q in QIDS}
    ((_, plain), (summary, _)) = evaluate_systems(
        retriever, ["bm25", "bm25@rewrite"], QUERIES, 10, warmup=0, rewrites=rewrites
    )
    assert [r["qid"] for r in plain] == QIDS
    assert {q for _, q in searched} == set(QUERIES["question"]) | {f"rewritten {q}" for q in QIDS}
    # in turn, starting with the other system each time; the retriever never sees the suffix
    question = dict(zip(QIDS, QUERIES["question"], strict=True))
    expected = []
    for i, qid in enumerate(QIDS):
        pair = [("bm25", question[qid]), ("bm25", f"rewritten {qid}")]
        expected += pair if i % 2 == 0 else pair[::-1]
    assert searched == expected
    latency = summary["latency_ms"]
    assert latency["rewrite"] == {"p50": 1000.0, "p95": 1000.0}
    assert 1000.0 < latency["total"]["p50"] < 1000.0 + max(totals) + 1


@pytest.mark.parametrize("rewrites", [None, {QIDS[0]: {"query": "x", "ms": 1.0}}])
def test_rewrite_system_needs_a_rewrite_for_every_question(retriever, rewrites):  # noqa: F811
    with pytest.raises(ValueError, match="no rewritten query"):
        evaluate_systems(retriever, ["bm25@rewrite"], QUERIES, rewrites=rewrites)


def test_answer_saved_uses_the_top_k_abstracts():
    seen: list = []
    parents = {str(i): f"abstract {i}" for i in range(10)}
    llm = fake_llm(lambda body: "Answer: no\nExplanation: see [1].", seen)
    out = answer_saved(llm, "Q?", list(parents), parents, top_k=2, max_tokens=64)
    prompt = seen[0]["messages"][-1]["content"]
    assert "abstract 0" in prompt and "abstract 1" in prompt and "abstract 2" not in prompt
    assert out["contexts"] == ["0", "1"] and out["ranked"] == list(parents)
    assert (out["label"], out["cited"]) == ("no", ["1"])
    assert set(out["timings_ms"]) == {"generate"}


@pytest.mark.parametrize("top_k", [0, 11])
def test_answer_saved_rejects_more_abstracts_than_were_saved(top_k):
    with pytest.raises(ValueError, match="top_k"):
        answer_saved(fake_llm(lambda body: ""), "Q?", ["1"] * 10, {"1": "a"}, top_k, 64)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Data and results folders with a saved retrieval run, and no Qdrant."""
    data, results = tmp_path / "data", tmp_path / "results"
    data.mkdir()
    (results / "runs").mkdir(parents=True)
    queries = QUERIES.assign(final_decision="yes", long_answer="It does.")
    queries.to_parquet(data / "queries.parquet")
    pmids = [d.pmid for d in DOCS]
    pd.DataFrame({"pmid": pmids, "text": [d.text for d in DOCS]}).to_parquet(data / "docs.parquet")
    meta = {"device": "mps", "dense_dtype": "fp32"}
    meta["rewrites"] = {"run": "rw", "model": "m", "backend": "b", "generator_hardware": "g"}
    meta |= _input_hashes(Settings(data_dir=data))
    systems = ("bm25", "bm25+rerank@rewrite")
    rows = [{"qid": q, "top10": pmids} for q in QIDS]
    summaries = [{"system": x, "n_queries": len(QIDS), **SCORES} for x in systems]
    monkeypatch.setattr("clinical_rag.evaluate.hardware_info", lambda: {"platform": "TestOS"})
    write_results(results, "ret", summaries, dict.fromkeys(systems, rows), meta)
    monkeypatch.setenv("CRAG_DATA_DIR", str(data))
    monkeypatch.setenv("CRAG_RESULTS_DIR", str(results))
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")  # nothing listens here
    return results


def test_generate_from_a_saved_run(project, monkeypatch):
    monkeypatch.setattr(
        generate, "LLMClient", lambda *a: fake_llm(lambda body: "Answer: yes\nExplanation: ok.")
    )
    args = ["generate", *SERVER, "--retrieval-run", "ret", "--top-k", "2"]
    main([*args, "--system", "bm25", "--name", "gen"])
    out = json.loads((project / "gen.json").read_text())
    assert out["summary"]["n"] == len(QIDS) and out["summary"]["accuracy"] == 1.0
    assert out["meta"]["retrieval"] == "saved: ret_bm25.jsonl"
    assert out["meta"]["retrieval_hardware"].endswith("TestOS; device mps, fp32")
    assert out["meta"]["rewrites"] is None
    assert list(out["summary"]["latency_ms"]) == ["generate"]
    # a rewritten run says which rewrites it used
    main([*args, "--system", "bm25+rerank@rewrite", "--name", "gen_rw"])
    assert json.loads((project / "gen_rw.json").read_text())["meta"]["rewrites"]["run"] == "rw"
    # the report says the rewrite time was measured separately
    assert "rewritten by `m` (b; g)" in (project / "ret.md").read_text()


def test_generate_refuses_mismatched_inputs(project, monkeypatch):
    calls: list = []
    monkeypatch.setattr(generate, "LLMClient", lambda *a: fake_llm(lambda body: "yes", calls))
    args = ["generate", *SERVER, "--retrieval-run", "ret", "--name", "gen"]
    with pytest.raises(SystemExit, match="no system dense"):
        main([*args, "--system", "dense"])
    with pytest.raises(SystemExit, match="top-k"):
        main([*args, "--system", "bm25", "--top-k", "11"])
    with pytest.raises(SystemExit, match="@rewrite system needs"):
        main(["generate", *SERVER, "--system", "bm25@rewrite", "--name", "gen"])
    with pytest.raises(SystemExit, match="another kind of run"):  # "ret" is a retrieval run
        main([*args[:-1], "ret", "--system", "bm25"])
    run = project / "runs" / "ret_bm25.jsonl"
    rows = run.read_bytes()
    run.write_bytes(rows.replace(b'"qid"', b'"qid" ', 1))
    with pytest.raises(SystemExit, match="doesn't belong"):
        main([*args, "--system", "bm25"])
    run.write_bytes(rows)
    data = project.parent / "data" / "docs.parquet"
    pd.read_parquet(data).assign(text="changed").to_parquet(data)
    with pytest.raises(SystemExit, match="other questions or abstracts"):
        main([*args, "--system", "bm25"])
    assert calls == [] and not (project / "gen.config.json").exists()  # nothing was started


def test_generate_sends_one_unsaved_warm_up_per_start(project, monkeypatch):
    calls: list = []
    monkeypatch.setattr(generate, "LLMClient", lambda *a: fake_llm(lambda body: "yes", calls))
    args = ["generate", *SERVER, "--retrieval-run", "ret", "--system", "bm25", "--name", "gen"]
    main([*args, "--limit-queries", "2"])
    assert len(calls) == 1 + 2
    main(args)  # resumes with the other questions
    assert len(calls) == (1 + 2) + (1 + len(QIDS) - 2)
    main(args)  # nothing left to do
    assert len(calls) == (1 + 2) + (1 + len(QIDS) - 2)
    assert json.loads((project / "gen.json").read_text())["summary"]["n"] == len(QIDS)


def test_rewrites_of_other_questions_are_refused(project):
    s = Settings(data_dir=project.parent / "data", results_dir=project)
    (project / "rw.jsonl").write_text('{"qid": "1", "query": "x", "ms": 1.0}\n')
    config = project / "rw.config.json"
    config.write_text(json.dumps({"queries_sha256": _input_hashes(s)["queries_sha256"]}))
    rows, details = _load_rewrites(s, "rw")
    assert rows["1"]["query"] == "x" and details["run"] == "rw"
    config.write_text(json.dumps({"queries_sha256": "other"}))
    with pytest.raises(SystemExit, match="other questions"):
        _load_rewrites(s, "rw")


def test_live_rewriting_cannot_be_combined_with_a_saved_run(project):
    with pytest.raises(SystemExit, match="--rewrite"):
        main(["generate", *SERVER, "--retrieval-run", "ret", "--rewrite", "--name", "x"])


def test_rewrite_command_saves_queries_and_counts_fallbacks(project, monkeypatch):
    def reply(body):
        question = body["messages"][-1]["content"]
        if QUERIES["question"][0] in question:
            return ""
        leaked = QUERIES["question"][1] in question
        return "Query: aspirin bleeding" + ("<|endoftext|>You are" if leaked else "")

    monkeypatch.setattr(generate, "LLMClient", lambda *a: fake_llm(reply))
    main(["rewrite", *SERVER, "--name", "rw"])
    rows = [json.loads(line) for line in (project / "rw.jsonl").read_text().splitlines()]
    assert [r["qid"] for r in rows] == QIDS
    assert rows[0]["query"] == QUERIES["question"][0] and rows[0]["fallback"]
    assert rows[2]["query"] == "aspirin bleeding" and not rows[2]["fallback"]
    summary = json.loads((project / "rw.json").read_text())["summary"]
    assert (summary["n"], summary["fallbacks"]) == (len(QIDS), 1)
    assert summary["most_repeated_query"] == len(QIDS) - 2
    assert summary["special_token_replies"] == 1  # reported, so a missing stop token shows up


def test_judge_validate_saves_agreement_and_the_model_revision(project, monkeypatch):
    monkeypatch.setattr(generate, "LLMClient", lambda *a: fake_llm(lambda body: "Answer: yes"))
    args = ["--base-url", "http://test/v1", "--model", "m", "--backend", "fake"]
    args += ["--judge-hardware", "none"]
    main(["judge-validate", *args, "--model-revision", "r1", "--name", "jv"])
    saved = json.loads((project / "jv.json").read_text())
    assert saved["meta"]["model_revision"] == "r1"
    assert (saved["agreement"]["n"], saved["agreement"]["accuracy"]) == (len(QIDS), 1.0)
    assert json.loads((project / "jv.config.json").read_text())["model_revision"] == "r1"
    with pytest.raises(SystemExit, match="other settings"):  # rows of two revisions never mix
        main(["judge-validate", *args, "--model-revision", "r2", "--name", "jv"])
    main(["judge-validate", *args, "--name", "old"])  # without a revision, as on Kaggle
    assert "model_revision" not in json.loads((project / "old.config.json").read_text())
