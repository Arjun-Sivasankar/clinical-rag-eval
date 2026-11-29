"""Staged runs: rewrite -> retrieval with rewritten queries -> answers from saved retrieval.
No model and no Qdrant server: an in-memory index and a fake chat endpoint."""

import json

import httpx
import pandas as pd
import pytest
from test_retrieval import DOCS, QUERIES, retriever  # noqa: F401  (shared fixtures)

from clinical_rag import generate
from clinical_rag.cli import main
from clinical_rag.evaluate import evaluate_systems
from clinical_rag.generate import LLMClient
from clinical_rag.rag import answer_saved

QIDS = QUERIES["qid"].tolist()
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
    assert {s for s, _ in searched} == {"bm25"}  # the retriever never sees the suffix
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
    meta = {"hardware": {"platform": "TestOS"}, "device": "mps", "dense_dtype": "fp32"}
    meta["rewrites"] = {"run": "rw"}
    (results / "ret.json").write_text(json.dumps({"meta": meta, "summaries": []}))
    for system in ("bm25", "bm25@rewrite"):
        (results / "runs" / f"ret_{system}.jsonl").write_text(
            "".join(json.dumps({"qid": q, "top10": pmids}) + "\n" for q in QIDS)
        )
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
    main([*args, "--system", "bm25@rewrite", "--name", "gen_rw"])
    assert json.loads((project / "gen_rw.json").read_text())["meta"]["rewrites"] == {"run": "rw"}
    # resuming after the retrieval run has changed is refused
    with open(project / "runs" / "ret_bm25.jsonl", "a") as f:
        f.write(json.dumps({"qid": "new", "top10": []}) + "\n")
    with pytest.raises(SystemExit, match="retrieval_sha256"):
        main([*args, "--system", "bm25", "--name", "gen"])


def test_live_rewriting_cannot_be_combined_with_a_saved_run(project):
    with pytest.raises(SystemExit, match="--rewrite"):
        main(["generate", *SERVER, "--retrieval-run", "ret", "--rewrite", "--name", "x"])


def test_rewrite_command_saves_queries_and_counts_fallbacks(project, monkeypatch):
    def reply(body):
        question = body["messages"][-1]["content"]
        return "" if QUERIES["question"][0] in question else "Query: aspirin bleeding"

    monkeypatch.setattr(generate, "LLMClient", lambda *a: fake_llm(reply))
    main(["rewrite", *SERVER, "--name", "rw"])
    rows = [json.loads(line) for line in (project / "rw.jsonl").read_text().splitlines()]
    assert [r["qid"] for r in rows] == QIDS
    assert rows[0]["query"] == QUERIES["question"][0] and rows[0]["fallback"]
    assert rows[1]["query"] == "aspirin bleeding" and not rows[1]["fallback"]
    summary = json.loads((project / "rw.json").read_text())["summary"]
    assert (summary["n"], summary["fallbacks"]) == (len(QIDS), 1)
    assert summary["most_repeated_query"] == len(QIDS) - 1
