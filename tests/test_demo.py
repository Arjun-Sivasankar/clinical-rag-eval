"""The CPU demo's data and search, with fake encoders (no downloads)."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
from test_retrieval import DOCS, QUERIES, FakeDense, FakeReranker, FakeSparse

from clinical_rag.chunking import chunk_corpus
from clinical_rag.demo import Demo, build, cached_answers, select_documents


def test_select_documents_keeps_every_gold_abstract():
    pmids = [str(i) for i in range(100)]
    picked = select_documents(pmids, ["5", "7", "5"], 10)
    assert len(picked) == 10 and {"5", "7"} <= picked
    assert picked == select_documents(pmids[::-1], ["7", "5"], 10)  # order doesn't matter
    assert picked != select_documents(pmids, ["5", "7"], 10, seed=1)
    assert select_documents(pmids, ["5"], 1000) == set(pmids)
    with pytest.raises(ValueError, match="not in the corpus"):
        select_documents(pmids, ["missing"], 10)
    with pytest.raises(ValueError, match="smaller than"):
        select_documents(pmids, ["5", "7"], 1)


def test_cached_answers_skip_empty_replies():
    row = {"raw": " Answer: yes ", "label": "yes", "gold_label": "no", "contexts": ["1"]}
    rows = [{**row, "qid": "a", "raw": " "}, {**row, "qid": "b"}, {**row, "qid": "c"}]
    out = cached_answers(rows, {"a": "A?", "b": "B?", "c": "C?"}, 1)
    assert out == [
        {
            "question": "B?",
            "answer": "Answer: yes",
            "label": "yes",
            "expert_label": "no",
            "contexts": ["1"],
        }
    ]


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    chunks = chunk_corpus(DOCS, max_words=50)
    texts = [c.text for c in chunks]
    pd.DataFrame({"pmid": [d.pmid for d in DOCS], "text": [d.text for d in DOCS]}).to_parquet(
        folder / "docs.parquet"
    )
    QUERIES.to_parquet(folder / "queries.parquet")
    fields = ("chunk_id", "pmid", "section", "position", "text")
    pd.DataFrame({f: [getattr(c, f) for c in chunks] for f in fields}).to_parquet(
        folder / "chunks.parquet"
    )
    np.save(folder / "dense_BAAI__bge-small-en-v1.5.npy", FakeDense().encode_docs(texts))
    cache = {"key": {"avg_len": 42.0}, "vectors": FakeSparse().encode_docs(texts)}
    (folder / "sparse_Qdrant__bm25.pkl").write_bytes(pickle.dumps(cache))
    row = {"raw": "Answer: yes", "label": "yes", "gold_label": "yes", "contexts": ["200"]}
    rows = [{**row, "qid": q} for q in QUERIES["qid"]]
    (folder / "gen.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    keys = ("model", "model_revision", "backend", "generator_hardware", "system")
    (folder / "gen.config.json").write_text(json.dumps({k: f"{k}!" for k in keys}))
    return folder


def _load(folder):
    return Demo.load(folder, FakeDense(), FakeSparse(), FakeReranker())


def test_demo_finds_the_gold_abstract_in_the_small_index(data, tmp_path):
    n_gold = QUERIES["gold_pmid"].nunique()
    info = build(data, data / "gen.jsonl", tmp_path / "out", n_docs=n_gold, n_questions=2)
    assert info["n_docs"] == n_gold <= info["n_docs_full"] == len(DOCS)
    assert info["examples"] == 2 and info["answers"]["model"] == "model!"
    demo = _load(tmp_path / "out")
    assert set(demo.parents) == set(QUERIES["gold_pmid"])
    for row in QUERIES.itertuples():
        top, ms = demo.search(f"  {row.question}\n", k=2)
        assert top[0]["pmid"] == row.gold_pmid and len(top) <= 2
        assert {"search", "rerank", "total"} <= set(ms)


def test_small_index_keeps_each_chunks_own_vectors(data, tmp_path):
    from clinical_rag.demo import load_sparse

    n_gold = QUERIES["gold_pmid"].nunique()
    build(data, data / "gen.jsonl", tmp_path / "out", n_docs=n_gold, n_questions=1)
    texts = pd.read_parquet(tmp_path / "out" / "chunks.parquet")["text"].tolist()
    dense = np.load(tmp_path / "out" / "dense.npy")
    np.testing.assert_allclose(dense, FakeDense().encode_docs(texts), atol=1e-3)
    saved = load_sparse(tmp_path / "out" / "sparse.npz")
    for got, want in zip(saved, FakeSparse().encode_docs(texts), strict=True):
        assert got.indices == list(want.indices)
        assert got.values == pytest.approx(list(want.values))


def test_cached_answers_only_for_the_exact_question(data, tmp_path):
    n_gold = QUERIES["gold_pmid"].nunique()
    build(data, data / "gen.jsonl", tmp_path / "out", n_docs=n_gold, n_questions=1)
    demo = _load(tmp_path / "out")
    question = QUERIES["question"][0]
    assert demo.cached(f" {question} ")["expert_label"] == "yes"
    assert demo.cached(QUERIES["question"][1]) is None
    assert demo.cached(question + " Really?") is None


def test_bad_questions_and_used_folders_are_refused(data, tmp_path):
    n_gold = QUERIES["gold_pmid"].nunique()
    out = tmp_path / "out"
    build(data, data / "gen.jsonl", out, n_docs=n_gold, n_questions=1)
    with pytest.raises(FileExistsError):
        build(data, data / "gen.jsonl", out, n_docs=n_gold, n_questions=1)
    demo = _load(out)
    for question in ("", "  a ", "x" * 1001):
        with pytest.raises(ValueError, match="3 to 1,000"):
            demo.search(question)
