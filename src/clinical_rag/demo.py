"""Data, search and result text for the CPU demo in `space/` (not published).

`python -m clinical_rag.demo --out space/data` builds a small index from the full one. The demo
then searches and reranks live on the CPU, and shows cached answers for some PubMedQA questions.

The small index has every gold abstract but only a sample of the other abstracts. Finding the
right one is easier than in the benchmark, so the demo's results are not benchmark results.
"""

from __future__ import annotations

import argparse
import html
import json
import pickle
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .chunking import Chunk
from .encoders import SparseVec
from .index import create_collection, make_client, upsert_chunks
from .retrieve import Retriever

COLLECTION = "demo"
SYSTEM = "hybrid_dbsf+rerank_parent"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"  # small enough for a CPU
SEED = 42


class QuestionError(ValueError):
    """The question can't be searched; the message is meant for the user."""


def normalise(question: str) -> str:
    """The question with single spaces, as it's searched and matched."""
    return " ".join(question.split())


def live_html(question: str, abstracts: Sequence[dict], ms: dict[str, float]) -> str:
    """The live results, with the question they answer. Text from users and data is escaped."""
    e = html.escape
    parts = [
        f"<p>Live results for <b>{e(question)}</b>. Search {ms['search']:.0f} ms, reranking "
        f"{ms['rerank']:.0f} ms, {ms['total']:.0f} ms in total.</p>"
    ]
    for i, a in enumerate(abstracts, 1):
        pmid = e(a["pmid"])
        parts.append(
            f"<details {'open' if i == 1 else ''}><summary>{i}. "
            f"<a href='https://pubmed.ncbi.nlm.nih.gov/{pmid}/' target='_blank' "
            f"rel='noopener'>PMID {pmid}</a> (reranker score {a['score']:.2f})</summary>"
            f"<p style='white-space:pre-wrap'>{e(a['text'])}</p></details>"
        )
    return "".join(parts)


def cached_html(question: str, answer: dict | None, meta: dict) -> str:
    """The cached answer, labelled as cached, or a note that there isn't one. Escaped."""
    e = html.escape
    if not answer:
        return f"<p>There's no cached answer for <b>{e(question)}</b>. No model runs here.</p>"
    a = meta["answers"]
    sources = ", ".join(e(p) for p in answer["contexts"])
    return (
        f"<p><b>Cached answer, not generated now</b>, for <b>{e(question)}</b>. Made earlier by "
        f"{e(a['model'])} ({e(a['backend'])}; {e(a['generator_hardware'])}), from abstracts "
        f"found in all {meta['n_docs_full']:,} (PMIDs {sources}). These can differ from the live "
        "results.</p>"
        f"<p style='white-space:pre-wrap'>{e(answer['answer'])}</p>"
        f"<p>Expert label: <b>{e(answer['expert_label'])}</b>. The model's answer can be wrong.</p>"
    )


def select_documents(
    pmids: Sequence[str], gold: Iterable[str], n: int, seed: int = SEED
) -> set[str]:
    """All gold abstracts, plus a random sample of the others, `n` in total."""
    gold = set(gold)
    if missing := gold - set(pmids):
        raise ValueError(f"{len(missing)} gold abstracts are not in the corpus")
    if n < len(gold):
        raise ValueError(f"n={n} is smaller than the {len(gold)} gold abstracts")
    others = sorted(set(pmids) - gold)
    return gold | set(random.Random(seed).sample(others, min(n - len(gold), len(others))))


def cached_answers(rows: Sequence[dict], questions: dict[str, str], n: int) -> list[dict]:
    """The first `n` generated answers that aren't empty, with their question."""
    out = []
    for r in rows:
        if r["raw"].strip():
            out.append(
                {
                    "question": questions[r["qid"]],
                    "answer": r["raw"].strip(),
                    "label": r["label"],
                    "expert_label": r["gold_label"],
                    "contexts": r["contexts"],
                }
            )
        if len(out) == n:
            break
    return out


def build(data_dir: Path, answers_path: Path, out: Path, n_docs: int, n_questions: int) -> dict:
    """Write the demo's data into the new folder `out`."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    docs = pd.read_parquet(data_dir / "docs.parquet", columns=["pmid", "text"])
    queries = pd.read_parquet(data_dir / "queries.parquet")
    chunks = pd.read_parquet(data_dir / "chunks.parquet")
    dense = np.load(data_dir / "dense_BAAI__bge-small-en-v1.5.npy", mmap_mode="r")
    cache = pickle.loads((data_dir / "sparse_Qdrant__bm25.pkl").read_bytes())
    sparse, avg_len = cache["vectors"], cache["key"]["avg_len"]
    if not len(chunks) == len(dense) == len(sparse):
        raise ValueError("the chunks, dense vectors and BM25 vectors don't match")

    keep = select_documents(docs["pmid"].tolist(), queries["gold_pmid"], n_docs)
    picked = np.flatnonzero(chunks["pmid"].isin(keep).to_numpy())
    vectors = [sparse[i] for i in picked]
    generations = [json.loads(x) for x in answers_path.read_text("utf-8").splitlines()]
    config = json.loads(answers_path.with_suffix(".config.json").read_text("utf-8"))
    questions = dict(zip(queries["qid"], queries["question"], strict=True))
    examples = cached_answers(generations, questions, n_questions)
    meta = {
        "n_docs": len(keep),
        "n_docs_full": len(docs),
        "n_chunks": len(picked),
        "bm25_avg_len": avg_len,
        "seed": SEED,
        "answers": {
            k: config[k]
            for k in ("model", "model_revision", "backend", "generator_hardware", "system")
        },
    }

    out.mkdir(parents=True, exist_ok=True)
    docs[docs["pmid"].isin(keep)].to_parquet(out / "docs.parquet", index=False)
    chunks.iloc[picked][["pmid", "section", "position", "text"]].to_parquet(
        out / "chunks.parquet", index=False
    )
    np.save(out / "dense.npy", np.asarray(dense[picked], dtype=np.float16))
    np.savez_compressed(
        out / "sparse.npz",
        offsets=np.cumsum([0, *(len(v.indices) for v in vectors)]),
        indices=np.concatenate([np.asarray(v.indices, dtype=np.int64) for v in vectors]),
        values=np.concatenate([np.asarray(v.values, dtype=np.float32) for v in vectors]),
    )
    for name, value in (("examples.json", examples), ("meta.json", meta)):
        text = json.dumps(value, indent=1, ensure_ascii=False)
        (out / name).write_text(text + "\n", encoding="utf-8", newline="\n")
    return {**meta, "examples": len(examples)}


def load_sparse(path: Path) -> list[SparseVec]:
    with np.load(path) as f:
        offsets, indices, values = f["offsets"], f["indices"], f["values"]
    return [
        SparseVec(indices=indices[a:b].tolist(), values=values[a:b].tolist())
        for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    ]


@dataclass
class Demo:
    retriever: Retriever
    parents: dict[str, str]
    examples: dict[str, dict]  # question -> cached answer
    meta: dict

    @classmethod
    def load(cls, folder: Path, dense=None, sparse=None, reranker=None) -> Demo:
        """Build the in-memory index. The encoders and the reranker can be replaced (tests)."""
        from .encoders import FastEmbedBM25Encoder, SentenceTransformerEncoder
        from .rerank import CrossEncoderReranker

        meta = json.loads((folder / "meta.json").read_text("utf-8"))
        rows = pd.read_parquet(folder / "chunks.parquet")
        chunks = [
            Chunk(chunk_id=i, pmid=r.pmid, section=r.section, position=int(r.position), text=r.text)
            for i, r in enumerate(rows.itertuples(index=False))
        ]
        docs = pd.read_parquet(folder / "docs.parquet")
        parents = dict(zip(docs["pmid"], docs["text"], strict=True))
        vectors = np.load(folder / "dense.npy").astype(np.float32)
        dense = dense or SentenceTransformerEncoder(
            "BAAI/bge-small-en-v1.5",
            "Represent this sentence for searching relevant passages: ",
            "cpu",
        )
        sparse = sparse or FastEmbedBM25Encoder(avg_len=meta["bm25_avg_len"])
        reranker = reranker or CrossEncoderReranker(RERANKER, "cpu")
        client = make_client(":memory:")
        create_collection(client, COLLECTION, dim=vectors.shape[1])
        upsert_chunks(client, COLLECTION, chunks, vectors, load_sparse(folder / "sparse.npz"))
        examples = json.loads((folder / "examples.json").read_text("utf-8"))
        retriever = Retriever(client, COLLECTION, dense, sparse, reranker=reranker, parents=parents)
        by_question = {normalise(e["question"]): e for e in examples}
        return cls(retriever, parents, by_question, meta)

    def search(self, question: str, k: int = 5) -> tuple[list[dict], dict[str, float]]:
        """The top `k` abstracts after reranking, and the time of each stage in ms."""
        question = normalise(question)
        if not 3 <= len(question) <= 1000:
            raise QuestionError("Enter a question of 3 to 1,000 characters.")
        res = self.retriever.search(SYSTEM, question, limit=100)
        best: dict[str, float] = {}
        for hit in res.hits:
            best.setdefault(hit.pmid, hit.score)
        top = [
            {"pmid": pmid, "score": best[pmid], "text": self.parents[pmid]}
            for pmid in res.ranked_pmids()[:k]
        ]
        return top, res.timings_ms

    def cached(self, question: str) -> dict | None:
        """The cached answer to exactly this question, if there is one."""
        return self.examples.get(normalise(question))

    def answer(self, question: str) -> tuple[str, str]:
        """(live results, cached answer) as HTML. An invalid question gives its message and no
        cached answer, so nothing from the previous question stays on the page."""
        try:
            abstracts, ms = self.search(question)
        except QuestionError as error:
            return f"<p>{html.escape(str(error))}</p>", ""
        question = normalise(question)
        live = live_html(question, abstracts, ms)
        return live, cached_html(question, self.cached(question), self.meta)


def main(argv: list[str] | None = None) -> None:
    from .config import get_settings

    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="new or empty folder")
    ap.add_argument("--answers", default="m3_generate_rerank", help="`crag generate` run")
    ap.add_argument("--docs", type=int, default=5000)
    ap.add_argument("--questions", type=int, default=200)
    args = ap.parse_args(argv)
    answers = s.results_dir / f"{args.answers}.jsonl"
    print(json.dumps(build(s.data_dir, answers, args.out, args.docs, args.questions), indent=2))


if __name__ == "__main__":
    main()
