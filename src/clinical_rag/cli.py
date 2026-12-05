"""Command line: `crag prepare`, `crag index`, `crag eval-retrieval`."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import time

import numpy as np
import pandas as pd

from .config import get_settings

log = logging.getLogger("clinical_rag")


def _slug(name: str) -> str:
    return name.replace("/", "__")


def _texts_sha1(texts: list[str]) -> str:
    """Hash of an ordered list of texts; each text is length-prefixed, so no two lists collide
    by concatenation."""
    h = hashlib.sha1()
    for t in texts:
        b = t.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def cmd_prepare(args) -> None:
    from .chunking import chunk_corpus
    from .data import build_corpus, download

    s = get_settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    paths = download()
    docs, queries = build_corpus(paths)
    if args.max_docs:
        # Keep every gold abstract, then fill with distractors up to max_docs.
        gold = set(queries["gold_pmid"])
        keep = [d for d in docs if d.pmid in gold]
        if args.max_docs < len(keep):
            log.warning(
                "--max-docs %d < %d gold abstracts; keeping all gold", args.max_docs, len(keep)
            )
        keep += [d for d in docs if d.pmid not in gold][: max(0, args.max_docs - len(keep))]
        docs = keep
    chunks = chunk_corpus(docs, max_words=s.max_chunk_words)
    if not chunks:
        raise SystemExit("no chunks produced; check the downloaded splits")
    pd.DataFrame(
        {
            "pmid": [d.pmid for d in docs],
            "split": [d.split for d in docs],
            "text": [d.text for d in docs],
        }
    ).to_parquet(s.data_dir / "docs.parquet", index=False)
    pd.DataFrame(
        {
            "chunk_id": [c.chunk_id for c in chunks],
            "pmid": [c.pmid for c in chunks],
            "section": [c.section for c in chunks],
            "position": [c.position for c in chunks],
            "text": [c.text for c in chunks],
        }
    ).to_parquet(s.data_dir / "chunks.parquet", index=False)
    queries.to_parquet(s.data_dir / "queries.parquet", index=False)
    words = np.array([len(c.text.split()) for c in chunks])
    stats = {
        "n_docs": len(docs),
        "n_chunks": len(chunks),
        "n_queries": len(queries),
        "chunk_words_mean": float(words.mean()),
        "chunk_words_p95": float(np.percentile(words, 95)),
        "label_counts": queries["final_decision"].value_counts().to_dict(),
    }
    (s.data_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log.info("prepared: %s", stats)


def _load_chunks():
    from .chunking import Chunk

    s = get_settings()
    df = pd.read_parquet(s.data_dir / "chunks.parquet")
    return [
        Chunk(
            chunk_id=int(r.chunk_id),
            pmid=r.pmid,
            section=r.section,
            position=int(r.position),
            text=r.text,
        )
        for r in df.itertuples(index=False)
    ]


def _load_parents() -> dict[str, str]:
    df = pd.read_parquet(get_settings().data_dir / "docs.parquet", columns=["pmid", "text"])
    return dict(zip(df["pmid"], df["text"], strict=True))


def cmd_index(args) -> None:
    from .encoders import FastEmbedBM25Encoder, SentenceTransformerEncoder
    from .index import create_collection, make_client, upsert_chunks

    s = get_settings()
    chunks = _load_chunks()
    texts = [c.text for c in chunks]
    timing = {}

    dense_path = s.data_dir / f"dense_{_slug(s.dense_model)}.npy"
    if dense_path.exists() and not args.reembed:
        dense = np.load(dense_path)
    else:
        enc = SentenceTransformerEncoder(s.dense_model, s.dense_query_prefix, s.device)
        t0 = time.perf_counter()
        dense = enc.encode_docs(texts, batch_size=args.batch_size)
        timing["dense_embed_s"] = time.perf_counter() - t0
        timing["dense_device"] = enc.device
        np.save(dense_path, dense)

    # BM25 length normalisation uses the corpus's own mean document length (in BM25 tokens),
    # not fastembed's default of 256. The cache is reused only for the exact same avg_len and
    # chunk texts, built by the same fastembed version (its tokenizer and stemmer).
    from importlib.metadata import version

    avg_len = args.bm25_avg_len or FastEmbedBM25Encoder(s.sparse_model).mean_doc_len(texts)
    sparse_key = {
        "avg_len": avg_len,
        "texts_sha1": _texts_sha1(texts),
        "fastembed": version("fastembed"),
    }
    sparse_path = s.data_dir / f"sparse_{_slug(s.sparse_model)}.pkl"
    cached = pickle.loads(sparse_path.read_bytes()) if sparse_path.exists() else None
    if isinstance(cached, dict) and cached.get("key") == sparse_key and not args.reembed:
        sparse = cached["vectors"]
    else:
        enc_s = FastEmbedBM25Encoder(s.sparse_model, avg_len=avg_len)
        t0 = time.perf_counter()
        sparse = enc_s.encode_docs(texts)
        timing["sparse_embed_s"] = time.perf_counter() - t0
        sparse_path.write_bytes(pickle.dumps({"key": sparse_key, "vectors": sparse}))
    timing["bm25_avg_len"] = avg_len

    # The collection is about to be replaced: drop metadata describing the old one first.
    (s.data_dir / "index_meta.json").unlink(missing_ok=True)
    client = make_client(s.qdrant_location)
    create_collection(client, s.collection, dim=dense.shape[1], recreate=True)
    t0 = time.perf_counter()
    upsert_chunks(client, s.collection, chunks, dense, sparse)
    timing["upsert_s"] = time.perf_counter() - t0
    timing["n_points"] = client.count(s.collection, exact=True).count
    # Written only after a successful upload, so eval metadata describes what is in Qdrant.
    (s.data_dir / "index_meta.json").write_text(
        json.dumps({"bm25_avg_len": avg_len, "sparse_model": s.sparse_model}, indent=2) + "\n",
        encoding="utf-8",
    )
    # Merge, so a re-upload from cached embeddings keeps the embedding timings of the first run.
    tpath = s.data_dir / f"index_timing_{_slug(s.dense_model)}.json"
    old = json.loads(tpath.read_text(encoding="utf-8")) if tpath.exists() else {}
    timing = {**old, **timing}
    tpath.write_text(json.dumps(timing, indent=2), encoding="utf-8")
    log.info("indexed: %s", timing)


def cmd_eval_retrieval(args) -> None:
    from .encoders import FastEmbedBM25Encoder, SentenceTransformerEncoder
    from .evaluate import REWRITE, evaluate_systems, format_table, write_results
    from .index import make_client
    from .rerank import CrossEncoderReranker
    from .retrieve import Retriever

    s = get_settings()
    queries = pd.read_parquet(s.data_dir / "queries.parquet")
    if args.limit_queries:
        queries = queries.head(args.limit_queries)
    stats = json.loads((s.data_dir / "corpus_stats.json").read_text(encoding="utf-8"))
    index_meta_path = s.data_dir / "index_meta.json"
    index_meta = (
        json.loads(index_meta_path.read_text(encoding="utf-8")) if index_meta_path.exists() else {}
    )
    client = make_client(s.qdrant_location)
    retriever = Retriever(
        client,
        s.collection,
        SentenceTransformerEncoder(s.dense_model, s.dense_query_prefix, s.device),
        FastEmbedBM25Encoder(s.sparse_model, avg_len=index_meta.get("bm25_avg_len")),
        prefetch_limit=args.prefetch_limit,
        reranker=CrossEncoderReranker(args.reranker, s.device) if args.reranker else None,
        rerank_depth=args.rerank_depth,
        parents=_load_parents() if "rerank_parent" in args.systems else None,
        rerank_parents=args.rerank_parents,
    )
    systems = args.systems.split(",")
    rewrites, rewrites_meta = _load_rewrites(s, args.rewrites)
    results = evaluate_systems(
        retriever, systems, queries, chunk_limit=args.chunk_limit, rewrites=rewrites
    )
    summaries = [summary for summary, _ in results]
    per_query = {system: rows for system, (_, rows) in zip(systems, results, strict=True)}
    # Embedded (local) mode has no server info endpoint.
    server = client.info().version if s.qdrant_location.startswith("http") else "embedded"
    meta = {
        **stats,
        "dense_model": s.dense_model,
        "sparse_model": s.sparse_model,
        "bm25_avg_len": index_meta.get("bm25_avg_len"),
        "qdrant_location": s.qdrant_location,
        "qdrant_server": server,
        "chunk_limit": args.chunk_limit,
        "prefetch_limit": args.prefetch_limit,
        "device": retriever.dense.device,
        "dense_dtype": retriever.dense.dtype,
        "reranker": args.reranker or None,
        "reranker_dtype": retriever.reranker.dtype if retriever.reranker else None,
        # chunk mode reranks the top rerank_depth chunks; parent mode the top rerank_parents
        # abstracts found in the base retriever's top max(chunk_limit, prefetch_limit) chunks
        "rerank_depth": args.rerank_depth
        if any(x.removesuffix(REWRITE).endswith("+rerank") for x in systems)
        else None,
        "rerank_parents": args.rerank_parents if "rerank_parent" in args.systems else None,
        "rewrites": rewrites_meta,
        **_input_hashes(s),
    }
    path = write_results(s.results_dir, args.name, summaries, per_query, meta)
    print(format_table(summaries))
    log.info("wrote %s", path)


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _input_hashes(s) -> dict[str, str]:
    """Checksums of the questions and abstracts, so runs on different data are never mixed."""
    return {
        "queries_sha256": _sha256(s.data_dir / "queries.parquet"),
        "docs_sha256": _sha256(s.data_dir / "docs.parquet"),
    }


def _prompt_sha256(*messages) -> str:
    """Checksum of complete prompts (system and user templates), built from sample text."""
    return hashlib.sha256(json.dumps(messages).encode()).hexdigest()[:16]


def _load_rewrites(s, name: str) -> tuple[dict[str, dict] | None, dict | None]:
    """A `crag rewrite` run as (qid -> row, details to save with the results)."""
    if not name:
        return None, None
    path = s.results_dir / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    config = json.loads(path.with_suffix(".config.json").read_text(encoding="utf-8"))
    if config.get("queries_sha256") != _input_hashes(s)["queries_sha256"]:
        raise SystemExit(f"{name} was made from other questions; run `crag rewrite` again")
    return {r["qid"]: r for r in rows}, {"run": name, "sha256": _sha256(path), **config}


def _llm_setup(args, hardware: str | None, hardware_flag: str) -> dict:
    """Where the model runs: a local server (--base-url, --backend and a hardware label) or a
    hosted --provider, which fills those in and needs a spending cap. The key is checked here,
    before anything is written."""
    import math

    from .providers import PROVIDERS, api_key

    hosted = PROVIDERS[args.provider] if args.provider else None
    if hosted and (args.base_url or args.backend or hardware):
        # the provider sets these, so the key only goes to its URL and the labels stay true
        raise SystemExit(f"--provider sets --base-url, --backend and {hardware_flag} itself")
    setup = {
        "hosted": hosted,
        "base_url": args.base_url or (hosted and hosted["base_url"]),
        "backend": args.backend or (hosted and hosted["backend"]),
        "hardware": hardware or (hosted and hosted["hardware"]),
    }
    if not (setup["base_url"] and setup["backend"] and setup["hardware"]):
        raise SystemExit(f"give --base-url, --backend and {hardware_flag}, or a --provider")
    if hosted and args.max_allowance is None:
        raise SystemExit("a hosted run needs a spending cap: --max-allowance (USD)")
    if args.max_allowance is not None and not (
        math.isfinite(args.max_allowance) and args.max_allowance > 0
    ):
        raise SystemExit("--max-allowance must be a positive number of US dollars")
    if args.max_allowance is not None and not hosted:
        raise SystemExit("--max-allowance only works with a --provider that reports costs")
    setup["key"] = api_key() if hosted else None
    return setup


def _llm_client(args, setup: dict, done: dict):
    """The client for `_llm_setup`. A hosted client starts its spending at what the saved rows
    of this run already used."""
    from .generate import LLMClient
    from .providers import USER_AGENT

    if not setup["hosted"]:
        return LLMClient(setup["base_url"], args.model)
    return LLMClient(
        setup["base_url"],
        args.model,
        api_key=setup["key"],
        extra_body={},  # no Qwen-specific request fields: the API's defaults apply
        headers={"User-Agent": USER_AGENT},
        session_header=setup["hosted"]["session_header"],
        timeout=300.0,  # reasoning models can take minutes
        retries=1,  # a timed-out call may still be billed, and isn't counted
        max_allowance=args.max_allowance,
        spent=_spent(done),
    )


def _spent(done: dict) -> float:
    """What the saved rows of a resumed hosted run already used (USD of allowance)."""
    return sum(r.get("usage", {}).get("allowance", 0.0) for r in done.values())


def cmd_rewrite(args) -> None:
    """Rewrite every question into a search query and save it, for `eval-retrieval --rewrites`.
    Resumable like `generate`."""
    from collections import Counter
    from datetime import UTC, datetime

    from tqdm import tqdm

    from .generate import (
        STOP,
        BudgetExceeded,
        has_special_token,
        parse_rewrite,
        rewrite_messages,
        usage_totals,
    )
    from .metrics import percentiles
    from .rag import open_run

    s = get_settings()
    setup = _llm_setup(args, args.generator_hardware, "--generator-hardware")
    hosted = setup["hosted"]
    if not hosted and not args.model_revision:
        raise SystemExit("a local run needs --model-revision: the model commit the server loaded")
    queries = pd.read_parquet(s.data_dir / "queries.parquet")
    if args.limit_queries:
        queries = queries.head(args.limit_queries)
    rows_path = s.results_dir / f"{args.name}.jsonl"
    config = {
        "task": "rewrite",
        "model": args.model,
        "model_revision": args.model_revision,
        "backend": setup["backend"],
        "generator_hardware": setup["hardware"],
        "prompt_sha256": _prompt_sha256(rewrite_messages("Q")),
        "max_tokens": args.max_tokens,
        "stop": [] if hosted else list(STOP),
        "queries_sha256": _input_hashes(s)["queries_sha256"],
    }
    if hosted:
        config |= {"provider": args.provider, "base_url": setup["base_url"]}
    done = open_run(rows_path, config)
    stopped = None
    with (
        _llm_client(args, setup, done) as llm,
        open(rows_path, "a", encoding="utf-8", newline="\n") as f,
    ):
        todo = [row for row in queries.itertuples(index=False) if row.qid not in done]
        # warm-up, not saved: the first call after a local server starts is slower. A hosted
        # API gets none, because it would be paid for and not counted.
        for row in todo[: 0 if hosted else 1]:
            llm.chat(rewrite_messages(row.question), max_tokens=config["max_tokens"])
        for row in tqdm(todo, desc=args.name):
            try:
                c = llm.chat(rewrite_messages(row.question), max_tokens=config["max_tokens"])
            except BudgetExceeded as e:
                stopped = str(e)
                break
            query = parse_rewrite(c.text, fallback="")
            out = {
                "qid": row.qid,
                "query": query or row.question,
                "fallback": not query,  # empty reply: the original question is used
                "special_token": has_special_token(c.text),
                "completion_tokens": c.completion_tokens,
                "ms": c.latency_ms,
            }
            if usage := c.usage():
                out["usage"] = usage
            f.write(json.dumps(out) + "\n")
            f.flush()
            done[row.qid] = out
    rows = [done[q] for q in queries["qid"] if q in done]
    if stopped:
        # no summary for part of a run: the rows stay, and the command with a higher cap
        # continues it (the cap covers the whole run)
        raise SystemExit(f"{args.name}: {stopped}; {len(rows)} of {len(queries)} rows saved")
    summary = {
        "n": len(rows),
        "fallbacks": sum(r["fallback"] for r in rows),
        "special_token_replies": sum(r["special_token"] for r in rows),
        "hit_token_limit": sum((r["completion_tokens"] or 0) >= config["max_tokens"] for r in rows),
        "query_words": percentiles([len(r["query"].split()) for r in rows]),
        "latency_ms": percentiles([r["ms"] for r in rows]),
    }
    repeated = Counter(r["query"] for r in rows).most_common(1)
    summary["most_repeated_query"] = repeated[0][1] if repeated else 0
    if any("usage" in r for r in rows):
        summary["usage"] = usage_totals(rows)
    meta = {**config, "finished_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    (s.results_dir / f"{args.name}.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log.info("%s: %s", args.name, summary)


def _live_answers(args, s, llm):
    """Live retrieval: (function that answers a row, its run settings, more details to save)."""
    from .encoders import FastEmbedBM25Encoder, SentenceTransformerEncoder
    from .generate import rewrite_messages
    from .hardware import hardware_info, machine
    from .index import make_client
    from .rag import RAGPipeline
    from .rerank import CrossEncoderReranker
    from .retrieve import Retriever

    index_meta = json.loads((s.data_dir / "index_meta.json").read_text(encoding="utf-8"))
    retriever = Retriever(
        make_client(s.qdrant_location),
        s.collection,
        SentenceTransformerEncoder(s.dense_model, s.dense_query_prefix, s.device),
        FastEmbedBM25Encoder(s.sparse_model, avg_len=index_meta.get("bm25_avg_len")),
        reranker=CrossEncoderReranker(args.reranker, s.device)
        if "+rerank" in args.system
        else None,
        parents=_load_parents(),
    )
    pipe = RAGPipeline(
        retriever, llm, retriever.parents, args.system, args.top_k, args.rewrite, args.max_tokens
    )
    reranker = retriever.reranker
    hardware = hardware_info()
    settings = {
        "retrieval": "live",
        "retrieval_machine": machine(hardware),
        "device": retriever.dense.device,
        "dense_dtype": retriever.dense.dtype,
        "reranker_dtype": reranker.dtype if reranker else None,
        "reranker": args.reranker if "+rerank" in args.system else None,
        "rewrite": args.rewrite,
        "dense_model": s.dense_model,
        "bm25_avg_len": index_meta.get("bm25_avg_len"),
    }
    if args.rewrite:
        settings["rewrite_prompt_sha256"] = _prompt_sha256(rewrite_messages("Q"))
    return lambda row: pipe.run(row.question), settings, {"retrieval_hardware": hardware}


def _saved_answers(args, s, llm):
    """The same, with the abstracts of a saved `eval-retrieval` run instead of live retrieval."""
    from .hardware import describe
    from .rag import answer_saved

    run_path = s.results_dir / "runs" / f"{args.retrieval_run}_{args.system}.jsonl"
    result = json.loads((s.results_dir / f"{args.retrieval_run}.json").read_text("utf-8"))
    meta = result["meta"]
    if args.system not in [x["system"] for x in result["summaries"]]:
        raise SystemExit(f"{args.retrieval_run}.json has no system {args.system}")
    sha256 = _sha256(run_path)
    if meta.get("runs_sha256", {}).get(args.system) != sha256:
        raise SystemExit(f"{run_path.name} doesn't belong to {args.retrieval_run}.json")
    if any(meta.get(k) != v for k, v in _input_hashes(s).items()):
        raise SystemExit(f"{args.retrieval_run} was made from other questions or abstracts")
    top10 = {
        r["qid"]: r["top10"]
        for r in map(json.loads, run_path.read_text(encoding="utf-8").splitlines())
    }
    parents = _load_parents()
    settings = {
        "retrieval": f"saved: {run_path.name}",
        "retrieval_sha256": sha256,
        "retrieval_hardware": describe(meta),
        "reranker": meta.get("reranker") if "+rerank" in args.system else None,
        "rewrites": meta.get("rewrites") if args.system.endswith("@rewrite") else None,
        "dense_model": meta.get("dense_model"),
        "bm25_avg_len": meta.get("bm25_avg_len"),
    }

    def run(row):
        if row.qid not in top10:
            raise SystemExit(f"{run_path.name} has no question {row.qid}")
        return answer_saved(llm, row.question, top10[row.qid], parents, args.top_k, args.max_tokens)

    return run, settings, {}


def cmd_generate(args) -> None:
    """Answer the questions, retrieving live or from a saved retrieval run. Resumable: rows
    already in results/<name>.jsonl are kept and skipped."""
    from datetime import UTC, datetime

    from tqdm import tqdm

    from .generate import STOP, BudgetExceeded, answer_messages
    from .rag import open_run, summarise

    if args.retrieval_run and args.rewrite:
        raise SystemExit("--rewrite needs live retrieval; use a saved @rewrite system instead")
    if args.provider and args.rewrite:
        # live rewriting has a fixed 64-token reply limit, too short for a reasoning model
        raise SystemExit("a hosted run can't rewrite live; use a saved @rewrite system instead")
    if args.system.endswith("@rewrite") and not args.retrieval_run:
        raise SystemExit("an @rewrite system needs --retrieval-run; live, use --rewrite")
    if not 1 <= args.top_k <= 10:
        raise SystemExit("--top-k must be between 1 and 10")
    s = get_settings()
    setup = _llm_setup(args, args.generator_hardware, "--generator-hardware")
    hosted = setup["hosted"]
    if not hosted and not args.model_revision:
        raise SystemExit("a local run needs --model-revision: the model commit the server loaded")
    queries = pd.read_parquet(s.data_dir / "queries.parquet")
    if args.limit_queries:
        queries = queries.head(args.limit_queries)
    rows_path = s.results_dir / f"{args.name}.jsonl"
    stopped = None
    with _llm_client(args, setup, {}) as llm:
        answers = _saved_answers if args.retrieval_run else _live_answers
        answer_row, retrieval_settings, details = answers(args, s, llm)
        # Part of the resume check, so a run never mixes rows (or latencies) from two set-ups.
        run_config = {
            "model": args.model,
            "model_revision": args.model_revision,
            "backend": setup["backend"],
            "generator_hardware": setup["hardware"],
            "system": args.system,
            "top_k": args.top_k,
            "max_tokens": args.max_tokens,
            "stop": [] if hosted else list(STOP),
            "prompt_sha256": _prompt_sha256(answer_messages("Q", [("1", "A"), ("2", "B")])),
            **_input_hashes(s),
            **retrieval_settings,
        }
        if hosted:
            run_config |= {"provider": args.provider, "base_url": setup["base_url"]}
        done = open_run(rows_path, run_config)
        llm.spent = _spent(done)  # the cap covers the whole run, resumed or not
        with open(rows_path, "a", encoding="utf-8", newline="\n") as f:
            todo = [row for row in queries.itertuples(index=False) if row.qid not in done]
            # warm-up, not saved: the first call after a local server starts is slower. A
            # hosted API gets none, because it would be paid for and not counted.
            for row in todo[: 0 if hosted else 1]:
                answer_row(row)
            for row in tqdm(todo, desc=args.name):
                try:
                    answered = answer_row(row)
                except BudgetExceeded as e:
                    stopped = str(e)
                    break
                out = {
                    "qid": row.qid,
                    "gold_pmid": row.gold_pmid,
                    "gold_label": row.final_decision,
                    **answered,
                }
                f.write(json.dumps(out) + "\n")
                f.flush()
                done[row.qid] = out
    rows = [done[q] for q in queries["qid"] if q in done]
    if stopped:
        # no summary for part of a run: the command with a higher cap continues it
        raise SystemExit(f"{args.name}: {stopped}; {len(rows)} of {len(queries)} rows saved")
    summary = summarise(rows)
    meta = {
        **run_config,
        **details,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (s.results_dir / f"{args.name}.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log.info("%s: %s", args.name, {k: summary[k] for k in ("n", "accuracy", "macro_f1")})


def cmd_judge_validate(args) -> None:
    """Validate the LLM judge: label PubMedQA's reference conclusions and compare with the
    experts' yes/no/maybe. Resumable like `generate`."""
    from datetime import UTC, datetime

    from tqdm import tqdm

    from .generate import STOP, BudgetExceeded, has_special_token, usage_totals
    from .judge import agreement, judge, judge_messages
    from .metrics import percentiles
    from .rag import open_run

    s = get_settings()
    queries = pd.read_parquet(s.data_dir / "queries.parquet")
    if args.limit_queries:
        queries = queries.head(args.limit_queries)
    rows_path = s.results_dir / f"{args.name}.jsonl"
    setup = _llm_setup(args, args.judge_hardware, "--judge-hardware")
    hosted, base_url, backend, hardware = (
        setup[k] for k in ("hosted", "base_url", "backend", "hardware")
    )
    # a hosted model gets no Qwen-specific request fields: its own defaults apply
    stop = [] if hosted else list(STOP)
    checksums = {
        "prompt_sha256": _prompt_sha256(judge_messages("Q", "T")),
        "queries_sha256": _input_hashes(s)["queries_sha256"],
    }
    config = {"model": args.model, "backend": backend, "task": "validate", "stop": stop}
    if args.model_revision:
        config["model_revision"] = args.model_revision
    if hosted:  # local runs keep their old settings, so saved local runs can still be resumed
        config |= {"provider": args.provider, "base_url": base_url, **checksums}
    if args.max_tokens != 32:
        config["max_tokens"] = args.max_tokens
    done = open_run(rows_path, config)
    llm = _llm_client(args, setup, done)
    stopped = None
    with llm, open(rows_path, "a", encoding="utf-8", newline="\n") as f:
        for row in tqdm(queries.itertuples(index=False), total=len(queries), desc=args.name):
            if row.qid in done:
                continue
            try:
                label, raw, ms, usage = judge(
                    llm, row.question, row.long_answer, max_tokens=args.max_tokens
                )
            except BudgetExceeded as e:
                stopped = str(e)
                break
            out = {"qid": row.qid, "gold": row.final_decision, "judge": label, "raw": raw, "ms": ms}
            if usage:
                out["usage"] = usage
            f.write(json.dumps(out) + "\n")
            f.flush()
            done[row.qid] = out
    rows = [done[q] for q in queries["qid"] if q in done]
    if stopped:
        # no summary for part of a run: the rows stay, and the command with a higher cap
        # continues it (the cap covers the whole run)
        raise SystemExit(f"{args.name}: {stopped}; {len(rows)} of {len(queries)} rows saved")
    result = agreement([r["gold"] for r in rows], [r["judge"] for r in rows])
    result["latency_ms"] = percentiles([r["ms"] for r in rows])
    result["special_token_replies"] = sum(has_special_token(r["raw"]) for r in rows)
    meta = {
        "model": args.model,
        "model_revision": args.model_revision,
        "backend": backend,
        "stop": stop,
        "judge_hardware": hardware,
        "max_tokens": args.max_tokens,
        **checksums,
        **({"provider": args.provider} if hosted else {}),
        **({"usage": usage_totals(rows)} if any("usage" in r for r in rows) else {}),
        "input": "question + PubMedQA long_answer (reference conclusion)",
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (s.results_dir / f"{args.name}.json").write_text(
        json.dumps({"meta": meta, "agreement": result}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log.info("%s: accuracy %.3f kappa %.3f", args.name, result["accuracy"], result["cohen_kappa"])


def cmd_ragas(args) -> None:
    """RAGAS scores for a `crag generate` run. Resumable: scored qids are skipped."""
    import asyncio
    from datetime import UTC, datetime
    from importlib.metadata import version

    from .encoders import resolve_device
    from .generate import STOP, BudgetExceeded, usage_totals
    from .metrics import percentiles
    from .providers import USER_AGENT
    from .rag import open_run
    from .ragas_eval import (
        Meter,
        check_endpoint,
        check_thinking_off,
        make_embeddings,
        make_llm,
        make_metrics,
        samples_from_generations,
        score_in_batches,
        summarise_scores,
    )

    s = get_settings()
    setup = _llm_setup(args, args.evaluator_hardware, "--evaluator-hardware")
    hosted = setup["hosted"]
    if not hosted and not args.model_revision:
        raise SystemExit("a local evaluator needs --model-revision (the commit the server loaded)")
    gen_path = s.results_dir / f"{args.generations}.jsonl"
    gen_bytes = gen_path.read_bytes()  # read once, so the checksum covers exactly these rows
    gen_rows = [json.loads(line) for line in gen_bytes.decode("utf-8").splitlines()]
    gen_config = json.loads(gen_path.with_suffix(".config.json").read_text("utf-8"))
    inputs = _input_hashes(s)
    if any(gen_config.get(k) != v for k, v in inputs.items()):
        raise SystemExit(f"{args.generations} was made from other questions or abstracts")
    device = resolve_device(s.device)
    queries = pd.read_parquet(s.data_dir / "queries.parquet").set_index("qid")
    if args.limit:  # before empty answers are skipped, so every run plans the same questions
        gen_rows = gen_rows[: args.limit]
    planned = [r["qid"] for r in gen_rows]
    samples = samples_from_generations(
        gen_rows, queries["question"], queries["long_answer"], _load_parents()
    )
    rows_path = s.results_dir / f"{args.name}.jsonl"
    config = {
        "generations": args.generations,
        "generations_sha256": hashlib.sha256(gen_bytes).hexdigest()[:16],
        **inputs,
        "evaluator": args.model,
        "evaluator_revision": args.model_revision,
        # a hosted model gets no Qwen-specific request fields: the API's defaults apply
        "evaluator_thinking": "API default" if hosted else False,
        "evaluator_stop": [] if hosted else list(STOP),
        "evaluator_max_tokens": args.max_tokens,
        "concurrency": args.workers,
        "evaluator_backend": setup["backend"],
        "evaluator_hardware": setup["hardware"],
        "embeddings": args.embeddings,
        "embeddings_device": device,
        "ragas": version("ragas"),
        "packages": {
            x: version(x) for x in ("instructor", "openai", "sentence-transformers", "torch")
        },
    }
    if hosted:  # local runs keep their old settings, so saved local runs can still be resumed
        config |= {"provider": args.provider, "base_url": setup["base_url"]}
    done = open_run(rows_path, config)
    todo = [x for x in samples if x["qid"] not in done]
    meter = None
    # what earlier attempts spent on samples they didn't save (cut short, failed or stopped)
    discarded_path = s.results_dir / f"{args.name}.discarded.json"
    discarded = 0.0
    if discarded_path.exists():
        discarded = json.loads(discarded_path.read_text("utf-8"))["allowance"]
    if hosted:
        meter = Meter(args.max_allowance, _spent(done) + discarded, hosted["session_header"])
    else:
        check_endpoint(setup["base_url"])  # fail fast on a wrong URL or a server that is down
        check_thinking_off(setup["base_url"], args.model)

    with open(rows_path, "a", encoding="utf-8", newline="\n") as f:

        def save(rows):
            for row in rows:
                f.write(json.dumps(row) + "\n")
                done[row["qid"]] = row
            f.flush()
            log.info("ragas: %d/%d scored", len(done), len(samples))

        async def run():  # one event loop for the whole run; the async client is bound to it
            llm = make_llm(
                setup["base_url"],
                args.model,
                **({"api_key": setup["key"]} if hosted else {}),
                max_tokens=args.max_tokens,
                meter=meter,
                headers={"User-Agent": USER_AGENT} if hosted else None,
            )
            metrics = make_metrics(llm, make_embeddings(args.embeddings, device))
            await score_in_batches(todo, metrics, args.batch, args.workers, save)

        try:
            asyncio.run(run())
        except BudgetExceeded as e:
            # no summary for part of a run: the rows stay, and the command with a higher cap
            # continues it (the cap covers the whole run)
            raise SystemExit(
                f"{args.name}: {e}; {len(done)} of {len(samples)} samples scored"
            ) from None
        finally:  # also after a crash or Ctrl-C, so the next attempt counts this spending
            if meter is not None and meter.spent - _spent(done) > discarded + 1e-9:
                discarded_path.write_text(
                    json.dumps({"allowance": round(meter.spent - _spent(done), 6)}) + "\n",
                    encoding="utf-8",
                )
    scores = [done[x["qid"]] for x in samples if x["qid"] in done]
    meta = {
        **config,
        "question_ids": planned,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    summary = summarise_scores(scores, planned=len(planned))
    # With several workers, samples wait for each other, so this is not evaluator compute time.
    summary["seconds_per_sample"] = percentiles([x["seconds"] for x in scores])
    if any(x.get("usage") for x in scores):
        summary["usage"] = usage_totals(scores)
    (s.results_dir / f"{args.name}.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log.info("%s: %s", args.name, summary)


def cmd_bench_server(args) -> None:
    """Measure a model server on RAG prompts: time to first token, tokens/s and peak memory."""
    from datetime import UTC, datetime

    import httpx

    from .generate import STOP, answer_messages
    from .hardware import hardware_info
    from .server_bench import memory_mb, stream_chat, summarise

    s = get_settings()
    out_path = s.results_dir / f"{args.name}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; use a new --name")
    if args.server_pid:
        memory_mb(args.server_pid)  # fail now, not after the run
    parents = _load_parents()
    queries = pd.read_parquet(s.data_dir / "queries.parquet")
    need = args.warmup + args.requests
    if need > len(queries):
        raise SystemExit(f"--warmup + --requests = {need}, but there are {len(queries)} questions")
    # No retrieval here: each prompt gets its own gold abstract and those of the next questions,
    # so it holds top_k real abstracts.
    pmids = queries["gold_pmid"].tolist()
    prompts = []
    for i, question in enumerate(queries["question"].head(need)):
        picked = [pmids[(i + j) % len(pmids)] for j in range(args.top_k)]
        prompts.append(answer_messages(question, [(p, parents[p]) for p in picked]))
    with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=300.0) as http:
        for messages in prompts[: args.warmup]:
            stream_chat(http, args.model, messages, args.max_tokens)
        rows = [
            stream_chat(http, args.model, messages, args.max_tokens)
            for messages in prompts[args.warmup :]
        ]
    meta = {
        "model": args.model,
        "model_revision": args.model_revision,
        "backend": args.backend,
        "server_hardware": args.server_hardware,
        "server_command": args.server_command,
        "client_hardware": hardware_info(),
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "thinking": False,
        "stop": list(STOP),
        "warmup_requests": args.warmup,
        "concurrency": 1,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    result = {"meta": meta, "summary": summarise(rows), "requests": rows}
    if args.server_pid:
        result["server_memory"] = memory_mb(args.server_pid)
    with open(out_path, "x", encoding="utf-8", newline="\n") as f:  # never overwrites
        f.write(json.dumps(result, indent=2) + "\n")
    log.info("%s: %s %s", args.name, result["summary"], result.get("server_memory", ""))


def cmd_push_prompts(args) -> None:
    """Save the local prompts in the local Langfuse as new versions, and print the versions."""
    from .prompts import push_local_prompts
    from .tracing import make_client

    client = make_client()
    if client is None:
        raise SystemExit("set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL")
    versions = push_local_prompts(client)
    print("CRAG_PROMPT_VERSIONS=" + ",".join(f"{k}={v}" for k, v in versions.items()))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    p = argparse.ArgumentParser(prog="crag", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    from .providers import PROVIDERS

    pp = sub.add_parser("prepare", help="download PubMedQA, build corpus, chunk")
    pp.add_argument("--max-docs", type=int, default=0, help="subset: all gold docs + distractors")
    pp.set_defaults(fn=cmd_prepare)

    pi = sub.add_parser("index", help="embed chunks (dense + BM25) and load Qdrant")
    pi.add_argument("--batch-size", type=int, default=256)
    pi.add_argument("--reembed", action="store_true")
    pi.add_argument(
        "--bm25-avg-len", type=float, default=0.0, help="BM25 avg doc length (default: corpus mean)"
    )
    pi.set_defaults(fn=cmd_index)

    pe = sub.add_parser("eval-retrieval", help="retrieval ablation with metrics and latency")
    pe.add_argument("--systems", default="bm25,dense,hybrid_rrf,hybrid_dbsf")
    pe.add_argument("--limit-queries", type=int, default=0)
    pe.add_argument("--chunk-limit", type=int, default=100)
    pe.add_argument("--prefetch-limit", type=int, default=100)
    pe.add_argument("--reranker", default="", help="cross-encoder model for `<system>+rerank`")
    pe.add_argument("--rerank-depth", type=int, default=50, help="chunks passed to the reranker")
    pe.add_argument(
        "--rerank-parents", type=int, default=20, help="abstracts passed to `+rerank_parent`"
    )
    pe.add_argument(
        "--rewrites", default="", help="`crag rewrite` run, for systems that end in @rewrite"
    )
    pe.add_argument("--name", default="m1_retrieval")
    pe.set_defaults(fn=cmd_eval_retrieval)

    pg = sub.add_parser("generate", help="answer questions with the RAG pipeline (resumable)")
    pg.add_argument("--provider", choices=sorted(PROVIDERS), help="a hosted API instead")
    pg.add_argument(
        "--max-allowance", type=float, help="stop once the run has used this much (USD)"
    )
    pg.add_argument("--base-url", help="OpenAI-compatible API, e.g. .../v1 (or a --provider)")
    pg.add_argument("--model", required=True, help="model name as the server knows it")
    pg.add_argument("--model-revision", default="", help="model commit the server loaded")
    pg.add_argument("--backend", help="serving stack, e.g. 'vllm 0.x' (not with --provider)")
    pg.add_argument(
        "--generator-hardware",
        help="where the model runs, e.g. 'Mac mini M4' (not with --provider)",
    )
    pg.add_argument("--system", default="hybrid_dbsf+rerank_parent")
    pg.add_argument("--reranker", default="ncbi/MedCPT-Cross-Encoder")
    pg.add_argument("--top-k", type=int, default=3, help="abstracts given to the generator")
    pg.add_argument(
        "--retrieval-run",
        default="",
        help="use the abstracts saved by this eval-retrieval run for --system (no Qdrant needed)",
    )
    pg.add_argument("--rewrite", action="store_true", help="rewrite the query before retrieval")
    pg.add_argument("--max-tokens", type=int, default=256, help="reply limit, with reasoning")
    pg.add_argument("--limit-queries", type=int, default=0)
    pg.add_argument("--name", required=True, help="results/<name>.jsonl and .json")
    pg.set_defaults(fn=cmd_generate)

    pw = sub.add_parser("rewrite", help="rewrite the questions into search queries (resumable)")
    pw.add_argument("--provider", choices=sorted(PROVIDERS), help="a hosted API instead")
    pw.add_argument(
        "--max-allowance", type=float, help="stop once the run has used this much (USD)"
    )
    pw.add_argument("--base-url", help="OpenAI-compatible API (not needed with --provider)")
    pw.add_argument("--model", required=True)
    pw.add_argument("--model-revision", default="", help="model commit the server loaded")
    pw.add_argument("--backend", help="server and version (not needed with --provider)")
    pw.add_argument("--generator-hardware", help="not needed with --provider")
    pw.add_argument("--max-tokens", type=int, default=64, help="reply limit, with reasoning")
    pw.add_argument("--limit-queries", type=int, default=0)
    pw.add_argument("--name", required=True, help="results/<name>.jsonl and .json")
    pw.set_defaults(fn=cmd_rewrite)

    pj = sub.add_parser("judge-validate", help="judge agreement with expert labels (resumable)")
    pj.add_argument("--provider", choices=sorted(PROVIDERS), help="a hosted API instead")
    pj.add_argument("--base-url", help="OpenAI-compatible API (not needed with --provider)")
    pj.add_argument("--model", required=True)
    pj.add_argument("--model-revision", default="", help="model commit the server loaded")
    pj.add_argument("--backend", help="server and version (not needed with --provider)")
    pj.add_argument("--judge-hardware", help="not needed with --provider")
    pj.add_argument("--max-tokens", type=int, default=32, help="reply limit, with reasoning")
    pj.add_argument(
        "--max-allowance", type=float, help="stop once the run has used this much (USD)"
    )
    pj.add_argument("--limit-queries", type=int, default=0)
    pj.add_argument("--name", required=True)
    pj.set_defaults(fn=cmd_judge_validate)

    pr = sub.add_parser("ragas", help="RAGAS scores for a generate run (needs the eval extra)")
    pr.add_argument("--generations", required=True, help="name of a `generate` run in results/")
    pr.add_argument("--base-url", help="evaluator LLM, OpenAI-compatible (local server)")
    pr.add_argument("--model", required=True)
    pr.add_argument(
        "--model-revision", default="", help="model commit the server loaded (local server)"
    )
    pr.add_argument("--backend")
    pr.add_argument("--evaluator-hardware")
    pr.add_argument("--provider", choices=sorted(PROVIDERS), help="a hosted API instead")
    pr.add_argument(
        "--max-allowance",
        type=float,
        help="stop once the run has used this much (USD; hosted). Calls already under way "
        "still finish, so it can go over by up to one call per worker",
    )
    pr.add_argument("--embeddings", default="BAAI/bge-small-en-v1.5")
    pr.add_argument("--max-tokens", type=int, default=1024, help="per evaluator reply")
    pr.add_argument("--workers", type=int, default=2, help="concurrent samples")
    pr.add_argument("--batch", type=int, default=20, help="samples per saved batch")
    pr.add_argument("--limit", type=int, default=0)
    pr.add_argument("--name", required=True)
    pr.set_defaults(fn=cmd_ragas)

    pb = sub.add_parser("bench-server", help="speed and memory of a model server on RAG prompts")
    pb.add_argument("--base-url", required=True, help="OpenAI-compatible API, e.g. .../v1")
    pb.add_argument("--model", required=True)
    pb.add_argument("--model-revision", required=True, help="model commit the server loaded")
    pb.add_argument("--backend", required=True, help="e.g. 'mlx-lm 0.32.2'")
    pb.add_argument("--server-hardware", required=True, help="including the precision")
    pb.add_argument("--server-command", required=True, help="exact command, saved with the result")
    pb.add_argument(
        "--server-pid",
        type=int,
        default=0,
        help="macOS: also record the peak memory of this process (the one that owns the port)",
    )
    pb.add_argument("--requests", type=int, default=50)
    pb.add_argument("--warmup", type=int, default=3, help="requests sent first and not measured")
    pb.add_argument("--top-k", type=int, default=3, help="abstracts per prompt")
    pb.add_argument("--max-tokens", type=int, default=256)
    pb.add_argument("--name", required=True, help="results/<name>.json")
    pb.set_defaults(fn=cmd_bench_server)

    pp = sub.add_parser("push-prompts", help="save the local prompts in a local Langfuse")
    pp.set_defaults(fn=cmd_push_prompts)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
