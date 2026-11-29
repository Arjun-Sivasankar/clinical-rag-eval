# m3_retrieval_mac

Corpus: 62249 abstracts, 207664 chunks. Queries: 1000 PubMedQA expert-labelled questions. Dense model: `BAAI/bge-small-en-v1.5`; sparse: `Qdrant/bm25` (BM25 avg_len 42.4 = corpus mean); reranker: `ncbi/MedCPT-Cross-Encoder` (`+rerank`: top None chunks; `+rerank_parent`: top 20 parent abstracts). Hardware: Apple M4 (16 GB), macOS-26.3.1-arm64-arm-64bit; device mps, fp32; Qdrant 1.20.0 at `http://localhost:6333`.

Scored at abstract level (best chunk per PMID) over the top 100 retrieved chunks; one gold abstract per question, so Recall@k = Hit@k. Latency: one query at a time; *search* is the Qdrant call; *rerank* is the batched cross-encoder pass; *end-to-end* adds query encoding.

Systems ending in `@rewrite` search with a query rewritten by `mlx-community/Qwen3-1.7B-bf16` (mlx-lm 0.32.2, mlx 0.32.5; Mac mini M4 16 GB, MLX bf16). The rewriting ran earlier, on its own. Its saved time is added to their end-to-end time, so that total wasn't measured in one go.

| System | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR@10 | nDCG@10 | Search p50 / p95 (ms) | Rerank p50 / p95 (ms) | End-to-end p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.793 | 0.908 | 0.934 | 0.956 | 0.843 | 0.865 | 6.6 / 16.1 | - | 6.7 / 16.2 |
| dense | 0.823 | 0.949 | 0.965 | 0.973 | 0.878 | 0.899 | 7.2 / 18.2 | - | 17.0 / 32.4 |
| hybrid_dbsf | 0.842 | 0.957 | 0.970 | 0.981 | 0.892 | 0.911 | 5.5 / 17.8 | - | 12.4 / 28.7 |
| hybrid_dbsf+rerank_parent | 0.891 | 0.975 | 0.979 | 0.981 | 0.930 | 0.942 | 4.5 / 15.4 | 1051.2 / 1211.9 | 1063.3 / 1229.0 |
| hybrid_dbsf+rerank_parent@rewrite | 0.866 | 0.964 | 0.972 | 0.974 | 0.910 | 0.926 | 10.4 / 22.4 | 1031.0 / 1166.6 | 1619.5 / 1975.6 |

Generated 2026-11-29T09:56:45+00:00 by `crag eval-retrieval`.
