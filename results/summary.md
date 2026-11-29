| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Rerank p50 / p95 (ms) | End-to-end p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| BM25 (Qdrant sparse, IDF) | 0.793 | 0.908 | 0.934 | 0.843 | 0.865 | - | 17 / 30 |
| Dense (bge-small-en-v1.5) | 0.822 | 0.952 | 0.968 | 0.878 | 0.900 | - | 30 / 51 |
| Hybrid, RRF fusion | 0.829 | 0.959 | 0.977 | 0.885 | 0.908 | - | 32 / 55 |
| Hybrid, DBSF fusion | 0.843 | 0.958 | 0.972 | 0.893 | 0.913 | - | 31 / 54 |
| Hybrid DBSF + bge-reranker-base, chunks | 0.660 | 0.878 | 0.939 | 0.754 | 0.798 | 153 / 220 | 195 / 264 |
| Hybrid DBSF + bge-reranker-base, abstracts | 0.831 | 0.949 | 0.971 | 0.883 | 0.905 | 109 / 150 | 149 / 199 |
| Hybrid DBSF + MiniLM-L6 (ms-marco), chunks | 0.832 | 0.939 | 0.963 | 0.880 | 0.901 | 41 / 64 | 80 / 117 |
| Hybrid DBSF + MiniLM-L6 (ms-marco), abstracts | 0.864 | 0.959 | 0.974 | 0.905 | 0.922 | 33 / 53 | 73 / 107 |
| Hybrid DBSF + MedCPT cross-encoder, chunks | 0.872 | 0.967 | 0.981 | 0.915 | 0.931 | 127 / 187 | 168 / 234 |
| Hybrid DBSF + MedCPT cross-encoder, abstracts | 0.892 | 0.975 | 0.979 | 0.930 | 0.943 | 99 / 134 | 136 / 182 |

Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (8.0 GB), Windows-11-10.0.26200-SP0; device cuda, fp16.

| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Rerank p50 / p95 (ms) | End-to-end p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| BM25 (Qdrant sparse, IDF) | 0.793 | 0.908 | 0.934 | 0.843 | 0.865 | - | 7 / 16 |
| Dense (bge-small-en-v1.5) | 0.823 | 0.949 | 0.965 | 0.878 | 0.899 | - | 17 / 32 |
| Hybrid, DBSF fusion | 0.842 | 0.957 | 0.970 | 0.892 | 0.911 | - | 12 / 29 |
| Hybrid DBSF + MedCPT cross-encoder, abstracts | 0.891 | 0.975 | 0.979 | 0.930 | 0.942 | 1051 / 1212 | 1063 / 1229 |
| Query rewriting (Qwen3-1.7B) + hybrid DBSF + MedCPT, abstracts | 0.866 | 0.964 | 0.972 | 0.910 | 0.926 | 1031 / 1167 | 1620 / 1976 |

Hardware: Apple M4 (16 GB), macOS-26.3.1-arm64-arm-64bit; device mps, fp32. Queries were rewritten by mlx-community/Qwen3-1.7B-bf16 (mlx-lm 0.32.2, mlx 0.32.5; Mac mini M4 16 GB, MLX bf16) in an earlier run. Its saved time is added to the end-to-end time, so that total wasn't measured in one go. The rewriting may not reproduce exactly (see the README's caveats).

### Answers to all questions

Pipeline: `hybrid_dbsf+rerank_parent` (ncbi/MedCPT-Cross-Encoder), top 3 abstracts. Generator: `mlx-community/Qwen3-1.7B-bf16` (mlx-lm 0.32.2, mlx 0.32.5; Mac mini M4 16 GB, MLX bf16). Retrieval was run earlier (Apple M4 (16 GB), macOS-26.3.1-arm64-arm-64bit; device mps, fp32).

| Questions | Accuracy | Macro-F1 | Accuracy / macro-F1 of always saying "yes" | Gold abstract in the context | Cites the gold abstract | No label found | Generation p50 / p95 (s) |
|---|---|---|---|---|---|---|---|
| 1,000 | 0.400 | 0.350 | 0.552 / 0.237 | 0.969 | 0.591 | 34 | 6.6 / 9.5 |
