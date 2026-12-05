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
| Query rewriting + DBSF + MedCPT, abstracts | 0.866 | 0.964 | 0.972 | 0.910 | 0.926 | 1031 / 1167 | 1620 / 1976 |

Hardware: Apple M4 (16 GB), macOS-26.3.1-arm64-arm-64bit; device mps, fp32. Queries were rewritten by mlx-community/Qwen3-1.7B-bf16 (mlx-lm 0.32.2, mlx 0.32.5; Mac mini M4 16 GB, MLX bf16) in an earlier run. Its saved time is added to the end-to-end time, so that total wasn't measured in one go. The rewriting may not reproduce exactly (see the README's caveats).

### Answers to all questions

Pipeline: `hybrid_dbsf+rerank_parent` (ncbi/MedCPT-Cross-Encoder), top 3 abstracts. Generator: `mlx-community/Qwen3-1.7B-bf16` (mlx-lm 0.32.2, mlx 0.32.5; Mac mini M4 16 GB, MLX bf16). Retrieval was run earlier (Apple M4 (16 GB), macOS-26.3.1-arm64-arm-64bit; device mps, fp32).

| Questions | Accuracy | Macro-F1 | Accuracy / macro-F1 of always saying "yes" | Gold abstract in the context | Cites the gold abstract | No label found | Generation p50 / p95 (s) |
|---|---|---|---|---|---|---|---|
| 1,000 | 0.400 | 0.350 | 0.552 / 0.237 | 0.969 | 0.591 | 34 | 6.6 / 9.5 |

### A hosted model on the same abstracts

Both models got the same 1,000 questions, the same top 3 abstracts for each (`hybrid_dbsf+rerank_parent`, from the saved search) and the same prompt.

| Generator | Where it ran | Reasoning | Reply limit | Accuracy | Macro-F1 | Says maybe | Cites the gold abstract | No label found | Generation p50 / p95 (s) |
|---|---|---|---|---|---|---|---|---|---|
| `mlx-community/Qwen3-1.7B-bf16` | Mac mini M4 16 GB, MLX bf16 | off | 256 | 0.400 | 0.350 | 470 | 0.591 | 34 | 6.6 / 9.5 |
| `deepseek-v4.1-flash` | hosted API (OpenCode Go); hardware and precision unknown | on (231 tokens per call) | 2,048 | 0.623 | 0.573 | 350 | 0.951 | 0 | 4.6 / 9.0 |

Going from the local model to `deepseek-v4.1-flash` changes accuracy by +22.3 points (95% interval +18.8 to +25.8) and macro-F1 by +0.223 (+0.190 to +0.256). The hosted model answers 299 questions correctly that the local model gets wrong, and 76 the other way round (exact McNemar p = 2e-32). Its 1,000 calls used 1,018,521 input and 303,694 output tokens (230,501 of them reasoning), as the API reported them: $0.33 at the provider's list price, and $0.20 of the plan's allowance (OpenCode Go API). Its times include the network and an unknown server, so they can't be compared with the Mac's.

### Every pipeline with the hosted model

`deepseek-v4.1-flash` (hosted API (OpenCode Go); hardware and precision unknown) answered all 1,000 questions for each pipeline, from the top 3 abstracts its search saved, with the same prompt. Recall@1 is the search's own score (Apple M4 (16 GB), macOS-26.3.1-arm64-arm-64bit; device mps, fp32). Each pipeline is compared with hybrid + reranking on the same questions: the difference in accuracy with a paired bootstrap 95% interval, and an exact McNemar test, Holm-adjusted across the 4 comparisons (the intervals aren't adjusted).

| Pipeline | Recall@1 (search) | Gold abstract in the context | Accuracy | Macro-F1 | Cites the gold abstract | No label found | Accuracy vs hybrid + reranking, points (95% interval) | McNemar p (Holm) |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.793 | 0.882 | 0.583 | 0.541 | 0.876 | 0 | -4.0 (-6.5 to -1.5) | 0.010 |
| Dense | 0.823 | 0.928 | 0.623 | 0.573 | 0.920 | 0 | +0.0 (-2.2 to +2.2) | 1.000 |
| Hybrid DBSF | 0.842 | 0.935 | 0.615 | 0.565 | 0.929 | 0 | -0.8 (-2.9 to +1.2) | 1.000 |
| Hybrid + MedCPT reranking | 0.891 | 0.969 | 0.623 | 0.573 | 0.951 | 0 | (baseline) | - |
| Hybrid + reranking + query rewriting | 0.866 | 0.949 | 0.634 | 0.573 | 0.940 | 0 | +1.1 (-1.0 to +3.2) | 1.000 |

The rewriting row searched with the queries of `m3_rewrites_qwen3-1.7b-bf16`. The 5 runs used $1.67 at the provider's list price, and $1.00 of the plan's allowance. Their times aren't shown.

### Final ablation with RAGAS

| Pipeline | Recall@5 | nDCG@10 | Faithfulness | Context recall | Answer correctness | Retrieval p95 (ms) |
|---|---|---|---|---|---|---|
| BM25 | 0.908 | 0.865 | 0.750 | 0.761 | 0.584 | 16 |
| Dense | 0.949 | 0.899 | 0.726 | 0.747 | 0.609 | 32 |
| Hybrid DBSF | 0.957 | 0.911 | 0.783 | 0.744 | 0.563 | 29 |
| Hybrid + MedCPT reranking | 0.975 | 0.942 | 0.776 | 0.789 | 0.553 | 1229 |
| Hybrid + reranking + query rewriting | 0.964 | 0.926 | 0.672 | 0.789 | 0.558 | 1976 |

Recall@5, nDCG@10 and the retrieval p95 cover 1,000 questions (Apple M4 (16 GB), macOS-26.3.1-arm64-arm-64bit; device mps, fp32). The p95 doesn't include generating the answer. For the last row, it includes the rewriting time, which was measured separately and then added.

The RAGAS scores cover the first 30 questions in dataset order, the same ones in every row. Answers come from `mlx-community/Qwen3-1.7B-bf16` (mlx-lm 0.32.2, mlx 0.32.5; Mac mini M4 16 GB, MLX bf16), with the top 3 abstracts. RAGAS 0.4.4; evaluator `mlx-community/Qwen3-4B-4bit` (mlx-lm 0.32.2, mlx 0.32.5; Mac mini M4 16 GB, MLX 4-bit); embeddings `BAAI/bge-small-en-v1.5`. The evaluator hasn't been checked against experts. Every answer could be scored on all three. With 30 questions, small differences can be chance.

### RAGAS with `glm-5.3-flash` as the evaluator

The same 30 answers per pipeline as above, scored again by `glm-5.3-flash` (hosted API (OpenCode Go); hardware and precision unknown; reply limit 4,096 tokens), with the same RAGAS 0.4.4 metrics and embeddings `BAAI/bge-small-en-v1.5`. The last three columns repeat the 4B evaluator's scores from the table above.

| Pipeline | Faithfulness | Context recall | Answer correctness | Faithfulness, 4B | Context recall, 4B | Answer correctness, 4B |
|---|---|---|---|---|---|---|
| BM25 | 0.687 | 0.600 | 0.392 | 0.750 | 0.761 | 0.584 |
| Dense | 0.699 | 0.672 | 0.406 | 0.726 | 0.747 | 0.609 |
| Hybrid DBSF | 0.728 | 0.619 | 0.416 | 0.783 | 0.744 | 0.563 |
| Hybrid + MedCPT reranking | 0.771 | 0.656 | 0.436 | 0.776 | 0.789 | 0.553 |
| Hybrid + reranking + query rewriting | 0.629 | 0.672 | 0.355 | 0.672 | 0.789 | 0.558 |

Each pipeline compared with hybrid + reranking under this evaluator: the difference and a paired bootstrap 95% interval (not adjusted for the 12 comparisons).

| Pipeline | Faithfulness | Context recall | Answer correctness |
|---|---|---|---|
| BM25 | -0.084 (-0.20 to +0.03) | -0.056 (-0.19 to +0.08) | -0.044 (-0.10 to +0.01) |
| Dense | -0.073 (-0.16 to +0.02) | +0.017 (-0.07 to +0.11) | -0.029 (-0.08 to +0.02) |
| Hybrid DBSF | -0.043 (-0.13 to +0.04) | -0.036 (-0.14 to +0.05) | -0.020 (-0.08 to +0.03) |
| Hybrid + reranking + query rewriting | -0.142 (-0.26 to -0.02) | +0.017 (-0.08 to +0.11) | -0.081 (-0.13 to -0.03) |

How closely the two evaluators agree on the same answers (Pearson correlation of their scores): faithfulness r = 0.23 (150 answers); context recall r = 0.31 (150 answers); answer correctness r = 0.21 (150 answers). As a yes/no/maybe judge, the same model agrees with the experts on 0.792 of 1,000 questions (kappa 0.647; see below). That checks it on a related task, not on RAGAS's own steps. Its 900 calls used $0.31 at the provider's list price, and $0.31 of the plan's allowance. With 30 questions, small differences can be chance.

### Checking the LLM judge against the experts

For each question, a judge read the question and the article's own conclusion, and said whether that conclusion answers yes, no or maybe. This checks the judges, not the pipeline's answers. Not every run saved its prompt's checksum, so these results alone don't show that the judges got the same prompt. Always saying "yes" would agree with the experts on 552 of 1,000 questions (0.552), with a kappa of 0.

| Judge | Where it ran | Reasoning | Reply limit (tokens) | Questions | Agrees with the experts | Cohen's kappa | Says maybe | No label found | p50 / p95 (ms) | API cost (list price) |
|---|---|---|---|---|---|---|---|---|---|---|
| `mlx-community/Qwen3-4B-4bit` | mlx-lm 0.32.2, mlx 0.32.5; Mac mini M4 16 GB, MLX 4-bit | off | 32 | 1,000 | 0.323 | 0.162 | 760 | 0 | 404 / 496 | none (local) |
| `glm-5.3` | OpenCode Go API; hosted API (OpenCode Go); hardware and precision unknown | on (197 tokens per call) | 2,048 | 1,000 | 0.790 | 0.651 | 176 | 4 | 6042 / 11989 | $1.10 |
| `glm-5.3-flash` | OpenCode Go API; hosted API (OpenCode Go); hardware and precision unknown | on (2 tokens per call) | 2,048 | 1,000 | 0.792 | 0.647 | 162 | 0 | 996 / 1695 | $0.03 |

`mlx-community/Qwen3-4B-4bit`:

| Experts' label | Judge: yes | Judge: no | Judge: maybe | No label found |
|---|---|---|---|---|
| yes | 116 | 2 | 434 | 0 |
| no | 5 | 107 | 226 | 0 |
| maybe | 7 | 3 | 100 | 0 |

`glm-5.3`:

| Experts' label | Judge: yes | Judge: no | Judge: maybe | No label found |
|---|---|---|---|---|
| yes | 437 | 20 | 94 | 1 |
| no | 9 | 299 | 28 | 2 |
| maybe | 33 | 22 | 54 | 1 |

`glm-5.3-flash`:

| Experts' label | Judge: yes | Judge: no | Judge: maybe | No label found |
|---|---|---|---|---|
| yes | 453 | 13 | 86 | 0 |
| no | 19 | 291 | 28 | 0 |
| maybe | 40 | 22 | 48 | 0 |

`mlx-community/Qwen3-4B-4bit` says maybe 760 times, and the experts 110 times. When it says yes or no (240 times), it agrees with the experts 223 times. `glm-5.3` says maybe 176 times, and the experts 110 times. When it says yes or no (820 times), it agrees with the experts 736 times. 4 replies had no label, and 4 of them used the whole limit of 2,048 tokens while still reasoning. Its 1,000 calls used 154,807 input and 201,796 output tokens (196,817 of them reasoning), as the API reported them: $1.10 at the provider's list price, and $0.33 of the plan's allowance (OpenCode Go API). `glm-5.3-flash` says maybe 162 times, and the experts 110 times. When it says yes or no (838 times), it agrees with the experts 744 times. Its 1,000 calls used 154,807 input and 6,626 output tokens (1,626 of them reasoning), as the API reported them: $0.03 at the provider's list price, and $0.03 of the plan's allowance (OpenCode Go API). Cohen's kappa is agreement beyond chance: 0 is chance, and 1 is full agreement.
