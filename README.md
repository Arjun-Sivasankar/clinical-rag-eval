# clinical-rag-eval

When a system answers medical questions from research papers, **which steps really help, and how
sure can we be?** This project builds such a system in stages, measures each stage on 1,000
questions from PubMedQA, and tests whether the differences could be chance.

This approach is called **RAG** (retrieval-augmented generation). The system first searches for
the abstracts that could answer a question, and then a language model answers using those. If the
search misses the right abstract, the model has to answer without it. So this project looks at
the search on its own first, and then at the answers.

It compares BM25, dense search, Qdrant hybrid search, hybrid search with cross-encoder reranking,
and query rewriting. It reports retrieval metrics, paired significance tests, the latency of each
stage and the quality of the answers. The search results come from two machines: a laptop with
an RTX 5060 and a Mac mini with an M4. Each table covers only one of them. The answers come from
the Mac mini, and for comparison from a hosted model through an API.

**Results page:** https://arjun-sivasankar.github.io/clinical-rag-eval/ (charts and tables,
rebuilt from `results/` on every change).

**Status:** retrieval (M1), reranking (M2), the model server, the query-rewriting comparison, the
answers to all 1,000 questions and the API in Docker are done. So are the RAGAS scores, for 30
questions per pipeline. The LLM judge has been checked against the experts' labels: the small
local model isn't good enough to use, and GLM-5.3 through the OpenCode Go API agrees with the
experts on about four questions in five, as does the far cheaper GLM-5.3 Flash. Flash also
scored the RAGAS answers a second time, and agrees poorly with the 4B evaluator. DeepSeek V4.1
Flash through the same API answers the 1,000 questions from the same abstracts far better than
the local model, and with it only BM25 gives clearly worse answers than hybrid + reranking (see
[Answer quality](#answer-quality-m3)). A recorded Langfuse trace comes next. The demo
(`space/`) works locally, but isn't published. See the
[milestones](https://github.com/Arjun-Sivasankar/clinical-rag-eval/milestones).

**On this page:** [How it works](#how-it-works) · [One question](#one-question-in-each-pipeline) ·
[How it's measured](#how-its-measured) · [Search results](#search-results) ·
[Answer results](#answer-quality-m3) · [Words used here](#words-used-here) ·
[Technical details](#technical-details) · [Run it yourself](#reproduce) · [Layout](#layout)

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/how-it-works-dark.svg">
  <img alt="Prepare once: PubMedQA abstracts are split into chunks, and Qdrant stores each chunk as words and as meaning. Each question, which can first be rewritten, then goes through hybrid search, the MedCPT reranker and a language model. The search and reranking get search scores. The model's answers are compared with the experts' labels and get RAGAS scores." src="docs/figures/how-it-works-light.svg">
</picture>

1. **Prepare once.** Each abstract is split into its sections, such as background, methods and
   results. Long sections are split further. These pieces are called chunks. Qdrant, a search
   database, stores each chunk in two ways: as **words** (BM25, which finds matching terms) and as
   **meaning** (a dense vector, which can find similar text in different words).
2. **Search.** Hybrid search uses both ways and combines the two lists. They can make different
   mistakes, so each can find abstracts that the other misses. RRF and DBSF are two ways to
   combine them: RRF uses the ranks, and DBSF uses the scores, adjusted to a similar scale.
3. **Rerank.** Search is fast because it compares vectors that were worked out earlier. A
   **cross-encoder** reads the question and an abstract together. That can be more accurate, but
   it's slower, so it only checks the best results from the search. MedCPT is a cross-encoder
   trained on PubMed searches.
4. **Answer.** Qwen3-1.7B gets the question and the top three abstracts. It answers yes, no or
   maybe, and explains why. It's also asked to cite the abstracts.
5. **Optional: rewrite the question first.** A model turns the question into a short keyword
   search. This is a common idea, but here it made the search worse.

**Why these questions?** In PubMedQA, each of the 1,000 questions has a yes, no or maybe label
from experts, and comes from one article. Of the 62,249 abstracts, exactly one **counts as right**:
the one from the question's own article. This README calls it the "right abstract". That makes the
search easy to score, but other abstracts may be relevant too, and they still count as wrong. So a
lower rank doesn't always mean a worse search. The other limits are in the [caveats](#caveats).

## One question in each pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/one-question-dark.svg">
  <img alt="Where the right abstract ranked for one real question. It isn't first with BM25, dense or hybrid search, but it's first with reranking, with or without query rewriting. The model's answer matches the experts' label, and it cites all the abstracts it got, including the right one. The note says how many of all the answers are right." src="docs/figures/one-question-light.svg">
</picture>

Each row is a pipeline, and the blue square shows where the right abstract ranked. Only the top
three abstracts go to the model, so with BM25 or hybrid search alone, it wouldn't have seen the
right one. Dense search put it third, and reranking moved it to the top.

This example was chosen because reranking helps **and** the answer is right, so it isn't typical.
Most of the model's answers are wrong (see the [answer results](#answer-quality-m3)), and for some
questions, reranking makes the result worse. Here, the model cites every abstract it got, so citing
the right one doesn't show that it used it. Only all the questions together show what helps.

## How it's measured

### Search

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rank-scores-dark.svg">
  <img alt="A table of what one question scores when its right abstract is at rank 1, 2, 5, 10 or 11. Recall at k is 1 if the rank is k or better, and 0 otherwise. MRR and nDCG fall step by step as the rank gets worse, and nDCG falls more slowly. All scores are 0 at rank 11." src="docs/figures/rank-scores-light.svg">
</picture>

- **Recall@1** is the main score: how often the right abstract is first. Recall@5 and Recall@10
  show how often it's anywhere in the top 5 or 10.
- **MRR@10** and **nDCG@10** also show how high it ranked, so rank 2 scores more than rank 9.
- **Latency:** p50 is the median time, and 95% of questions took no longer than the p95 time.

### Is a difference real, or could it be chance?

Even with 1,000 questions, two pipelines can score differently by chance. Both pipelines get the
same questions, so they're compared question by question:

- **A 95% interval** from a paired bootstrap. It picks 1,000 questions at random many times, with
  repeats, and works out the difference each time. The interval covers the middle 95% of those
  differences. A wide interval means the result is less certain.
- **An exact McNemar test** on Recall@1. It only looks at questions where one pipeline has the
  right abstract first and the other doesn't. The more one-sided these are, the smaller the
  p-value. A small p-value means chance alone would rarely give a split that's at least this
  one-sided.
- **The Holm adjustment.** With many comparisons, some can look clear just by chance. Holm raises
  the p-values to allow for that. In the graph of Recall@1 differences, a difference is
  **clear** if its adjusted p-value is below 0.05.

A difference that isn't clear could still be real. These questions just don't show it clearly.

### Answers

- **Accuracy** is the share of answers with the same label as the experts'. **Macro-F1** works out
  a score for each of yes, no and maybe, and then averages the three, so each one counts equally.
  Both are compared with always saying "yes", the most common label. A useful system should beat
  that.
- **RAGAS** uses another language model, the evaluator, to score the text of each answer:
  - **Faithfulness:** how much of the answer is supported by the abstracts the model got.
  - **Context recall:** how much of the article's own conclusion (the reference answer) is
    supported by those abstracts.
  - **Answer correctness:** how close the answer is to that conclusion, both in its statements and
    its overall meaning.

  The evaluator can make mistakes too, and it hasn't been checked against experts. So these
  scores are weaker evidence than the labels.

## Search results

These results cover 1,000 PubMedQA questions and 62,249 abstracts. `python -m clinical_rag.figures`
draws the graphs and writes the points and the table under them, all from the saved results. Before
it writes anything, it works out the scores again from the saved rows, and the comparisons,
intervals and p-values too. It stops if anything is different. The search latencies can't be
checked this way, because the time for each question isn't saved. `python -m clinical_rag.verify`
runs only these checks. The tests run them too, and fail if a figure or its text is out of date.

<!-- retrieval-figures:start -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/quality-speed-laptop-dark.svg">
  <img alt="Quality and speed on NVIDIA GeForce RTX 5060 Laptop GPU (8.0 GB), Windows-11-10.0.26200-SP0; device cuda, fp16: highest Recall@1: Hybrid DBSF + MedCPT cross-encoder, abstracts, 0.892, at 182 ms p95. Baseline: BM25 (Qdrant sparse, IDF), 0.793, at 30 ms p95" src="docs/figures/quality-speed-laptop-light.svg">
</picture>

- **NVIDIA GeForce RTX 5060 Laptop GPU (8.0 GB), Windows-11-10.0.26200-SP0; device cuda, fp16:** highest Recall@1: Hybrid DBSF + MedCPT cross-encoder, abstracts, 0.892, at 182 ms p95. Baseline: BM25 (Qdrant sparse, IDF), 0.793, at 30 ms p95.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/quality-speed-mac-dark.svg">
  <img alt="Quality and speed on Apple M4 (16 GB), macOS-26.3.1-arm64-arm-64bit; device mps, fp32: highest Recall@1: Hybrid DBSF + MedCPT cross-encoder, abstracts, 0.891, at 1229 ms p95. Baseline: BM25 (Qdrant sparse, IDF), 0.793, at 16 ms p95" src="docs/figures/quality-speed-mac-light.svg">
</picture>

- **Apple M4 (16 GB), macOS-26.3.1-arm64-arm-64bit; device mps, fp32:** highest Recall@1: Hybrid DBSF + MedCPT cross-encoder, abstracts, 0.891, at 1229 ms p95. Baseline: BM25 (Qdrant sparse, IDF), 0.793, at 16 ms p95.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/not-first-dark.svg">
  <img alt="How often the right abstract isn&#x27;t first, out of 1,000 questions on Apple M4 (16 GB), macOS-26.3.1-arm64-arm-64bit; device mps, fp32. BM25: 207; Dense: 177; Hybrid DBSF: 158; Hybrid + MedCPT reranking: 109; Hybrid + reranking + query rewriting: 134" src="docs/figures/not-first-light.svg">
</picture>

| Pipeline (Mac) | First | Rank 2-5 | Rank 6-10 | Below rank 10, or not found |
|---|---|---|---|---|
| BM25 | 793 | 115 | 26 | 66 |
| Dense | 823 | 126 | 16 | 35 |
| Hybrid DBSF | 842 | 115 | 13 | 30 |
| Hybrid + MedCPT reranking | 891 | 84 | 4 | 21 |
| Hybrid + reranking + query rewriting | 866 | 98 | 8 | 28 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/differences-dark.svg">
  <img alt="Recall@1 differences with 95% intervals. 6 of 13 are clear. In points: Hybrid RRF vs BM25: +3.6; Hybrid DBSF vs BM25: +5.0; Hybrid DBSF + MedCPT (chunks) vs Hybrid DBSF: +2.9; Hybrid DBSF + MedCPT (abstracts) vs Hybrid DBSF: +4.9; Hybrid DBSF + bge-reranker-base (chunks) vs Hybrid DBSF: -18.3; Hybrid DBSF + MedCPT (abstracts): rewriting vs none: -2.5" src="docs/figures/differences-light.svg">
</picture>

- **6 of the 13 differences are clear** (Holm-adjusted p below 0.05). The graph shows every comparison that's part of a Holm adjustment. In points of Recall@1:
  - Hybrid RRF vs BM25: +3.6
  - Hybrid DBSF vs BM25: +5.0
  - Hybrid DBSF + MedCPT (chunks) vs Hybrid DBSF: +2.9
  - Hybrid DBSF + MedCPT (abstracts) vs Hybrid DBSF: +4.9
  - Hybrid DBSF + bge-reranker-base (chunks) vs Hybrid DBSF: -18.3
  - Hybrid DBSF + MedCPT (abstracts): rewriting vs none: -2.5
- **The rest aren't clear:** they could be chance. That doesn't prove there's no difference.
<!-- retrieval-figures:end -->

### Full tables

<details>
<summary>Show the tables</summary>

<!-- results:start -->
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
<!-- results:end -->

</details>

Generated by `python -m clinical_rag.report` from `results/m1_retrieval.json`,
`results/m2_rerank_*.json` and `results/m3_retrieval_mac.json`; per-query rankings are in
`results/runs/`. Each table is from one machine, device and precision, so don't compare latencies
between tables. Both machines ran Qdrant 1.20.0 in Docker, next to the evaluation. Latency is one
query at a time (batch size 1), with the systems of one results file interleaved query by query;
end-to-end = query encoding + Qdrant search + reranking (+ rewriting, in the Mac table's last
row).

**Headline:** hybrid search + MedCPT reranking of parent abstracts raises Recall@1 from 0.793
(BM25) and 0.843 (hybrid) to 0.892, at 182 ms p95 end to end on a laptop GPU.

### What the numbers say

[How it's measured](#how-its-measured) explains the tests. The paired bootstrap intervals (CI) and
exact McNemar tests on the per-query runs are in `results/m1_significance_*.json` and
`results/m2_significance_*.json`. "Holm" is the McNemar p-value, adjusted for the comparisons of
its family (`results/m*_significance_holm.json`).

- **Hybrid clearly beats BM25:** hybrid DBSF +5.0 points of Recall@1 (CI [+3.0, +7.0], Holm
  p = 6e-6), hybrid RRF +3.6 (Holm p = 7e-4).
- **The smaller steps are suggestive, not conclusive.** Dense vs BM25 +2.9 (CI [+0.5, +5.3],
  p = 0.021, Holm 0.086); hybrid DBSF vs dense +2.1 (CI [+0.3, +3.8], p = 0.029, Holm 0.088);
  DBSF vs RRF +1.4 (CI [+0.1, +2.8] but p = 0.054, Holm 0.11; mixed evidence). Hybrid RRF vs
  dense shows no clear difference (+0.7, Holm p = 0.50).
- **A domain reranker helps most.** MedCPT on parent abstracts adds +4.9 points of Recall@1
  over hybrid DBSF (CI [+3.0, +6.8], Holm p = 4e-6) and +3.0 points of nDCG@10. MiniLM-L6 on
  abstracts adds +2.1 (p = 0.04, Holm 0.12: not conclusive); bge-reranker-base on abstracts
  isn't clearly different from the hybrid base (-1.2, p = 0.33).
- **Rerank whole abstracts, not chunks.** For every reranker, scoring the parent abstract beats
  scoring chunks on their own (Recall@1 +2.0 for MedCPT, p = 0.021; +3.2 for MiniLM, p = 2e-4;
  +17.1 for bge-reranker-base, p = 3e-31; `results/m2_significance_parent_vs_chunks.json`).
  These three p-values aren't adjusted, and these tests aren't in the graph. If Holm is applied
  to just these three, they all stay below 0.05. If it's applied to all nine reranking tests
  together, MedCPT's p becomes 0.082, so its gain from whole abstracts is less certain.
  Chunk-level bge-reranker-base drops Recall@1 to 0.660: it ranks short, context-free sections
  (for example a section reading only "Palliative care clinic.") above the gold abstract.
- **BM25 needs the right length normalisation.** fastembed's `Qdrant/bm25` assumes an average
  document of 256 tokens; chunks here average 42.4. With the corpus mean, BM25 Recall@1 rose
  from 0.782 to 0.793 (#17).

- **Query rewriting makes it worse.** Letting Qwen3-1.7B turn each question into a keyword query
  first, before hybrid search and MedCPT reranking, lowers Recall@1 from 0.891 to 0.866: -2.5
  points (CI [-3.9, -1.1], p = 8e-4; `results/m3_significance_rewrite.json`). This is the only
  comparison in its family (`results/m3_significance_holm.json`), so Holm doesn't change its p.
  The rewriting itself takes 0.59 s (median) on the Mac. PubMedQA's questions come from article
  titles, so a shorter query can lose the words that match; that explanation isn't tested. Some
  queries are also odd: 8 of the 1,000 have no spaces. The prompt wasn't changed after seeing
  these scores.
- **The first rewriting run had a bug (#38).** 11 of its 1,000 queries ran on into unrelated text,
  because the MLX model was missing a stop token. That run scored 0.868, and the run after the
  fix 0.866, so the drop remains after the fix. Another 133 queries changed between the two runs
  (see the caveats), so the difference between these scores doesn't show the effect of the bug.
  Both runs are kept; the first is in `results/before_stop_fix/`.

### Caveats

- Only the abstract from the question's own article counts as right. Nobody checked whether other
  abstracts also answer the question. For the example question above, the abstract that dense
  search ranks first (PMID 24374891) is also about leaks after sleeve gastrectomy, but it counts as
  wrong.
- PubMedQA questions are derived from article titles, and the contexts are the same articles'
  abstracts without their conclusions, so lexical overlap is high and BM25 is a strong baseline.
- MedCPT was trained on PubMed search logs, so it may have seen these articles in training; the
  gain is real on this benchmark but may be smaller on unseen clinical text.
- There is no separate dev set: all variants were run on the same 1,000 questions and **all** are
  reported. The one choice made from these results is hybrid DBSF as the base for reranking.
- Re-running the same system changes about 1 of 1,000 rankings (approximate HNSW search, fp16),
  and rebuilding the index can move dense results by a few queries.
- The model server's replies can depend on what it handled earlier, even at temperature 0, so
  start a fresh server for each run. **The published rewriting run didn't:** its server had
  already handled other prompts, so the commands below may not reproduce its row exactly. 133 of
  its queries differ from the first run, not counting the 11 that had run on. On a fresh server,
  the first 100 questions gave the same queries as the first run, with or without the stop
  string (compared on the 96 that hadn't run on). MLX-LM's reuse of cached prompts is a likely
  cause, but that isn't proven. The evidence is in `results/m3_rewrite_repeatability.json`.
- On the Mac, the rewriting ran on its own, before the retrieval. A 16 GB Mac swaps heavily if
  the model server and Qdrant run together. So the rewriting time is added to the end-to-end
  latency of the Mac table's last row, not measured as part of it. That model ran in bf16, not
  the fp32 of the encoder and reranker.
- On the Mac, dense search alone is slower than hybrid search (17 ms against 12 ms end to end,
  median), although hybrid does more work. The cause isn't known, so don't read much into
  differences of a few milliseconds in that table.
- Latency is measured on shared computers, with other apps open. Systems in one results file
  are measured in turns, query by query. On the laptop, latencies from different files can
  differ by 10-20 ms.

## Answer quality (M3)

<!-- answer-figures:start -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/answers-dark.svg">
  <img alt="The model&#x27;s answers against the experts&#x27; labels: accuracy 0.400, against 0.552 for always saying &quot;yes&quot;. Macro-F1 0.350, against 0.237. The model says maybe 470 times, and the experts 110 times. Both agree on maybe 49 times" src="docs/figures/answers-light.svg">
</picture>

- **Answers to all 1,000 questions:** accuracy 0.400, against 0.552 for always saying "yes". Macro-F1 0.350, against 0.237. The model says maybe 470 times, and the experts 110 times. Both agree on maybe 49 times.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/ragas-dark.svg">
  <img alt="RAGAS differences from hybrid search with reranking. 10 of the 12 intervals include 0 for all 10 random seeds (30 questions). That doesn&#x27;t rule out a difference: with so few questions, small ones can&#x27;t be shown. Hybrid + reranking + query rewriting, faithfulness: -0.104 (95% interval -0.21 to -0.01); Dense, answer correctness: +0.055 (95% interval -0.0002 to +0.11). It misses 0 for 5 of 10 random seeds" src="docs/figures/ragas-light.svg">
</picture>

- **RAGAS differences from hybrid search + reranking:** 10 of the 12 intervals include 0 for all 10 random seeds (30 questions). That doesn't rule out a difference: with so few questions, small ones can't be shown.
- **Misses 0 for every seed:** Hybrid + reranking + query rewriting, faithfulness: -0.104 (95% interval -0.21 to -0.01).
- **Depends on the random seed:** Dense, answer correctness: +0.055 (95% interval -0.0002 to +0.11). It misses 0 for 5 of 10 random seeds.
- The intervals aren't adjusted for making 12 comparisons, so missing 0 isn't proof of a difference either.
<!-- answer-figures:end -->

<details>
<summary>Show the answer tables</summary>

<!-- answers:start -->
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
<!-- answers:end -->

</details>

- **The answers are less accurate than always saying "yes".** Qwen3-1.7B's accuracy is 0.400, and
  always saying "yes" scores 0.552. Its macro-F1, which weighs the three labels equally, is
  higher: 0.350 against 0.237.
- **Missing abstracts alone don't explain it.** The right abstract is among the three in the
  prompt for 969 of the 1,000 questions. Even if the other 31 became correct and nothing else
  changed, the accuracy would be at most 0.431. Whether the other abstracts in the prompt
  distract the model isn't tested.
- The model says "maybe" for 470 questions, but only 110 have that expert label. 421 of the 470
  have the label yes or no.
- 34 answers have no usable label and count as wrong. 8 answers reached the 256-token limit, but
  all of them still have a label.
- The prompt and the settings weren't changed after seeing these scores. No questions were held
  out here to tune them on. Why the model says "maybe" so often isn't tested either.
- Per-question answers and settings are in `results/m3_generate_rerank.*`. Only the generation
  is timed there. The search and reranking times are in `results/m3_retrieval_mac.json`.
- **A hosted model answers much better from the same abstracts.** DeepSeek V4.1 Flash
  through the OpenCode Go API (reasoning on, replies of up to 2,048 tokens) gets accuracy 0.623
  and macro-F1 0.573 on the same 1,000 questions, against 0.400 and 0.350 for Qwen3-1.7B. It also
  beats always saying "yes" (0.552). The difference is far too large to be chance (exact McNemar
  p = 2e-32). With the same abstracts, another model scores 22 points higher, so the search isn't
  what holds Qwen3-1.7B back. DeepSeek still says "maybe" 350 times, and the experts said yes or no for 291
  of those. It cites the right abstract in 951 answers, against 591 for Qwen3-1.7B.
- Three things change together, so the run doesn't say which one matters: the model, its
  reasoning, and the reply limit. No hosted reply was cut off (the longest used 1,769 tokens).
  PubMedQA has been public since 2019, so a large hosted model may have seen these questions or
  their abstracts in training; that can't be checked here. It's one run of a hosted model whose
  hardware and precision aren't known, so its times aren't compared with the Mac's. The prompt
  wasn't changed. Per-question answers are in `results/m3_generate_rerank_deepseek-v4.1-flash.*`,
  and the comparison in `results/m3_significance_answers.json`.
- **With the hosted model, only BM25 gives clearly worse answers.** DeepSeek V4.1 Flash answered
  the 1,000 questions once for each pipeline, from that pipeline's own top 3 abstracts. BM25 is
  4.0 points below hybrid + reranking (95% interval -6.5 to -1.5; McNemar p = 0.010 after the
  Holm adjustment). Dense search, hybrid search and query rewriting are all within about a point
  of it, and none of those differences can be told apart from chance (Holm p = 1.000). That
  isn't proof that they are equal: with one run each, the intervals still allow differences of
  about 2 to 3 points either way. BM25 wasn't compared with dense or hybrid search. From BM25 to
  hybrid + reranking, Recall@1 rises from 0.793 to 0.891 and the right abstract is in the prompt
  for 969 questions instead of 882. Even where the accuracy is the same (dense search and hybrid
  + reranking, both 0.623), one run is right and the other wrong on 130 questions, 65 each way,
  and their labels differ on 149. The same pipeline wasn't run twice, so how much the hosted
  model's answers vary from run to run isn't known. Some runs overlapped, and two were continued
  after the API's rate limit stopped them, so no times are reported. The
  rewriting row searched with Qwen3-1.7B's rewritten queries; DeepSeek's own rewrites haven't
  been searched yet. The answers are in `results/m3_generate_<pipeline>_deepseek-v4.1-flash.*`,
  and the comparisons in `results/m3_significance_answers_pipelines.json`.
- **The RAGAS scores don't show a clear difference between hybrid + reranking and the other
  pipelines.** The other four were each compared with it on the same 30 questions, with a paired
  percentile bootstrap on each of the three scores. They weren't compared with each other. Of the
  12 intervals, 10 include zero for all ten random seeds that were checked. That doesn't rule
  out a difference: 30 questions are too few to show small ones. Query rewriting's faithfulness is 0.104 lower (95% CI -0.21
  to -0.01). Dense search's answer correctness is 0.055 higher (0.00 to 0.11), but the lower end
  is so close to zero that it depends on the random seed: the interval excluded zero for 5 of 10
  seeds (`results/m3_ragas_bootstrap_seeds.json`). The intervals aren't adjusted for making 12
  comparisons, so this isn't enough to name a winner. Better retrieval scores (over all 1,000 questions) didn't
  clearly mean better RAGAS scores (over 30). All 12 are in `results/m3_ragas_significance.json`.
- **The local 4B judge isn't good enough; GLM-5.3 (hosted, reasoning on) is much closer to the
  experts.** Both judges got the same prompt: `src/clinical_rag/prompts.py` hasn't changed since
  29 Nov, before either run. The local Qwen3-4B (4-bit, thinking off, replies of up to 32 tokens)
  answers "maybe" for most questions, so on accuracy it agrees with the experts far less often
  than always saying "yes" would. GLM-5.3 through the OpenCode Go API (reasoning on, up to 2,048
  tokens) says "maybe" far less often, and agrees with the experts on about four questions in five.
  So the prompt alone doesn't cause the "maybe" habit: the model, its reasoning, or both do, and
  these runs don't separate them. GLM-5.3 still disagrees on about one question in five, most
  often by saying "maybe" where the experts said "yes", and it gets only about half of the
  experts' "maybe" questions. It's one run of a hosted model whose hardware and precision aren't
  known. The prompt wasn't changed after either result, because there are no held-out questions to
  tune it on. The pipeline's answers are still scored by reading their `Answer:` line, not by a
  judge. Other judges that could run on the Mac, such as Qwen3-4B with thinking on or the 8B model
  in `notebooks/`, haven't been tried.
- **GLM-5.3 Flash judges about as well as GLM-5.3, for about a twelfth of the plan's allowance.**
  With the same prompt and reply limit, it agrees with the experts on 0.792 of the questions (kappa 0.647),
  against 0.790 (0.651) for GLM-5.3, and every reply had a label. It reports about 2 reasoning
  tokens per call, against 197, so it hardly reasons at all, and its median reply took about 1 s
  instead of 6 s. Its 1,000 calls used $0.03 of the plan's allowance, against $0.33. With one run
  each, the 2-question difference in accuracy says nothing about which is better. GLM-5.3 was
  tried as a RAGAS evaluator first, but it reasoned so long that, on 3 test answers, 6 of 9 replies
  were cut off at 4,096 tokens and 3 of 9 at 8,192. So Flash is the second RAGAS evaluator below.
- The RAGAS evaluator is a 4B model, quantized to 4 bits, that hasn't been checked against
  experts. The same model, used as the yes/no/maybe judge, agreed poorly with the experts (see
  above), so treat the RAGAS scores with extra care. The scores depend on it and on the RAGAS version, so compare them only within this
  table. The number of questions (30) came from a timing sample (`results/m3_ragas_timing.json`),
  not from the scores. They're the first 30 in dataset order. Per-answer scores are in `results/m3_ragas_*.jsonl`.
- **A second RAGAS evaluator gives at most a hint: both score query rewriting's faithfulness
  lowest.** GLM-5.3 Flash scored the same 150 answers (30 per pipeline). It puts rewriting's
  faithfulness 0.142 below hybrid + reranking (95% interval -0.26 to -0.02), and the 4B evaluator
  0.104 below (-0.21 to -0.01). Both intervals only just miss zero, and with a correction for the
  12 comparisons in each table, neither would. Flash also scores rewriting's answer correctness
  0.081 lower (-0.13 to -0.03), where the 4B evaluator sees no difference (+0.005, -0.03 to
  +0.04); that one stays below zero with the correction (-0.16 to -0.02), but only under one
  evaluator. The other ten intervals include zero. Answer by answer, the two evaluators agree
  poorly (Pearson r 0.21 to 0.31), and Flash's context recall and answer correctness are lower for
  every pipeline. So these scores depend a lot on the evaluator: compare rows within one
  evaluator's table, not across them. Flash was checked against the experts as a yes/no/maybe
  judge, not on RAGAS's own steps, and 30 questions can't show small differences. The scores are
  in `results/m3_ragas_*_glm-5.3-flash.*`, and the comparisons in
  `results/m3_ragas_significance_glm-5.3-flash.json`. Its 900 saved calls used $0.31 of the plan's
  allowance; test runs used about $0.13 more.

## Words used here

| Word | Meaning |
|---|---|
| **RAG** | Retrieval-augmented generation: search for relevant text first, then have a language model answer using it. |
| **Corpus, abstract, chunk** | The corpus is all the abstracts that are searched. A chunk is one piece of an abstract. |
| **Gold abstract, right abstract** | The one abstract that counts as right for a question: the one from its own article. Other abstracts may be relevant too. |
| **PMID** | The number that identifies an article in PubMed. |
| **BM25** | Keyword search. Rare words that match count more, and long texts don't win just by being long. |
| **Dense vector, embedding** | A list of numbers that stands for a text's meaning. Similar texts get similar numbers. |
| **Qdrant** | The database that stores the vectors and searches them. |
| **Hybrid search, RRF, DBSF** | BM25 and dense search together. RRF combines the two lists by rank, and DBSF by score. |
| **Cross-encoder, reranker** | A model that reads the question with each result and puts the results in a new order. |
| **Query rewriting** | Turning the question into a different search query before searching. |
| **Ablation** | Adding or removing one part at a time, to see what it changes. |
| **Point** | One percentage point: from 0.80 to 0.81 is one point. |
| **fp16, fp32, bf16, 4-bit** | How precisely a model's numbers are stored. Lower precision needs less memory, but can change the results a little. |
| **CUDA, MPS, MLX** | How models use the GPU: CUDA on NVIDIA. On Apple computers, PyTorch uses MPS, and MLX is Apple's own library. |

## Technical details

- **Data:** the 1,000 expert-labelled PubMedQA questions (`pqa_labeled`) are the queries, each
  with one gold abstract. The corpus pools the abstracts of `pqa_labeled` + `pqa_unlabeled`
  (62,249 abstracts), so every question has ~62k distractors.
- **Hierarchical chunking:** one chunk per labelled abstract section (BACKGROUND, METHODS,
  RESULTS, ...), long sections split into windows of whole sentences (max 200 words):
  207,664 chunks, 60 words on average. Scoring is per abstract (best chunk per PMID).
- **Qdrant:** one collection, a named dense vector (`BAAI/bge-small-en-v1.5`, 384-d, cosine) and a
  named sparse vector (fastembed `Qdrant/bm25`, length-normalised by the corpus mean, IDF applied
  by Qdrant) per chunk. Hybrid search is one `query_points` call with two prefetches (top 100
  each) fused by RRF or DBSF.
- **Reranking:** a cross-encoder scores (question, passage) pairs in one batched pass, either
  the top 50 chunks (`+rerank`) or the top 20 distinct parent abstracts (`+rerank_parent`).
- **Indexing cost** (`results/m1_corpus_and_indexing.json`): dense embedding of 207,664 chunks
  137 s on the RTX 5060, BM25 encoding 22 s on CPU, upload to Qdrant 93 s.

## Reproduce

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, an NVIDIA GPU with CUDA 12.8+
drivers (CPU works, slower). From the repo root:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
docker compose up -d qdrant

python -m clinical_rag.cli prepare          # download PubMedQA, chunk -> data/
python -m clinical_rag.cli index            # embed + load Qdrant
python -m clinical_rag.cli eval-retrieval   # M1 -> results/m1_retrieval.{json,md}
python -m clinical_rag.cli eval-retrieval --reranker ncbi/MedCPT-Cross-Encoder \
  --systems hybrid_dbsf,hybrid_dbsf+rerank,hybrid_dbsf+rerank_parent \
  --name m2_rerank_MedCPT-Cross-Encoder     # M2; same for the other two rerankers
python -m clinical_rag.significance results/runs/m1_retrieval_bm25.jsonl \
  results/runs/m1_retrieval_dense.jsonl     # paired tests: base run, then compared runs
python -m clinical_rag.significance holm results/m2_significance_vs_hybrid_dbsf.json  # Holm
python -m clinical_rag.report               # results table -> results/summary.md and README
python -m clinical_rag.figures              # graphs and findings -> docs/figures/ and README
```

Or `make eval` (Git Bash or Linux/macOS). Use `.venv/bin/python` on Linux/macOS. Settings come
from environment variables (`QDRANT_URL`, `CRAG_DENSE_MODEL`, `CRAG_DEVICE`, ...; see
`src/clinical_rag/config.py`). Tests run without downloads or a GPU (in-memory Qdrant, fake
encoders): `python -m pytest -m "not slow and not server"`.

### Mac results (M3)

The Mac table (M3) runs in stages, so the model server and Qdrant never run together:

```bash
make serve-mlx                              # in another terminal; restart it before each run
python -m clinical_rag.cli rewrite --base-url http://127.0.0.1:8081/v1 \
  --model mlx-community/Qwen3-1.7B-bf16 --model-revision 9cd6692855d3e06772228e9a962b2606359b2d24 \
  --backend "mlx-lm 0.32.2, mlx 0.32.5" --generator-hardware "Mac mini M4 16 GB, MLX bf16" \
  --name m3_rewrites_qwen3-1.7b-bf16
# or rewrite through the OpenCode Go API (key in CRAG_LLM_API_KEY, never saved; a cap is required)
python -m clinical_rag.cli rewrite --provider opencode-go --model <model> --max-tokens 1024 \
  --max-allowance 0.50 --name m3_rewrites_<model>
# stop the model server, then start Qdrant; on Apple silicon, CRAG_DEVICE=mps uses the GPU (fp32)
CRAG_DEVICE=mps python -m clinical_rag.cli eval-retrieval --reranker ncbi/MedCPT-Cross-Encoder \
  --systems "bm25,dense,hybrid_dbsf,hybrid_dbsf+rerank_parent,hybrid_dbsf+rerank_parent@rewrite" \
  --rewrites m3_rewrites_qwen3-1.7b-bf16 --name m3_retrieval_mac
R=results/runs/m3_retrieval_mac_hybrid_dbsf+rerank_parent
python -m clinical_rag.significance $R.jsonl "$R@rewrite.jsonl" \
  --out results/m3_significance_rewrite.json
python -m clinical_rag.significance holm results/m3_significance_rewrite.json \
  --out results/m3_significance_holm.json
python -m clinical_rag.report
python -m clinical_rag.figures
```

The published rewriting row may not reproduce exactly; see the caveats. The answers and RAGAS
scores only need the model server. Start a fresh one for each command. For the BM25 row:

```bash
# terminal 1
make serve-mlx
# terminal 2
python -m clinical_rag.cli generate --base-url http://127.0.0.1:8081/v1 \
  --model mlx-community/Qwen3-1.7B-bf16 --model-revision 9cd6692855d3e06772228e9a962b2606359b2d24 \
  --backend "mlx-lm 0.32.2, mlx 0.32.5" --generator-hardware "Mac mini M4 16 GB, MLX bf16" \
  --retrieval-run m3_retrieval_mac --system bm25 --limit-queries 30 --name m3_generate_bm25
```

The answers can also come from a hosted model through the OpenCode Go API, with no local server.
It works like the hosted judge check below: the key stays in `CRAG_LLM_API_KEY`, each row saves
the call's tokens and cost, and `--max-allowance` is required. A hosted run gets the same answer
prompt, makes no unsaved warm-up call, and can't rewrite live, so use a saved `@rewrite` system.
`--max-tokens` counts the model's reasoning too, so give a reasoning model more room:

```bash
python -m clinical_rag.cli generate --provider opencode-go --model deepseek-v4.1-flash \
  --max-tokens 2048 --max-allowance 0.40 --retrieval-run m3_retrieval_mac \
  --system hybrid_dbsf+rerank_parent --name m3_generate_rerank_deepseek-v4.1-flash
python -m clinical_rag.significance answers results/m3_generate_rerank.jsonl \
  results/m3_generate_rerank_deepseek-v4.1-flash.jsonl --out results/m3_significance_answers.json
```

The same command with `--system bm25`, `dense`, `hybrid_dbsf` and
`hybrid_dbsf+rerank_parent@rewrite` (names `m3_generate_<bm25|dense|hybrid|rewrite>_deepseek-v4.1-flash`)
answers for every pipeline. Run them one at a time: four at once hit the API's rate limit, and a
stopped run continues when the command runs again. Then compare each with hybrid + reranking:

```bash
D=results/m3_generate; M=deepseek-v4.1-flash
python -m clinical_rag.significance answers ${D}_rerank_$M.jsonl ${D}_bm25_$M.jsonl \
  ${D}_dense_$M.jsonl ${D}_hybrid_$M.jsonl ${D}_rewrite_$M.jsonl \
  --out results/m3_significance_answers_pipelines.json
```

Then stop the server, start it again with the evaluator, and score the answers. The judge check
uses the same model. Restart the server before it:

```bash
# terminal 1
make serve-mlx MLX_MODEL=mlx-community/Qwen3-4B-4bit \
  MLX_REVISION=4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25
# terminal 2
uv pip install -e ".[eval]"
CRAG_DEVICE=mps python -m clinical_rag.cli ragas --base-url http://127.0.0.1:8081/v1 \
  --model mlx-community/Qwen3-4B-4bit --model-revision 4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25 \
  --backend "mlx-lm 0.32.2, mlx 0.32.5" --evaluator-hardware "Mac mini M4 16 GB, MLX 4-bit" \
  --workers 1 --batch 5 --generations m3_generate_bm25 --limit 30 --name m3_ragas_bm25
python -m clinical_rag.cli judge-validate --base-url http://127.0.0.1:8081/v1 \
  --model mlx-community/Qwen3-4B-4bit --model-revision 4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25 \
  --backend "mlx-lm 0.32.2, mlx 0.32.5" --judge-hardware "Mac mini M4 16 GB, MLX 4-bit" \
  --name m3_judge_validate_qwen3-4b-4bit      # start a fresh server for this too
```

The judge check can also use a hosted model through the OpenCode Go API, with no local server.
The key is read from `CRAG_LLM_API_KEY` and never written to a file. Every row saves the call's
tokens and the cost the API reports. A hosted run needs `--max-allowance`: the run stops before the
next call once it has used that many US dollars of the plan's allowance, counting rows saved
earlier. It also stops if a call's cost isn't reported or was billed outside the plan. One call can
take the total a little past the cap, and a call that times out isn't counted. To continue a
stopped run, run the command again with a higher cap. The prompt is the same one the local judge
gets, including its `/no_think`, so the runs can be compared.

```bash
read -rs CRAG_LLM_API_KEY && export CRAG_LLM_API_KEY   # paste the key; it isn't shown or saved
python -m clinical_rag.cli judge-validate --provider opencode-go \
  --model <model> --max-tokens 2048 --max-allowance 1.00 --name m3_judge_validate_<model>
```

| Row | `--system` | Answers (`--name`) | Scores (`--name`) |
|---|---|---|---|
| BM25 | `bm25` | `m3_generate_bm25` | `m3_ragas_bm25` |
| Dense | `dense` | `m3_generate_dense` | `m3_ragas_dense` |
| Hybrid | `hybrid_dbsf` | `m3_generate_hybrid` | `m3_ragas_hybrid` |
| Reranking | `hybrid_dbsf+rerank_parent` | `m3_generate_rerank` (no `--limit-queries`: all 1,000) | `m3_ragas_rerank` |
| Rewriting | `hybrid_dbsf+rerank_parent@rewrite` | `m3_generate_rewrite` | `m3_ragas_rewrite` |

Once all five are done, these commands build the comparison and the tables:

```bash
python -m clinical_rag.significance ragas results/m3_ragas_rerank.jsonl \
  results/m3_ragas_bm25.jsonl results/m3_ragas_dense.jsonl results/m3_ragas_hybrid.jsonl \
  results/m3_ragas_rewrite.jsonl --out results/m3_ragas_significance.json
python -m clinical_rag.significance seeds results/m3_ragas_rerank.jsonl \
  results/m3_ragas_bm25.jsonl results/m3_ragas_dense.jsonl results/m3_ragas_hybrid.jsonl \
  results/m3_ragas_rewrite.jsonl --out results/m3_ragas_bootstrap_seeds.json
python -m clinical_rag.report
python -m clinical_rag.figures
```

The same answers can be scored again by a hosted evaluator, with the key in `CRAG_LLM_API_KEY`
and a spending cap, as for `generate`. Each row saves its calls' tokens and cost. Run one at a
time: several runs at once hit the API's rate limit.

```bash
for p in rerank bm25 dense hybrid rewrite; do
  python -m clinical_rag.cli ragas --generations m3_generate_$p --provider opencode-go \
    --model glm-5.3-flash --max-tokens 4096 --max-allowance 0.50 --workers 2 --batch 5 \
    --limit 30 --name m3_ragas_${p}_glm-5.3-flash
done
R=results/m3_ragas; F=glm-5.3-flash
python -m clinical_rag.significance ragas ${R}_rerank_$F.jsonl ${R}_bm25_$F.jsonl \
  ${R}_dense_$F.jsonl ${R}_hybrid_$F.jsonl ${R}_rewrite_$F.jsonl \
  --out results/m3_ragas_significance_glm-5.3-flash.json
```

### Model server (Apple silicon)

The generator runs on MLX-LM, which serves an OpenAI-compatible API. Why it's used is in
[ADR 1](docs/adr/0001-mlx-lm-generator.md). MLX-LM gets its own venv:

```bash
uv venv --python 3.12 ~/.venvs/mlx-lm
uv pip install --python ~/.venvs/mlx-lm/bin/python mlx-lm==0.32.2
make serve-mlx    # http://127.0.0.1:8081/v1, this machine only; stop it with Ctrl+C
```

The first start downloads the model (about 3.5 GB) into the Hugging Face cache (`HF_HOME`).
`make serve-mlx` stops if the model's main branch is no longer revision
`9cd6692855d3e06772228e9a962b2606359b2d24`, which all the measured runs used. The server itself
runs offline and only lets its own origin read its replies. In another terminal, this
checks that the server answers:

```bash
CRAG_LLM_BASE_URL=http://127.0.0.1:8081/v1 CRAG_LLM_MODEL=mlx-community/Qwen3-1.7B-bf16 \
  python -m pytest -m server
```

On a Mac mini (M4, 16 GB; MLX, bf16), 50 prompts with three abstracts each (median 1,082 tokens),
sent one at a time after 3 warm-up requests, gave:

- time to first token: 1.04 s median, 1.23 s p95
- full answer: 5.5 s median, 6.7 s p95 (median 114 tokens; every answer ended on its own)
- prompts: 958 uncached tokens/s, up to the first answer token
- answers: 25.4 tokens/s after the first token
- server memory: 5.0 GB at its peak since it started, so including loading the model and some
  short trials (the macOS `phys_footprint`, which includes GPU memory)

The server's exact command and the result of every request are in
`results/m3_server_mlx_qwen3-1.7b-bf16.json`. The result from before the stop-token fix (#38)
is in `results/m3_server_mlx_qwen3-1.7b-bf16_before_stop_fix.json`. To measure your own server, see
`python -m clinical_rag.cli bench-server --help`.

### Tracing and versioned prompts (optional)

The API (`uvicorn clinical_rag.api:app`) can send traces to a [Langfuse](https://langfuse.com)
server on the same machine. Each `/answer` request becomes one trace, with a span for each stage:
rewriting, search, reranking and generation. The judge code also has a span. Tracing is off unless
it's set up. Evaluation runs (`crag ...`) aren't traced, and they always use the prompts in
`src/clinical_rag/prompts.py`.

```bash
uv pip install -e ".[tracing]"
make langfuse                      # random secrets in .env.langfuse, then http://127.0.0.1:3000
set -a; . ./.env.langfuse; set +a
python -m clinical_rag.cli push-prompts            # prints CRAG_PROMPT_VERSIONS=...
export CRAG_PROMPT_VERSIONS=crag-answer=1,crag-rewrite=1    # optional: use these exact versions
uvicorn clinical_rag.api:app --host 127.0.0.1 --port 8088
make langfuse-down
```

- **Only this machine:** traces hold questions and abstracts, so any other host is refused. The
  Langfuse SDK sends to Langfuse's cloud if no address is set, so the address is required.
  Proxies and redirects aren't used, and other OpenTelemetry tools in the process don't get
  these traces.
- **No default secrets:** `make langfuse-env` writes random ones, and Compose won't start without
  them. Only the web page has a port, on localhost, and Langfuse's usage telemetry is off. The
  other services are on an internal network with no way out.
- **Pinned prompts:** a pinned version that can't be fetched is an error. The local prompt is
  never used in its place. The judge only runs in evaluations, so its prompt can't be pinned.
- To open the web page, create a local user on it. Not checked yet: this Compose file hasn't been
  started. The tests check the spans with the real SDK, without a server.

### API in Docker

After `crag prepare` and `crag index`, this starts Qdrant and the API. Both have ports on this
machine only:

```bash
docker compose up -d --build        # API: http://127.0.0.1:8088, docs at /docs
for url in http://127.0.0.1:6333/readyz http://127.0.0.1:8088/health; do
  curl -sf --retry 60 --retry-delay 2 --retry-all-errors -o /dev/null $url   # wait until ready
done
curl -s http://127.0.0.1:8088/search -H 'Content-Type: application/json' \
  -d '{"question": "Does aspirin reduce the risk of preeclampsia?", "k": 3}'
docker compose down                 # keeps the index and the models in their volumes
```

- The API runs on the CPU, as a normal user, with the data folder mounted read-only
  (`CRAG_DATA_DIR`, default `./data`). It downloads its models on first use, into a volume or the
  folder in `CRAG_MODEL_CACHE`. Start both paths with `./` or `/`: Docker treats a bare name as
  a volume. On Linux, create the model folder first and make it writable for user ID 1000.
- `/answer` also needs a model server, and returns 503 without one. To use `make serve-mlx` on the
  same Mac, set `CRAG_LLM_BASE_URL=http://host.docker.internal:8081/v1`. That hasn't been tried
  yet; only the 503 has been checked. On a 16 GB Mac, the model server, Qdrant and the API
  together may cause heavy swapping.

## Layout

```
src/clinical_rag/   data.py chunking.py encoders.py index.py retrieve.py rerank.py
                    metrics.py evaluate.py significance.py report.py cli.py
                    hardware.py generate.py server_bench.py rag.py ragas_eval.py judge.py
                    final.py prompts.py tracing.py langfuse_env.py demo.py
                    api.py site.py figures.py verify.py
results/            metrics JSON + Markdown per run, significance tests, summary.md,
                    runs/*.jsonl (gold rank and top 10 per query)
docs/adr/           decisions with trade-offs
docs/figures/       the README figures, in light and dark versions, and the example question
space/              CPU demo: live search with a small index, and cached answers (not published)
tests/              pytest suite (data, chunking, metrics, retrieval, reranking, significance)
```

## Data and model licences

- PubMedQA: MIT licence ([github.com/pubmedqa/pubmedqa](https://github.com/pubmedqa/pubmedqa);
  Jin et al., EMNLP 2019), loaded from the authors' Hugging Face copy `qiaojin/PubMedQA`.
- Models (downloaded at run time, not redistributed): `BAAI/bge-small-en-v1.5` and
  `BAAI/bge-reranker-base` (MIT), `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0),
  `ncbi/MedCPT-Cross-Encoder` (see its model card), fastembed `Qdrant/bm25`,
  `mlx-community/Qwen3-1.7B-bf16` (Apache-2.0).

## Licence

MIT, see [LICENSE](LICENSE). Author: Arjun Sivasankar ([github.com/Arjun-Sivasankar](https://github.com/Arjun-Sivasankar)).
