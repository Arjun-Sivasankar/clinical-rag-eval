---
title: Biomedical search demo
emoji: 🔎
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
models:
  - BAAI/bge-small-en-v1.5
  - cross-encoder/ms-marco-MiniLM-L6-v2
datasets:
  - qiaojin/PubMedQA
---

# Biomedical search demo

Live hybrid search and reranking on the CPU over 5,000 PubMedQA abstracts. They include the
right one for every benchmark question, so finding it is easier than in the benchmark. Cached
answers are labelled as cached: no language model runs here. This isn't the benchmark. Its measured results
are in [clinical-rag-eval](https://github.com/Arjun-Sivasankar/clinical-rag-eval).

For research only, not medical advice. Please don't enter personal or patient information.

Data: PubMedQA (MIT licence; Jin et al., EMNLP 2019).

## Build it locally

From the root of the repository, with the project installed, after `crag prepare`, `crag index`
and the answer run:

```bash
python -m clinical_rag.demo --out space/data
pip install gradio==6.32.0
python space/app.py      # http://127.0.0.1:7860
```

`space/data` isn't in git. `CRAG_DEMO_DATA` can point to another folder. This demo hasn't been
published.
