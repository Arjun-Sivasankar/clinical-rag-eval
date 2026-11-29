"""Gradio app for the CPU demo. Live: hybrid search and reranking. Cached: the answers."""

from __future__ import annotations

import os
from pathlib import Path

# No usage data: both are read when the libraries are imported.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr  # noqa: E402

from clinical_rag.demo import RERANKER, Demo  # noqa: E402

DEMO = Demo.load(Path(os.environ.get("CRAG_DEMO_DATA", Path(__file__).parent / "data")))
META = DEMO.meta
REPO = "https://github.com/Arjun-Sivasankar/clinical-rag-eval"

INTRO = f"""# Biomedical search demo (PubMedQA)

**Live, on the CPU:** hybrid search (BM25 + `bge-small-en-v1.5`) over {META["n_docs"]:,} abstracts,
then reranking with `{RERANKER}`.

**Cached:** answers to some PubMedQA questions, generated earlier. No language model runs here.

This isn't the benchmark. It has {META["n_docs"]:,} of the benchmark's {META["n_docs_full"]:,}
abstracts. It deliberately includes the right one for every benchmark question, so finding it is
easier. It also uses a smaller reranker.
[Measured results and code]({REPO}). **For research only, not medical advice.** Please don't
enter personal or patient information."""


with gr.Blocks(title="Biomedical search demo") as app:
    gr.Markdown(INTRO)
    box = gr.Textbox(label="Question", lines=2, max_length=1000)
    button = gr.Button("Search", variant="primary")
    gr.Examples([[q] for q in list(DEMO.examples)[:8]], inputs=box, label="Questions with answers")
    live, cached = gr.HTML(label="Abstracts"), gr.HTML(label="Cached answer")
    button.click(DEMO.answer, box, [live, cached])
    box.submit(DEMO.answer, box, [live, cached])
    # clear the old results as soon as the question changes; each result also names its question
    box.change(lambda: ("", ""), None, [live, cached], queue=False)

if __name__ == "__main__":
    # On 127.0.0.1, unless GRADIO_SERVER_NAME says otherwise (as on Spaces). Never a public link.
    app.launch(share=False)
