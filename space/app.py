"""Gradio app for the CPU demo. Live: hybrid search and reranking. Cached: the answers."""

from __future__ import annotations

import html
import os
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # read when Gradio is imported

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
abstracts, so finding the right one is easier, and it uses a smaller reranker.
[Measured results and code]({REPO}). **For research only, not medical advice.** Please don't
enter personal or patient information."""


def cached_html(question: str) -> str:
    answer = DEMO.cached(question)
    if not answer:
        return "<p>There's no cached answer for this question. No model runs here.</p>"
    a = META["answers"]
    e = html.escape
    sources = ", ".join(e(p) for p in answer["contexts"])
    return (
        "<p><b>Cached answer, not generated now.</b> Made earlier by "
        f"{e(a['model'])} ({e(a['backend'])}; {e(a['generator_hardware'])}), from abstracts "
        f"found in all {META['n_docs_full']:,} (PMIDs {sources}). These can differ from the live "
        "results.</p>"
        f"<p style='white-space:pre-wrap'>{e(answer['answer'])}</p>"
        f"<p>Expert label: <b>{e(answer['expert_label'])}</b>. The model's answer can be wrong.</p>"
    )


def run(question: str):
    try:
        abstracts, ms = DEMO.search(question or "")
    except ValueError as e:
        raise gr.Error(str(e)) from e
    parts = [
        f"<p>Live results. Search {ms['search']:.0f} ms, reranking {ms['rerank']:.0f} ms, "
        f"{ms['total']:.0f} ms in total.</p>"
    ]
    for i, a in enumerate(abstracts, 1):
        pmid = html.escape(a["pmid"])
        parts.append(
            f"<details {'open' if i == 1 else ''}><summary>{i}. "
            f"<a href='https://pubmed.ncbi.nlm.nih.gov/{pmid}/' target='_blank' "
            f"rel='noopener'>PMID {pmid}</a> (reranker score {a['score']:.2f})</summary>"
            f"<p style='white-space:pre-wrap'>{html.escape(a['text'])}</p></details>"
        )
    return "".join(parts), cached_html(question)


with gr.Blocks(title="Biomedical search demo") as app:
    gr.Markdown(INTRO)
    box = gr.Textbox(label="Question", lines=2, max_length=1000)
    button = gr.Button("Search", variant="primary")
    gr.Examples([[q] for q in list(DEMO.examples)[:8]], inputs=box, label="Questions with answers")
    live, cached = gr.HTML(label="Abstracts"), gr.HTML(label="Cached answer")
    button.click(run, box, [live, cached])
    box.submit(run, box, [live, cached])

if __name__ == "__main__":
    app.launch()  # on 127.0.0.1, unless GRADIO_SERVER_NAME says otherwise (as on Spaces)
