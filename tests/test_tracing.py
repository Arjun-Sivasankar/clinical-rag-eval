"""Langfuse tracing: local servers only, off by default, one span per stage.

The span tests use the real SDK with an in-memory exporter, so nothing is sent. They're skipped
without the `tracing` extra.
"""

import json

import httpx
import pytest
from test_retrieval import DOCS, FakeReranker, retriever  # noqa: F401  (shared fixtures)

from clinical_rag.generate import LLMClient
from clinical_rag.judge import judge
from clinical_rag.prompts import Prompt
from clinical_rag.rag import RAGPipeline
from clinical_rag.tracing import (
    LangfuseTracer,
    NullTracer,
    check_local,
    make_client,
    make_tracer,
)

ENV = {
    "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
    "LANGFUSE_SECRET_KEY": "sk-lf-test",
    "LANGFUSE_BASE_URL": "http://127.0.0.1:9",  # nothing listens here
}


@pytest.mark.parametrize(
    "url", ["http://localhost:3000", "http://127.0.0.1:3000", "https://[::1]:3000/x"]
)
def test_servers_on_this_machine_are_accepted(url):
    assert check_local(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "https://cloud.langfuse.com",
        "http://127.0.0.1.example.com:3000",
        "http://localhost@example.com",
        "http://example.com/localhost",
        "http://0.0.0.0:3000",
        "http://192.168.1.5:3000",
        "localhost:3000",
        "ftp://localhost",
        "",
    ],
)
def test_other_hosts_are_refused(url):
    with pytest.raises(ValueError, match="must be on this machine"):
        check_local(url)


def test_user_names_in_the_url_are_refused():
    with pytest.raises(ValueError, match="user name or password"):
        check_local("http://user:pw@localhost:3000")


def test_tracing_is_off_by_default():
    assert make_client({}) is None
    assert isinstance(make_tracer(None), NullTracer)
    with make_tracer(None).span("x", "generation", input="y") as span:
        assert span.update(output="z") is None


@pytest.mark.parametrize("missing", list(ENV))
def test_partial_settings_are_refused(missing):
    """Above all the address: without it, the SDK would send traces to Langfuse's cloud."""
    with pytest.raises(ValueError, match="together"):
        make_client({k: v for k, v in ENV.items() if k != missing})


def test_remote_servers_and_the_old_address_setting_are_refused():
    with pytest.raises(ValueError, match="must be on this machine"):
        make_client({**ENV, "LANGFUSE_BASE_URL": "https://cloud.langfuse.com"})
    with pytest.raises(ValueError, match="not LANGFUSE_HOST"):
        make_client({**ENV, "LANGFUSE_HOST": "http://localhost:3000"})


def _llm(reply):
    def handler(request):
        system = json.loads(request.content)["messages"][0]["content"]
        text = "aspirin bleeding" if system.startswith("Rewrite") else reply
        usage = {"prompt_tokens": 30, "completion_tokens": 8}
        body = {"choices": [{"message": {"content": text}}], "usage": usage}
        return httpx.Response(200, json=body)

    return LLMClient("http://test/v1", "test-model", transport=httpx.MockTransport(handler))


@pytest.fixture
def traced():
    """(tracer, function that returns the finished spans by name)."""
    pytest.importorskip("langfuse")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    client = make_client(
        {**ENV, "LANGFUSE_PUBLIC_KEY": f"pk-lf-{id(exporter)}"},  # the SDK keeps one per key
        span_exporter=exporter,
        tracer_provider=TracerProvider(),  # not the process-wide one
    )

    def spans():
        client.flush()
        return {s.name: s for s in exporter.get_finished_spans()}

    yield LangfuseTracer(client), spans
    client.shutdown()


def _attributes(span):
    return {k.removeprefix("langfuse.observation."): v for k, v in span.attributes.items()}


def test_each_stage_gets_a_span_in_one_trace(traced, retriever, monkeypatch):  # noqa: F811
    tracer, spans = traced
    parents = {d.pmid: d.text for d in DOCS}
    monkeypatch.setattr(retriever, "reranker", FakeReranker())
    monkeypatch.setattr(retriever, "parents", parents)
    pipe = RAGPipeline(
        retriever,
        _llm("Answer: yes\nExplanation: It does [200]."),
        parents,
        system="dense+rerank_parent",
        rewrite=True,
        tracer=tracer,
    )
    out = pipe.run("Does aspirin increase bleeding risk?")
    assert out["label"] == "yes"
    found = spans()
    assert set(found) == {"rag", "rewrite", "retrieve", "search", "rerank", "generate"}
    assert len({s.context.trace_id for s in found.values()}) == 1
    ids = {s.context.span_id: name for name, s in found.items()}
    parent = {name: s.parent and ids[s.parent.span_id] for name, s in found.items()}
    assert parent == {
        "rag": None,
        "rewrite": "rag",
        "retrieve": "rag",
        "search": "retrieve",
        "rerank": "retrieve",
        "generate": "rag",
    }
    assert all(s.end_time >= s.start_time for s in found.values())  # so each has a latency
    generate = _attributes(found["generate"])
    assert generate["type"] == "generation" and generate["model.name"] == "test-model"
    assert json.loads(generate["usage_details"]) == {"input": 30, "output": 8}
    assert "It does [200]" in generate["output"] and "Abstracts:" in generate["input"]
    assert "aspirin bleeding" in _attributes(found["search"])["input"]


def test_judge_gets_a_span(traced):
    tracer, spans = traced
    assert judge(_llm("Answer: no"), "Q?", "It doesn't.", tracer=tracer)[0] == "no"
    assert _attributes(spans()["judge"])["type"] == "generation"


def test_errors_still_reach_the_caller(traced, retriever):  # noqa: F811
    tracer, spans = traced
    pipe = RAGPipeline(retriever, _llm("x"), {}, system="nope", tracer=tracer)
    with pytest.raises(ValueError, match="unknown system"):
        pipe.run("Does aspirin increase bleeding risk?")
    assert "rag" in spans()


def test_pinned_prompts_are_used_with_tracing_off(retriever):  # noqa: F811
    seen = []

    def handler(request):
        seen.append(json.loads(request.content)["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "Answer: no"}}]})

    prompt = Prompt("crag-answer", (("user", "PINNED {{question}} {{abstracts}}"),), version=4)
    pipe = RAGPipeline(
        retriever,
        LLMClient("http://test/v1", "m", transport=httpx.MockTransport(handler)),
        {d.pmid: d.text for d in DOCS},
        system="dense",
        prompts={"crag-answer": prompt},
    )
    assert pipe.run("Does aspirin increase bleeding risk?")["label"] == "no"
    assert seen[0][0]["content"].startswith("PINNED Does aspirin")
