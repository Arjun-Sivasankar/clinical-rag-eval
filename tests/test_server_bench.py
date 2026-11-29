"""Server benchmark: stream parsing, rates and memory parsing (no model, no server)."""

import json
import os

import httpx
import pytest

from clinical_rag.generate import LLMClient, answer_messages, parse_label
from clinical_rag.server_bench import parse_footprint, sse_data, stream_chat, summarise

USAGE = {"prompt_tokens": 100, "completion_tokens": 5}


def _events(*events) -> str:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def _client(text: str, seen: list | None = None) -> httpx.Client:
    def handler(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, text=text)

    return httpx.Client(base_url="http://test/v1", transport=httpx.MockTransport(handler))


def _delta(text=None):
    return {"choices": [{"delta": {"role": "assistant"} | ({"content": text} if text else {})}]}


def test_sse_data_splits_on_newlines_only():
    chunks = ['data: {"a": "x\u2028', 'y"}\r\n\r', "\n: ping\nda", "ta: [DONE]"]
    assert list(sse_data(chunks)) == ['{"a": "x\u2028y"}', "[DONE]"]


@pytest.mark.parametrize(
    "delta",
    [{"reasoning": "hmm"}, {"reasoning_content": "hmm"}, {"content": "<think>\nhmm"}],
)
def test_stream_chat_rejects_reasoning(delta):
    events = _events({"choices": [{"delta": delta}]}, {"choices": [], "usage": USAGE})
    with pytest.raises(ValueError, match="thinking"):
        stream_chat(_client(events), "m", [], 8)


def test_stream_chat_counts_special_tokens_split_across_chunks():
    events = _events(_delta("yes<|endof"), _delta("text|>You are"), {"usage": USAGE})
    out = stream_chat(_client(events), "m", [], 8)
    assert out["special_token"] and summarise([out])["special_token_replies"] == 1


def test_stream_chat_keeps_unreported_cache_hits_apart_from_zero():
    last = {"choices": [{"delta": {}, "finish_reason": "length"}]}
    out = stream_chat(_client(_events(_delta("hi"), last, {"usage": USAGE})), "m", [], 8)
    assert out["cached_tokens"] is None and out["finish_reason"] == "length"
    summary = summarise([out])
    assert summary["cached_tokens_total"] is None
    assert summary["uncached_prompt_tokens_per_s"] is None
    assert summary["finish_reasons"] == {"length": 1}


def test_stream_chat_times_the_first_text_and_reads_usage():
    usage = {**USAGE, "prompt_tokens_details": {"cached_tokens": 40}}
    seen: list = []
    # The role-only event is not the first token. The clock runs at the start, first text and end.
    stop = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
    text = ": keep-alive\n\n" + _events(_delta(), _delta("Answer"), _delta(": yes"), stop)
    text = text.replace("data: [DONE]", f"data: {json.dumps({'choices': [], 'usage': usage})}")
    ticks = iter([1.0, 1.5, 3.5])
    out = stream_chat(_client(text, seen), "m", [], 64, clock=lambda: next(ticks))
    assert out == {
        "ttft_ms": 500.0,
        "total_ms": 2500.0,
        "prompt_tokens": 100,
        "cached_tokens": 40,
        "completion_tokens": 5,
        "finish_reason": "stop",
        "special_token": False,
    }
    assert seen[0]["stream"] and seen[0]["temperature"] == 0.0
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen[0]["stop"] == ["<|endoftext|>"]


def test_stream_chat_without_text_or_usage():
    with pytest.raises(ValueError, match="no text"):
        stream_chat(_client(_events({"choices": [], "usage": USAGE})), "m", [], 8)
    with pytest.raises(ValueError, match="no token usage"):
        stream_chat(_client(_events(_delta("hi"))), "m", [], 8)


def test_summarise_rates():
    rows = [
        # 100 - 40 = 60 new prompt tokens in 0.5 s; 4 tokens after the first in 2 s
        {
            "ttft_ms": 500.0,
            "total_ms": 2500.0,
            "prompt_tokens": 100,
            "cached_tokens": 40,
            "completion_tokens": 5,
            "finish_reason": "stop",
            "special_token": False,
        },
        # 240 new prompt tokens in 1.5 s; 10 tokens after the first in 1.5 s
        {
            "ttft_ms": 1500.0,
            "total_ms": 3000.0,
            "prompt_tokens": 240,
            "cached_tokens": 0,
            "completion_tokens": 11,
            "finish_reason": "stop",
            "special_token": False,
        },
    ]
    s = summarise(rows)
    assert s["n_requests"] == 2 and s["cached_tokens_total"] == 40
    assert s["uncached_prompt_tokens_per_s"] == pytest.approx(300 / 2.0)
    assert s["decode_tokens_per_s"] == pytest.approx(14 / 3.5)


def test_decode_rate_needs_more_than_one_token():
    row = {"ttft_ms": 1.0, "total_ms": 2.0, "prompt_tokens": 1, "cached_tokens": 0}
    row |= {"finish_reason": "stop", "special_token": False}
    assert summarise([{**row, "completion_tokens": 1}])["decode_tokens_per_s"] is None


def test_parse_footprint():
    text = """Python [15845]: 64-bit    Footprint: 3692 MB (16384 bytes per page)
    phys_footprint: 3692 MB
    phys_footprint_peak: 4.5 GB
"""
    assert parse_footprint(text) == {
        "phys_footprint_mb": 3692.0,
        "phys_footprint_peak_mb": 4608.0,
    }
    assert parse_footprint("no such process") == {}


@pytest.mark.server
@pytest.mark.skipif(
    not (os.environ.get("CRAG_LLM_BASE_URL") and os.environ.get("CRAG_LLM_MODEL")),
    reason="set CRAG_LLM_BASE_URL and CRAG_LLM_MODEL",
)
def test_model_server_answers():
    contexts = [("1", "In a randomised trial, drug A lowered blood pressure more than placebo.")]
    messages = answer_messages("Does drug A lower blood pressure?", contexts)
    with LLMClient(os.environ["CRAG_LLM_BASE_URL"], os.environ["CRAG_LLM_MODEL"]) as llm:
        reply = llm.chat(messages)
    assert "<think>" not in reply.text
    assert parse_label(reply.text) == "yes"
