"""RAGAS wiring with a stub evaluator LLM and hand-checked verdicts.

The pure helpers run everywhere. The scoring tests need the `eval` extra (ragas) and are
skipped when it is not installed (as in CI).
"""

import asyncio
import json
import math
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from clinical_rag.ragas_eval import samples_from_generations, summarise_scores

ROWS = [
    {
        "qid": "1",
        "raw": "<think>x</think>\nAnswer: yes\nExplanation: Statins lower LDL [10].",
        "contexts": ["10", "20"],
        "query": "statins ldl",
    },
    {"qid": "2", "raw": "", "contexts": ["20"], "query": "q"},  # empty reply: skipped
]
QUESTIONS = {"1": "Do statins lower LDL?", "2": "Q2?"}
REFERENCES = {"1": "Statins reduced LDL by a third.", "2": "ref"}
PARENTS = {"10": "Statins lowered LDL cholesterol.", "20": "Unrelated abstract."}


def test_samples_from_generations():
    s = samples_from_generations(ROWS, QUESTIONS, REFERENCES, PARENTS)
    assert len(s) == 1
    assert s[0] == {
        "qid": "1",
        "user_input": "Do statins lower LDL?",  # original question, not the rewritten query
        "response": "Answer: yes\nExplanation: Statins lower LDL [10].",  # think block removed
        "retrieved_contexts": ["Statins lowered LDL cholesterol.", "Unrelated abstract."],
        "reference": "Statins reduced LDL by a third.",
    }


def test_summarise_scores_ignores_failures():
    scores = [
        {"qid": "1", "faithfulness": 1.0, "context_recall": 0.5, "answer_correctness": 0.2},
        {"qid": "2", "faithfulness": 0.0, "context_recall": math.nan, "answer_correctness": 0.4},
    ]
    s = summarise_scores(scores)
    assert s["n"] == 2 and s["faithfulness"] == 0.5 and s["context_recall"] == 0.5
    assert s["context_recall_failed"] == 1 and s["answer_correctness"] == pytest.approx(0.3)
    # three more planned questions had an empty answer or failed completely
    s = summarise_scores(scores, planned=5)
    assert s["n"] == 5 and s["faithfulness"] == 0.5
    assert s["faithfulness_failed"] == 3 and s["context_recall_failed"] == 4


def test_usage_tracking_is_off_even_if_the_environment_turns_it_on():
    code = "import clinical_rag.ragas_eval, os; print(os.environ['RAGAS_DO_NOT_TRACK'])"
    env = {**os.environ, "RAGAS_DO_NOT_TRACK": "false"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "true", out.stderr


def _thinking_check(message):
    from clinical_rag.ragas_eval import check_thinking_off

    def handler(request):
        body = json.loads(request.content)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["stop"] == ["<|endoftext|>"]
        return httpx.Response(200, json={"choices": [{"message": message}]})

    check_thinking_off("http://test/v1", "m", transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("content", ["yes", "<think>\n\n</think>\n\nyes"])
def test_replies_without_reasoning_pass_the_thinking_check(content):
    _thinking_check({"content": content})


@pytest.mark.parametrize(
    "message",
    [
        {"content": "<think>17 is odd</think>yes"},
        {"content": "<think>17 is odd"},  # cut off at the token limit
        {"content": "yes", "reasoning": "17 is odd"},
        {"content": None, "reasoning_content": "17 is odd"},
    ],
)
def test_reasoning_fails_the_thinking_check(message):
    with pytest.raises(ValueError, match="reasoning"):
        _thinking_check(message)


def test_ragas_command_refuses_answers_made_from_other_data(tmp_path, monkeypatch):
    from clinical_rag.cli import main

    for name in ("queries", "docs"):
        (tmp_path / f"{name}.parquet").write_bytes(name.encode())
    (tmp_path / "gen.jsonl").write_text("")
    (tmp_path / "gen.config.json").write_text('{"queries_sha256": "x", "docs_sha256": "y"}')
    monkeypatch.setenv("CRAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CRAG_RESULTS_DIR", str(tmp_path))
    args = ["--base-url", "http://127.0.0.1:9/v1", "--model", "m", "--model-revision", "r"]
    args += ["--backend", "b", "--evaluator-hardware", "h", "--name", "scores"]
    with pytest.raises(SystemExit, match="other questions or abstracts"):
        main(["ragas", "--generations", "gen", *args])
    assert not (tmp_path / "scores.config.json").exists()


def test_ragas_command_checks_where_the_evaluator_runs_before_writing(tmp_path, monkeypatch):
    from clinical_rag.cli import main

    monkeypatch.setenv("CRAG_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("CRAG_LLM_API_KEY", "oc_test_key_0123456789abcdefghijklmnopqrstuvwxyz")
    base = ["ragas", "--generations", "gen", "--model", "m", "--name", "scores"]
    hosted = [*base, "--provider", "opencode-go"]
    local = [*base, "--base-url", "http://127.0.0.1:9/v1", "--backend", "b"]
    local += ["--evaluator-hardware", "h"]
    for argv, error in [
        (hosted, "needs a spending cap"),
        ([*hosted, "--max-allowance", "1", "--backend", "b"], "sets --base-url"),
        ([*local, "--max-allowance", "1"], "only works with a --provider"),
        (local, "needs --model-revision"),
    ]:
        with pytest.raises(SystemExit, match=error):
            main(argv)
    assert not list(tmp_path.iterdir())  # nothing written


ragas = pytest.importorskip("ragas")


class StubLLM(ragas.llms.base.InstructorBaseRagasLLM):
    """Answers each RAGAS prompt type with a fixed, hand-chosen structured output."""

    def __init__(self, replies):
        self.replies = replies  # response-model class name -> dict
        self.calls = []

    def generate(self, prompt, response_model):
        self.calls.append(response_model.__name__)
        return response_model.model_validate(self.replies[response_model.__name__])

    async def agenerate(self, prompt, response_model):
        return self.generate(prompt, response_model)


REPLIES = {
    # faithfulness + answer correctness: answer split into 2 statements
    "StatementGeneratorOutput": {"statements": ["Statins lower LDL.", "They cure cancer."]},
    # faithfulness: 1 of 2 statements supported by the abstracts -> 0.5
    "NLIStatementOutput": {
        "statements": [
            {"statement": "Statins lower LDL.", "reason": "stated", "verdict": 1},
            {"statement": "They cure cancer.", "reason": "not stated", "verdict": 0},
        ]
    },
    # context recall: 2 of 3 reference statements attributable -> 2/3
    "ContextRecallOutput": {
        "classifications": [
            {"statement": "a", "reason": "r", "attributed": 1},
            {"statement": "b", "reason": "r", "attributed": 1},
            {"statement": "c", "reason": "r", "attributed": 0},
        ]
    },
    # answer correctness: TP=1, FP=1, FN=1 -> F1 = 1 / (1 + 0.5 * (1 + 1)) = 0.5
    "ClassificationWithReason": {
        "TP": [{"statement": "Statins lower LDL.", "reason": "r"}],
        "FP": [{"statement": "They cure cancer.", "reason": "r"}],
        "FN": [{"statement": "by a third", "reason": "r"}],
    },
}


def _metrics(llm):
    from ragas.metrics.collections import AnswerCorrectness, ContextRecall, Faithfulness

    return {
        "faithfulness": Faithfulness(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        # factuality only, so no embedding model is needed in the test
        "answer_correctness": AnswerCorrectness(llm=llm, weights=[1.0, 0.0]),
    }


def test_scores_match_hand_computed_values():
    from clinical_rag.ragas_eval import score_samples

    llm = StubLLM(REPLIES)
    samples = samples_from_generations(ROWS, QUESTIONS, REFERENCES, PARENTS)
    [s] = asyncio.run(score_samples(samples, _metrics(llm)))
    assert s["qid"] == "1"
    assert s["faithfulness"] == pytest.approx(0.5)
    assert s["context_recall"] == pytest.approx(2 / 3)
    assert s["answer_correctness"] == pytest.approx(0.5)
    assert "NLIStatementOutput" in llm.calls and "ContextRecallOutput" in llm.calls


def test_bad_evaluator_reply_becomes_nan_with_error():
    from clinical_rag.ragas_eval import score_samples

    broken = dict(REPLIES, NLIStatementOutput={"statements": "not a list"})
    samples = samples_from_generations(ROWS, QUESTIONS, REFERENCES, PARENTS)
    [s] = asyncio.run(score_samples(samples, _metrics(StubLLM(broken))))
    assert math.isnan(s["faithfulness"]) and "faithfulness_error" in s
    assert s["context_recall"] == pytest.approx(2 / 3)  # other metrics still scored


def test_whole_batch_failure_stops_and_saves_nothing():
    from clinical_rag.ragas_eval import EvaluatorDown, score_in_batches

    class DownLLM(StubLLM):
        def generate(self, prompt, response_model):
            raise ConnectionError("evaluator down")

    samples = samples_from_generations(ROWS, QUESTIONS, REFERENCES, PARENTS)
    saved = []
    with pytest.raises(EvaluatorDown, match="evaluator down"):
        asyncio.run(score_in_batches(samples, _metrics(DownLLM({})), 1, 1, saved.extend))
    assert saved == []  # nothing marked done, so a resumed run retries


def test_batches_save_partial_failures_and_skip_all_failed_rows():
    from clinical_rag.ragas_eval import all_failed, score_in_batches

    samples = samples_from_generations(ROWS, QUESTIONS, REFERENCES, PARENTS) * 2
    saved = []
    asyncio.run(score_in_batches(samples, _metrics(StubLLM(REPLIES)), 1, 1, saved.extend))
    names = ["faithfulness", "context_recall", "answer_correctness"]
    assert len(saved) == 2 and not any(all_failed(r, names) for r in saved)


def test_missing_parent_abstract_is_a_clear_error():
    with pytest.raises(KeyError, match="not in docs.parquet"):
        samples_from_generations(ROWS, QUESTIONS, REFERENCES, {"10": "only one"})


def test_check_endpoint_fails_fast():
    from clinical_rag.ragas_eval import EvaluatorDown, check_endpoint

    with pytest.raises(EvaluatorDown):
        check_endpoint("http://127.0.0.1:9/v1", timeout=0.5)  # nothing listens on port 9


def test_ragas_itself_reports_no_usage():
    from ragas._analytics import do_not_track

    assert do_not_track()


def test_no_evaluator_is_made_while_tracking_is_on(monkeypatch):
    from clinical_rag.ragas_eval import make_llm

    monkeypatch.setattr("ragas._analytics.do_not_track", lambda: False)
    with pytest.raises(RuntimeError, match="tracking"):
        make_llm("http://127.0.0.1:9/v1", "m")


def test_evaluator_requests_turn_thinking_off_and_stop_on_endoftext():
    from ragas.metrics.collections.context_recall.util import ContextRecallOutput

    from clinical_rag.ragas_eval import make_llm

    seen: list = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            reply = json.dumps(REPLIES["ContextRecallOutput"])
            message = {"role": "assistant", "content": f"```json\n{reply}\n```"}
            choice = {"index": 0, "finish_reason": "stop", "message": message}
            usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            data = json.dumps(
                {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "m",
                    "choices": [choice],
                    "usage": usage,
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        llm = make_llm(f"http://127.0.0.1:{server.server_port}/v1", "m", max_tokens=77)
        out = asyncio.run(llm.agenerate("prompt", ContextRecallOutput))
    finally:
        server.shutdown()
        server.server_close()
    assert [c.attributed for c in out.classifications] == [1, 1, 0]
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen[0]["stop"] == ["<|endoftext|>"]
    assert seen[0]["max_tokens"] == 77 and seen[0]["temperature"] == 0.0


class FakeAPI:
    """A hosted API that answers every call with the context-recall reply and the given usage
    (one per call, the last one repeated), and keeps each request's headers and body."""

    def __init__(self, *usages):
        self.usages, self.seen = list(usages), []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.seen.append(({k.lower(): v for k, v in self.headers.items()}, body))
                usage = api.usages[min(len(api.seen), len(api.usages)) - 1]
                reply = json.dumps(REPLIES["ContextRecallOutput"])
                message = {"role": "assistant", "content": f"```json\n{reply}\n```"}
                choice = {"index": 0, "finish_reason": "stop", "message": message}
                data = json.dumps(
                    {
                        "id": "x",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "m",
                        "choices": [choice],
                        "usage": usage,
                    }
                ).encode()
                if isinstance(usage, str):  # a reply that isn't JSON
                    data = usage.encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def _billed(allowance, **extra):
    opencode = {"allowance": allowance, "list_cost": 2 * allowance, "billing_source": "go"}
    return {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "completion_tokens_details": {"reasoning_tokens": 3},
        "opencode": opencode | extra,
    }


def _hosted_recall(api, meter, n_samples, workers=1, batch=1):
    from ragas.metrics.collections import ContextRecall

    from clinical_rag.ragas_eval import make_llm, score_in_batches

    samples = samples_from_generations(ROWS, QUESTIONS, REFERENCES, PARENTS)
    samples = [dict(samples[0], qid=str(i)) for i in range(n_samples)]
    saved = []

    async def run():
        llm = make_llm(api.url, "m", api_key="sk-test", meter=meter, headers={"User-Agent": "t"})
        metrics = {"context_recall": ContextRecall(llm=llm)}
        await score_in_batches(samples, metrics, batch, workers, saved.extend)

    return saved, run


def test_a_hosted_evaluator_counts_each_sample_s_calls_and_sends_no_qwen_fields():
    from clinical_rag.ragas_eval import Meter

    meter = Meter(max_allowance=1.0, session_header="x-opencode-session")
    with FakeAPI(_billed(0.01)) as api:
        saved, run = _hosted_recall(api, meter, 3, workers=2, batch=3)
        asyncio.run(run())
    assert [r["context_recall"] for r in saved] == pytest.approx([2 / 3] * 3)
    for r in saved:  # each sample made one call, and only its own is in its row
        assert r["usage"] == {
            "calls": 1,
            "input": 10,
            "output": 5,
            "reasoning": 3,
            "allowance": 0.01,
            "list_cost": 0.02,
        }
    assert meter.spent == pytest.approx(0.03)
    sessions = {h["x-opencode-session"] for h, _ in api.seen}
    assert len(sessions) == 3  # a fresh session id for every call
    headers, body = api.seen[0]
    assert headers["user-agent"] == "t" and headers["authorization"] == "Bearer sk-test"
    assert "stop" not in body and "chat_template_kwargs" not in body


def test_a_hosted_evaluator_stops_at_its_cap_and_keeps_the_finished_samples():
    from clinical_rag.generate import BudgetExceeded
    from clinical_rag.ragas_eval import Meter

    meter = Meter(max_allowance=0.05, spent=0.01)  # 0.01 already used by saved rows
    with FakeAPI(_billed(0.02)) as api:
        saved, run = _hosted_recall(api, meter, 5)
        with pytest.raises(BudgetExceeded, match="spending cap reached"):
            asyncio.run(run())
    # 0.01 + 2 x 0.02 = 0.05 reaches the cap, so the third call is refused before it is sent
    assert [r["qid"] for r in saved] == ["0", "1"] and len(api.seen) == 2


@pytest.mark.parametrize(
    "usage",
    [{"prompt_tokens": 1}, _billed(0.01, billing_source="balance")],
    ids=["no cost", "not from the allowance"],
)
def test_a_hosted_evaluator_stops_when_a_cost_isnt_counted(usage):
    from clinical_rag.generate import BudgetExceeded
    from clinical_rag.ragas_eval import Meter

    meter = Meter(max_allowance=5.0)
    with FakeAPI(usage) as api:
        saved, run = _hosted_recall(api, meter, 3)
        with pytest.raises(BudgetExceeded):
            asyncio.run(run())
    assert len(saved) == 1 and len(api.seen) == 1  # that call is kept, the next one refused


def test_a_hosted_evaluator_stops_when_a_call_fails_before_its_cost_is_known():
    from clinical_rag.generate import BudgetExceeded
    from clinical_rag.ragas_eval import Meter

    class Closed:  # nothing listens on port 9, so every call fails to connect
        url = "http://127.0.0.1:9/v1"

    meter = Meter(max_allowance=5.0)
    saved, run = _hosted_recall(Closed, meter, 2)
    with pytest.raises(BudgetExceeded, match="before its cost was known"):
        asyncio.run(run())
    assert saved == [] and meter.stopped  # and the client's retry was refused


def test_a_hosted_evaluator_stops_when_a_reply_cant_be_read():
    from clinical_rag.generate import BudgetExceeded
    from clinical_rag.ragas_eval import Meter

    meter = Meter(max_allowance=5.0)
    with FakeAPI("not json") as api:
        saved, run = _hosted_recall(api, meter, 2)
        with pytest.raises(BudgetExceeded, match="couldn't be read"):
            asyncio.run(run())
    assert saved == []
