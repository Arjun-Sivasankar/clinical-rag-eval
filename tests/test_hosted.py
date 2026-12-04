"""Hosted API models: the key stays out of every saved file, each call's use is saved, and a
spending cap stops a run before the next call. No network: a fake OpenAI-compatible server."""

import json
import re

import httpx
import pytest
from test_staged_runs import QIDS, fake_llm, project  # noqa: F401  (shared fixtures)

from clinical_rag import generate
from clinical_rag.cli import main
from clinical_rag.config import REPO_ROOT
from clinical_rag.generate import BudgetExceeded, LLMClient, usage_totals

KEY = "oc_test_key_0123456789abcdefghijklmnopqrstuvwxyz"
# what a leaked key would look like: OpenCode Go and OpenAI-style keys, or a sent header
LEAK = re.compile(r"oc_[A-Za-z0-9_-]{30,}|sk-[A-Za-z0-9_-]{20,}|Bearer [A-Za-z0-9_-]{12,}")


def opencode_reply(content="Answer: yes", allowance=0.001):
    usage = {
        "prompt_tokens": 40,
        "completion_tokens": 30,
        "completion_tokens_details": {"reasoning_tokens": 25},
        "cost": 0,
        "opencode": {"billing_source": "go", "list_cost": 0.002, "allowance": allowance},
    }
    return {"choices": [{"message": {"content": content}}], "usage": usage}


def test_each_request_has_its_own_session_id_and_the_key_is_never_shown():
    reqs = []

    def handler(request):
        reqs.append(request)
        return httpx.Response(200, json=opencode_reply())

    llm = LLMClient(
        "http://fake/v1",
        "m",
        api_key=KEY,
        extra_body={},
        headers={"User-Agent": "ua"},
        session_header="x-opencode-session",
        transport=httpx.MockTransport(handler),
    )
    c = llm.chat([{"role": "user", "content": "hi"}])
    llm.chat([{"role": "user", "content": "hi"}])
    ids = [r.headers["x-opencode-session"] for r in reqs]
    assert len(set(ids)) == 2 and all(ids)
    assert reqs[0].headers["user-agent"] == "ua"
    assert reqs[0].headers["authorization"] == f"Bearer {KEY}"
    assert "stop" not in json.loads(reqs[0].content)  # no Qwen-specific fields
    assert c.usage() == {
        "input": 40,
        "output": 30,
        "reasoning": 25,
        "allowance": 0.001,
        "list_cost": 0.002,
    }
    assert llm.spent == pytest.approx(0.002)
    assert KEY not in repr(llm)


def test_the_spending_cap_stops_before_the_next_call():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=opencode_reply(allowance=0.4))

    llm = LLMClient(
        "http://fake/v1", "m", max_allowance=1.0, spent=0.3, transport=httpx.MockTransport(handler)
    )
    llm.chat([{"role": "user", "content": "a"}])  # 0.3 -> 0.7
    llm.chat([{"role": "user", "content": "b"}])  # 0.7 -> 1.1
    with pytest.raises(BudgetExceeded, match="1.1000 of 1.0000"):
        llm.chat([{"role": "user", "content": "c"}])
    assert len(calls) == 2


def test_usage_totals():
    rows = [
        {"usage": {"input": 10, "output": 5, "allowance": 0.25}},
        {"usage": {"input": 20, "output": 7, "reasoning": 3, "allowance": 0}},
        {},
    ]
    assert usage_totals(rows) == {
        "calls": 2,
        "input": 30,
        "output": 12,
        "reasoning": 3,
        "allowance": 0.25,
    }


def _hosted(monkeypatch, allowance=0.001):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=opencode_reply(allowance=allowance))

    real = LLMClient
    monkeypatch.setattr(
        generate,
        "LLMClient",
        lambda *a, **k: real(*a, **k, transport=httpx.MockTransport(handler)),
    )
    return seen


ARGS = ["judge-validate", "--provider", "opencode-go", "--model", "m", "--max-tokens", "600"]
ARGS += ["--max-allowance", "100"]  # a later --max-allowance replaces it


def test_a_hosted_judge_run_saves_use_and_never_the_key(project, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    seen = _hosted(monkeypatch)
    main([*ARGS, "--name", "api"])
    assert str(seen[0].url).startswith("https://opencode.ai/inference/go/openai/v1/")
    body = json.loads(seen[0].content)
    assert "stop" not in body and "chat_template_kwargs" not in body  # no Qwen-specific fields
    assert body["max_tokens"] == 600
    saved = json.loads((project / "api.json").read_text())
    meta = saved["meta"]
    assert meta["provider"] == "opencode-go" and meta["max_tokens"] == 600
    assert "hardware and precision unknown" in meta["judge_hardware"]
    assert meta["usage"] == {
        "calls": len(QIDS),
        "input": 40 * len(QIDS),
        "output": 30 * len(QIDS),
        "reasoning": 25 * len(QIDS),
        "allowance": round(0.001 * len(QIDS), 6),
        "list_cost": round(0.002 * len(QIDS), 6),
    }
    config = json.loads((project / "api.config.json").read_text())
    assert config["stop"] == [] and config["prompt_sha256"] and config["queries_sha256"]
    for path in project.iterdir():
        if path.is_file() and not path.name.startswith("._"):  # macOS metadata on exFAT
            assert KEY not in path.read_text(), path


def test_a_hosted_run_stops_at_its_cap_and_resumes(project, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    seen = _hosted(monkeypatch, allowance=0.5)
    with pytest.raises(SystemExit, match=f"spending cap reached.*2 of {len(QIDS)} rows saved"):
        main([*ARGS, "--max-allowance", "0.9", "--name", "api"])
    assert len(seen) == 2 and not (project / "api.json").exists()
    with pytest.raises(SystemExit, match="spending cap"):  # the cap counts the saved rows too
        main([*ARGS, "--max-allowance", "0.9", "--name", "api"])
    assert len(seen) == 2
    main([*ARGS, "--max-allowance", "100", "--name", "api"])
    assert json.loads((project / "api.json").read_text())["agreement"]["n"] == len(QIDS)


def test_a_hosted_run_needs_the_key_and_a_cap(project, monkeypatch):  # noqa: F811
    monkeypatch.delenv("CRAG_LLM_API_KEY", raising=False)
    _hosted(monkeypatch)
    with pytest.raises(SystemExit, match="set CRAG_LLM_API_KEY"):
        main([*ARGS, "--name", "api"])
    assert not (project / "api.config.json").exists()  # checked before anything is written
    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    no_cap = ["judge-validate", "--provider", "opencode-go", "--model", "m", "--name", "api"]
    with pytest.raises(SystemExit, match="needs a spending cap"):
        main(no_cap)
    local = ["judge-validate", "--base-url", "http://test/v1", "--model", "m", "--backend", "b"]
    with pytest.raises(SystemExit, match="only works with a --provider"):
        main([*local, "--judge-hardware", "h", "--max-allowance", "1", "--name", "loc"])


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": 1, "completion_tokens": 1},  # no cost reported
        {"cost": 0.01, "opencode": {"billing_source": "balance", "allowance": 0}},  # paid
    ],
)
def test_a_capped_client_stops_when_a_cost_isnt_counted(usage):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "x"}}], "usage": usage}
        )

    llm = LLMClient(
        "http://fake/v1", "m", max_allowance=5.0, transport=httpx.MockTransport(handler)
    )
    llm.chat([{"role": "user", "content": "a"}])  # kept, as it was already made
    with pytest.raises(BudgetExceeded, match="stopped"):
        llm.chat([{"role": "user", "content": "b"}])
    assert len(calls) == 1


def test_an_error_reply_never_shows_the_key():
    def handler(request):
        return httpx.Response(401, text=f"invalid key {KEY}")

    llm = LLMClient("http://fake/v1", "m", api_key=KEY, transport=httpx.MockTransport(handler))
    with pytest.raises(generate.LLMError) as e:
        llm.chat([{"role": "user", "content": "a"}])
    assert KEY not in str(e.value) and "***" in str(e.value)


def test_no_key_is_in_the_committed_results_or_docs():
    paths = [
        REPO_ROOT / "README.md",
        *(REPO_ROOT / "results").rglob("*"),
        *(REPO_ROOT / "docs").rglob("*"),
    ]
    for path in paths:
        if path.name.startswith("._"):  # macOS metadata on exFAT, never committed
            continue
        if path.is_file() and path.suffix in {".md", ".json", ".jsonl", ".svg", ".txt", ".csv"}:
            match = LEAK.search(path.read_text(encoding="utf-8", errors="replace"))
            assert match is None, f"{path}: something like a key"


REWRITE = ["rewrite", "--provider", "opencode-go", "--model", "m", "--max-tokens", "900"]


def test_a_hosted_rewrite_run_saves_use_and_makes_no_warm_up_call(project, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    seen = _hosted(monkeypatch)
    main([*REWRITE, "--max-allowance", "100", "--name", "rw_api"])
    assert len(seen) == len(QIDS)  # one call per question, no unsaved warm-up call
    body = json.loads(seen[0].content)
    assert body["max_tokens"] == 900 and "stop" not in body and "chat_template_kwargs" not in body
    saved = json.loads((project / "rw_api.json").read_text())
    assert saved["meta"]["provider"] == "opencode-go"
    assert "hardware and precision unknown" in saved["meta"]["generator_hardware"]
    assert saved["summary"]["usage"]["calls"] == len(QIDS)
    rows = [json.loads(line) for line in (project / "rw_api.jsonl").read_text().splitlines()]
    assert all(r["usage"]["allowance"] == 0.001 for r in rows)
    for path in project.iterdir():
        if path.is_file() and not path.name.startswith("._"):
            assert KEY not in path.read_text(), path


def test_a_hosted_rewrite_run_stops_at_its_cap(project, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    seen = _hosted(monkeypatch, allowance=0.5)
    with pytest.raises(SystemExit, match=f"spending cap reached.*2 of {len(QIDS)} rows saved"):
        main([*REWRITE, "--max-allowance", "0.9", "--name", "rw_api"])
    assert len(seen) == 2 and not (project / "rw_api.json").exists()
    main([*REWRITE, "--max-allowance", "100", "--name", "rw_api"])  # continues, not restarts
    assert len(seen) == len(QIDS)
    assert json.loads((project / "rw_api.json").read_text())["summary"]["n"] == len(QIDS)
    with pytest.raises(SystemExit, match="needs a spending cap"):
        main([*REWRITE, "--name", "rw_api2"])


@pytest.mark.parametrize("cap", ["nan", "inf", "0", "-1"])
def test_the_cap_must_be_a_positive_number(project, monkeypatch, cap):  # noqa: F811
    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    _hosted(monkeypatch)
    with pytest.raises(SystemExit, match="must be a positive number"):
        main([*REWRITE, "--max-allowance", cap, "--name", "rw_api"])


@pytest.mark.parametrize(
    "flag",
    [["--base-url", "http://elsewhere/v1"], ["--backend", "b"], ["--generator-hardware", "h"]],
)
def test_a_provider_s_url_and_labels_cant_be_replaced(project, monkeypatch, flag):  # noqa: F811
    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    seen = _hosted(monkeypatch)
    with pytest.raises(SystemExit, match="--provider sets"):
        main([*REWRITE, *flag, "--max-allowance", "1", "--name", "rw_api"])
    assert not seen and not (project / "rw_api.config.json").exists()


def test_a_hosted_rewrite_run_without_the_key_writes_nothing(project, monkeypatch):  # noqa: F811
    monkeypatch.delenv("CRAG_LLM_API_KEY", raising=False)
    _hosted(monkeypatch)
    with pytest.raises(SystemExit, match="set CRAG_LLM_API_KEY"):
        main([*REWRITE, "--max-allowance", "1", "--name", "rw_api"])
    assert not (project / "rw_api.config.json").exists()


def test_a_local_rewrite_run_keeps_its_settings_and_warm_up(project, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setattr(
        generate, "LLMClient", lambda *a: fake_llm(lambda body: "Query: aspirin", seen)
    )
    local = ["rewrite", "--base-url", "http://test/v1", "--model", "m", "--backend", "b"]
    main([*local, "--model-revision", "r", "--generator-hardware", "h", "--name", "loc"])
    assert len(seen) == len(QIDS) + 1  # one unsaved warm-up call
    assert "stop" in seen[0] and "chat_template_kwargs" in seen[0] and seen[0]["max_tokens"] == 64
    config = json.loads((project / "loc.config.json").read_text())
    assert set(config) == {
        "task",
        "model",
        "model_revision",
        "backend",
        "generator_hardware",
        "prompt_sha256",
        "max_tokens",
        "stop",
        "queries_sha256",
    }  # the same keys as the saved Qwen3-1.7B run, so it can be resumed


def test_a_local_rewrite_run_still_needs_its_server_details(project, monkeypatch):  # noqa: F811
    with pytest.raises(SystemExit, match="give --base-url, --backend and --generator-hardware"):
        main(["rewrite", "--model", "m", "--model-revision", "r", "--name", "x"])
    local = ["rewrite", "--base-url", "http://test/v1", "--model", "m", "--backend", "b"]
    with pytest.raises(SystemExit, match="needs --model-revision"):
        main([*local, "--generator-hardware", "h", "--name", "x"])


GENERATE = ["generate", "--provider", "opencode-go", "--model", "m", "--max-tokens", "800"]
GENERATE += ["--retrieval-run", "ret", "--system", "bm25", "--top-k", "2"]


def test_a_hosted_answer_run_saves_use_and_makes_no_warm_up_call(project, monkeypatch):  # noqa: F811
    from clinical_rag.verify import check_answers

    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    seen = _hosted(monkeypatch)
    main([*GENERATE, "--max-allowance", "100", "--name", "gen_api"])
    assert len(seen) == len(QIDS)  # one call per question, no unsaved warm-up call
    body = json.loads(seen[0].content)
    assert body["max_tokens"] == 800 and "stop" not in body and "chat_template_kwargs" not in body
    saved = json.loads((project / "gen_api.json").read_text())
    meta, summary = saved["meta"], saved["summary"]
    assert meta["provider"] == "opencode-go" and meta["stop"] == []
    assert "hardware and precision unknown" in meta["generator_hardware"]
    assert summary["n"] == len(QIDS) and summary["accuracy"] == 1.0
    assert summary["usage"] == {
        "calls": len(QIDS),
        "input": 40 * len(QIDS),
        "output": 30 * len(QIDS),
        "reasoning": 25 * len(QIDS),
        "allowance": round(0.001 * len(QIDS), 6),
        "list_cost": round(0.002 * len(QIDS), 6),
    }
    check_answers(project, ["gen_api"])  # the saved use adds up from the rows
    for path in project.iterdir():
        if path.is_file() and not path.name.startswith("._"):
            assert KEY not in path.read_text(), path


def test_a_hosted_answer_run_stops_at_its_cap_and_resumes(project, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    seen = _hosted(monkeypatch, allowance=0.5)
    with pytest.raises(SystemExit, match=f"spending cap reached.*2 of {len(QIDS)} rows saved"):
        main([*GENERATE, "--max-allowance", "0.9", "--name", "gen_api"])
    assert len(seen) == 2 and not (project / "gen_api.json").exists()
    with pytest.raises(SystemExit, match="spending cap"):  # the cap counts the saved rows too
        main([*GENERATE, "--max-allowance", "0.9", "--name", "gen_api"])
    assert len(seen) == 2
    main([*GENERATE, "--max-allowance", "100", "--name", "gen_api"])
    assert len(seen) == len(QIDS)
    assert json.loads((project / "gen_api.json").read_text())["summary"]["n"] == len(QIDS)


def test_a_hosted_answer_run_checks_its_settings_before_any_call(project, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    seen = _hosted(monkeypatch)
    live = ["generate", "--provider", "opencode-go", "--model", "m", "--max-allowance", "1"]
    with pytest.raises(SystemExit, match="can't rewrite live"):
        main([*live, "--rewrite", "--name", "x"])
    with pytest.raises(SystemExit, match="needs a spending cap"):
        main([*GENERATE, "--name", "x"])
    with pytest.raises(SystemExit, match="--provider sets"):
        main([*GENERATE, "--backend", "b", "--max-allowance", "1", "--name", "x"])
    monkeypatch.delenv("CRAG_LLM_API_KEY")
    with pytest.raises(SystemExit, match="set CRAG_LLM_API_KEY"):
        main([*GENERATE, "--max-allowance", "1", "--name", "x"])
    assert not seen and not (project / "x.config.json").exists()


def test_a_local_answer_run_keeps_its_settings_and_warm_up(project, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setattr(
        generate, "LLMClient", lambda *a: fake_llm(lambda body: "Answer: yes", seen)
    )
    local = ["generate", "--base-url", "http://test/v1", "--model", "m", "--backend", "b"]
    local += ["--retrieval-run", "ret", "--system", "bm25", "--generator-hardware", "h"]
    with pytest.raises(SystemExit, match="needs --model-revision"):
        main([*local, "--name", "loc"])
    main([*local, "--model-revision", "r", "--name", "loc"])
    assert len(seen) == len(QIDS) + 1  # one unsaved warm-up call
    assert "stop" in seen[0] and "chat_template_kwargs" in seen[0]
    saved = json.loads((project / "loc.json").read_text())
    assert "provider" not in saved["meta"] and "usage" not in saved["summary"]
    rows = [json.loads(line) for line in (project / "loc.jsonl").read_text().splitlines()]
    assert not any("usage" in r for r in rows)  # rows like the saved local runs


def test_a_hosted_answer_without_a_cost_keeps_its_tokens_and_stops_the_run(project, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CRAG_LLM_API_KEY", KEY)
    reply = opencode_reply()
    del reply["usage"]["opencode"]  # the API didn't say what the call cost
    real = LLMClient
    monkeypatch.setattr(
        generate,
        "LLMClient",
        lambda *a, **k: real(
            *a, **k, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply))
        ),
    )
    with pytest.raises(SystemExit, match=f"didn't report.*1 of {len(QIDS)} rows saved"):
        main([*GENERATE, "--max-allowance", "1", "--name", "gen_api"])
    rows = [json.loads(line) for line in (project / "gen_api.jsonl").read_text().splitlines()]
    assert rows[0]["usage"] == {"input": 40, "output": 30, "reasoning": 25}
