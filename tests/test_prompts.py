"""Prompt templates and pinned prompt versions (with a fake Langfuse client)."""

import json
from types import SimpleNamespace

import pytest

from clinical_rag.cli import _prompt_sha256
from clinical_rag.config import REPO_ROOT
from clinical_rag.generate import answer_messages, rewrite_messages
from clinical_rag.prompts import (
    ANSWER,
    JUDGE,
    LOCAL,
    REWRITE,
    Prompt,
    load_prompts,
    pinned_versions,
    push_local_prompts,
)


def _config(name):
    return json.loads((REPO_ROOT / "results" / f"{name}.config.json").read_text("utf-8"))


def test_local_prompts_are_the_ones_behind_the_published_results():
    answer = _prompt_sha256(answer_messages("Q", [("1", "A"), ("2", "B")]))
    assert answer == _config("m3_generate_rerank")["prompt_sha256"]
    rewrite = _prompt_sha256(rewrite_messages("Q"))
    assert rewrite == _config("m3_rewrites_qwen3-1.7b-bf16")["prompt_sha256"]


def test_values_are_never_treated_as_templates():
    (_, user) = ANSWER.render(abstracts="{{question}} {{ x }}", question="{{abstracts}}?")
    assert user["content"] == (
        "Abstracts:\n\n{{question}} {{ x }}\n\nQuestion: {{abstracts}}?\n/no_think"
    )


@pytest.mark.parametrize("values", [{}, {"question": "q", "other": "x"}])
def test_render_needs_exactly_its_variables(values):
    with pytest.raises(ValueError, match="crag-rewrite needs"):
        REWRITE.render(**values)


def test_pinned_versions():
    assert pinned_versions({}) == {}
    env = {"CRAG_PROMPT_VERSIONS": " crag-answer=3 , crag-rewrite = 1,"}
    assert pinned_versions(env) == {"crag-answer": 3, "crag-rewrite": 1}


@pytest.mark.parametrize(
    "text",
    [
        "crag-answer",
        "crag-answer=latest",
        "crag-answer=0",
        "other=1",
        "crag-answer=²",
        "crag-judge=1",
    ],
)
def test_bad_pins_are_refused(text):
    with pytest.raises(ValueError, match="isn't name=version"):
        pinned_versions({"CRAG_PROMPT_VERSIONS": text})


def test_a_prompt_cant_be_pinned_twice():
    with pytest.raises(ValueError, match="twice"):
        pinned_versions({"CRAG_PROMPT_VERSIONS": "crag-answer=1,crag-answer=2"})


class FakeClient:
    def __init__(self, **changes):
        self.changes, self.calls, self.created = changes, [], []

    def get_prompt(self, name, **kwargs):
        self.calls.append((name, kwargs))
        messages = [{"role": "user", "content": "NEW {{question}} {{abstracts}}"}]
        found = {"version": kwargs["version"], "prompt": messages, "is_fallback": False}
        return SimpleNamespace(**(found | self.changes))

    def create_prompt(self, **kwargs):
        self.created.append(kwargs)
        return SimpleNamespace(version=len(self.created))


PIN = {"CRAG_PROMPT_VERSIONS": "crag-answer=2"}


def test_only_the_pinned_prompt_comes_from_langfuse():
    client = FakeClient()
    prompts = load_prompts(client, PIN)
    assert client.calls == [("crag-answer", {"version": 2, "type": "chat"})]
    prompt = prompts["crag-answer"]
    assert prompt.version == 2 and prompt.source.version == 2
    assert answer_messages("Q", [("1", "A")], prompt) == [
        {"role": "user", "content": "NEW Q [1]\nA"}
    ]
    assert prompts["crag-rewrite"] is REWRITE and prompts["crag-judge"] is JUDGE


def test_without_pins_langfuse_isnt_asked():
    client = FakeClient()
    assert load_prompts(client, {}) == LOCAL and client.calls == []


@pytest.mark.parametrize(
    ("client", "message"),
    [
        (None, "Langfuse isn't configured"),
        (FakeClient(version=1), "didn't return crag-answer version 2"),
        (FakeClient(is_fallback=True), "didn't return crag-answer version 2"),
        (FakeClient(prompt=[{"role": "user", "content": "{{question}}"}]), "version 2 uses"),
        (
            FakeClient(
                prompt=[{"role": "user", "content": "{{question}} {{abstracts}} {{my-var}}"}]
            ),
            "isn't a variable",
        ),
    ],
)
def test_a_pinned_prompt_never_falls_back_to_another_one(client, message):
    with pytest.raises(ValueError, match=message):
        load_prompts(client, PIN)


def test_push_keeps_the_templates():
    client = FakeClient()
    versions = push_local_prompts(client)
    assert versions == {"crag-answer": 1, "crag-rewrite": 2}  # the judge isn't used by the API
    pushed = client.created[0]
    messages = tuple((m["role"], m["content"]) for m in pushed["prompt"])
    assert Prompt(pushed["name"], messages) == ANSWER and pushed["type"] == "chat"
