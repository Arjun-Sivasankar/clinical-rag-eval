"""The prompts, as templates with a name. They can also be stored in Langfuse, with versions.

The local templates here are the default, and the ones behind the published results. To use a
version from Langfuse instead, pin it exactly, for example
`CRAG_PROMPT_VERSIONS=crag-answer=2,crag-rewrite=1`. A pinned version that can't be fetched is an
error: the local prompt is never used in its place.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_VARIABLE = re.compile(r"\{\{\s*(\w+)\s*\}\}")


@dataclass(frozen=True)
class Prompt:
    """Chat messages with `{{variables}}`. `version` is None for the local prompt."""

    name: str
    messages: tuple[tuple[str, str], ...]  # (role, template)
    version: int | None = None
    source: Any = None  # the Langfuse prompt object, to link it to a trace

    @property
    def variables(self) -> set[str]:
        return {v for _, text in self.messages for v in _VARIABLE.findall(text)}

    def render(self, **values: str) -> list[dict]:
        """Fill in the variables in one pass, so `{{...}}` inside a value stays as it is."""
        if self.variables != set(values):
            raise ValueError(f"{self.name} needs {sorted(self.variables)}, got {sorted(values)}")
        return [
            {"role": role, "content": _VARIABLE.sub(lambda m: values[m.group(1)], text)}
            for role, text in self.messages
        ]


ANSWER = Prompt(
    "crag-answer",
    (
        (
            "system",
            "You answer biomedical research questions using only the abstracts provided. "
            "Reply in exactly this format:\n"
            "Answer: yes | no | maybe\n"
            "Explanation: one to three sentences, citing the supporting abstracts as [PMID].\n"
            "Say maybe when the abstracts are inconclusive or do not answer the question.",
        ),
        ("user", "Abstracts:\n\n{{abstracts}}\n\nQuestion: {{question}}\n/no_think"),
    ),
)
REWRITE = Prompt(
    "crag-rewrite",
    (
        (
            "system",
            "Rewrite the user's biomedical question as a short keyword search query for PubMed: "
            "key medical terms, synonyms and abbreviations, no question words, at most 20 words. "
            "Reply with the query only.",
        ),
        ("user", "{{question}}\n/no_think"),
    ),
)
JUDGE = Prompt(
    "crag-judge",
    (
        (
            "system",
            "You grade answers to biomedical research questions. Read the question and the "
            "text, and decide what the text concludes about the question: yes, no, or maybe "
            "(the evidence is mixed, conditional or insufficient). Judge only what the text "
            "says, not what you believe. Reply with exactly one line: Answer: yes | no | maybe",
        ),
        ("user", "Question: {{question}}\n\nText: {{text}}\n/no_think"),
    ),
)
LOCAL = {p.name: p for p in (ANSWER, REWRITE, JUDGE)}
# The API uses these two. The judge only runs in evaluations, always with its local
# prompt, so it can't be pinned.
PINNABLE = (ANSWER.name, REWRITE.name)


def pinned_versions(env: Mapping[str, str] | None = None) -> dict[str, int]:
    """Parse `CRAG_PROMPT_VERSIONS`: comma-separated `name=version`."""
    text = (os.environ if env is None else env).get("CRAG_PROMPT_VERSIONS", "").strip()
    versions: dict[str, int] = {}
    for item in filter(None, (x.strip() for x in text.split(","))):
        name, sep, version = (x.strip() for x in item.partition("="))
        if name not in PINNABLE or not sep or not version.isdecimal() or int(version) < 1:
            raise ValueError(
                f"CRAG_PROMPT_VERSIONS: {item!r} isn't name=version with a name from "
                f"{sorted(PINNABLE)}"
            )
        if name in versions:
            raise ValueError(f"CRAG_PROMPT_VERSIONS lists {name} twice")
        versions[name] = int(version)
    return versions


def load_prompts(client: Any = None, env: Mapping[str, str] | None = None) -> dict[str, Prompt]:
    """The prompts to use: pinned versions from Langfuse (`client`), and local ones otherwise."""
    prompts = dict(LOCAL)
    for name, version in pinned_versions(env).items():
        if client is None:
            raise ValueError("CRAG_PROMPT_VERSIONS is set, but Langfuse isn't configured")
        found = client.get_prompt(name, version=version, type="chat")
        if getattr(found, "is_fallback", False) or found.version != version:
            raise ValueError(f"Langfuse didn't return {name} version {version}")
        messages = tuple((m["role"], m["content"]) for m in found.prompt)
        prompt = Prompt(name, messages, version, found)
        rest = [_VARIABLE.sub("", text) for _, text in messages]
        if any("{{" in text or "}}" in text for text in rest):
            raise ValueError(f"{name} version {version} has a {{{{...}}}} that isn't a variable")
        if prompt.variables != LOCAL[name].variables:
            raise ValueError(
                f"{name} version {version} uses {sorted(prompt.variables)}, not "
                f"{sorted(LOCAL[name].variables)}"
            )
        prompts[name] = prompt
    return prompts


def push_local_prompts(client: Any) -> dict[str, int]:
    """Save the local prompts that can be pinned as new versions, and return the versions. Langfuse
    numbers them; nothing changes which version is used (that takes a pin)."""
    return {
        p.name: client.create_prompt(
            name=p.name,
            type="chat",
            prompt=[{"role": role, "content": text} for role, text in p.messages],
        ).version
        for p in (ANSWER, REWRITE)
    }
