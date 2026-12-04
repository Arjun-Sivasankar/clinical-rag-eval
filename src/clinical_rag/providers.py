"""Hosted OpenAI-compatible APIs, as an alternative to a local MLX-LM or vLLM server.

The API key comes from the `CRAG_LLM_API_KEY` environment variable and is never written to a
result, config or log. OpenCode Go asks clients to send their own user agent and a session id;
each request gets a fresh one, because every call here is a separate one-turn conversation.
"""

from __future__ import annotations

import os

from . import __version__

API_KEY_ENV = "CRAG_LLM_API_KEY"
USER_AGENT = f"clinical-rag-eval/{__version__}"

PROVIDERS = {
    "opencode-go": {
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "session_header": "x-opencode-session",
        "backend": "OpenCode Go API",
        "hardware": "hosted API (OpenCode Go); hardware and precision unknown",
    },
}


def api_key() -> str:
    """The key from the environment, or a clear error. It is never printed."""
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise SystemExit(f"set {API_KEY_ENV} to use a hosted provider (it is never saved)")
    return key
