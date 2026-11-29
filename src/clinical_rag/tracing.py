"""Optional Langfuse tracing, off unless it's configured (install with the `tracing` extra).

Traces hold questions, abstracts and answers, so they may only go to a Langfuse server on this
machine. Langfuse's SDK sends to its hosted cloud if no address is set, so `LANGFUSE_BASE_URL` is
required together with the keys, and other hosts are refused.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Protocol
from urllib.parse import urlsplit

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
KEYS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")


class Span(Protocol):
    def update(self, **fields: Any) -> Any: ...


class Tracer(Protocol):
    def span(self, name: str, kind: str = "span", **fields: Any): ...


class _NullSpan:
    def update(self, **fields: Any) -> None:
        pass


class NullTracer:
    """Tracing is off: spans do nothing."""

    @contextmanager
    def span(self, name: str, kind: str = "span", **fields: Any) -> Iterator[Span]:
        yield _NullSpan()


class LangfuseTracer:
    """Nested spans in Langfuse. `kind` is a Langfuse observation type, such as "retriever"."""

    def __init__(self, client: Any):
        self.client = client

    def span(self, name: str, kind: str = "span", **fields: Any):
        return self.client.start_as_current_observation(name=name, as_type=kind, **fields)


def check_local(url: str) -> str:
    """The URL, if it points to this machine."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.hostname not in LOCAL_HOSTS:
        raise ValueError(
            f"LANGFUSE_BASE_URL must be on this machine ({', '.join(sorted(LOCAL_HOSTS))}); "
            "traces hold questions and abstracts"
        )
    if parts.username or parts.password:
        raise ValueError("LANGFUSE_BASE_URL must not contain a user name or password")
    return url


def _exporter(base_url: str, public_key: str, secret_key: str) -> Any:
    """Like the SDK's own exporter, but it ignores proxy settings and follows no redirects."""
    import base64

    import requests
    from langfuse import __version__
    from opentelemetry.exporter.otlp.proto.http import Compression
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    session = requests.Session()
    session.trust_env = False  # no HTTP_PROXY, and no ~/.netrc
    session.max_redirects = 0  # a redirect is an error
    login = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    return OTLPSpanExporter(
        endpoint=f"{base_url.rstrip('/')}/api/public/otel/v1/traces",
        headers={
            "Authorization": f"Basic {login}",
            "x-langfuse-sdk-name": "python",
            "x-langfuse-sdk-version": __version__,
            "x-langfuse-public-key": public_key,
            "x-langfuse-ingestion-version": "4",
        },
        timeout=10,
        compression=Compression.Gzip,
        session=session,
    )


def make_client(env: Mapping[str, str] | None = None, **options: Any) -> Any | None:
    """A Langfuse client for the local server, or None if tracing isn't configured. A partly
    configured one is an error. `options` replace parts of the client (used by the tests).

    - Nothing uses a proxy or follows a redirect, so traces and prompts stay on this machine.
    - The client has its own trace provider, so other OpenTelemetry exporters in the same
      process don't receive its traces.
    """
    env = os.environ if env is None else env
    # LANGFUSE_HOST is the SDK's older name for the address. It isn't used here, and refusing it
    # avoids confusion about where traces would go.
    if env.get("LANGFUSE_HOST"):
        raise ValueError("use LANGFUSE_BASE_URL, not LANGFUSE_HOST")
    keys = [env.get(k, "") for k in KEYS]
    base_url = env.get("LANGFUSE_BASE_URL", "")
    if not any(keys) and not base_url:
        return None
    if not all(keys) or not base_url:
        raise ValueError(f"tracing needs {', '.join(KEYS)} and LANGFUSE_BASE_URL together")
    check_local(base_url)

    import httpx
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider

    public_key, secret_key = keys
    defaults = {
        "httpx_client": httpx.Client(timeout=10, trust_env=False, follow_redirects=False),
        "tracer_provider": TracerProvider(),
    }
    if "span_exporter" not in options:
        defaults["span_exporter"] = _exporter(base_url, public_key, secret_key)
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=base_url,
        **{**defaults, **options},
    )


def make_tracer(client: Any | None) -> Tracer:
    return LangfuseTracer(client) if client is not None else NullTracer()
