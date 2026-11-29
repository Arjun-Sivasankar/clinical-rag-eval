"""Every port published by the Compose files in the repo root must be bound to localhost."""

import os
import re

import pytest
import yaml

from clinical_rag.config import REPO_ROOT

COMPOSE_FILES = sorted(
    p
    for p in REPO_ROOT.glob("*compose*")
    if p.suffix in (".yml", ".yaml") and not p.name.startswith(".")
)


def host_ip(port) -> str | None:
    """Host address of a Compose port entry ("ip:host:container" or the long form), if any."""
    if isinstance(port, dict):
        return port.get("host_ip")
    address, sep, _ = str(port).rpartition(":")[0].rpartition(":")
    return address if sep else None


@pytest.mark.parametrize(
    ("port", "expected"),
    [
        ("127.0.0.1:6333:6333", "127.0.0.1"),
        ("0.0.0.0:6333:6333", "0.0.0.0"),
        ("127.0.0.1::6333", "127.0.0.1"),
        ("[::]:6333:6333", "[::]"),
        ("6333:6333", None),
        ("6333", None),
        (6333, None),
        ({"target": 6333, "published": "6333"}, None),
        ({"target": 6333, "published": "6333", "host_ip": "127.0.0.1"}, "127.0.0.1"),
    ],
)
def test_host_ip(port, expected):
    assert host_ip(port) == expected


def test_compose_files_found():
    assert COMPOSE_FILES


@pytest.mark.parametrize("path", COMPOSE_FILES, ids=lambda p: p.name)
def test_ports_are_localhost_only(path):
    services = yaml.safe_load(path.read_text(encoding="utf-8"))["services"]
    for name, service in services.items():
        assert service.get("network_mode") != "host", f"{name} uses the host network"
        for port in service.get("ports", []):
            assert host_ip(port) == "127.0.0.1", f"{name} publishes {port!r} beyond localhost"


def test_langfuse_has_no_default_secrets_open_services_or_telemetry():
    text = (REPO_ROOT / "docker-compose.langfuse.yml").read_text(encoding="utf-8")
    compose = yaml.safe_load(text)
    services = compose["services"]
    assert compose["networks"]["internal"] == {"internal": True}
    assert [name for name, s in services.items() if "ports" in s] == ["langfuse-web"]
    for name, service in services.items():
        assert "@sha256:" in service["image"], f"{name} isn't pinned"
        assert service["mem_limit"] and "restart" not in service
        extra = ["web"] if name == "langfuse-web" else []
        assert service["networks"] == ["internal", *extra]
    for name in ("langfuse-web", "langfuse-worker"):
        assert services[name]["environment"]["TELEMETRY_ENABLED"] == "false"
    # every variable is required (":?"), so nothing starts with an empty or default secret
    used = re.findall(r"[$][{](\w+)([^}]*)[}]", text)
    assert used and all(rest.startswith(":?") for _, rest in used)
    example = (REPO_ROOT / ".env.langfuse.example").read_text(encoding="utf-8")
    # empty, so that Compose refuses a copy of the example file
    values = dict(re.findall(r"^(\w+)=(.*)$", example, re.M))
    assert {name for name, _ in used} <= set(values)
    assert all(values[name] == "" for name, _ in used)
    assert ".env.langfuse" in (REPO_ROOT / ".gitignore").read_text("utf-8").splitlines()


def test_langfuse_secrets_are_random_private_and_kept(tmp_path):
    from clinical_rag.langfuse_env import write_env

    first, second = tmp_path / "a", tmp_path / "b"
    assert write_env(first) and write_env(second)
    values = dict(line.split("=", 1) for line in first.read_text().splitlines())
    example = (REPO_ROOT / ".env.langfuse.example").read_text(encoding="utf-8")
    assert set(values) == set(re.findall(r"^(\w+)=", example, re.M))
    assert values["LANGFUSE_BASE_URL"] == "http://127.0.0.1:3000"
    assert re.fullmatch(r"[0-9a-f]{64}", values["LANGFUSE_ENCRYPTION_KEY"])
    secret = [v for k, v in values.items() if k != "LANGFUSE_BASE_URL"]
    assert len(set(secret)) == len(secret)
    assert not set(secret) & {x.split("=", 1)[1] for x in second.read_text().splitlines()}
    if os.name == "posix":
        assert first.stat().st_mode & 0o077 == 0
    before = first.read_text()
    assert not write_env(first) and first.read_text() == before
