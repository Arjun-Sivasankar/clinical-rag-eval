"""Every port published by the Compose files in the repo root must be bound to localhost."""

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
