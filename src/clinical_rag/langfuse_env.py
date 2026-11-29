"""Write random secrets for the local Langfuse (`make langfuse-env`). Standard library only."""

from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

RANDOM = (
    "LANGFUSE_POSTGRES_PASSWORD",
    "LANGFUSE_CLICKHOUSE_PASSWORD",
    "LANGFUSE_MINIO_PASSWORD",
    "LANGFUSE_REDIS_PASSWORD",
    "LANGFUSE_SALT",
    "LANGFUSE_ENCRYPTION_KEY",  # must be 64 hex digits
    "LANGFUSE_NEXTAUTH_SECRET",
)


def write_env(path: Path) -> bool:
    """Create `path`, readable only by its owner. An existing file is kept, because Langfuse's
    data can't be read with other secrets. Returns whether the file was created."""
    lines = [
        f"LANGFUSE_PUBLIC_KEY=pk-lf-{secrets.token_hex(16)}",
        f"LANGFUSE_SECRET_KEY=sk-lf-{secrets.token_hex(16)}",
        "LANGFUSE_BASE_URL=http://127.0.0.1:3000",
        *(f"{name}={secrets.token_hex(32)}" for name in RANDOM),
    ]
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with open(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return True


if __name__ == "__main__":
    target = Path(sys.argv[1])
    print(f"{target}: {'created' if write_env(target) else 'kept the existing file'}")
