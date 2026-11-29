"""Hardware a run used: what to record, and how to describe it next to the numbers.

Standard library only (torch is imported lazily), so the results page builds without the models.
"""

from __future__ import annotations

import platform
import subprocess


def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, check=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _mac_info() -> dict:
    """Chip and memory on macOS (an Apple GPU has no memory of its own); empty elsewhere."""
    info: dict = {}
    if platform.system() == "Darwin":
        if chip := _sysctl("machdep.cpu.brand_string"):
            info["chip"] = chip
        if memory := _sysctl("hw.memsize"):
            info["memory_gb"] = round(int(memory) / 2**30)
    return info


def _cpu_model() -> str:
    """CPU model name. On Linux platform.processor() is often just the architecture, so read
    /proc/cpuinfo there."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                key, _, value = line.partition(":")
                if key.strip() == "model name" and value.strip():
                    return value.strip()
    except OSError:  # not Linux
        pass
    return platform.processor() or platform.machine()


def hardware_info() -> dict:
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": _cpu_model(),
        **_mac_info(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except ImportError:  # pragma: no cover
        pass
    from importlib.metadata import PackageNotFoundError, version

    for pkg in ("qdrant-client", "sentence-transformers", "fastembed"):
        try:
            info[pkg] = version(pkg)
        except PackageNotFoundError:  # pragma: no cover
            pass
    return info


def machine(hw: dict) -> str:
    """The machine in one phrase, such as 'Apple M4 (16 GB), macOS-26.3'."""
    if hw.get("gpu"):
        name, memory = hw["gpu"], hw.get("gpu_vram_gb")
    elif hw.get("chip"):
        name, memory = hw["chip"], hw.get("memory_gb")
    else:
        name, memory = f"CPU only ({hw.get('cpu') or 'model not recorded'})", None
    size = f" ({memory} GB)" if memory else ""
    return f"{name}{size}, {hw.get('platform', 'unknown platform')}"


def describe(meta: dict) -> str:
    """Machine, device and precision of one results file, from its `meta`.

    Result files written before the precision was saved (M1, M2) ran fp16 on CUDA and fp32 on
    every other device: that is what the encoder and reranker code did ("cuda:1" was fp32 too).
    """
    device = meta.get("device")
    if not device:
        return machine(meta["hardware"])
    default = "fp16" if device == "cuda" else "fp32"
    dense = meta.get("dense_dtype") or default
    reranker = (meta.get("reranker_dtype") or default) if meta.get("reranker") else dense
    precision = dense if dense == reranker else f"encoder {dense}, reranker {reranker}"
    return f"{machine(meta['hardware'])}; device {device}, {precision}"
