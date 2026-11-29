"""Hardware detection and the labels shown next to results."""

import pytest

from clinical_rag import hardware
from clinical_rag.hardware import describe, hardware_info, machine

LAPTOP = {"gpu": "RTX 5060", "gpu_vram_gb": 8.0, "platform": "Windows-11"}
MAC = {"chip": "Apple M4", "memory_gb": 16, "platform": "macOS-26.3"}


def test_machine():
    assert machine(LAPTOP) == "RTX 5060 (8.0 GB), Windows-11"
    assert machine(MAC) == "Apple M4 (16 GB), macOS-26.3"
    assert machine({"platform": "Linux", "cpu": "Xeon"}) == "CPU only (Xeon), Linux"
    assert machine({"platform": "Linux"}) == "CPU only (model not recorded), Linux"


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        # M1 and M2 files have no dense precision: fp16 on CUDA, as the code ran then
        ({"hardware": LAPTOP, "device": "cuda"}, "device cuda, fp16"),
        ({"hardware": LAPTOP, "device": "cuda", "reranker": "x"}, "device cuda, fp16"),
        ({"hardware": LAPTOP, "device": "cuda:1"}, "device cuda:1, fp32"),
        (
            {"hardware": MAC, "device": "cpu", "dense_dtype": "fp32", "reranker": ""},
            "device cpu, fp32",
        ),
        (
            {
                "hardware": MAC,
                "device": "mps",
                "dense_dtype": "fp32",
                "reranker": "x",
                "reranker_dtype": "fp16",
            },
            "device mps, encoder fp32, reranker fp16",
        ),
    ],
)
def test_describe_device_and_precision(meta, expected):
    assert describe(meta) == f"{machine(meta['hardware'])}; {expected}"


def test_describe_without_device():
    assert describe({"hardware": MAC}) == machine(MAC)


# These call _mac_info, not hardware_info: patching platform.system changes it for the whole
# process, and importing torch on Linux while it says "Darwin" would load a macOS library.
def test_mac_chip_and_memory(monkeypatch):
    values = {"machdep.cpu.brand_string": "Apple M4", "hw.memsize": str(16 * 2**30)}
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware, "_sysctl", values.get)
    assert hardware._mac_info() == {"chip": "Apple M4", "memory_gb": 16}


def test_failed_sysctl_is_left_out(monkeypatch):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware, "_sysctl", lambda name: None)
    assert hardware._mac_info() == {}


def test_no_mac_info_on_other_systems(monkeypatch):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    assert hardware._mac_info() == {}


def test_hardware_info_has_the_basics():
    assert {"platform", "python", "cpu"} <= hardware_info().keys()
