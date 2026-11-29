"""Results page built from a tiny fixture of result files (no models, no Qdrant)."""

import json
import re

import pytest

from clinical_rag.report import ROWS, build, by_hardware, collect
from clinical_rag.site import LABEL_WIDTH, build_page, dot_plot, pretty_run


def _summary(system, r1, p95, rerank=False):
    lat = {"search": {"p50": 10.0, "p95": 20.0}, "total": {"p50": p95 / 2, "p95": p95}}
    if rerank:
        lat["rerank"] = {"p50": 50.0, "p95": 80.0}
    return {
        "system": system,
        "n_queries": 3,
        "recall@1": r1,
        "recall@5": 0.9,
        "recall@10": 0.95,
        "recall@20": 0.97,
        "mrr@10": 0.8,
        "ndcg@10": 0.85,
        "latency_ms": lat,
    }


@pytest.fixture
def results(tmp_path):
    stems: dict[str, list] = {}
    for i, (_, stem, system) in enumerate(ROWS):
        stems.setdefault(stem, []).append(
            _summary(system, 0.70 + i * 0.01, 30.0 + 10 * i, "+rerank" in system)
        )
    hw = {"gpu": "Test GPU <8GB>", "gpu_vram_gb": 8.0, "platform": "TestOS"}
    for stem, summaries in stems.items():
        (tmp_path / f"{stem}.json").write_text(
            json.dumps({"meta": {"hardware": hw, "device": "cuda"}, "summaries": summaries})
        )
    (tmp_path / "m1_significance_holm.json").write_text(
        json.dumps(
            [
                {
                    "base": "m1_retrieval_bm25",
                    "new": "m1_retrieval_dense",
                    "recall@1_diff": 0.029,
                    "p_value": 0.021,
                    "p_holm": 0.086,
                }
            ]
        )
    )
    return tmp_path


def test_collect_matches_rows(results):
    rows = collect(results)
    assert [r["label"] for r in rows] == [label for label, _, _ in ROWS]
    assert {r["hardware"] for r in rows} == {"Test GPU <8GB> (8.0 GB), TestOS; device cuda, fp16"}


@pytest.fixture
def two_machines(results):
    """The MiniLM rows ran on a second set-up (a Mac, on the CPU)."""
    path = results / "m2_rerank_ms-marco-MiniLM-L6-v2.json"
    data = json.loads(path.read_text())
    data["meta"] = {
        "hardware": {"chip": "Apple M4", "memory_gb": 16, "platform": "macOS"},
        "device": "cpu",
        "dense_dtype": "fp32",
    }
    path.write_text(json.dumps(data))
    return results


MAC_LABEL = "Apple M4 (16 GB), macOS; device cpu, fp32"


def test_each_machine_gets_its_own_rows(two_machines):
    groups = by_hardware(collect(two_machines))
    laptop, mac = groups.values()
    assert list(groups)[1] == MAC_LABEL
    assert {r["source"] for r in mac} == {"m2_rerank_ms-marco-MiniLM-L6-v2"}
    assert len(laptop) + len(mac) == len(ROWS)


def test_markdown_has_one_labelled_table_per_machine(two_machines):
    laptop, mac = build(two_machines).split("| Pipeline |")[1:]
    assert "Hardware: Test GPU" in laptop and "MiniLM" not in laptop
    assert f"Hardware: {MAC_LABEL}." in mac and "BM25" not in mac


def test_page_has_one_labelled_section_per_machine(two_machines):
    page = build_page(two_machines)
    intro, laptop, mac = page.split("<h2>Results: ")
    assert "Measured on: Test GPU" in intro
    assert laptop.startswith("Test GPU") and "MiniLM" not in laptop
    mac = mac.split("<h2>")[0]  # up to the significance section
    assert mac.startswith(f"{MAC_LABEL}</h2>") and "BM25" not in mac
    assert "laptop" not in page  # nothing about the hardware is hard-coded


def test_page_numbers_come_from_results(results):
    page = build_page(results)
    best = 0.70 + (len(ROWS) - 1) * 0.01
    assert f"{best:.3f} Recall@1" in page  # hero = best row
    assert page.count("<tr><td>") == len(ROWS) + 1  # table rows + 1 significance row
    assert "Dense vs BM25" in page and "+2.9" in page and "0.086" in page
    assert "Test GPU &lt;8GB&gt;" in page  # escaped
    assert page.count('class="dot"') == 2 * len(ROWS)  # two dot plots


def test_significance_tables_are_labelled_by_machine(two_machines):
    path = two_machines / "m1_significance_holm.json"
    (row,) = json.loads(path.read_text())
    mac_run = "m2_rerank_ms-marco-MiniLM-L6-v2_hybrid_dbsf+rerank"
    path.write_text(
        json.dumps(
            [
                row,
                {**row, "base": mac_run, "new": mac_run + "_parent"},
                {**row, "new": mac_run},
                {**row, "new": "deleted_run"},
            ]
        )
    )
    tables = build_page(two_machines).split("Runs on: ")[1:]
    labels = [t.split("</p>")[0] for t in tables]
    laptop = "Test GPU &lt;8GB&gt; (8.0 GB), TestOS; device cuda, fp16"
    assert labels == [
        laptop,
        MAC_LABEL,
        f"different set-ups: {MAC_LABEL} vs {laptop}",
        f"different set-ups: hardware not recorded vs {laptop}",
    ]
    assert [t.count("<tr><td>") for t in tables] == [1, 1, 1, 1]


def test_page_without_significance_files(results):
    (results / "m1_significance_holm.json").unlink()
    assert "Is it significant?" not in build_page(results)


def test_dot_plot_positions_within_axis():
    rows = [{"label": "a", "v": 0.6}, {"label": "b", "v": 0.95}]
    svg = dot_plot(rows, lambda r: r["v"], ".2f", 0.6, 0.95, [0.6, 0.95])
    xs = [float(x) for x in re.findall(r'cx="([\d.]+)"', svg)]
    assert xs == [330.0, 890.0]  # label column 330 px, plot 560 px wide
    assert "<title>a: 0.60</title>" in svg


def test_pretty_run():
    assert pretty_run("m1_retrieval_hybrid_dbsf") == "Hybrid DBSF"
    assert pretty_run("m2_rerank_MedCPT-Cross-Encoder_hybrid_dbsf+rerank_parent") == (
        "Hybrid DBSF + MedCPT (abstracts)"
    )
    assert pretty_run("m2_rerank_bge-reranker-base_hybrid_dbsf+rerank") == (
        "Hybrid DBSF + bge-reranker-base (chunks)"
    )
    mac = "m3_retrieval_mac_hybrid_dbsf"
    assert pretty_run(mac) == "Hybrid DBSF"
    assert pretty_run(f"{mac}+rerank_parent") == "Hybrid DBSF + MedCPT (abstracts)"
    assert pretty_run(f"{mac}+rerank_parent@rewrite") == (
        "Rewritten query + Hybrid DBSF + MedCPT (abstracts)"
    )
    assert pretty_run("something_else") == "something_else"


def test_rewrite_rows_say_how_they_were_measured(results):
    path = results / "m3_retrieval_mac.json"
    data = json.loads(path.read_text())
    data["meta"]["hardware"] = {"chip": "Apple M4", "memory_gb": 16, "platform": "macOS"}
    rewrites = {"model": "Qwen", "backend": "mlx", "generator_hardware": "M4 & bf16"}
    data["meta"] |= {"device": "mps", "dense_dtype": "fp32", "rewrites": rewrites}
    path.write_text(json.dumps(data))
    laptop, mac = build(results).split("| Pipeline |")[1:]
    note = "Queries were rewritten by Qwen (mlx; M4 & bf16) in an earlier run."
    assert note in mac and note not in laptop
    assert "so that total wasn't measured in one go." in mac
    page = build_page(results)
    _, laptop, mac = page.split("<h2>Results: ")
    page_note = "Queries were rewritten by Qwen (mlx; M4 &amp; bf16)"
    assert mac.startswith("Apple M4") and page_note in mac and page_note not in laptop
    assert "total wasn&#x27;t measured in one go." in mac


def test_markdown_table_uses_the_same_rows(results):
    md = build(results)
    data_rows = [ln for ln in md.splitlines()[2:] if ln.startswith("| ")]  # after header + |---|
    assert len(data_rows) == len(ROWS)


def test_dot_plot_clamps_out_of_range_values():
    svg = dot_plot([{"label": "low", "v": 0.1}], lambda r: r["v"], ".1f", 0.6, 1.0, [0.6, 1.0])
    assert re.findall(r'cx="([\d.]+)"', svg) == ["330.0"]  # pinned to the axis start


def test_page_counts_come_from_results(results):
    page = build_page(results)
    assert "Share of the 3 questions" in page  # n_queries from the fixture
    assert "up from 0.700 for BM25" in page  # BM25 found by system id


def test_labels_fit_the_chart():
    """About 7 px per character at 12 px: labels must fit left of the plot, and the last tick
    label must fit on the right."""
    for label, _, _ in ROWS:
        assert len(label) * 7 <= LABEL_WIDTH - 12, label
    svg = dot_plot([{"v": 1.0, "label": "a"}], lambda r: r["v"], ".0f", 0, 2000, [0, 2000], " ms")
    width = float(re.search(r'viewBox="0 0 (\d+) ', svg).group(1))
    last_tick = float(re.findall(r'<text x="([\d.]+)"[^>]*>2000 ms</text>', svg)[0])
    assert last_tick + len("2000 ms") * 7 / 2 <= width
