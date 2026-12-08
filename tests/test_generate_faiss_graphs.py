"""
Tests for faiss/generate_faiss_graphs.py.

That script has no main() guard: it reads summary CSVs and draws plots as soon as it
is imported, and it creates results/archive/... under the repo root. So it is run as
a subprocess inside the throwaway `mini_repo` copy, never imported in-process.
"""

import os
import subprocess
import sys

import pytest

import faiss_config
from conftest import make_trials

SUFFIX = "tiny"
ARCHIVE = ("results", "archive", "teammate_runs", "faiss")

EXPECTED_PNGS = [
    f"faiss_selectivity_qps_{SUFFIX}.png",
    f"faiss_selectivity_latency_{SUFFIX}.png",
    f"faiss_selectivity_recall_{SUFFIX}.png",
    f"faiss_concurrency_qps_{SUFFIX}.png",
    f"faiss_concurrency_latency_{SUFFIX}.png",
    f"faiss_ef_sweep_recall_vs_latency_{SUFFIX}.png",
    f"faiss_cold_warm_latency_{SUFFIX}.png",
]


def archive_dir(root):
    return root.joinpath(*ARCHIVE)


def write_summaries(root, only=None):
    """Write synthetic summary CSVs (same columns the real benchmarks emit)."""
    out = archive_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    summarize = faiss_config.summarize_trials
    base = {"backend": "faiss", "dataset": SUFFIX}
    sel_metrics = ["p99_ms", "qps", "recall_at_10"]

    tables = {
        "selectivity": summarize(
            make_trials(
                [dict(base, strategy=s, filter=f)
                 for s in ("pre_filter", "post_filter")
                 for f in ("unfiltered", "50pct", "10pct", "1pct")],
                sel_metrics,
            ),
            ["backend", "dataset", "strategy", "filter"], sel_metrics,
        ),
        "concurrency": summarize(
            make_trials([dict(base, clients=c) for c in (1, 4, 8, 16, 32)], ["p99_ms", "qps"]),
            ["backend", "dataset", "clients"], ["p99_ms", "qps"],
        ),
        "ef_sweep": summarize(
            make_trials([dict(base, ef_search=e) for e in (10, 25, 50, 100, 200)],
                        ["p99_ms", "recall_at_10"]),
            ["backend", "dataset", "ef_search"], ["p99_ms", "recall_at_10"],
        ),
        "cold_warm": summarize(
            make_trials([dict(base, state=s) for s in ("cold", "warm")],
                        ["index_load_ms", "p50_ms", "p95_ms", "p99_ms"]),
            ["backend", "dataset", "state"], ["index_load_ms", "p50_ms", "p95_ms", "p99_ms"],
        ),
    }
    for name, df in tables.items():
        if only is None or name in only:
            df.to_csv(out / f"faiss_{name}_summary_{SUFFIX}.csv", index=False)


def run_graphs(root):
    env = {**os.environ, "MPLBACKEND": "Agg", "DATASET_SUFFIX": SUFFIX}
    return subprocess.run(
        [sys.executable, str(root / "faiss" / "generate_faiss_graphs.py")],
        cwd=root, env=env, capture_output=True, text=True, timeout=300,
    )


def test_all_seven_graphs_are_generated_from_complete_summaries(mini_repo):
    write_summaries(mini_repo)
    proc = run_graphs(mini_repo)

    assert proc.returncode == 0, proc.stderr
    for name in EXPECTED_PNGS:
        png = archive_dir(mini_repo) / name
        assert png.exists() and png.stat().st_size > 5_000, f"missing or empty: {name}"

    assert "Filter selectivity graphs generated" in proc.stdout
    assert "Concurrency graphs generated" in proc.stdout
    assert "efSearch Recall vs. Latency graph generated" in proc.stdout
    assert "Cold vs. Warm graph generated" in proc.stdout
    assert "Skipping" not in proc.stdout


def test_pngs_are_valid_images(mini_repo):
    write_summaries(mini_repo)
    run_graphs(mini_repo)
    for name in EXPECTED_PNGS:
        header = (archive_dir(mini_repo) / name).read_bytes()[:8]
        assert header == b"\x89PNG\r\n\x1a\n", name


def test_missing_summaries_are_skipped_instead_of_crashing(mini_repo):
    proc = run_graphs(mini_repo)  # no summary CSVs at all

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("Skipping") == 4
    assert list(archive_dir(mini_repo).glob("*.png")) == []


def test_one_missing_summary_only_skips_its_own_graphs(mini_repo):
    write_summaries(mini_repo, only={"selectivity", "concurrency", "ef_sweep"})  # no cold_warm
    proc = run_graphs(mini_repo)

    assert proc.returncode == 0, proc.stderr
    assert "Skipping Cold vs. Warm graph" in proc.stdout
    assert proc.stdout.count("Skipping") == 1
    pngs = {p.name for p in archive_dir(mini_repo).glob("*.png")}
    assert pngs == set(EXPECTED_PNGS) - {f"faiss_cold_warm_latency_{SUFFIX}.png"}


def test_graphs_are_written_under_the_archive_folder_only(mini_repo):
    write_summaries(mini_repo)
    run_graphs(mini_repo)
    pngs_elsewhere = [
        p for p in mini_repo.rglob("*.png") if archive_dir(mini_repo) not in p.parents
    ]
    assert pngs_elsewhere == []
