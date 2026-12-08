"""
Tests for the FAISS benchmark scripts:
bench_selectivity, bench_ef_sweep, bench_cold_warm, bench_concurrency,
bench_scale, and load_and_index.

Two kinds of tests:
  * unit tests on the helper functions (run_prefilter, run_postfilter, run_pass,
    worker_task, get_scales), using a 300-vector index or a fake index object
  * smoke tests that run each script's main() on a tiny synthetic dataset and
    check the CSVs it writes (names, row counts, columns, value ranges)
"""

import subprocess
import sys
import threading
import time

import faiss
import numpy as np
import pandas as pd
import pytest

import bench_cold_warm
import bench_concurrency
import bench_ef_sweep
import bench_scale
import bench_selectivity
import faiss_config
import load_and_index
from conftest import FILTER_NAMES, K, exact_topk

SUMMARY_STATS = ("median", "iqr", "std", "min", "max")


def read_csv(results_dir, name):
    return pd.read_csv(results_dir / name)


# =========================================================================== #
# bench_selectivity: run_prefilter / run_postfilter
# =========================================================================== #
@pytest.fixture
def half_mask():
    mask = np.zeros(300, dtype=bool)
    mask[::2] = True  # even rows are eligible
    return mask


def test_filters_constant_lists_the_four_selectivities_in_order():
    assert [name for name, _ in bench_selectivity.FILTERS] == FILTER_NAMES
    assert dict(bench_selectivity.FILTERS)["unfiltered"] is None
    assert dict(bench_selectivity.FILTERS)["1pct"] == "sel_1pct"


def test_prefilter_without_selector_matches_a_plain_search(small_index):
    index, vecs = small_index
    queries = vecs[:5]
    lat, retrieved = bench_selectivity.run_prefilter(index, queries, None)

    _, expected = index.search(queries, K, params=faiss.SearchParametersHNSW(efSearch=50))
    np.testing.assert_array_equal(retrieved, expected)
    assert lat.shape == (5,) and (lat > 0).all()
    assert retrieved.shape == (5, K) and retrieved.dtype == np.int64


def test_prefilter_with_selector_only_returns_eligible_ids(small_index, half_mask):
    index, vecs = small_index
    selector = faiss.IDSelectorBatch(np.flatnonzero(half_mask).astype(np.int64))
    _, retrieved = bench_selectivity.run_prefilter(index, vecs[:20], selector)

    found = retrieved[retrieved >= 0]
    assert found.size > 0
    assert half_mask[found].all()


def test_prefilter_returns_full_rows_when_half_the_corpus_is_eligible(small_index, half_mask):
    index, vecs = small_index
    selector = faiss.IDSelectorBatch(np.flatnonzero(half_mask).astype(np.int64))
    _, retrieved = bench_selectivity.run_prefilter(index, vecs[:20], selector)
    assert (retrieved >= 0).all()


def test_postfilter_without_mask_is_a_plain_top_k(small_index):
    index, vecs = small_index
    queries = vecs[:5]
    lat, retrieved = bench_selectivity.run_postfilter(index, queries, None)

    _, expected = index.search(queries, K, params=faiss.SearchParametersHNSW(efSearch=50))
    np.testing.assert_array_equal(retrieved, expected)
    assert lat.shape == (5,) and (lat > 0).all()


def test_postfilter_keeps_only_eligible_ids_in_rank_order(small_index, half_mask):
    index, vecs = small_index
    queries = vecs[:8]
    _, retrieved = bench_selectivity.run_postfilter(index, queries, half_mask)

    # Reference: top-100 at efSearch=100, drop ineligible, keep the first K.
    _, top100 = index.search(queries, 100, params=faiss.SearchParametersHNSW(efSearch=100))
    for i in range(len(queries)):
        expected = [int(x) for x in top100[i] if x >= 0 and half_mask[x]][:K]
        got = [int(x) for x in retrieved[i] if x >= 0]
        assert got == expected


def test_postfilter_pads_with_minus_one_when_too_few_survive(small_index):
    index, vecs = small_index
    mask = np.zeros(300, dtype=bool)
    mask[:3] = True  # only 3 eligible rows exist
    _, retrieved = bench_selectivity.run_postfilter(index, vecs[:6], mask)

    for row in retrieved:
        valid = row[row >= 0]
        assert len(valid) <= 3
        assert mask[valid].all()
        # Padding is contiguous at the end of the row.
        assert (row[len(valid):] == -1).all()


def test_postfilter_with_empty_mask_returns_only_padding(small_index):
    index, vecs = small_index
    _, retrieved = bench_selectivity.run_postfilter(index, vecs[:4], np.zeros(300, dtype=bool))
    assert (retrieved == -1).all()


def test_postfilter_with_all_true_mask_equals_the_unfiltered_top_k(small_index):
    index, vecs = small_index
    queries = vecs[:5]
    _, filtered = bench_selectivity.run_postfilter(index, queries, np.ones(300, dtype=bool))
    _, top100 = index.search(queries, 100, params=faiss.SearchParametersHNSW(efSearch=100))
    np.testing.assert_array_equal(filtered, top100[:, :K])


def test_postfilter_survives_an_index_smaller_than_the_over_fetch_size():
    # ntotal (60) < 100: FAISS pads the result with -1, which must be skipped.
    rng = np.random.default_rng(3)
    vecs = rng.standard_normal((60, 16)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    index = faiss_config.build_hnsw_index(vecs)
    mask = np.ones(60, dtype=bool)

    _, retrieved = bench_selectivity.run_postfilter(index, vecs[:3], mask)
    assert retrieved.shape == (3, K)
    assert (retrieved >= 0).all() and (retrieved < 60).all()


def test_prefilter_beats_postfilter_recall_on_a_tight_filter(point_at, dataset):
    """The headline result on slide 8: at 1% selectivity post-filtering collapses."""
    point_at(bench_selectivity)
    passages, queries, meta = faiss_config.load_artifacts(need_passages=True)
    index = faiss_config.build_hnsw_index(passages)
    mask = meta["sel_1pct"].to_numpy(dtype=bool)
    gt = faiss_config.load_ground_truth("1pct")
    selector = faiss.IDSelectorBatch(np.ascontiguousarray(np.flatnonzero(mask), dtype=np.int64))

    _, pre = bench_selectivity.run_prefilter(index, queries, selector)
    _, post = bench_selectivity.run_postfilter(index, queries, mask)
    pre_recall = faiss_config.compute_recall_at_k(pre, gt)
    post_recall = faiss_config.compute_recall_at_k(post, gt)

    assert post_recall < 0.5  # top-100 of 1,000 can hold only ~10% of the 10 eligible rows
    assert pre_recall > post_recall


# =========================================================================== #
# bench_selectivity.main
# =========================================================================== #
def test_selectivity_main_writes_trials_and_summary(point_at, dataset):
    point_at(bench_selectivity)
    bench_selectivity.main()

    trials = read_csv(dataset.results_dir, "faiss_selectivity_trials_tiny.csv")
    summary = read_csv(dataset.results_dir, "faiss_selectivity_summary_tiny.csv")

    # 2 strategies x 4 filters x 2 trials
    assert len(trials) == 2 * 4 * 2
    assert set(trials["strategy"]) == {"pre_filter", "post_filter"}
    assert set(trials["filter"]) == set(FILTER_NAMES)
    assert (trials["backend"] == "faiss").all() and (trials["docker_ram_mb"] == 0.0).all()
    assert trials["recall_at_10"].between(0.0, 1.0).all()
    assert (trials["p50_ms"] > 0).all() and (trials["qps"] > 0).all()
    assert (trials["p50_ms"] <= trials["p99_ms"]).all()

    assert len(summary) == 2 * 4
    assert (summary["n_trials"] == 2).all()
    for stat in SUMMARY_STATS:
        assert f"recall_at_10_{stat}" in summary.columns


def test_selectivity_main_unfiltered_recall_is_high_and_1pct_postfilter_is_low(point_at, dataset):
    point_at(bench_selectivity)
    bench_selectivity.main()
    summary = read_csv(dataset.results_dir, "faiss_selectivity_summary_tiny.csv")

    def recall(strategy, flt):
        row = summary[(summary["strategy"] == strategy) & (summary["filter"] == flt)]
        return float(row["recall_at_10_median"].iloc[0])

    assert recall("pre_filter", "unfiltered") >= 0.9
    assert recall("post_filter", "unfiltered") >= 0.9
    assert recall("post_filter", "1pct") < 0.5


# =========================================================================== #
# bench_ef_sweep
# =========================================================================== #
def test_ef_sweep_values_are_the_documented_grid():
    assert bench_ef_sweep.EF_VALUES == [10, 25, 50, 100, 200]


def test_ef_sweep_main_writes_one_row_per_ef_per_trial(point_at, dataset):
    point_at(bench_ef_sweep)
    bench_ef_sweep.main()

    trials = read_csv(dataset.results_dir, "faiss_ef_sweep_trials_tiny.csv")
    summary = read_csv(dataset.results_dir, "faiss_ef_sweep_summary_tiny.csv")

    assert len(trials) == 5 * 2
    assert sorted(trials["ef_search"].unique()) == [10, 25, 50, 100, 200]
    assert trials["recall_at_10"].between(0.0, 1.0).all()
    assert (trials["p99_ms"] >= trials["p50_ms"]).all()

    assert len(summary) == 5
    assert list(summary["ef_search"]) == [10, 25, 50, 100, 200]
    assert (summary["n_trials"] == 2).all()


def test_ef_sweep_recall_does_not_get_worse_with_more_search_effort(point_at, dataset):
    point_at(bench_ef_sweep)
    bench_ef_sweep.main()
    summary = read_csv(dataset.results_dir, "faiss_ef_sweep_summary_tiny.csv").set_index("ef_search")

    assert summary.loc[200, "recall_at_10_median"] >= summary.loc[10, "recall_at_10_median"]
    assert summary.loc[200, "recall_at_10_median"] >= 0.95


# =========================================================================== #
# bench_cold_warm
# =========================================================================== #
def test_run_pass_returns_one_latency_per_query(small_index):
    index, vecs = small_index
    lat = bench_cold_warm.run_pass(index, vecs[:7])
    assert lat.shape == (7,)
    assert (lat > 0).all()


def test_cold_warm_main_writes_cold_and_warm_rows(point_at, dataset):
    point_at(bench_cold_warm)
    bench_cold_warm.main()

    trials = read_csv(dataset.results_dir, "faiss_cold_warm_trials_tiny.csv")
    summary = read_csv(dataset.results_dir, "faiss_cold_warm_summary_tiny.csv")

    assert len(trials) == 2 * 2  # cold + warm, 2 trials
    assert set(trials["state"]) == {"cold", "warm"}

    cold = trials[trials["state"] == "cold"]
    warm = trials[trials["state"] == "warm"]
    assert (cold["index_load_ms"] > 0).all()  # real disk load was timed
    assert (warm["index_load_ms"] == 0.0).all()  # no load in the warm phase
    assert (cold["first_query_ms"] > 0).all() and (warm["first_query_ms"] > 0).all()

    assert sorted(summary["state"]) == ["cold", "warm"]
    for stat in SUMMARY_STATS:
        assert f"first_query_ms_{stat}" in summary.columns
        assert f"index_load_ms_{stat}" in summary.columns


def test_cold_warm_main_removes_its_temporary_index_file(point_at, dataset):
    point_at(bench_cold_warm)
    bench_cold_warm.main()
    assert list(dataset.data_dir.glob("temp_hnsw_*.index")) == []


def test_cold_warm_main_removes_temp_index_even_if_loading_fails(point_at, dataset, monkeypatch):
    point_at(bench_cold_warm)

    def boom(_path):
        raise RuntimeError("simulated read failure")

    monkeypatch.setattr(faiss, "read_index", boom)
    with pytest.raises(RuntimeError, match="simulated read failure"):
        bench_cold_warm.main()
    assert list(dataset.data_dir.glob("temp_hnsw_*.index")) == []


# =========================================================================== #
# bench_concurrency
# =========================================================================== #
class FakeIndex:
    """Stands in for a FAISS index: records concurrency and which queries arrive."""

    def __init__(self, service_s=0.005):
        self.service_s = service_s
        self.active = 0
        self.max_active = 0
        self.seen = []
        self._lock = threading.Lock()

    def search(self, q, k):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.seen.append(float(q[0, 0]))
        time.sleep(self.service_s)
        with self._lock:
            self.active -= 1


def run_clients(index, q_vecs, n_clients, slots):
    sem = threading.BoundedSemaphore(slots)
    results = [None] * n_clients

    def go(i):
        results[i] = bench_concurrency.worker_task(index, q_vecs, sem)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(n_clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def test_client_counts_are_the_documented_sweep():
    assert bench_concurrency.CLIENT_COUNTS == [1, 4, 8, 16, 32]
    assert bench_concurrency.QUERIES_PER_CLIENT == 50


def test_worker_task_returns_one_latency_per_query(monkeypatch):
    monkeypatch.setattr(bench_concurrency, "QUERIES_PER_CLIENT", 6)
    q_vecs = np.arange(12, dtype=np.float32).reshape(4, 3)
    lat = run_clients(FakeIndex(service_s=0.001), q_vecs, 1, 4)[0]
    assert len(lat) == 6
    assert all(x > 0 for x in lat)


def test_worker_task_cycles_through_the_query_set(monkeypatch):
    monkeypatch.setattr(bench_concurrency, "QUERIES_PER_CLIENT", 7)
    q_vecs = np.arange(3, dtype=np.float32).reshape(3, 1)  # first values: 0, 1, 2
    index = FakeIndex(service_s=0)
    run_clients(index, q_vecs, 1, 1)
    assert index.seen == [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0]


def test_worker_task_never_exceeds_the_search_slot_limit(monkeypatch):
    monkeypatch.setattr(bench_concurrency, "QUERIES_PER_CLIENT", 4)
    q_vecs = np.zeros((2, 3), dtype=np.float32)
    index = FakeIndex(service_s=0.005)
    run_clients(index, q_vecs, n_clients=12, slots=4)
    assert 1 <= index.max_active <= 4


def test_worker_task_latency_includes_time_spent_queueing(monkeypatch):
    # One slot, three clients, 10 ms of service each: the last client waits ~20 ms
    # before its first search even starts, and that wait must show up in latency.
    monkeypatch.setattr(bench_concurrency, "QUERIES_PER_CLIENT", 1)
    q_vecs = np.zeros((1, 3), dtype=np.float32)
    results = run_clients(FakeIndex(service_s=0.010), q_vecs, n_clients=3, slots=1)
    all_lat = [x for r in results for x in r]
    assert max(all_lat) >= 15.0
    assert min(all_lat) >= 9.0  # nobody is faster than the service time itself


def test_concurrency_main_reports_expected_queries_per_client_count(point_at, dataset, monkeypatch):
    point_at(bench_concurrency)
    monkeypatch.setattr(bench_concurrency, "CLIENT_COUNTS", [1, 4])
    monkeypatch.setattr(bench_concurrency, "QUERIES_PER_CLIENT", 5)
    bench_concurrency.main()

    trials = read_csv(dataset.results_dir, "faiss_concurrency_trials_tiny.csv")
    summary = read_csv(dataset.results_dir, "faiss_concurrency_summary_tiny.csv")

    assert len(trials) == 2 * 2  # 2 client counts x 2 trials
    assert (trials["total_queries"] == trials["clients"] * 5).all()
    assert (trials["qps"] > 0).all() and (trials["p50_ms"] <= trials["p99_ms"]).all()
    assert (trials["docker_ram_mb"] == 0.0).all() and (trials["faiss_ram_mb"] >= 0).all()

    assert list(summary["clients"]) == [1, 4]
    assert (summary["n_trials"] == 2).all()


def test_concurrency_main_limits_active_searches_to_the_faiss_thread_budget(point_at, dataset, monkeypatch):
    point_at(bench_concurrency)
    monkeypatch.setattr(bench_concurrency, "CLIENT_COUNTS", [1])
    monkeypatch.setattr(bench_concurrency, "QUERIES_PER_CLIENT", 2)

    real = threading.BoundedSemaphore
    slots_requested = []

    def spy(value=1):
        slots_requested.append(value)
        return real(value)

    monkeypatch.setattr(bench_concurrency.threading, "BoundedSemaphore", spy)
    bench_concurrency.main()
    assert slots_requested == [faiss_config.FAISS_THREADS]


# =========================================================================== #
# bench_scale
# =========================================================================== #
def test_default_scales_are_the_documented_trec_covid_sizes():
    assert bench_scale.DEFAULT_SCALES == ["50k", "100k", "full171k"]


def test_get_scales_defaults_when_env_is_unset(monkeypatch):
    monkeypatch.delenv("SCALE_DATASETS", raising=False)
    assert bench_scale.get_scales() == ["50k", "100k", "full171k"]


def test_get_scales_defaults_when_env_is_empty(monkeypatch):
    monkeypatch.setenv("SCALE_DATASETS", "")
    assert bench_scale.get_scales() == ["50k", "100k", "full171k"]


def test_get_scales_parses_and_trims_a_comma_list(monkeypatch):
    monkeypatch.setenv("SCALE_DATASETS", " 50k, 250k ,500k ")
    assert bench_scale.get_scales() == ["50k", "250k", "500k"]


def test_get_scales_drops_empty_entries(monkeypatch):
    monkeypatch.setenv("SCALE_DATASETS", "50k,,100k,")
    assert bench_scale.get_scales() == ["50k", "100k"]


def test_run_single_scale_returns_one_row_per_trial(point_at, dataset):
    point_at(bench_scale)
    df = bench_scale.run_single_scale("tiny")

    assert len(df) == 2
    assert list(df["trial"]) == [1, 2]
    assert (df["dataset"] == "tiny").all()
    assert (df["num_docs"] == len(dataset.passages)).all()
    assert (df["backend"] == "faiss").all() and (df["docker_ram_mb"] == 0.0).all()
    assert df["recall_at_10"].between(0.0, 1.0).all()
    assert (df["faiss_ram_mb"] >= 0).all()
    # The index is built once per scale, so build time is shared across its trials.
    assert df["index_build_s"].nunique() == 1 and df["index_build_s"].iloc[0] > 0


def test_single_scale_flag_writes_only_the_requested_csv(point_at, dataset, monkeypatch, tmp_path):
    point_at(bench_scale)
    out = tmp_path / "one_scale.csv"
    monkeypatch.setattr(sys, "argv", ["bench_scale.py", "--single-scale", "tiny", "--out-csv", str(out)])
    bench_scale.main()

    assert len(pd.read_csv(out)) == 2
    # The --single-scale path must not write the combined summary files.
    assert not (dataset.results_dir / "faiss_scale_summary.csv").exists()
    assert not (dataset.results_dir / "faiss_scale_trials.csv").exists()


def _run_script(root, script, env_extra):
    import os

    env = {**os.environ, "MPLBACKEND": "Agg", **env_extra}
    return subprocess.run(
        [sys.executable, str(root / "faiss" / script)],
        cwd=root, env=env, capture_output=True, text=True, timeout=300,
    )


def test_scale_script_runs_each_scale_in_its_own_process(mini_repo):
    proc = _run_script(mini_repo, "bench_scale.py", {"SCALE_DATASETS": "tiny_a,tiny_b", "NUM_TRIALS": "2"})
    assert proc.returncode == 0, proc.stderr

    results = mini_repo / "results"
    trials = pd.read_csv(results / "faiss_scale_trials.csv")
    summary = pd.read_csv(results / "faiss_scale_summary.csv")

    assert set(trials["dataset"]) == {"tiny_a", "tiny_b"}
    assert len(trials) == 2 * 2
    assert len(summary) == 2 and (summary["n_trials"] == 2).all()
    # Per-scale temp CSVs are cleaned up.
    assert list(results.glob(".tmp_faiss_scale_*.csv")) == []


def test_scale_script_fails_loudly_and_cleans_up_for_a_missing_dataset(mini_repo):
    proc = _run_script(mini_repo, "bench_scale.py", {"SCALE_DATASETS": "does_not_exist", "NUM_TRIALS": "2"})
    assert proc.returncode != 0
    results = mini_repo / "results"
    assert list(results.glob(".tmp_faiss_scale_*.csv")) == []
    assert not (results / "faiss_scale_summary.csv").exists()


# =========================================================================== #
# load_and_index
# =========================================================================== #
def test_load_and_index_writes_a_single_row_build_report(point_at, dataset):
    point_at(load_and_index)
    load_and_index.main()

    df = read_csv(dataset.results_dir, "faiss_index_build_tiny.csv")
    assert len(df) == 1
    row = df.iloc[0]

    assert list(df.columns) == [
        "backend", "dataset", "num_docs", "index_build_s",
        "faiss_ram_mb", "docker_ram_mb", "docker_cpu_pct",
    ]
    assert row["backend"] == "faiss" and row["dataset"] == "tiny"
    assert row["num_docs"] == len(dataset.passages)
    assert row["index_build_s"] > 0
    assert row["faiss_ram_mb"] >= 0
    assert row["docker_ram_mb"] == 0.0  # FAISS runs in-process, not in Docker
    assert row["docker_cpu_pct"] > 0


def test_load_and_index_build_time_is_rounded_to_milliseconds(point_at, dataset):
    point_at(load_and_index)
    load_and_index.main()
    value = read_csv(dataset.results_dir, "faiss_index_build_tiny.csv")["index_build_s"].iloc[0]
    assert round(value, 3) == value
