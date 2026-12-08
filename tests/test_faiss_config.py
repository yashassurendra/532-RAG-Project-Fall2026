"""Unit tests for faiss/faiss_config.py (shared config, index builder, metrics)."""

import contextlib
import importlib
import os
from types import SimpleNamespace

import faiss
import numpy as np
import pandas as pd
import pytest

import faiss_config


@contextlib.contextmanager
def reloaded_config(**env):
    """
    Re-import faiss_config under temporary environment variables, then restore it.
    faiss_config reads NUM_TRIALS / FAISS_THREADS / DATASET_SUFFIX at import time.
    """
    mp = pytest.MonkeyPatch()
    try:
        for key, value in env.items():
            mp.setenv(key, str(value))
        yield importlib.reload(faiss_config)
    finally:
        mp.undo()
        importlib.reload(faiss_config)


# --------------------------------------------------------------------------- #
# Constants and import-time configuration
# --------------------------------------------------------------------------- #
def test_hnsw_parameters_match_the_documented_config():
    # These must stay aligned with the Redis and pgvector configs on slides 4-6.
    assert faiss_config.K == 10
    assert faiss_config.HNSW_M == 16
    assert faiss_config.HNSW_EF_CONSTRUCTION == 200
    assert faiss_config.DEFAULT_EF_SEARCH == 50


def test_paths_are_anchored_to_the_repo_root():
    assert faiss_config.ROOT_DIR == faiss_config.SCRIPT_DIR.parent
    assert faiss_config.DATA_DIR == faiss_config.ROOT_DIR / "data" / "processed"
    assert faiss_config.RESULTS_DIR == faiss_config.ROOT_DIR / "results"


def test_num_trials_defaults_to_three(monkeypatch):
    monkeypatch.delenv("NUM_TRIALS", raising=False)
    with reloaded_config() as cfg:
        assert cfg.NUM_TRIALS == 3


def test_num_trials_can_be_overridden_by_env():
    with reloaded_config(NUM_TRIALS=5) as cfg:
        assert cfg.NUM_TRIALS == 5


def test_faiss_threads_defaults_to_four(monkeypatch):
    monkeypatch.delenv("FAISS_THREADS", raising=False)
    with reloaded_config() as cfg:
        assert cfg.FAISS_THREADS == 4
        assert faiss.omp_get_max_threads() == 4


def test_faiss_threads_env_sets_openmp_thread_count():
    with reloaded_config(FAISS_THREADS=2) as cfg:
        assert cfg.FAISS_THREADS == 2
        assert faiss.omp_get_max_threads() == 2


@pytest.mark.parametrize("bad_value", ["0", "-1"])
def test_non_positive_faiss_threads_is_rejected(bad_value):
    with pytest.raises(ValueError, match="FAISS_THREADS must be positive"):
        with reloaded_config(FAISS_THREADS=bad_value):
            pass


# --------------------------------------------------------------------------- #
# get_dataset_suffix
# --------------------------------------------------------------------------- #
def test_dataset_suffix_prefers_env_var(monkeypatch, tmp_path):
    (tmp_path / "passages_other.npy").touch()
    monkeypatch.setattr(faiss_config, "DATA_DIR", tmp_path)
    monkeypatch.setenv("DATASET_SUFFIX", "from_env")
    assert faiss_config.get_dataset_suffix() == "from_env"


def test_dataset_suffix_autodetects_most_recent_passages_file(monkeypatch, tmp_path):
    older, newer = tmp_path / "passages_100k.npy", tmp_path / "passages_full171k.npy"
    older.touch()
    newer.touch()
    os.utime(older, (1_000, 1_000))
    os.utime(newer, (2_000, 2_000))
    monkeypatch.delenv("DATASET_SUFFIX", raising=False)
    monkeypatch.setattr(faiss_config, "DATA_DIR", tmp_path)
    assert faiss_config.get_dataset_suffix() == "full171k"


def test_dataset_suffix_keeps_underscores_in_name(monkeypatch, tmp_path):
    (tmp_path / "passages_quora_500k.npy").touch()
    monkeypatch.delenv("DATASET_SUFFIX", raising=False)
    monkeypatch.setattr(faiss_config, "DATA_DIR", tmp_path)
    assert faiss_config.get_dataset_suffix() == "quora_500k"


def test_dataset_suffix_ignores_non_passage_files(monkeypatch, tmp_path):
    (tmp_path / "queries_100k.npy").touch()
    (tmp_path / "metadata_100k.parquet").touch()
    monkeypatch.delenv("DATASET_SUFFIX", raising=False)
    monkeypatch.setattr(faiss_config, "DATA_DIR", tmp_path)
    assert faiss_config.get_dataset_suffix() == "full171k"


@pytest.mark.parametrize("case", ["empty_dir", "missing_dir"])
def test_dataset_suffix_falls_back_to_full171k(monkeypatch, tmp_path, case):
    data_dir = tmp_path if case == "empty_dir" else tmp_path / "does_not_exist"
    monkeypatch.delenv("DATASET_SUFFIX", raising=False)
    monkeypatch.setattr(faiss_config, "DATA_DIR", data_dir)
    assert faiss_config.get_dataset_suffix() == "full171k"


# --------------------------------------------------------------------------- #
# Artifact loading
# --------------------------------------------------------------------------- #
def test_load_artifacts_returns_float32_contiguous_arrays(point_at):
    ds = point_at()
    passages, queries, meta = faiss_config.load_artifacts(need_passages=True)

    assert passages.dtype == np.float32 and passages.flags["C_CONTIGUOUS"]
    assert queries.dtype == np.float32 and queries.flags["C_CONTIGUOUS"]
    assert passages.shape == ds.passages.shape
    assert queries.shape == ds.queries.shape
    assert len(meta) == len(ds.passages)
    np.testing.assert_allclose(passages, ds.passages)


def test_load_artifacts_skips_passages_unless_requested(point_at):
    point_at()
    passages, queries, meta = faiss_config.load_artifacts()
    assert passages is None
    assert queries is not None and isinstance(meta, pd.DataFrame)


def test_load_artifacts_honours_explicit_suffix(point_at, dataset):
    from conftest import write_dataset

    point_at()
    write_dataset(dataset.data_dir, "other", n=200, nq=3, seed=5)
    passages, queries, meta = faiss_config.load_artifacts(need_passages=True, suffix="other")
    assert passages.shape[0] == 200 and queries.shape[0] == 3 and len(meta) == 200


def test_load_artifacts_creates_missing_results_dir(point_at, dataset):
    point_at()
    dataset.results_dir.rmdir()
    faiss_config.load_artifacts()
    assert dataset.results_dir.is_dir()


def test_load_artifacts_raises_for_missing_files(point_at):
    point_at()
    with pytest.raises(FileNotFoundError):
        faiss_config.load_artifacts(suffix="nope")


def test_load_ground_truth_reads_the_right_filter_file(point_at, dataset):
    point_at()
    gt = faiss_config.load_ground_truth("50pct")
    assert gt.shape == (len(dataset.queries), 10)
    # Every ground-truth id for the 50% filter must be an eligible row.
    assert dataset.masks["50pct"][gt].all()


def test_load_ground_truth_honours_explicit_suffix(point_at, dataset):
    from conftest import write_dataset

    point_at()
    write_dataset(dataset.data_dir, "other", n=500, nq=4, seed=9)
    assert faiss_config.load_ground_truth("unfiltered", suffix="other").shape == (4, 10)


# --------------------------------------------------------------------------- #
# build_hnsw_index
# --------------------------------------------------------------------------- #
def test_build_hnsw_index_uses_documented_settings(small_index):
    index, vecs = small_index
    assert isinstance(index, faiss.IndexHNSWFlat)
    assert index.ntotal == len(vecs)
    assert index.d == vecs.shape[1]
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    assert index.hnsw.efConstruction == faiss_config.HNSW_EF_CONSTRUCTION
    assert index.hnsw.efSearch == faiss_config.DEFAULT_EF_SEARCH


def test_build_hnsw_index_accepts_custom_parameters():
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((100, 8)).astype(np.float32)
    index = faiss_config.build_hnsw_index(vecs, m=8, ef_construction=40, ef_search=20)
    assert index.hnsw.efConstruction == 40
    assert index.hnsw.efSearch == 20


def test_build_hnsw_index_casts_float64_input():
    rng = np.random.default_rng(0)
    vecs64 = rng.standard_normal((100, 8))
    index = faiss_config.build_hnsw_index(vecs64)
    assert index.ntotal == 100


def test_build_hnsw_index_accepts_non_contiguous_input():
    rng = np.random.default_rng(0)
    wide = rng.standard_normal((100, 16)).astype(np.float32)
    strided = wide[:, ::2]  # non-contiguous view, 8 columns
    assert not strided.flags["C_CONTIGUOUS"]
    index = faiss_config.build_hnsw_index(strided)
    assert index.ntotal == 100 and index.d == 8


def test_build_hnsw_index_finds_each_vector_as_its_own_nearest_neighbor(small_index):
    index, vecs = small_index
    _, ids = index.search(vecs, 1)
    # HNSW is approximate, but a self-query on 300 points should almost never miss.
    assert (ids[:, 0] == np.arange(len(vecs))).mean() >= 0.97


def test_build_hnsw_index_does_not_modify_the_input_array():
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((50, 8)).astype(np.float32)
    before = vecs.copy()
    faiss_config.build_hnsw_index(vecs)
    np.testing.assert_array_equal(vecs, before)


# --------------------------------------------------------------------------- #
# compute_recall_at_k
# --------------------------------------------------------------------------- #
def _gt(rows):
    return np.array(rows, dtype=np.int64)


def test_recall_is_one_for_identical_results():
    gt = _gt([list(range(10)), list(range(10, 20))])
    assert faiss_config.compute_recall_at_k(gt.copy(), gt) == 1.0


def test_recall_ignores_result_order():
    gt = _gt([list(range(10))])
    shuffled = _gt([list(reversed(range(10)))])
    assert faiss_config.compute_recall_at_k(shuffled, gt) == 1.0


def test_recall_is_zero_for_disjoint_results():
    gt = _gt([list(range(10))])
    other = _gt([list(range(100, 110))])
    assert faiss_config.compute_recall_at_k(other, gt) == 0.0


def test_recall_counts_partial_overlap():
    gt = _gt([list(range(10))])
    retrieved = _gt([[0, 1, 2, 3, 4, 100, 101, 102, 103, 104]])
    assert faiss_config.compute_recall_at_k(retrieved, gt) == pytest.approx(0.5)


def test_recall_ignores_minus_one_padding():
    gt = _gt([list(range(10))])
    retrieved = _gt([[0, 1, 2, -1, -1, -1, -1, -1, -1, -1]])
    assert faiss_config.compute_recall_at_k(retrieved, gt) == pytest.approx(0.3)


def test_recall_all_padding_is_zero():
    gt = _gt([list(range(10))])
    assert faiss_config.compute_recall_at_k(np.full((1, 10), -1), gt) == 0.0


def test_recall_counts_duplicate_hits_once():
    gt = _gt([list(range(10))])
    retrieved = _gt([[3] * 10])
    assert faiss_config.compute_recall_at_k(retrieved, gt) == pytest.approx(0.1)


def test_recall_only_looks_at_the_first_k_columns():
    gt = _gt([list(range(10))])
    # Correct ids hidden past column 10 must not count.
    retrieved = _gt([[100 + i for i in range(10)] + list(range(10))])
    assert faiss_config.compute_recall_at_k(retrieved, gt, k=10) == 0.0


def test_recall_uses_k_for_both_sides_and_denominator():
    gt = _gt([list(range(10))])
    retrieved = _gt([[0, 1, 2, 3, 4, 99, 99, 99, 99, 99]])
    assert faiss_config.compute_recall_at_k(retrieved, gt, k=5) == 1.0


def test_recall_is_the_mean_across_queries():
    gt = _gt([list(range(10)), list(range(10))])
    retrieved = _gt([list(range(10)), list(range(100, 110))])
    assert faiss_config.compute_recall_at_k(retrieved, gt) == pytest.approx(0.5)


def test_recall_on_real_index_matches_brute_force(point_at, dataset):
    from conftest import exact_topk

    point_at()
    passages, queries, _ = faiss_config.load_artifacts(need_passages=True)
    index = faiss_config.build_hnsw_index(passages, ef_search=200)
    _, ids = index.search(queries, 10)
    gt = exact_topk(dataset.passages, dataset.queries)
    assert faiss_config.compute_recall_at_k(ids, gt) >= 0.9


# --------------------------------------------------------------------------- #
# Process metrics
# --------------------------------------------------------------------------- #
def test_get_process_cpu_seconds_sums_user_and_system(monkeypatch):
    fake = SimpleNamespace(cpu_times=lambda: SimpleNamespace(user=1.5, system=0.25))
    monkeypatch.setattr(faiss_config, "_PROCESS", fake)
    assert faiss_config.get_process_cpu_seconds() == pytest.approx(1.75)


def test_get_process_rss_mb_converts_bytes_to_mebibytes(monkeypatch):
    fake = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=256 * 1024 * 1024))
    monkeypatch.setattr(faiss_config, "_PROCESS", fake)
    assert faiss_config.get_process_rss_mb() == pytest.approx(256.0)


def test_process_metrics_are_sane_for_the_real_process():
    cpu_before = faiss_config.get_process_cpu_seconds()
    sum(i * i for i in range(300_000))  # burn a little CPU
    assert faiss_config.get_process_cpu_seconds() >= cpu_before
    rss = faiss_config.get_process_rss_mb()
    assert isinstance(rss, float) and rss > 0


# --------------------------------------------------------------------------- #
# summarize_trials
# --------------------------------------------------------------------------- #
def _trials(values, backend="faiss"):
    return pd.DataFrame(
        {"backend": backend, "trial": range(1, len(values) + 1), "p50_ms": values}
    )


def test_summarize_trials_computes_every_statistic():
    df = _trials([1.0, 2.0, 3.0, 4.0])
    out = faiss_config.summarize_trials(df, ["backend"], ["p50_ms"])
    row = out.iloc[0]

    assert row["n_trials"] == 4
    assert row["p50_ms_median"] == pytest.approx(2.5)
    assert row["p50_ms_iqr"] == pytest.approx(1.5)  # 3.25 - 1.75
    assert row["p50_ms_std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert row["p50_ms_min"] == 1.0
    assert row["p50_ms_max"] == 4.0


def test_summarize_trials_three_trial_case_used_in_the_project():
    # The deck reports median and [min-max] over 3 trials.
    out = faiss_config.summarize_trials(_trials([0.12, 0.13, 0.12]), ["backend"], ["p50_ms"])
    row = out.iloc[0]
    assert row["p50_ms_median"] == pytest.approx(0.12)
    assert row["p50_ms_min"] == pytest.approx(0.12)
    assert row["p50_ms_max"] == pytest.approx(0.13)
    assert row["p50_ms_min"] <= row["p50_ms_median"] <= row["p50_ms_max"]


def test_summarize_trials_single_trial_has_zero_spread():
    out = faiss_config.summarize_trials(_trials([5.0]), ["backend"], ["p50_ms"])
    row = out.iloc[0]
    assert row["n_trials"] == 1
    assert row["p50_ms_std"] == 0.0
    assert row["p50_ms_iqr"] == 0.0
    assert row["p50_ms_min"] == row["p50_ms_max"] == row["p50_ms_median"] == 5.0


def test_summarize_trials_groups_by_every_key_column():
    df = pd.DataFrame(
        {
            "backend": ["faiss"] * 6,
            "clients": [1, 1, 1, 4, 4, 4],
            "qps": [10.0, 11.0, 12.0, 100.0, 110.0, 120.0],
        }
    )
    out = faiss_config.summarize_trials(df, ["backend", "clients"], ["qps"])
    assert list(out["clients"]) == [1, 4]
    assert list(out["qps_median"]) == [11.0, 110.0]
    assert list(out["n_trials"]) == [3, 3]


def test_summarize_trials_preserves_first_appearance_order():
    df = pd.DataFrame(
        {"backend": ["faiss"] * 4, "ef_search": [200, 200, 10, 10], "p99_ms": [1.0, 1.2, 0.2, 0.3]}
    )
    out = faiss_config.summarize_trials(df, ["backend", "ef_search"], ["p99_ms"])
    assert list(out["ef_search"]) == [200, 10]  # not sorted


def test_summarize_trials_handles_multiple_metrics():
    df = pd.DataFrame(
        {"backend": ["faiss"] * 3, "p50_ms": [1.0, 2.0, 3.0], "qps": [100.0, 200.0, 300.0]}
    )
    out = faiss_config.summarize_trials(df, ["backend"], ["p50_ms", "qps"])
    expected = {
        "backend", "n_trials",
        *(f"{m}_{s}" for m in ("p50_ms", "qps") for s in ("median", "iqr", "std", "min", "max")),
    }
    assert set(out.columns) == expected


def test_summarize_trials_output_has_the_columns_the_plot_script_reads():
    # plot_all_slides.get_err looks for <base>_min/_max first, then _q1/_q3, then _iqr.
    out = faiss_config.summarize_trials(_trials([1.0, 2.0, 3.0]), ["backend"], ["p50_ms"])
    assert {"p50_ms_median", "p50_ms_min", "p50_ms_max", "p50_ms_iqr"} <= set(out.columns)
