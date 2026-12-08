"""
Unit tests for the PostgreSQL + pgvector benchmark suite.
Run from the repository root with:
    pytest -v tests/test_postgres_benchmarks.py
"""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

# Allow importing scripts directly from postgres/
POSTGRES_DIR = Path(__file__).resolve().parent.parent / "postgres"
sys.path.insert(0, str(POSTGRES_DIR))

import postgres_config  # unique name (faiss uses faiss_config), safe to import normally


def _load_postgres_module(name: str, shadow: dict | None = None):
    """Load postgres/<name>.py by file path under the unique name ``pg_<name>``.

    faiss/ and postgres/ both define bench_*.py and load_and_index.py. A plain
    ``import bench_selectivity`` is answered from sys.modules, so whichever test
    file is collected first (test_faiss_benchmarks.py) silently wins and these
    tests end up exercising the FAISS scripts. Loading by path avoids that.

    ``shadow`` maps bare module names that the script itself imports (bench_scale
    does ``from load_and_index import ...``) to the Postgres modules, for the
    duration of the load only.
    """
    alias = f"pg_{name}"
    spec = importlib.util.spec_from_file_location(alias, POSTGRES_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module

    shadow = shadow or {}
    saved = {k: sys.modules.get(k) for k in shadow}
    sys.modules.update(shadow)
    try:
        spec.loader.exec_module(module)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return module


load_and_index = _load_postgres_module("load_and_index")
bench_cold_warm = _load_postgres_module("bench_cold_warm")
bench_concurrency = _load_postgres_module("bench_concurrency")
bench_selectivity = _load_postgres_module("bench_selectivity")
bench_scale = _load_postgres_module("bench_scale", shadow={"load_and_index": load_and_index})


# ---------------------------------------------------------------------------
# Helpers / Fixtures
# ---------------------------------------------------------------------------

class FakeCursor:
    """Minimal context-manager cursor that records executed SQL and returns canned rows."""

    def __init__(self, fetchall_results=None, fetchone_results=None):
        self.executed = []
        self._fetchall = list(fetchall_results or [])
        self._fetchone = list(fetchone_results or [])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        return self._fetchall.pop(0) if self._fetchall else []

    def fetchone(self):
        return self._fetchone.pop(0) if self._fetchone else (0,)


class FakeConnection:
    """Minimal psycopg2-like connection wrapper around FakeCursor."""

    def __init__(self, cursor=None):
        self.cursor_obj = cursor or FakeCursor()
        self.autocommit = False
        self.committed = 0
        self.closed = False

    def cursor(self):
        return self.cursor_obj

    def commit(self):
        self.committed += 1

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------------
# postgres_config.py tests
# ---------------------------------------------------------------------------

def test_vector_literal_formats_float32_array():
    vec = np.array([0.5, -1.25, 0.0], dtype=np.float32)
    assert postgres_config.vector_literal(vec) == "[0.5,-1.25,0.0]"


def test_compute_recall_at_k_exact_partial_and_padded():
    gt = np.array([
        [0, 1, 2, 3],
        [10, 11, 12, 13],
        [20, 21, 22, 23],
    ], dtype=np.int64)
    retrieved = np.array([
        [0, 1, 2, 3],      # 4/4 = 1.0
        [10, 11, 99, 98],  # 2/4 = 0.5
        [20, -1, -1, -1],  # 1/4 = 0.25 (-1 padding ignored)
    ], dtype=np.int64)

    recall = postgres_config.compute_recall_at_k(retrieved, gt, k=4)
    assert recall == pytest.approx((1.0 + 0.5 + 0.25) / 3.0)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("180.8MiB / 4GiB", 180.8),
        ("2GiB / 4GiB", 2048.0),
        ("512KiB / 4GiB", 0.5),
        ("1048576B / 4GiB", 1.0),
        ("invalid_string", 0.0),
        ("100TiB / 4GiB", 0.0),
    ],
)
def test_parse_docker_mem_mb(raw, expected):
    assert postgres_config._parse_docker_mem_mb(raw) == pytest.approx(expected)


def test_summarize_trials_aggregations():
    df = pd.DataFrame([
        {"backend": "postgres", "state": "warm", "p50_ms": 1.0, "qps": 100.0},
        {"backend": "postgres", "state": "warm", "p50_ms": 2.0, "qps": 200.0},
        {"backend": "postgres", "state": "warm", "p50_ms": 4.0, "qps": 300.0},
        {"backend": "postgres", "state": "cold", "p50_ms": 10.0, "qps": 50.0},
    ])

    summary = postgres_config.summarize_trials(
        df, group_cols=["backend", "state"], metric_cols=["p50_ms", "qps"]
    )
    assert len(summary) == 2

    warm = summary[summary["state"] == "warm"].iloc[0]
    assert warm["n_trials"] == 3
    assert warm["p50_ms_median"] == pytest.approx(2.0)
    assert warm["p50_ms_min"] == pytest.approx(1.0)
    assert warm["p50_ms_max"] == pytest.approx(4.0)
    assert warm["p50_ms_iqr"] == pytest.approx(1.5)
    assert warm["p50_ms_std"] == pytest.approx(np.std([1.0, 2.0, 4.0], ddof=1))

    # Single-trial group should report std == 0.0
    cold = summary[summary["state"] == "cold"].iloc[0]
    assert cold["n_trials"] == 1
    assert cold["p50_ms_std"] == 0.0


def test_get_dataset_suffix_env_and_autodetect(monkeypatch, tmp_path):
    monkeypatch.setenv("DATASET_SUFFIX", "custom50k")
    assert postgres_config.get_dataset_suffix() == "custom50k"

    monkeypatch.delenv("DATASET_SUFFIX", raising=False)
    monkeypatch.setattr(postgres_config, "DATA_DIR", tmp_path)

    # Empty dir falls back to full171k
    assert postgres_config.get_dataset_suffix() == "full171k"

    # Picks most recently modified passages_*.npy
    f1 = tmp_path / "passages_50k.npy"
    f2 = tmp_path / "passages_100k.npy"
    f1.write_bytes(b"a")
    f2.write_bytes(b"b")
    f1.touch()
    # Explicitly make f2 newer
    import os
    os.utime(f1, (1000, 1000))
    os.utime(f2, (2000, 2000))
    assert postgres_config.get_dataset_suffix() == "100k"


def test_configure_session_executes_hnsw_settings():
    conn = FakeConnection()
    postgres_config.configure_session(conn, ef_search=100, iterative_scan="off")
    sqls = [sql for sql, _ in conn.cursor_obj.executed]
    assert sqls == [
        "SET hnsw.ef_search = 100",
        "SET hnsw.iterative_scan = off",
    ]


def test_get_postgres_cpu_seconds_cgroup_v2_v1_and_error(monkeypatch):
    # cgroup v2 format (microseconds)
    monkeypatch.setattr(
        postgres_config.subprocess,
        "check_output",
        lambda *a, **kw: "usage_usec 2500000\nuser_usec 2000000\n",
    )
    assert postgres_config.get_postgres_cpu_seconds() == pytest.approx(2.5)

    # cgroup v1 format (nanoseconds)
    monkeypatch.setattr(
        postgres_config.subprocess,
        "check_output",
        lambda *a, **kw: "3000000000\n",
    )
    assert postgres_config.get_postgres_cpu_seconds() == pytest.approx(3.0)

    # Docker unavailable -> 0.0
    def raise_err(*a, **kw):
        raise RuntimeError("docker unavailable")

    monkeypatch.setattr(postgres_config.subprocess, "check_output", raise_err)
    assert postgres_config.get_postgres_cpu_seconds() == 0.0


def test_get_postgres_buffer_mb():
    cursor = FakeCursor(fetchone_results=[(10 * 1024 * 1024,)])
    conn = FakeConnection(cursor=cursor)
    assert postgres_config.get_postgres_buffer_mb(conn) == pytest.approx(10.0)


def test_get_postgres_and_docker_stats(monkeypatch):
    cursor = FakeCursor(fetchone_results=[(4 * 1024 * 1024,)])
    conn = FakeConnection(cursor=cursor)
    monkeypatch.setattr(
        postgres_config.subprocess,
        "check_output",
        lambda *a, **kw: "256.5MiB / 4GiB|123.4%",
    )
    pg_mb, docker_mb, cpu_pct = postgres_config.get_postgres_and_docker_stats(conn)
    assert pg_mb == pytest.approx(4.0)
    assert docker_mb == pytest.approx(256.5)
    assert cpu_pct == pytest.approx(123.4)


# ---------------------------------------------------------------------------
# load_and_index.py tests
# ---------------------------------------------------------------------------

def test_create_schema_creates_extensions_and_table():
    conn = FakeConnection()
    load_and_index.create_schema(conn, dim=384)

    sqls = [sql for sql, _ in conn.cursor_obj.executed]
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in s for s in sqls)
    assert any("CREATE EXTENSION IF NOT EXISTS pg_buffercache" in s for s in sqls)
    assert any(f"DROP TABLE IF EXISTS {postgres_config.TABLE_NAME}" in s for s in sqls)
    assert any(f"CREATE TABLE {postgres_config.TABLE_NAME}" in s and "vector(384)" in s for s in sqls)
    assert conn.committed == 1


# ---------------------------------------------------------------------------
# bench_selectivity.py tests
# ---------------------------------------------------------------------------

def test_knn_sql_structure():
    sql = bench_selectivity.knn_sql("WHERE sel_10pct = TRUE", 10)
    assert f"FROM {postgres_config.TABLE_NAME}" in sql
    assert "WHERE sel_10pct = TRUE" in sql
    assert f"ORDER BY {postgres_config.VECTOR_COLUMN} <#> %s::vector" in sql
    assert "LIMIT 10" in sql


def test_run_prefilter_sets_strict_order_and_pads_missing(monkeypatch):
    monkeypatch.setattr(bench_selectivity, "K", 3)
    cursor = FakeCursor(fetchall_results=[[(5,), (2,), (9,)], [(7,)]])
    conn = FakeConnection(cursor=cursor)

    lat_ms, retrieved = bench_selectivity.run_prefilter(
        conn, ["[0.1,0.2]", "[0.3,0.4]"], "WHERE sel_1pct = TRUE"
    )

    assert lat_ms.shape == (2,)
    assert np.all(lat_ms >= 0.0)
    assert np.array_equal(retrieved, np.array([[5, 2, 9], [7, -1, -1]], dtype=np.int64))
    assert ("SET hnsw.iterative_scan = strict_order", None) in cursor.executed


def test_run_postfilter_applies_mask_and_truncates_to_k(monkeypatch):
    monkeypatch.setattr(bench_selectivity, "K", 2)
    monkeypatch.setattr(bench_selectivity, "POSTFILTER_K_OVER", 100)

    # Query 1 returns [0, 1, 2, 3]; only 1 and 3 pass mask -> [1, 3]
    # Query 2 returns [0, 2]; none pass mask -> [-1, -1]
    cursor = FakeCursor(fetchall_results=[[(0,), (1,), (2,), (3,)], [(0,), (2,)]])
    conn = FakeConnection(cursor=cursor)
    mask = np.array([False, True, False, True], dtype=bool)

    lat_ms, retrieved = bench_selectivity.run_postfilter(conn, ["[0.1]", "[0.2]"], mask)

    assert lat_ms.shape == (2,)
    assert np.array_equal(retrieved, np.array([[1, 3], [-1, -1]], dtype=np.int64))
    assert ("SET hnsw.iterative_scan = off", None) in cursor.executed
    assert ("SET hnsw.ef_search = 100", None) in cursor.executed


# ---------------------------------------------------------------------------
# bench_cold_warm.py tests
# ---------------------------------------------------------------------------

def test_cold_warm_run_pass_executes_all_queries():
    cursor = FakeCursor(fetchall_results=[[(1,)], [(2,)], [(3,)]])
    conn = FakeConnection(cursor=cursor)

    lat_ms = bench_cold_warm.run_pass(conn, ["[0.1]", "[0.2]", "[0.3]"])
    assert isinstance(lat_ms, np.ndarray)
    assert lat_ms.shape == (3,)
    assert np.all(lat_ms >= 0.0)
    assert len(cursor.executed) == 3


# ---------------------------------------------------------------------------
# bench_concurrency.py tests
# ---------------------------------------------------------------------------

def test_worker_task_wraps_queries_and_returns_connection(monkeypatch):
    monkeypatch.setattr(bench_concurrency, "QUERIES_PER_CLIENT", 5)
    conn = FakeConnection()
    pool = MagicMock()
    pool.getconn.return_value = conn

    latencies = bench_concurrency.worker_task(pool, ["[0.1]", "[0.2]"])
    assert len(latencies) == 5
    assert [params for _, params in conn.cursor_obj.executed] == [
        ("[0.1]",), ("[0.2]",), ("[0.1]",), ("[0.2]",), ("[0.1]",)
    ]
    pool.putconn.assert_called_once_with(conn)


def test_prepare_pool_configures_and_returns_all_connections(monkeypatch):
    conns = [FakeConnection() for _ in range(3)]
    pool = MagicMock()
    pool.getconn.side_effect = conns
    monkeypatch.setattr(bench_concurrency, "get_postgres_pool", lambda max_connections: pool)

    returned_pool = bench_concurrency.prepare_pool(3)
    assert returned_pool is pool
    assert all(c.autocommit is True for c in conns)
    assert pool.putconn.call_count == 3


# ---------------------------------------------------------------------------
# bench_scale.py tests
# ---------------------------------------------------------------------------

def test_get_scales_default_and_env(monkeypatch):
    monkeypatch.delenv("SCALE_DATASETS", raising=False)
    assert bench_scale.get_scales() == bench_scale.DEFAULT_SCALES

    monkeypatch.setenv("SCALE_DATASETS", " 25k , 50k , , 100k ")
    assert bench_scale.get_scales() == ["25k", "50k", "100k"]