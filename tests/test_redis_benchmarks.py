"""
Unit tests for the Redis Stack benchmark suite.
Run from the repository root with:
    pytest -v tests/test_redis_benchmarks.py

The tests are fully offline: Redis is replaced by an in-memory fake, so no Redis
server or Docker container is needed.
"""

import importlib.util
import itertools
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from redis.commands.search.query import Query

# Allow importing scripts directly from redis/
REDIS_DIR = Path(__file__).resolve().parent.parent / "redis"
sys.path.insert(0, str(REDIS_DIR))

import redis_config  # unique name (faiss uses faiss_config), safe to import normally


def _load_redis_module(name: str, shadow: dict | None = None):
    """Load redis/<name>.py by file path under the unique name ``rd_<name>``.

    faiss/, postgres/ and redis/ all define bench_*.py and load_and_index.py. A
    plain ``import bench_selectivity`` is answered from sys.modules, so whichever
    test file is collected first silently wins and these tests would end up
    exercising another backend's scripts. Loading by path avoids that.

    ``shadow`` maps bare module names that the script itself imports (bench_scale
    does ``from load_and_index import ...``) to the Redis modules, for the
    duration of the load only.
    """
    alias = f"rd_{name}"
    spec = importlib.util.spec_from_file_location(alias, REDIS_DIR / f"{name}.py")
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


load_and_index = _load_redis_module("load_and_index")
bench_cold_warm = _load_redis_module("bench_cold_warm")
bench_concurrency = _load_redis_module("bench_concurrency")
bench_ef_sweep = _load_redis_module("bench_ef_sweep")
bench_selectivity = _load_redis_module("bench_selectivity")
bench_scale = _load_redis_module("bench_scale", shadow={"load_and_index": load_and_index})


# ---------------------------------------------------------------------------
# Helpers / Fakes
# ---------------------------------------------------------------------------

def _as_doc_id(value):
    """Ints become 'doc:<n>' keys; strings/bytes are passed through untouched."""
    return f"doc:{value}" if isinstance(value, (int, np.integer)) else value


class FakeDoc:
    def __init__(self, doc_id):
        self.id = doc_id


class FakeSearchResult:
    def __init__(self, docs):
        self.docs = docs


@dataclass
class SearchCall:
    index: str
    query: str
    args: list
    params: dict

    @property
    def vec(self) -> bytes:
        return self.params["vec"]

    @property
    def limit(self) -> tuple:
        i = self.args.index("LIMIT")
        return tuple(self.args[i + 1 : i + 3])

    @property
    def dialect(self):
        return self.args[self.args.index("DIALECT") + 1]


class FakePipeline:
    def __init__(self):
        self.hset_calls = []   # (key, mapping)
        self.batch_sizes = []  # number of hset calls flushed by each execute()
        self._pending = 0

    def hset(self, key, mapping=None):
        self.hset_calls.append((key, mapping))
        self._pending += 1

    def execute(self):
        self.batch_sizes.append(self._pending)
        self._pending = 0
        return []


class FakeIndex:
    """What ``r.ft(name)`` returns."""

    def __init__(self, fake, name):
        self._r = fake
        self.name = name

    def search(self, query, query_params=None):
        r = self._r
        with r._lock:
            r.searches.append(
                SearchCall(self.name, query.query_string(), query.get_args(), query_params)
            )
            if r._handler is not None:
                ids = r._handler(query.query_string(), query_params)
            elif r._results:
                ids = r._results.pop(0)
            else:
                ids = r.doc_ids
        return FakeSearchResult([FakeDoc(_as_doc_id(i)) for i in ids])

    def info(self):
        r = self._r
        r.index_info_calls += 1
        return r._info_responses.pop(0) if r._info_responses else {"indexing": 0}

    def dropindex(self, delete_documents=False):
        self._r.events.append("dropindex")
        self._r.dropped.append((self.name, delete_documents))
        if self._r.drop_error is not None:
            raise self._r.drop_error

    def create_index(self, fields, definition=None):
        self._r.events.append("create_index")
        self._r.created.append((self.name, list(fields), definition))


class FakeRedis:
    """In-memory stand-in for redis.Redis covering only what the scripts use."""

    def __init__(self, doc_ids=None, results=None, handler=None,
                 info_responses=None, info_data=None, drop_error=None):
        self.doc_ids = list(doc_ids or [])      # default doc ids returned by every search
        self._results = list(results or [])     # per-search doc-id lists, consumed in order
        self._handler = handler                 # optional (query_string, params) -> doc ids
        self._info_responses = list(info_responses or [])
        self.info_data = info_data or {}        # r.info(section) payloads
        self.drop_error = drop_error
        self._lock = threading.Lock()
        self.searches: list[SearchCall] = []
        self.index_info_calls = 0
        self.dropped = []
        self.created = []
        self.pipelines: list[FakePipeline] = []
        self.flushed = 0
        self.events = []
        self.closed = False
        self.pinged = False

    def ping(self):
        self.pinged = True
        return True

    def close(self):
        self.closed = True

    def info(self, section=None):
        return self.info_data.get(section, {})

    def flushdb(self):
        self.flushed += 1
        self.events.append("flushdb")

    def pipeline(self, transaction=True):
        pipe = FakePipeline()
        self.pipelines.append(pipe)
        return pipe

    def ft(self, name):
        return FakeIndex(self, name)


def make_q_vecs(n, dim=3, seed=0):
    return np.random.default_rng(seed).random((n, dim), dtype=np.float32)


def make_meta(n, row_idx_start=0):
    return pd.DataFrame({
        "row_idx": np.arange(row_idx_start, row_idx_start + n),
        "doc_id": [f"d{i}" for i in range(n)],
        "category": ["c"] * n,
        "access_group": np.arange(n) % 3,
        "timestamp": 1_700_000_000 + np.arange(n),
        "selectivity_bucket": ["b"] * n,
        "sel_50pct": [i % 2 == 0 for i in range(n)],
        "sel_10pct": [i % 10 == 0 for i in range(n)],
        "sel_1pct": [i == 0 for i in range(n)],
    })


def fake_redis_factory(monkeypatch, module, **fake_kwargs):
    """Make ``module.redis.Redis(...)`` hand out fresh FakeRedis clients; returns that list."""
    clients = []
    lock = threading.Lock()

    def factory(*args, **kwargs):
        client = FakeRedis(**fake_kwargs)
        client.ctor_kwargs = kwargs
        with lock:
            clients.append(client)
        return client

    monkeypatch.setattr(module.redis, "Redis", factory)
    return clients


def patch_outputs(monkeypatch, module, tmp_path, suffix="t"):
    monkeypatch.setattr(module, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(module, "DATASET_SUFFIX", suffix)


# ---------------------------------------------------------------------------
# redis_config.py tests
# ---------------------------------------------------------------------------

def test_get_dataset_suffix_env_and_autodetect(monkeypatch, tmp_path):
    monkeypatch.setenv("DATASET_SUFFIX", "custom50k")
    assert redis_config.get_dataset_suffix() == "custom50k"

    monkeypatch.delenv("DATASET_SUFFIX", raising=False)
    monkeypatch.setattr(redis_config, "DATA_DIR", tmp_path)

    # Empty dir falls back to full171k
    assert redis_config.get_dataset_suffix() == "full171k"

    # Picks most recently modified passages_*.npy
    f1 = tmp_path / "passages_50k.npy"
    f2 = tmp_path / "passages_100k.npy"
    f1.write_bytes(b"a")
    f2.write_bytes(b"b")
    import os
    os.utime(f1, (1000, 1000))
    os.utime(f2, (2000, 2000))
    assert redis_config.get_dataset_suffix() == "100k"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("doc:12345", 12345),
        (b"doc:7", 7),
        ("idx:doc:42", 42),
        ("99", 99),
    ],
)
def test_parse_doc_id(raw, expected):
    assert redis_config.parse_doc_id(raw) == expected


def test_parse_doc_id_rejects_non_numeric_keys():
    with pytest.raises(ValueError):
        redis_config.parse_doc_id("doc:abc")


def test_doc_prefix_round_trips_through_parse_doc_id():
    assert redis_config.parse_doc_id(f"{redis_config.DOC_PREFIX}12345") == 12345


def test_compute_recall_at_k_exact_partial_and_padded():
    gt = np.array([[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]], dtype=np.int64)
    retrieved = np.array([
        [0, 1, 2, 3],      # 4/4 = 1.0
        [10, 11, 99, 98],  # 2/4 = 0.5
        [20, -1, -1, -1],  # 1/4 = 0.25 (-1 padding ignored)
    ], dtype=np.int64)

    recall = redis_config.compute_recall_at_k(retrieved, gt, k=4)
    assert recall == pytest.approx((1.0 + 0.5 + 0.25) / 3.0)


def test_compute_recall_at_k_defaults_to_10():
    gt = np.arange(10, dtype=np.int64).reshape(1, 10)
    retrieved = np.array([[0, 1, 2, 3, 4, -1, -1, -1, -1, -1]], dtype=np.int64)
    assert redis_config.compute_recall_at_k(retrieved, gt) == pytest.approx(0.5)


def test_get_redis_cpu_seconds_sums_sys_and_user():
    r = FakeRedis(info_data={"cpu": {"used_cpu_sys": 1.5, "used_cpu_user": 2.0}})
    assert redis_config.get_redis_cpu_seconds(r) == pytest.approx(3.5)
    assert redis_config.get_redis_cpu_seconds(FakeRedis()) == 0.0


def test_get_redis_stats_returns_used_peak_and_cpu():
    mb = 1024 * 1024
    r = FakeRedis(info_data={
        "memory": {"used_memory": 10 * mb, "used_memory_peak": 20 * mb},
        "cpu": {"used_cpu_sys": 1.0, "used_cpu_user": 2.5},
    })
    used, peak, cpu = redis_config.get_redis_stats(r)
    assert (used, peak, cpu) == (pytest.approx(10.0), pytest.approx(20.0), pytest.approx(3.5))


@pytest.mark.parametrize(
    "docker_out, expected_docker_mb",
    [
        ("180.8MiB / 4GiB", 180.8),
        ("2GiB / 4GiB", 2048.0),
        ("1.5GiB / 4GiB", 1536.0),
        ("garbage", 0.0),
        ("100TiB / 4GiB", 0.0),  # unsupported unit falls back to 0.0 instead of raising
    ],
)
def test_get_memory_stats_parses_docker_output(monkeypatch, docker_out, expected_docker_mb):
    r = FakeRedis(info_data={"memory": {"used_memory": 5 * 1024 * 1024}})
    monkeypatch.setattr(redis_config.subprocess, "check_output", lambda *a, **kw: docker_out + "\n")
    redis_mb, docker_mb = redis_config.get_memory_stats(r)
    assert redis_mb == pytest.approx(5.0)
    assert docker_mb == pytest.approx(expected_docker_mb)


def test_get_memory_stats_survives_docker_failure(monkeypatch):
    r = FakeRedis(info_data={"memory": {"used_memory": 3 * 1024 * 1024}})

    def raise_err(*a, **kw):
        raise RuntimeError("docker unavailable")

    monkeypatch.setattr(redis_config.subprocess, "check_output", raise_err)
    assert redis_config.get_memory_stats(r) == (pytest.approx(3.0), 0.0)


def test_get_docker_and_redis_stats(monkeypatch):
    r = FakeRedis(info_data={"memory": {"used_memory": 4 * 1024 * 1024}})
    monkeypatch.setattr(
        redis_config.subprocess, "check_output", lambda *a, **kw: "256.5MiB / 4GiB|123.4%"
    )
    redis_mb, docker_mb, cpu_pct = redis_config.get_docker_and_redis_stats(r)
    assert redis_mb == pytest.approx(4.0)
    assert docker_mb == pytest.approx(256.5)
    assert cpu_pct == pytest.approx(123.4)


def test_get_docker_and_redis_stats_survives_docker_failure(monkeypatch):
    r = FakeRedis(info_data={"memory": {"used_memory": 4 * 1024 * 1024}})

    def raise_err(*a, **kw):
        raise RuntimeError("docker unavailable")

    monkeypatch.setattr(redis_config.subprocess, "check_output", raise_err)
    assert redis_config.get_docker_and_redis_stats(r) == (pytest.approx(4.0), 0.0, 0.0)


def test_get_redis_client_pings_and_uses_config(monkeypatch):
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        seen["client"] = FakeRedis()
        return seen["client"]

    monkeypatch.setattr(redis_config.redis, "Redis", factory)
    client = redis_config.get_redis_client()

    assert client is seen["client"]
    assert client.pinged
    assert seen["host"] == redis_config.REDIS_HOST
    assert seen["port"] == redis_config.REDIS_PORT
    assert seen["decode_responses"] is False  # vectors/ids are handled as raw bytes


def test_get_redis_pool_passes_limits(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        redis_config.redis, "ConnectionPool", lambda **kwargs: seen.update(kwargs) or "pool"
    )
    assert redis_config.get_redis_pool(max_connections=12) == "pool"
    assert seen["max_connections"] == 12
    assert seen["host"] == redis_config.REDIS_HOST
    assert seen["port"] == redis_config.REDIS_PORT
    assert seen["decode_responses"] is False


def test_load_artifacts_and_ground_truth(monkeypatch, tmp_path):
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    # float64 on disk to prove the loaders cast to float32
    np.save(data_dir / "queries_x.npy", np.ones((2, 4), dtype=np.float64))
    np.save(data_dir / "passages_x.npy", np.ones((3, 4), dtype=np.float64))
    np.save(data_dir / "gt_top10_unfiltered_x.npy", np.arange(20).reshape(2, 10))
    make_meta(3).to_parquet(data_dir / "metadata_x.parquet")

    monkeypatch.setattr(redis_config, "DATA_DIR", data_dir)
    monkeypatch.setattr(redis_config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(redis_config, "DATASET_SUFFIX", "x")

    p_vecs, q_vecs, meta = redis_config.load_artifacts(need_passages=False)
    assert p_vecs is None
    assert q_vecs.dtype == np.float32 and q_vecs.shape == (2, 4)
    assert list(meta["row_idx"]) == [0, 1, 2]
    assert (tmp_path / "results").is_dir()

    p_vecs, _, _ = redis_config.load_artifacts(need_passages=True)
    assert p_vecs.dtype == np.float32 and p_vecs.shape == (3, 4)

    gt = redis_config.load_ground_truth("unfiltered")
    assert np.array_equal(gt, np.arange(20).reshape(2, 10))


def test_summarize_trials_aggregations():
    df = pd.DataFrame([
        {"backend": "redis", "state": "warm", "p50_ms": 1.0, "qps": 100.0},
        {"backend": "redis", "state": "warm", "p50_ms": 2.0, "qps": 200.0},
        {"backend": "redis", "state": "warm", "p50_ms": 4.0, "qps": 300.0},
        {"backend": "redis", "state": "cold", "p50_ms": 10.0, "qps": 50.0},
    ])

    summary = redis_config.summarize_trials(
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


# ---------------------------------------------------------------------------
# load_and_index.py tests
# ---------------------------------------------------------------------------

def test_create_schema_drops_old_index_then_builds_hnsw_ip_index():
    r = FakeRedis()
    load_and_index.create_schema(r, dim=384)

    # Old index AND its documents are dropped before the new index is created
    assert r.dropped == [(redis_config.INDEX_NAME, True)]
    assert r.events == ["dropindex", "create_index"]

    (name, fields, definition), = r.created
    assert name == redis_config.INDEX_NAME
    assert [f.name for f in fields] == [
        "row_idx", "doc_id", "category", "access_group", "timestamp",
        "selectivity_bucket", "sel_50pct", "sel_10pct", "sel_1pct", redis_config.VECTOR_FIELD,
    ]

    by_name = {f.name: f for f in fields}
    for tag in ("sel_50pct", "sel_10pct", "sel_1pct"):
        assert by_name[tag].args[0] == "TAG"  # filters use @sel_X:{1}, which needs TAG fields

    vec_args = by_name[redis_config.VECTOR_FIELD].args
    assert vec_args[:2] == ["VECTOR", "HNSW"]
    params = dict(zip(vec_args[3::2], vec_args[4::2]))
    assert params == {
        "TYPE": "FLOAT32",
        "DIM": 384,
        "DISTANCE_METRIC": "IP",
        "M": 16,
        "EF_CONSTRUCTION": 200,
        "EF_RUNTIME": redis_config.DEFAULT_EF_RUNTIME,
    }

    assert "HASH" in definition.args
    assert redis_config.DOC_PREFIX in definition.args


def test_create_schema_ignores_missing_index():
    r = FakeRedis(drop_error=RuntimeError("Unknown index name"))
    load_and_index.create_schema(r, dim=8)
    assert len(r.created) == 1


def test_load_and_index_main_batches_loads_waits_and_writes_csv(monkeypatch, tmp_path):
    n, dim = 5, 4
    p_vecs = make_q_vecs(n, dim=dim, seed=1)
    meta = make_meta(n, row_idx_start=10)  # non-zero start proves keys come from row_idx
    r = FakeRedis(info_responses=[{"indexing": "1"}, {b"indexing": b"0"}])

    cpu_samples = iter([(0.0, 0.0, 10.0), (0.0, 0.0, 14.0)])
    monkeypatch.setattr(load_and_index, "load_artifacts", lambda need_passages=False: (p_vecs, None, meta))
    monkeypatch.setattr(load_and_index, "get_redis_client", lambda: r)
    monkeypatch.setattr(load_and_index, "get_redis_stats", lambda _r: next(cpu_samples))
    monkeypatch.setattr(load_and_index, "get_docker_and_redis_stats", lambda _r: (12.5, 99.0, 50.0))
    monkeypatch.setattr(load_and_index, "BATCH_SIZE", 2)
    monkeypatch.setattr(load_and_index.time, "sleep", lambda s: None)
    patch_outputs(monkeypatch, load_and_index, tmp_path)

    load_and_index.main()

    pipe, = r.pipelines
    assert pipe.batch_sizes == [2, 2, 1]  # flushed every BATCH_SIZE docs plus the tail
    assert [k for k, _ in pipe.hset_calls] == [f"doc:{i}" for i in range(10, 15)]
    for i, (_, mapping) in enumerate(pipe.hset_calls):
        assert mapping["embedding"] == p_vecs[i].tobytes()
        assert mapping["sel_50pct"] == ("1" if meta.iloc[i]["sel_50pct"] else "0")
        assert mapping["sel_1pct"] == ("1" if meta.iloc[i]["sel_1pct"] else "0")
        assert mapping["row_idx"] == 10 + i

    assert r.index_info_calls == 2  # polled until the background HNSW build reported done

    out = pd.read_csv(tmp_path / "redis_index_build_t.csv")
    assert list(out.columns) == [
        "backend", "dataset", "num_docs", "index_build_s",
        "redis_ram_mb", "docker_ram_mb", "docker_cpu_pct",
    ]
    row = out.iloc[0]
    assert (row["backend"], row["dataset"], row["num_docs"]) == ("redis", "t", n)
    assert row["redis_ram_mb"] == pytest.approx(12.5)
    assert row["docker_ram_mb"] == pytest.approx(99.0)
    assert row["docker_cpu_pct"] > 0.0  # 4 CPU-seconds over the build window


# ---------------------------------------------------------------------------
# bench_selectivity.py tests
# ---------------------------------------------------------------------------

def test_filters_pair_each_tag_expression_with_its_mask_column():
    names = [name for name, _, _ in bench_selectivity.FILTERS]
    assert names == ["unfiltered", "50pct", "10pct", "1pct"]  # must match the gt_top10_<name> files

    for name, expr, mask_col in bench_selectivity.FILTERS:
        if name == "unfiltered":
            assert expr == "*" and mask_col is None
        else:
            assert mask_col == f"sel_{name}"
            assert expr == f"(@{mask_col}:{{1}})"


def test_run_prefilter_builds_native_hybrid_query_and_pads_missing(monkeypatch):
    monkeypatch.setattr(bench_selectivity, "K", 3)
    r = FakeRedis(results=[[5, 2, 9], [7]])
    q_vecs = make_q_vecs(2)

    lat_ms, retrieved = bench_selectivity.run_prefilter(r, q_vecs, "(@sel_1pct:{1})")

    assert lat_ms.shape == (2,) and np.all(lat_ms >= 0.0)
    assert np.array_equal(retrieved, np.array([[5, 2, 9], [7, -1, -1]], dtype=np.int64))

    expected = (
        f"(@sel_1pct:{{1}})=>[KNN 3 @{redis_config.VECTOR_FIELD} $vec "
        f"EF_RUNTIME {redis_config.DEFAULT_EF_RUNTIME} AS score]"
    )
    assert [c.query for c in r.searches] == [expected, expected]
    assert [c.vec for c in r.searches] == [v.tobytes() for v in q_vecs]
    assert all(c.limit == (0, 3) and c.dialect == 2 for c in r.searches)


def test_run_prefilter_truncates_to_k(monkeypatch):
    monkeypatch.setattr(bench_selectivity, "K", 3)
    r = FakeRedis(results=[[1, 2, 3, 4, 5]])
    _, retrieved = bench_selectivity.run_prefilter(r, make_q_vecs(1), "*")
    assert retrieved.tolist() == [[1, 2, 3]]


def test_run_postfilter_applies_mask_and_truncates_to_k(monkeypatch):
    monkeypatch.setattr(bench_selectivity, "K", 2)
    monkeypatch.setattr(bench_selectivity, "POSTFILTER_K_OVER", 100)

    # Query 1 returns [0, 1, 2, 3]; only 1 and 3 pass mask -> [1, 3]
    # Query 2 returns [0, 2]; none pass mask -> [-1, -1]
    r = FakeRedis(results=[[0, 1, 2, 3], [0, 2]])
    mask = np.array([False, True, False, True], dtype=bool)

    lat_ms, retrieved = bench_selectivity.run_postfilter(r, make_q_vecs(2), mask)

    assert lat_ms.shape == (2,)
    assert np.array_equal(retrieved, np.array([[1, 3], [-1, -1]], dtype=np.int64))

    # Over-retrieves 100 candidates with EF_RUNTIME raised to match (max(default, 100))
    expected = f"*=>[KNN 100 @{redis_config.VECTOR_FIELD} $vec EF_RUNTIME 100 AS score]"
    assert all(c.query == expected and c.limit == (0, 100) for c in r.searches)


def test_run_postfilter_stops_at_k_survivors(monkeypatch):
    monkeypatch.setattr(bench_selectivity, "K", 2)
    r = FakeRedis(results=[[0, 1, 2, 3, 4, 5]])
    mask = np.ones(6, dtype=bool)
    _, retrieved = bench_selectivity.run_postfilter(r, make_q_vecs(1), mask)
    assert retrieved.tolist() == [[0, 1]]


def test_run_postfilter_without_mask_fetches_only_k():
    r = FakeRedis(results=[list(range(10))])
    _, retrieved = bench_selectivity.run_postfilter(r, make_q_vecs(1), None)

    expected = (
        f"*=>[KNN 10 @{redis_config.VECTOR_FIELD} $vec "
        f"EF_RUNTIME {redis_config.DEFAULT_EF_RUNTIME} AS score]"
    )
    assert r.searches[0].query == expected
    assert r.searches[0].limit == (0, 10)
    assert retrieved.tolist() == [list(range(10))]


def test_run_postfilter_handles_bytes_doc_ids(monkeypatch):
    monkeypatch.setattr(bench_selectivity, "K", 2)
    r = FakeRedis(results=[[b"doc:1", b"doc:2", b"doc:3"]])
    mask = np.array([False, True, True, True], dtype=bool)
    _, retrieved = bench_selectivity.run_postfilter(r, make_q_vecs(1), mask)
    assert retrieved.tolist() == [[1, 2]]


def test_selectivity_main_runs_every_strategy_and_filter(monkeypatch, tmp_path):
    n_q, n_docs, n_trials = 3, 100, 2
    q_vecs = make_q_vecs(n_q)
    meta = make_meta(n_docs)
    meta[["sel_50pct", "sel_10pct", "sel_1pct"]] = True
    gt = np.tile(np.arange(10), (n_q, 1))
    r = FakeRedis(doc_ids=list(range(n_docs)))

    monkeypatch.setattr(bench_selectivity, "load_artifacts", lambda need_passages=False: (None, q_vecs, meta))
    monkeypatch.setattr(bench_selectivity, "load_ground_truth", lambda name: gt)
    monkeypatch.setattr(bench_selectivity, "get_redis_client", lambda: r)
    monkeypatch.setattr(bench_selectivity, "get_redis_cpu_seconds", lambda _r: 0.0)
    monkeypatch.setattr(bench_selectivity, "get_memory_stats", lambda _r: (1.0, 2.0))
    monkeypatch.setattr(bench_selectivity, "NUM_TRIALS", n_trials)
    patch_outputs(monkeypatch, bench_selectivity, tmp_path)

    bench_selectivity.main()

    trials = pd.read_csv(tmp_path / "redis_selectivity_trials_t.csv")
    assert len(trials) == 2 * 4 * n_trials  # {pre,post} x {100,50,10,1%} x trials
    assert set(trials["strategy"]) == {"pre_filter", "post_filter"}
    assert set(trials["filter"]) == {"unfiltered", "50pct", "10pct", "1pct"}
    assert (trials["recall_at_10"] == 1.0).all()
    assert (trials["backend"] == "redis").all()

    summary = pd.read_csv(tmp_path / "redis_selectivity_summary_t.csv")
    assert len(summary) == 8
    assert (summary["n_trials"] == n_trials).all()

    # warm-up (q_vecs[:10]) + one search per query per trial per strategy/filter
    assert len(r.searches) == n_q + (2 * 4 * n_trials * n_q)


# ---------------------------------------------------------------------------
# bench_cold_warm.py tests
# ---------------------------------------------------------------------------

def test_cold_warm_run_pass_executes_every_query():
    r = FakeRedis()
    q_vecs = make_q_vecs(3)
    q = Query("*=>[KNN 10 @embedding $vec AS score]").dialect(2)

    lat_ms = bench_cold_warm.run_pass(r, q, q_vecs)

    assert isinstance(lat_ms, np.ndarray) and lat_ms.shape == (3,)
    assert np.all(lat_ms >= 0.0)
    assert [c.index for c in r.searches] == [redis_config.INDEX_NAME] * 3
    assert [c.vec for c in r.searches] == [v.tobytes() for v in q_vecs]


def test_cold_warm_main_uses_fresh_client_each_trial(monkeypatch, tmp_path):
    n_q, n_trials = 4, 2
    q_vecs = make_q_vecs(n_q)
    clients = fake_redis_factory(monkeypatch, bench_cold_warm)
    monkeypatch.setattr(bench_cold_warm, "load_artifacts", lambda need_passages=False: (None, q_vecs, None))
    monkeypatch.setattr(bench_cold_warm, "NUM_TRIALS", n_trials)
    patch_outputs(monkeypatch, bench_cold_warm, tmp_path)

    bench_cold_warm.main()

    # One brand-new connection per trial, closed afterwards
    assert len(clients) == n_trials
    assert all(c.closed for c in clients)
    for c in clients:
        # first query + cold pass + 2 warmup passes + measured warm pass
        assert len(c.searches) == 1 + n_q + 2 * n_q + n_q
        assert c.searches[0].vec == q_vecs[0].tobytes()  # the cold query is the first query vector

    trials = pd.read_csv(tmp_path / "redis_cold_warm_trials_t.csv")
    assert trials["state"].tolist() == ["cold", "warm"] * n_trials
    assert trials["trial"].tolist() == [1, 1, 2, 2]
    assert (trials["first_query_ms"] > 0).all()
    assert (trials["qps"] > 0).all()

    summary = pd.read_csv(tmp_path / "redis_cold_warm_summary_t.csv")
    assert sorted(summary["state"]) == ["cold", "warm"]
    assert (summary["n_trials"] == n_trials).all()


# ---------------------------------------------------------------------------
# bench_concurrency.py tests
# ---------------------------------------------------------------------------

def test_worker_task_runs_queries_on_the_shared_pool(monkeypatch):
    monkeypatch.setattr(bench_concurrency, "QUERIES_PER_CLIENT", 5)
    clients = fake_redis_factory(monkeypatch, bench_concurrency)
    pool = MagicMock()
    q_bytes = [b"\x01", b"\x02"]
    query_str = "*=>[KNN 10 @embedding $vec EF_RUNTIME 50 AS score]"

    latencies = bench_concurrency.worker_task(pool, q_bytes, query_str)

    client, = clients
    assert client.ctor_kwargs == {"connection_pool": pool}
    assert len(latencies) == 5 and all(lat >= 0.0 for lat in latencies)
    assert [c.vec for c in client.searches] == [b"\x01", b"\x02", b"\x01", b"\x02", b"\x01"]
    assert all(c.query == query_str and c.limit == (0, redis_config.K) for c in client.searches)


def test_concurrency_main_sweeps_every_client_count(monkeypatch, tmp_path):
    n_trials, per_client = 2, 4
    q_vecs = make_q_vecs(6)
    admin = FakeRedis()
    pools = []

    def fake_pool(max_connections):
        pool = MagicMock(name=f"pool{max_connections}")
        pool.max_connections = max_connections
        pools.append(pool)
        return pool

    clients = fake_redis_factory(monkeypatch, bench_concurrency)
    cpu_clock = itertools.count(step=2)  # +2 CPU-seconds on every sample
    monkeypatch.setattr(bench_concurrency, "CLIENT_COUNTS", [1, 3])
    monkeypatch.setattr(bench_concurrency, "QUERIES_PER_CLIENT", per_client)
    monkeypatch.setattr(bench_concurrency, "NUM_TRIALS", n_trials)
    monkeypatch.setattr(bench_concurrency, "get_redis_client", lambda: admin)
    monkeypatch.setattr(bench_concurrency, "get_redis_pool", fake_pool)
    monkeypatch.setattr(bench_concurrency, "load_artifacts", lambda need_passages=False: (None, q_vecs, None))
    monkeypatch.setattr(bench_concurrency, "get_redis_cpu_seconds", lambda _r: float(next(cpu_clock)))
    monkeypatch.setattr(bench_concurrency, "get_memory_stats", lambda _r: (1.0, 2.0))
    patch_outputs(monkeypatch, bench_concurrency, tmp_path)

    bench_concurrency.main()

    assert len(admin.searches) == len(q_vecs)                # warm-up on the admin connection
    assert [p.max_connections for p in pools] == [1 + 4, 3 + 4]  # pool sized n_clients + 4
    assert all(p.disconnect.call_count == 1 for p in pools)
    assert len(clients) == n_trials * (1 + 3)                # one pooled client per worker per trial

    trials = pd.read_csv(tmp_path / "redis_concurrency_trials_t.csv")
    assert trials["clients"].tolist() == [1, 1, 3, 3]
    assert trials["total_queries"].tolist() == [per_client, per_client, 3 * per_client, 3 * per_client]
    assert (trials["qps"] > 0).all()
    assert (trials["active_cpu_pct"] > 0).all()

    summary = pd.read_csv(tmp_path / "redis_concurrency_summary_t.csv")
    assert summary["clients"].tolist() == [1, 3]


# ---------------------------------------------------------------------------
# bench_ef_sweep.py tests
# ---------------------------------------------------------------------------

def test_ef_sweep_main_varies_ef_runtime_and_scores_recall(monkeypatch, tmp_path):
    n_q, n_trials = 3, 2
    q_vecs = make_q_vecs(n_q)
    gt = np.tile(np.arange(10), (n_q, 1))

    def handler(query_string, params):
        if " EF_RUNTIME 10 " in query_string:      # low ef -> only half the true neighbours
            return [0, 1, 2, 3, 4, 90, 91, 92, 93, 94]
        return list(range(10))                      # everything else is exact

    r = FakeRedis(handler=handler)
    monkeypatch.setattr(bench_ef_sweep, "EF_VALUES", [10, 100])
    monkeypatch.setattr(bench_ef_sweep, "NUM_TRIALS", n_trials)
    monkeypatch.setattr(bench_ef_sweep, "get_redis_client", lambda: r)
    monkeypatch.setattr(bench_ef_sweep, "load_artifacts", lambda need_passages=False: (None, q_vecs, None))
    monkeypatch.setattr(bench_ef_sweep, "load_ground_truth", lambda name: gt)
    monkeypatch.setattr(bench_ef_sweep, "get_redis_cpu_seconds", lambda _r: 0.0)
    patch_outputs(monkeypatch, bench_ef_sweep, tmp_path)

    bench_ef_sweep.main()

    # warm-up at EF_RUNTIME 50 first, then each ef value for every trial and query
    assert all(" EF_RUNTIME 50 " in c.query for c in r.searches[:n_q])
    assert sum(" EF_RUNTIME 10 " in c.query for c in r.searches) == n_trials * n_q
    assert sum(" EF_RUNTIME 100 " in c.query for c in r.searches) == n_trials * n_q
    assert len(r.searches) == n_q + 2 * n_trials * n_q

    trials = pd.read_csv(tmp_path / "redis_ef_sweep_trials_t.csv")
    assert trials["ef_search"].tolist() == [10, 10, 100, 100]
    assert trials["recall_at_10"].tolist() == pytest.approx([0.5, 0.5, 1.0, 1.0])

    summary = pd.read_csv(tmp_path / "redis_ef_sweep_summary_t.csv")
    assert summary.set_index("ef_search")["recall_at_10_median"].to_dict() == pytest.approx(
        {10: 0.5, 100: 1.0}
    )


# ---------------------------------------------------------------------------
# bench_scale.py tests
# ---------------------------------------------------------------------------

def test_get_scales_default_and_env(monkeypatch):
    monkeypatch.delenv("SCALE_DATASETS", raising=False)
    assert bench_scale.get_scales() == bench_scale.DEFAULT_SCALES

    monkeypatch.setenv("SCALE_DATASETS", " 25k , 50k , , 100k ")
    assert bench_scale.get_scales() == ["25k", "50k", "100k"]


def test_load_scale_to_redis_flushes_creates_schema_and_bulk_loads(monkeypatch, tmp_path):
    n, dim = 5, 4
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    p_vecs64 = np.random.default_rng(2).random((n, dim))  # float64 on disk
    np.save(data_dir / "passages_s.npy", p_vecs64)
    np.save(data_dir / "queries_s.npy", np.ones((2, dim)))
    np.save(data_dir / "gt_top10_unfiltered_s.npy", np.arange(20).reshape(2, 10))
    meta = make_meta(n, row_idx_start=100)
    meta.to_parquet(data_dir / "metadata_s.parquet")

    r = FakeRedis(info_responses=[{"indexing": 1}, {"indexing": 1}])
    created = []
    monkeypatch.setattr(bench_scale, "DATA_DIR", data_dir)
    monkeypatch.setattr(bench_scale, "BATCH_SIZE", 2)
    monkeypatch.setattr(
        bench_scale, "create_schema",
        lambda _r, dim: (created.append(dim), _r.events.append("create_schema")),
    )
    monkeypatch.setattr(bench_scale.time, "sleep", lambda s: None)

    num_docs, build_s, q_vecs, gt = bench_scale.load_scale_to_redis(r, "s")

    assert num_docs == n
    assert build_s >= 0.0
    assert q_vecs.dtype == np.float32 and q_vecs.shape == (2, dim)
    assert np.array_equal(gt, np.arange(20).reshape(2, 10))

    assert r.events == ["flushdb", "create_schema"]  # wipe first, then rebuild the schema
    assert created == [dim]

    pipe, = r.pipelines
    assert pipe.batch_sizes == [2, 2, 1]
    assert [k for k, _ in pipe.hset_calls] == [f"doc:{i}" for i in range(100, 105)]
    p_vecs32 = p_vecs64.astype(np.float32)
    for i, (_, mapping) in enumerate(pipe.hset_calls):
        assert mapping["embedding"] == p_vecs32[i].tobytes()
        assert mapping["sel_10pct"] == ("1" if meta.iloc[i]["sel_10pct"] else "0")

    assert r.index_info_calls == 3  # two "still indexing" polls, then done


def test_scale_main_loads_each_scale_and_writes_summary(monkeypatch, tmp_path):
    n_q, n_trials = 3, 2
    q_vecs = make_q_vecs(n_q)
    gt = np.tile(np.arange(10), (n_q, 1))
    sizes = {"a": 100, "b": 200}
    loads = []

    def fake_loader(_r, scale):
        loads.append(scale)
        return sizes[scale], 1.5, q_vecs, gt

    r = FakeRedis(doc_ids=list(range(10)))
    monkeypatch.setenv("SCALE_DATASETS", "a,b")
    monkeypatch.setattr(bench_scale, "load_scale_to_redis", fake_loader)
    monkeypatch.setattr(bench_scale, "get_redis_client", lambda: r)
    monkeypatch.setattr(bench_scale, "get_redis_cpu_seconds", lambda _r: 0.0)
    monkeypatch.setattr(bench_scale, "get_memory_stats", lambda _r: (1.0, 2.0))
    monkeypatch.setattr(bench_scale, "NUM_TRIALS", n_trials)
    monkeypatch.setattr(bench_scale, "RESULTS_DIR", tmp_path / "results")

    bench_scale.main()

    assert loads == ["a", "b"]
    trials = pd.read_csv(tmp_path / "results" / "redis_scale_trials.csv")
    assert trials["dataset"].tolist() == ["a", "a", "b", "b"]
    assert trials["num_docs"].tolist() == [100, 100, 200, 200]
    assert (trials["index_build_s"] == 1.5).all()
    assert (trials["recall_at_10"] == 1.0).all()

    summary = pd.read_csv(tmp_path / "results" / "redis_scale_summary.csv")
    assert summary["num_docs"].tolist() == [100, 200]
