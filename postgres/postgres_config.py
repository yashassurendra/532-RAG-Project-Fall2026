"""
Shared configuration, PostgreSQL connection helpers, and metric utilities
for all PostgreSQL/pgvector final benchmark scripts.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from psycopg2.pool import ThreadedConnectionPool

# Anchor paths to the repository root (one level above postgres/)
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

# PostgreSQL container and schema constants
CONTAINER_NAME = "rag_postgres"
TABLE_NAME = "passages"
INDEX_NAME = "passages_embedding_hnsw"
VECTOR_COLUMN = "embedding"
K = 10
DEFAULT_EF_SEARCH = 50
NUM_TRIALS = int(os.getenv("NUM_TRIALS", "3"))

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "127.0.0.1")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "ragdb")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")


def get_dataset_suffix() -> str:
    """Return DATASET_SUFFIX env var if set, otherwise auto-detect the latest dataset."""
    env_suffix = os.getenv("DATASET_SUFFIX")
    if env_suffix:
        return env_suffix
    if DATA_DIR.exists():
        passage_files = list(DATA_DIR.glob("passages_*.npy"))
        if passage_files:
            latest = max(passage_files, key=lambda f: f.stat().st_mtime)
            match = re.search(r"passages_(.+)\.npy", latest.name)
            if match:
                return match.group(1)
    return "full171k"


DATASET_SUFFIX = get_dataset_suffix()


def _connect_kwargs() -> dict:
    return dict(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


def configure_session(connection, ef_search: int = DEFAULT_EF_SEARCH, iterative_scan: str = "strict_order"):
    """Set per-session pgvector HNSW search parameters on a connection."""
    with connection.cursor() as cursor:
        cursor.execute(f"SET hnsw.ef_search = {int(ef_search)}")
        cursor.execute(f"SET hnsw.iterative_scan = {iterative_scan}")


def get_postgres_connection(autocommit: bool = False):
    """Create a single PostgreSQL connection and verify the server is reachable."""
    connection = psycopg2.connect(**_connect_kwargs())
    connection.autocommit = autocommit
    with connection.cursor() as cursor:
        cursor.execute("SELECT 1")
        cursor.fetchone()
    return connection


def get_postgres_pool(max_connections: int = 64) -> ThreadedConnectionPool:
    """Create a thread-safe connection pool for multi-client concurrency sweeps."""
    return ThreadedConnectionPool(minconn=0, maxconn=max_connections, **_connect_kwargs())


def load_artifacts(need_passages: bool = False):
    """Load query vectors, metadata Parquet, and optionally passage vectors."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    q_vecs = np.load(DATA_DIR / f"queries_{DATASET_SUFFIX}.npy").astype(np.float32)
    meta = pd.read_parquet(DATA_DIR / f"metadata_{DATASET_SUFFIX}.parquet")
    p_vecs = (
        np.load(DATA_DIR / f"passages_{DATASET_SUFFIX}.npy").astype(np.float32)
        if need_passages
        else None
    )
    return p_vecs, q_vecs, meta


def load_ground_truth(filter_name: str) -> np.ndarray:
    """Load exact brute-force top-10 row_idx ground truth for a filter level."""
    return np.load(DATA_DIR / f"gt_top10_{filter_name}_{DATASET_SUFFIX}.npy")


def vector_literal(vector: np.ndarray) -> str:
    """Format an embedding as a PostgreSQL vector literal."""
    return "[" + ",".join(str(float(value)) for value in vector) + "]"


def compute_recall_at_k(retrieved: np.ndarray, ground_truth: np.ndarray, k: int = K) -> float:
    """Compute mean Recall@k across all queries (ignoring padded -1 entries)."""
    recalls = []
    for i in range(len(ground_truth)):
        ret_set = {int(x) for x in retrieved[i, :k] if int(x) >= 0}
        gt_set = set(int(x) for x in ground_truth[i, :k])
        recalls.append(len(ret_set.intersection(gt_set)) / float(k))
    return float(np.mean(recalls))


def get_postgres_cpu_seconds() -> float:
    """
    Return cumulative CPU time (seconds) consumed by the PostgreSQL container.

    PostgreSQL has no server-wide CPU counter like Redis' INFO cpu, so this reads
    the container's cgroup accounting (v2 cpu.stat, falling back to v1 cpuacct).
    Returns 0.0 if Docker is unavailable.
    """
    try:
        out = subprocess.check_output(
            [
                "docker", "exec", CONTAINER_NAME, "sh", "-c",
                "cat /sys/fs/cgroup/cpu.stat 2>/dev/null || "
                "cat /sys/fs/cgroup/cpuacct/cpuacct.usage",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        match = re.search(r"usage_usec\s+(\d+)", out)
        if match:
            return int(match.group(1)) / 1e6
        return int(out.splitlines()[0]) / 1e9
    except Exception:
        return 0.0


def get_postgres_buffer_mb(connection) -> float:
    """Return MB of this database's pages currently in PostgreSQL's shared buffers."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT count(*) * current_setting('block_size')::int
            FROM pg_buffercache
            WHERE reldatabase = (
                SELECT oid FROM pg_database WHERE datname = current_database()
            )
              AND usagecount > 0
            """
        )
        cached_bytes = cursor.fetchone()[0]
    return cached_bytes / (1024.0 * 1024.0)


_MEMORY_UNITS = {
    "B": 1.0 / (1024.0 * 1024.0),
    "kB": 1.0 / 1024.0,
    "KB": 1.0 / 1024.0,
    "MB": 1.0,
    "GB": 1024.0,
    "KiB": 1.0 / 1024.0,
    "MiB": 1.0,
    "GiB": 1024.0,
}


def _parse_docker_mem_mb(mem_usage: str) -> float:
    """Parse the used half of a `docker stats` MemUsage string (e.g. '180.8MiB / 4GiB')."""
    used = mem_usage.split("/", maxsplit=1)[0].strip()
    match = re.fullmatch(r"([\d.]+)\s*([A-Za-z]+)", used)
    if not match or match.group(2) not in _MEMORY_UNITS:
        return 0.0
    return float(match.group(1)) * _MEMORY_UNITS[match.group(2)]


def get_memory_stats(connection):
    """Return (postgres_buffer_ram_mb, docker_container_ram_mb)."""
    postgres_ram_mb = get_postgres_buffer_mb(connection)
    docker_ram_mb = 0.0
    try:
        out = subprocess.check_output(
            ["docker", "stats", CONTAINER_NAME, "--no-stream", "--format", "{{.MemUsage}}"],
            text=True,
        ).strip()
        docker_ram_mb = _parse_docker_mem_mb(out)
    except Exception:
        pass
    return postgres_ram_mb, docker_ram_mb


def get_postgres_and_docker_stats(connection):
    """Return (postgres_ram_mb, docker_ram_mb, docker_cpu_pct) from PostgreSQL and Docker."""
    postgres_ram_mb = get_postgres_buffer_mb(connection)
    docker_ram_mb, docker_cpu_pct = 0.0, 0.0
    try:
        out = subprocess.check_output(
            ["docker", "stats", CONTAINER_NAME, "--no-stream", "--format", "{{.MemUsage}}|{{.CPUPerc}}"],
            text=True,
        ).strip()
        mem_part, cpu_part = out.split("|")
        docker_ram_mb = _parse_docker_mem_mb(mem_part)
        docker_cpu_pct = float(cpu_part.replace("%", "").strip())
    except Exception:
        pass
    return postgres_ram_mb, docker_ram_mb, docker_cpu_pct


def summarize_trials(df: pd.DataFrame, group_cols: list, metric_cols: list) -> pd.DataFrame:
    """Aggregate per-trial metrics into median, IQR, std, min, and max per group."""
    rows = []
    for keys, grp in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_trials"] = len(grp)
        for col in metric_cols:
            vals = grp[col].to_numpy(dtype=float)
            row[f"{col}_median"] = float(np.median(vals))
            row[f"{col}_iqr"] = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{col}_min"] = float(np.min(vals))
            row[f"{col}_max"] = float(np.max(vals))
        rows.append(row)
    return pd.DataFrame(rows)
