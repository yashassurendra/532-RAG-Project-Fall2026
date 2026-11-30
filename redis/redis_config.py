"""
Shared configuration, Redis connection helpers, and metric utilities
for all Redis Stack final benchmark scripts.
"""

import os
import re
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import redis

# Anchor paths to the repository root (one level above redis/)
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

# Redis Stack container and schema constants
CONTAINER_NAME = "rag_redis_stack"
INDEX_NAME = "idx:passages"
DOC_PREFIX = "doc:"
VECTOR_FIELD = "embedding"
K = 10
DEFAULT_EF_RUNTIME = 50
NUM_TRIALS = int(os.getenv("NUM_TRIALS", "3"))

REDIS_HOST = os.getenv("REDIS_HOST", "127.0.0.1")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))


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


def get_redis_client() -> redis.Redis:
    """Create a single Redis client and verify the server is reachable."""
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=False)
    r.ping()
    return r


def get_redis_pool(max_connections: int = 64) -> redis.ConnectionPool:
    """Create a thread-safe connection pool for multi-client concurrency sweeps."""
    return redis.ConnectionPool(
        host=REDIS_HOST,
        port=REDIS_PORT,
        max_connections=max_connections,
        decode_responses=False,
    )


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


def parse_doc_id(raw_id) -> int:
    """Extract integer row_idx from a Redis key like 'doc:12345'."""
    if isinstance(raw_id, bytes):
        raw_id = raw_id.decode("utf-8", errors="ignore")
    return int(raw_id.split(":")[-1])


def compute_recall_at_k(retrieved: np.ndarray, ground_truth: np.ndarray, k: int = 10) -> float:
    """Compute mean Recall@k across all queries (ignoring padded -1 entries)."""
    recalls = []
    for i in range(len(ground_truth)):
        ret_set = {int(x) for x in retrieved[i, :k] if int(x) >= 0}
        gt_set = set(int(x) for x in ground_truth[i, :k])
        recalls.append(len(ret_set.intersection(gt_set)) / float(k))
    return float(np.mean(recalls))


def get_redis_cpu_seconds(r: redis.Redis) -> float:
    """Return cumulative Redis server CPU time (sys + user) in seconds."""
    cpu = r.info("cpu")
    return float(cpu.get("used_cpu_sys", 0.0)) + float(cpu.get("used_cpu_user", 0.0))


def get_redis_stats(r: redis.Redis):
    """Return (used_ram_mb, peak_ram_mb, cumulative_cpu_seconds) directly from Redis."""
    mem = r.info("memory")
    cpu = r.info("cpu")
    used_mb = mem.get("used_memory", 0) / (1024.0 * 1024.0)
    peak_mb = mem.get("used_memory_peak", 0) / (1024.0 * 1024.0)
    cpu_s = float(cpu.get("used_cpu_sys", 0.0)) + float(cpu.get("used_cpu_user", 0.0))
    return used_mb, peak_mb, cpu_s


def get_memory_stats(r: redis.Redis):
    """Return (redis_internal_ram_mb, docker_container_ram_mb)."""
    redis_ram_mb = r.info("memory").get("used_memory", 0) / (1024.0 * 1024.0)
    docker_ram_mb = 0.0
    try:
        out = subprocess.check_output(
            ["docker", "stats", CONTAINER_NAME, "--no-stream", "--format", "{{.MemUsage}}"],
            text=True,
        ).strip()
        mem_used = out.split("/")[0].strip()
        if "GiB" in mem_used:
            docker_ram_mb = float(mem_used.replace("GiB", "").strip()) * 1024.0
        elif "MiB" in mem_used:
            docker_ram_mb = float(mem_used.replace("MiB", "").strip())
    except Exception:
        pass
    return redis_ram_mb, docker_ram_mb


def get_docker_and_redis_stats(r: redis.Redis):
    """Return (redis_ram_mb, docker_ram_mb, docker_cpu_pct) from Redis and Docker."""
    redis_ram_mb = r.info("memory").get("used_memory", 0) / (1024.0 * 1024.0)
    docker_ram_mb, docker_cpu_pct = 0.0, 0.0
    try:
        out = subprocess.check_output(
            ["docker", "stats", CONTAINER_NAME, "--no-stream", "--format", "{{.MemUsage}}|{{.CPUPerc}}"],
            text=True,
        ).strip()
        mem_part, cpu_part = out.split("|")
        mem_used = mem_part.split("/")[0].strip()
        if "GiB" in mem_used:
            docker_ram_mb = float(mem_used.replace("GiB", "").strip()) * 1024.0
        elif "MiB" in mem_used:
            docker_ram_mb = float(mem_used.replace("MiB", "").strip())
        docker_cpu_pct = float(cpu_part.replace("%", "").strip())
    except Exception:
        pass
    return redis_ram_mb, docker_ram_mb, docker_cpu_pct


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