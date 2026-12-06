"""
Shared configuration, FAISS index builders, and metric utilities
for all FAISS final benchmark scripts.
"""

import os
import re
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import psutil

# Anchor paths to the repository root (one level above faiss/)
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

# HNSW parameters aligned with Redis Stack and PostgreSQL/pgvector
K = 10
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
DEFAULT_EF_SEARCH = 50
NUM_TRIALS = int(os.getenv("NUM_TRIALS", "3"))
FAISS_THREADS = int(os.getenv("FAISS_THREADS", "4"))

if FAISS_THREADS <= 0:
    raise ValueError("FAISS_THREADS must be positive")

# Match the four-CPU limits applied to the Redis and PostgreSQL containers.
faiss.omp_set_num_threads(FAISS_THREADS)

_PROCESS = psutil.Process(os.getpid())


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


def load_artifacts(need_passages: bool = False, suffix: str | None = None):
    """Load query vectors, metadata Parquet, and optionally passage vectors."""
    ds = suffix or DATASET_SUFFIX
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    q_vecs = np.ascontiguousarray(
        np.load(DATA_DIR / f"queries_{ds}.npy"), dtype=np.float32
    )
    meta = pd.read_parquet(DATA_DIR / f"metadata_{ds}.parquet")
    p_vecs = (
        np.ascontiguousarray(np.load(DATA_DIR / f"passages_{ds}.npy"), dtype=np.float32)
        if need_passages
        else None
    )
    return p_vecs, q_vecs, meta


def load_ground_truth(filter_name: str, suffix: str | None = None) -> np.ndarray:
    """Load exact brute-force top-10 row_idx ground truth for a filter level."""
    ds = suffix or DATASET_SUFFIX
    return np.load(DATA_DIR / f"gt_top10_{filter_name}_{ds}.npy")


def build_hnsw_index(
    passages: np.ndarray,
    m: int = HNSW_M,
    ef_construction: int = HNSW_EF_CONSTRUCTION,
    ef_search: int = DEFAULT_EF_SEARCH,
) -> faiss.IndexHNSWFlat:
    """Build a FAISS IndexHNSWFlat using Inner Product over normalized vectors."""
    faiss.omp_set_num_threads(FAISS_THREADS)
    vecs = np.ascontiguousarray(passages, dtype=np.float32)
    index = faiss.IndexHNSWFlat(vecs.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search
    index.add(vecs)
    return index


def compute_recall_at_k(retrieved: np.ndarray, ground_truth: np.ndarray, k: int = K) -> float:
    """Compute mean Recall@k across all queries (ignoring padded -1 entries)."""
    recalls = []
    for i in range(len(ground_truth)):
        ret_set = {int(x) for x in retrieved[i, :k] if int(x) >= 0}
        gt_set = set(int(x) for x in ground_truth[i, :k])
        recalls.append(len(ret_set.intersection(gt_set)) / float(k))
    return float(np.mean(recalls))


def get_process_cpu_seconds() -> float:
    """Return cumulative user + system CPU time (seconds) for this Python process."""
    times = _PROCESS.cpu_times()
    return float(times.user + times.system)


def get_process_rss_mb() -> float:
    """Return current process resident set size (MB)."""
    return float(_PROCESS.memory_info().rss / (1024.0 * 1024.0))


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
