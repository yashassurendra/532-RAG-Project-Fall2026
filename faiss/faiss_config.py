"""
Shared configuration, FAISS index/path helpers, and metric utilities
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
RESULTS_DIR = ROOT_DIR / "results" / "faiss"

# FAISS HNSW and benchmark constants
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
DEFAULT_EF_SEARCH = 50
FAISS_THREADS = int(os.getenv("FAISS_THREADS", "4"))
K = 10
NUM_TRIALS = int(os.getenv("NUM_TRIALS", "3"))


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
INDEX_PATH = DATA_DIR / f"faiss_hnsw_{DATASET_SUFFIX}.index"

_PROCESS = psutil.Process(os.getpid())


def configure_faiss_threads(threads: int = FAISS_THREADS) -> None:
    """Pin FAISS OpenMP thread count to match the 4-CPU benchmark budget."""
    faiss.omp_set_num_threads(threads)


def load_artifacts(need_passages: bool = False):
    """Load query vectors, metadata Parquet, and optionally passage vectors."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    q_vecs = np.ascontiguousarray(
        np.load(DATA_DIR / f"queries_{DATASET_SUFFIX}.npy"), dtype=np.float32
    )
    meta = pd.read_parquet(DATA_DIR / f"metadata_{DATASET_SUFFIX}.parquet")
    p_vecs = (
        np.ascontiguousarray(
            np.load(DATA_DIR / f"passages_{DATASET_SUFFIX}.npy"), dtype=np.float32
        )
        if need_passages
        else None
    )
    return p_vecs, q_vecs, meta


def load_ground_truth(filter_name: str) -> np.ndarray:
    """Load exact brute-force top-10 row_idx ground truth for a filter level."""
    return np.load(DATA_DIR / f"gt_top10_{filter_name}_{DATASET_SUFFIX}.npy")


def compute_recall_at_k(retrieved: np.ndarray, ground_truth: np.ndarray, k: int = 10) -> float:
    """Compute mean Recall@k across all queries (ignoring padded -1 entries)."""
    recalls = []
    for i in range(len(ground_truth)):
        ret_set = {int(x) for x in retrieved[i, :k] if int(x) >= 0}
        gt_set = set(int(x) for x in ground_truth[i, :k])
        recalls.append(len(ret_set.intersection(gt_set)) / float(k))
    return float(np.mean(recalls))


def get_process_cpu_seconds() -> float:
    """Return cumulative current-process CPU time (user + system) in seconds."""
    cpu = _PROCESS.cpu_times()
    return float(cpu.user + cpu.system)


def get_process_ram_mb() -> float:
    """Return current process resident memory (RSS) in MiB."""
    return _PROCESS.memory_info().rss / (1024.0 * 1024.0)


def get_faiss_stats():
    """Return (rss_ram_mb, cumulative_cpu_seconds) for the FAISS process."""
    return get_process_ram_mb(), get_process_cpu_seconds()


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