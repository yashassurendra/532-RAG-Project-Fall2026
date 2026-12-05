import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import psutil
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from faiss_backend import FaissBackend, DEFAULT_EF_SEARCH

DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results" / "faiss"
DATASET_SUFFIX = os.getenv("DATASET_SUFFIX", "full171k")
NUM_TRIALS = int(os.getenv("NUM_TRIALS", "3"))
THREAD_COUNTS = [1, 4, 8, 16, 32]
K = 10


def summarize_trials(df: pd.DataFrame, group_cols: list, metric_cols: list) -> pd.DataFrame:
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


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    process = psutil.Process(os.getpid())

    passages_path = DATA_DIR / f"passages_{DATASET_SUFFIX}.npy"
    metadata_path = DATA_DIR / f"metadata_{DATASET_SUFFIX}.parquet"
    queries_path = DATA_DIR / f"queries_{DATASET_SUFFIX}.npy"

    print(f"Starting {NUM_TRIALS}-trial FAISS concurrency benchmark ({DATASET_SUFFIX})...")
    backend = FaissBackend(passages_path, metadata_path, ef_search=DEFAULT_EF_SEARCH)
    q_vecs = np.ascontiguousarray(np.load(queries_path), dtype=np.float32)

    # Warmup
    for q in q_vecs[:10]:
        backend.search_prefilter(q, filter_col=None, k=K)

    def run_single_query(q):
        t0 = time.perf_counter()
        backend.search_prefilter(q, filter_col=None, k=K)
        return (time.perf_counter() - t0) * 1000.0

    trial_rows = []
    for threads in THREAD_COUNTS:
        # Each simulated client executes the full query set
        workload = [q_vecs[i] for _ in range(threads) for i in range(len(q_vecs))]
        total_queries = len(workload)

        for trial in range(1, NUM_TRIALS + 1):
            cpu_before = process.cpu_times()
            t_start = time.perf_counter()

            with ThreadPoolExecutor(max_workers=threads) as executor:
                lat_ms = list(executor.map(run_single_query, workload))

            wall_s = time.perf_counter() - t_start
            cpu_after = process.cpu_times()
            cpu_delta = (cpu_after.user + cpu_after.system) - (cpu_before.user + cpu_before.system)
            active_cpu_pct = (cpu_delta / wall_s) * 100.0 if wall_s > 0 else 0.0

            lat_arr = np.array(lat_ms, dtype=float)
            p50 = float(np.percentile(lat_arr, 50))
            p95 = float(np.percentile(lat_arr, 95))
            p99 = float(np.percentile(lat_arr, 99))
            qps = total_queries / wall_s

            trial_rows.append({
                "backend": "faiss",
                "dataset": DATASET_SUFFIX,
                "threads": threads,
                "trial": trial,
                "p50_ms": p50,
                "p95_ms": p95,
                "p99_ms": p99,
                "qps": qps,
                "active_cpu_pct": active_cpu_pct,
            })
            print(
                f"[threads={threads:2d} | trial {trial}/{NUM_TRIALS}] "
                f"p50={p50:.3f}ms  p99={p99:.3f}ms  QPS={qps:.0f}  CPU={active_cpu_pct:.1f}%"
            )

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "threads"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "active_cpu_pct"],
    )

    trials_csv = RESULTS_DIR / f"faiss_concurrency_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"faiss_concurrency_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()