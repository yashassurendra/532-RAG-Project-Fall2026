"""
Final Concurrency Sweep for FAISS.
Sweeps [1, 4, 8, 16, 32] concurrent client threads over 3 trials against the
shared in-memory HNSW index, measuring aggregate QPS, tail latency (p99),
active process CPU%, and memory usage.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import faiss
import numpy as np
import pandas as pd

# Ensure local faiss_config is imported cleanly regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faiss_config import (
    DATASET_SUFFIX,
    RESULTS_DIR,
    INDEX_PATH,
    K,
    DEFAULT_EF_SEARCH,
    FAISS_THREADS,
    NUM_TRIALS,
    configure_faiss_threads,
    load_artifacts,
    get_process_cpu_seconds,
    get_process_ram_mb,
    summarize_trials,
)

CLIENT_COUNTS = [1, 4, 8, 16, 32]
QUERIES_PER_CLIENT = 50  # Each thread runs all 50 queries (up to 1,600 total at 32 clients)


def worker_task(index: faiss.Index, q_vecs: np.ndarray) -> list:
    """Execute QUERIES_PER_CLIENT singleton searches on the shared CPU HNSW index."""
    params = faiss.SearchParametersHNSW(efSearch=DEFAULT_EF_SEARCH)
    latencies = []
    n_vecs = len(q_vecs)
    for i in range(QUERIES_PER_CLIENT):
        idx = i % n_vecs
        q = q_vecs[idx : idx + 1]
        t0 = time.perf_counter()
        index.search(q, K, params=params)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies


def main():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Serialized FAISS index not found at {INDEX_PATH}. Run faiss/load_and_index.py first."
        )

    configure_faiss_threads(FAISS_THREADS)
    _, q_vecs, _ = load_artifacts(need_passages=False)
    index = faiss.read_index(str(INDEX_PATH))

    # Warmup
    warm_params = faiss.SearchParametersHNSW(efSearch=DEFAULT_EF_SEARCH)
    for i in range(min(10, len(q_vecs))):
        index.search(q_vecs[i : i + 1], K, params=warm_params)

    trial_rows = []
    for n_clients in CLIENT_COUNTS:
        for trial in range(1, NUM_TRIALS + 1):
            cpu_before = get_process_cpu_seconds()
            t_start = time.perf_counter()

            with ThreadPoolExecutor(max_workers=n_clients) as executor:
                futures = [
                    executor.submit(worker_task, index, q_vecs)
                    for _ in range(n_clients)
                ]
                all_latencies = []
                for f in futures:
                    all_latencies.extend(f.result())

            wall_s = time.perf_counter() - t_start
            cpu_after = get_process_cpu_seconds()
            active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
            process_ram_mb = get_process_ram_mb()

            lat_arr = np.array(all_latencies)
            total_queries = len(lat_arr)
            qps = total_queries / wall_s

            trial_rows.append({
                "backend": "faiss",
                "dataset": DATASET_SUFFIX,
                "clients": n_clients,
                "trial": trial,
                "total_queries": total_queries,
                "p50_ms": float(np.percentile(lat_arr, 50)),
                "p95_ms": float(np.percentile(lat_arr, 95)),
                "p99_ms": float(np.percentile(lat_arr, 99)),
                "qps": qps,
                "active_cpu_pct": active_cpu_pct,
                "process_ram_mb": process_ram_mb,
            })
            print(
                f"[clients={n_clients:2d} | trial {trial}/{NUM_TRIALS}] "
                f"QPS={qps:7.1f}  p50={np.percentile(lat_arr, 50):.3f}ms  "
                f"p99={np.percentile(lat_arr, 99):.3f}ms  CPU={active_cpu_pct:.1f}%"
            )

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "clients"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "active_cpu_pct", "process_ram_mb"],
    )

    trials_csv = RESULTS_DIR / f"faiss_concurrency_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"faiss_concurrency_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()