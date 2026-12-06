"""
Final Concurrency Sweep for FAISS HNSW.
Sweeps [1, 4, 8, 16, 32] concurrent client threads over 3 trials (50 queries per
client, up to 1,600 total queries at 32 clients), measuring aggregate QPS, tail
latency (p99), active CPU%, and process RAM usage. At most four searches execute
at once to match the database containers' four-CPU budgets; client queueing is
included in per-query latency.
"""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from faiss_config import (
    DATASET_SUFFIX,
    DEFAULT_EF_SEARCH,
    FAISS_THREADS,
    K,
    NUM_TRIALS,
    RESULTS_DIR,
    build_hnsw_index,
    get_process_cpu_seconds,
    get_process_rss_mb,
    load_artifacts,
    summarize_trials,
)

CLIENT_COUNTS = [1, 4, 8, 16, 32]
QUERIES_PER_CLIENT = 50


def worker_task(
    index: faiss.IndexHNSWFlat,
    q_vecs: np.ndarray,
    search_slots: threading.BoundedSemaphore,
) -> list[float]:
    """Execute queries while limiting active searches to the four-CPU budget."""
    latencies = []
    n_vecs = len(q_vecs)
    for i in range(QUERIES_PER_CLIENT):
        q = q_vecs[i % n_vecs : (i % n_vecs) + 1]
        t0 = time.perf_counter()
        # Start timing before acquiring a slot so queueing contributes to client latency.
        with search_slots:
            index.search(q, K)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies


def main():
    base_ram_mb = get_process_rss_mb()
    passages, q_vecs, _ = load_artifacts(need_passages=True)
    index = build_hnsw_index(passages)
    faiss_ram_mb = max(0.0, get_process_rss_mb() - base_ram_mb)
    search_slots = threading.BoundedSemaphore(FAISS_THREADS)

    # Warmup
    for i in range(min(10, len(q_vecs))):
        index.search(q_vecs[i : i + 1], K)

    trial_rows = []
    for n_clients in CLIENT_COUNTS:
        for trial in range(1, NUM_TRIALS + 1):
            cpu_before = get_process_cpu_seconds()
            t_start = time.perf_counter()

            with ThreadPoolExecutor(max_workers=n_clients) as executor:
                futures = [
                    executor.submit(worker_task, index, q_vecs, search_slots)
                    for _ in range(n_clients)
                ]
                all_latencies = []
                for f in futures:
                    all_latencies.extend(f.result())

            wall_s = time.perf_counter() - t_start
            cpu_after = get_process_cpu_seconds()
            active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
            current_ram_mb = max(faiss_ram_mb, get_process_rss_mb() - base_ram_mb)

            lat_arr = np.array(all_latencies)
            total_queries = len(lat_arr)
            qps = total_queries / wall_s

            trial_rows.append(
                {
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
                    "faiss_ram_mb": current_ram_mb,
                    "docker_ram_mb": 0.0,
                }
            )
            print(
                f"[clients={n_clients:2d} | trial {trial}/{NUM_TRIALS}] "
                f"QPS={qps:7.1f}  p50={np.percentile(lat_arr, 50):.3f}ms  "
                f"p99={np.percentile(lat_arr, 99):.3f}ms  CPU={active_cpu_pct:.1f}%"
            )

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "clients"],
        metric_cols=[
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "qps",
            "active_cpu_pct",
            "faiss_ram_mb",
            "docker_ram_mb",
        ],
    )

    trials_csv = RESULTS_DIR / f"faiss_concurrency_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"faiss_concurrency_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()
