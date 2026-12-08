"""
Final Cold-Start vs. Warm Steady-State Benchmark for FAISS HNSW.
Measures fresh disk index load (index_load_ms) and cold first-query latency
separately vs. post-warmup steady-state latency (warm) over 3 trials,
matching the Redis and PostgreSQL cold/warm schema.
"""

import gc
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from faiss_config import (
    DATA_DIR,
    DATASET_SUFFIX,
    DEFAULT_EF_SEARCH,
    K,
    NUM_TRIALS,
    RESULTS_DIR,
    build_hnsw_index,
    load_artifacts,
    summarize_trials,
)


def run_pass(index: faiss.IndexHNSWFlat, q_vecs: np.ndarray) -> np.ndarray:
    """Execute all queries sequentially and return per-query latencies in ms."""
    lat_ms = []
    for i in range(len(q_vecs)):
        t0 = time.perf_counter()
        index.search(q_vecs[i : i + 1], K)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    return np.array(lat_ms)


def main():
    passages, q_vecs, _ = load_artifacts(need_passages=True)
    temp_index_path = DATA_DIR / f"temp_hnsw_{DATASET_SUFFIX}.index"

    index = build_hnsw_index(passages)
    faiss.write_index(index, str(temp_index_path))
    del index, passages
    gc.collect()

    trial_rows = []
    try:
        for trial in range(1, NUM_TRIALS + 1):
            # --- COLD PHASE: time disk load and first query separately ---
            t_load = time.perf_counter()
            cold_index = faiss.read_index(str(temp_index_path))
            cold_index.hnsw.efSearch = DEFAULT_EF_SEARCH
            index_load_ms = (time.perf_counter() - t_load) * 1000.0

            t0 = time.perf_counter()
            cold_index.search(q_vecs[0:1], K)
            first_query_ms = (time.perf_counter() - t0) * 1000.0

            cold_lat = run_pass(cold_index, q_vecs)
            trial_rows.append(
                {
                    "backend": "faiss",
                    "dataset": DATASET_SUFFIX,
                    "state": "cold",
                    "trial": trial,
                    "index_load_ms": index_load_ms,
                    "first_query_ms": first_query_ms,
                    "p50_ms": float(np.percentile(cold_lat, 50)),
                    "p95_ms": float(np.percentile(cold_lat, 95)),
                    "p99_ms": float(np.percentile(cold_lat, 99)),
                    "qps": len(q_vecs) / (np.sum(cold_lat) / 1000.0),
                }
            )

            # --- WARM PHASE: 2 full warmup passes in memory, then measure ---
            for _ in range(2):
                run_pass(cold_index, q_vecs)

            warm_lat = run_pass(cold_index, q_vecs)
            trial_rows.append(
                {
                    "backend": "faiss",
                    "dataset": DATASET_SUFFIX,
                    "state": "warm",
                    "trial": trial,
                    "index_load_ms": 0.0,
                    "first_query_ms": float(warm_lat[0]),
                    "p50_ms": float(np.percentile(warm_lat, 50)),
                    "p95_ms": float(np.percentile(warm_lat, 95)),
                    "p99_ms": float(np.percentile(warm_lat, 99)),
                    "qps": len(q_vecs) / (np.sum(warm_lat) / 1000.0),
                }
            )

            print(
                f"[trial {trial}/{NUM_TRIALS}] "
                f"COLD load={index_load_ms:.1f}ms first={first_query_ms:.3f}ms p50={np.percentile(cold_lat, 50):.3f}ms | "
                f"WARM p50={np.percentile(warm_lat, 50):.3f}ms p99={np.percentile(warm_lat, 99):.3f}ms"
            )
            del cold_index
            gc.collect()
    finally:
        if temp_index_path.exists():
            temp_index_path.unlink()

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "state"],
        metric_cols=["index_load_ms", "first_query_ms", "p50_ms", "p95_ms", "p99_ms", "qps"],
    )

    trials_csv = RESULTS_DIR / f"faiss_cold_warm_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"faiss_cold_warm_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()