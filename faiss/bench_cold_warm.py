"""
Final Cold-Start vs. Warm Steady-State Benchmark for FAISS.
Measures fresh-load index deserialization + first-query latency (cold) vs.
post-warmup steady-state latency (warm) over 3 trials for the final comparison table.
"""

import gc
import sys
import time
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
    summarize_trials,
)


def run_pass(index: faiss.Index, params: faiss.SearchParametersHNSW, q_vecs: np.ndarray) -> np.ndarray:
    """Execute all queries sequentially and return per-query latencies in ms."""
    lat_ms = []
    for i in range(len(q_vecs)):
        q = q_vecs[i : i + 1]
        t0 = time.perf_counter()
        index.search(q, K, params=params)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    return np.array(lat_ms)


def main():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Serialized FAISS index not found at {INDEX_PATH}. Run faiss/load_and_index.py first."
        )

    configure_faiss_threads(FAISS_THREADS)
    _, q_vecs, _ = load_artifacts(need_passages=False)
    params = faiss.SearchParametersHNSW(efSearch=DEFAULT_EF_SEARCH)

    trial_rows = []
    for trial in range(1, NUM_TRIALS + 1):
        # --- COLD PHASE: fresh index load from disk, zero warmup ---
        t_load = time.perf_counter()
        index = faiss.read_index(str(INDEX_PATH))
        index_load_ms = (time.perf_counter() - t_load) * 1000.0

        t0 = time.perf_counter()
        index.search(q_vecs[0:1], K, params=params)
        first_query_ms = (time.perf_counter() - t0) * 1000.0

        cold_lat = run_pass(index, params, q_vecs)
        trial_rows.append({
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
        })

        # --- WARM PHASE: 2 full warmup passes on the loaded index, then measure ---
        for _ in range(2):
            run_pass(index, params, q_vecs)

        warm_lat = run_pass(index, params, q_vecs)
        trial_rows.append({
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
        })

        del index
        gc.collect()
        print(
            f"[trial {trial}/{NUM_TRIALS}] "
            f"COLD load={index_load_ms:.1f}ms first={first_query_ms:.3f}ms p50={np.percentile(cold_lat, 50):.3f}ms | "
            f"WARM p50={np.percentile(warm_lat, 50):.3f}ms p99={np.percentile(warm_lat, 99):.3f}ms"
        )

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