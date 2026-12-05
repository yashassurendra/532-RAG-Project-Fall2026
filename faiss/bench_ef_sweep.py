"""
Final HNSW efSearch Sweep for FAISS.
Sweeps efSearch across [10, 25, 50, 100, 200] on unfiltered queries over 3 trials
to build the Recall@10 vs. Latency tradeoff curve.
"""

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
    load_ground_truth,
    compute_recall_at_k,
    get_process_cpu_seconds,
    summarize_trials,
)

EF_VALUES = [10, 25, 50, 100, 200]


def main():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Serialized FAISS index not found at {INDEX_PATH}. Run faiss/load_and_index.py first."
        )

    configure_faiss_threads(FAISS_THREADS)
    _, q_vecs, _ = load_artifacts(need_passages=False)
    gt = load_ground_truth("unfiltered")
    index = faiss.read_index(str(INDEX_PATH))

    # Warmup
    warm_params = faiss.SearchParametersHNSW(efSearch=DEFAULT_EF_SEARCH)
    for i in range(min(10, len(q_vecs))):
        index.search(q_vecs[i : i + 1], K, params=warm_params)

    trial_rows = []
    for ef in EF_VALUES:
        params = faiss.SearchParametersHNSW(efSearch=ef)

        for trial in range(1, NUM_TRIALS + 1):
            lat_ms = []
            retrieved = np.full((len(q_vecs), K), -1, dtype=np.int64)

            cpu_before = get_process_cpu_seconds()
            t_start = time.perf_counter()

            for i in range(len(q_vecs)):
                q = q_vecs[i : i + 1]
                t0 = time.perf_counter()
                _, indices = index.search(q, K, params=params)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                retrieved[i, :] = indices[0, :K]

            wall_s = time.perf_counter() - t_start
            cpu_after = get_process_cpu_seconds()
            active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
            lat_arr = np.array(lat_ms)
            recall = compute_recall_at_k(retrieved, gt, K)

            trial_rows.append({
                "backend": "faiss",
                "dataset": DATASET_SUFFIX,
                "ef_search": ef,
                "trial": trial,
                "p50_ms": float(np.percentile(lat_arr, 50)),
                "p95_ms": float(np.percentile(lat_arr, 95)),
                "p99_ms": float(np.percentile(lat_arr, 99)),
                "qps": len(q_vecs) / wall_s,
                "recall_at_10": recall,
                "active_cpu_pct": active_cpu_pct,
            })
            print(
                f"[ef_search={ef:3d} | trial {trial}/{NUM_TRIALS}] "
                f"p50={np.percentile(lat_arr, 50):.3f}ms  p99={np.percentile(lat_arr, 99):.3f}ms  "
                f"QPS={len(q_vecs)/wall_s:.0f}  Recall@10={recall:.4f}"
            )

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "ef_search"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "recall_at_10", "active_cpu_pct"],
    )

    trials_csv = RESULTS_DIR / f"faiss_ef_sweep_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"faiss_ef_sweep_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()