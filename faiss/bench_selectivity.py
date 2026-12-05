"""
Final Selectivity Benchmark for FAISS.
Compares Pre-Filtering (FAISS HNSW native IDSelectorBatch) vs. Post-Filtering
(unfiltered over-retrieval + Python metadata filtering) across
100% (unfiltered), 50%, 10%, and 1% selectivity over 3 trials.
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
    get_process_ram_mb,
    summarize_trials,
)

# Number of candidates fetched in post-filtering before applying the metadata mask
POSTFILTER_K_OVER = 100

FILTERS = [
    ("unfiltered", None),
    ("50pct", "sel_50pct"),
    ("10pct", "sel_10pct"),
    ("1pct", "sel_1pct"),
]


def run_prefilter(index: faiss.Index, q_vecs: np.ndarray, mask: np.ndarray):
    """Run FAISS HNSW native pre-filtered KNN using IDSelectorBatch for all queries."""
    if mask is None:
        params = faiss.SearchParametersHNSW(efSearch=DEFAULT_EF_SEARCH)
    else:
        allowed_ids = np.flatnonzero(mask).astype(np.int64)
        selector = faiss.IDSelectorBatch(allowed_ids)
        params = faiss.SearchParametersHNSW(efSearch=DEFAULT_EF_SEARCH, sel=selector)

    latencies_ms = []
    retrieved = np.full((len(q_vecs), K), -1, dtype=np.int64)

    for i in range(len(q_vecs)):
        q = q_vecs[i : i + 1]
        t0 = time.perf_counter()
        _, indices = index.search(q, K, params=params)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        retrieved[i, :] = indices[0, :K]

    return np.array(latencies_ms), retrieved


def run_postfilter(index: faiss.Index, q_vecs: np.ndarray, mask: np.ndarray):
    """Fetch unfiltered top-K_OVER from FAISS, then filter by metadata mask in Python."""
    k_fetch = K if mask is None else POSTFILTER_K_OVER
    ef_fetch = max(DEFAULT_EF_SEARCH, k_fetch)
    params = faiss.SearchParametersHNSW(efSearch=ef_fetch)

    latencies_ms = []
    retrieved = np.full((len(q_vecs), K), -1, dtype=np.int64)

    for i in range(len(q_vecs)):
        q = q_vecs[i : i + 1]
        t0 = time.perf_counter()
        _, indices = index.search(q, k_fetch, params=params)
        kept = []
        for idx in indices[0]:
            idx_int = int(idx)
            if idx_int < 0:
                continue
            if mask is None or mask[idx_int]:
                kept.append(idx_int)
                if len(kept) == K:
                    break
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        for j, idx_int in enumerate(kept):
            retrieved[i, j] = idx_int

    return np.array(latencies_ms), retrieved


def main():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Serialized FAISS index not found at {INDEX_PATH}. Run faiss/load_and_index.py first."
        )

    configure_faiss_threads(FAISS_THREADS)
    _, q_vecs, meta = load_artifacts(need_passages=False)
    index = faiss.read_index(str(INDEX_PATH))

    # Warmup pass so HNSW graph pages and CPU caches are warm
    warmup_params = faiss.SearchParametersHNSW(efSearch=DEFAULT_EF_SEARCH)
    for i in range(min(10, len(q_vecs))):
        index.search(q_vecs[i : i + 1], K, params=warmup_params)

    trial_rows = []
    for strategy in ["pre_filter", "post_filter"]:
        for filter_name, mask_col in FILTERS:
            gt = load_ground_truth(filter_name)
            mask = None if mask_col is None else meta[mask_col].to_numpy(dtype=bool)

            for trial in range(1, NUM_TRIALS + 1):
                cpu_before = get_process_cpu_seconds()
                t_start = time.perf_counter()

                if strategy == "pre_filter":
                    lat_ms, retrieved = run_prefilter(index, q_vecs, mask)
                else:
                    lat_ms, retrieved = run_postfilter(index, q_vecs, mask)

                wall_s = time.perf_counter() - t_start
                cpu_after = get_process_cpu_seconds()
                active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
                process_ram_mb = get_process_ram_mb()
                recall = compute_recall_at_k(retrieved, gt, K)

                trial_rows.append({
                    "backend": "faiss",
                    "dataset": DATASET_SUFFIX,
                    "strategy": strategy,
                    "filter": filter_name,
                    "trial": trial,
                    "p50_ms": float(np.percentile(lat_ms, 50)),
                    "p95_ms": float(np.percentile(lat_ms, 95)),
                    "p99_ms": float(np.percentile(lat_ms, 99)),
                    "qps": len(q_vecs) / wall_s,
                    "recall_at_10": recall,
                    "active_cpu_pct": active_cpu_pct,
                    "process_ram_mb": process_ram_mb,
                })
                print(
                    f"[{strategy:11s} | {filter_name:10s} | trial {trial}/{NUM_TRIALS}] "
                    f"p50={np.percentile(lat_ms, 50):.3f}ms  p99={np.percentile(lat_ms, 99):.3f}ms  "
                    f"QPS={len(q_vecs)/wall_s:.0f}  Recall@10={recall:.4f}"
                )

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "strategy", "filter"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "recall_at_10", "active_cpu_pct", "process_ram_mb"],
    )

    trials_csv = RESULTS_DIR / f"faiss_selectivity_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"faiss_selectivity_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()