"""
Dataset Scale Sweep for FAISS HNSW.
Sweeps TREC-COVID subsets [50k, 100k, full171k], rebuilding the IndexHNSWFlat
(M=16, efConstruction=200, efSearch=50, METRIC_INNER_PRODUCT) at each scale in
a fresh subprocess so process RSS accurately reflects each dataset size without
allocator retention from previous scales.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from faiss_config import (
    DEFAULT_EF_SEARCH,
    K,
    NUM_TRIALS,
    RESULTS_DIR,
    build_hnsw_index,
    compute_recall_at_k,
    get_process_cpu_seconds,
    get_process_rss_mb,
    load_artifacts,
    load_ground_truth,
    summarize_trials,
)

DEFAULT_SCALES = ["50k", "100k", "full171k"]


def get_scales() -> list[str]:
    raw = os.getenv("SCALE_DATASETS")
    return [s.strip() for s in raw.split(",") if s.strip()] if raw else DEFAULT_SCALES


def run_single_scale(scale: str) -> pd.DataFrame:
    print(f"\n=== FAISS Scale: {scale} ===")
    base_ram_mb = get_process_rss_mb()
    passages, q_vecs, meta = load_artifacts(need_passages=True, suffix=scale)
    gt = load_ground_truth("unfiltered", suffix=scale)
    num_docs = len(meta)

    t_build = time.perf_counter()
    index = build_hnsw_index(passages)
    index_build_s = time.perf_counter() - t_build
    faiss_ram_mb = max(0.0, get_process_rss_mb() - base_ram_mb)
    print(f"Built index for {num_docs:,} docs in {index_build_s:.3f}s ({faiss_ram_mb:.1f} MB)")

    params = faiss.SearchParametersHNSW(efSearch=DEFAULT_EF_SEARCH)
    for i in range(min(10, len(q_vecs))):
        index.search(q_vecs[i : i + 1], K, params=params)

    rows = []
    for trial in range(1, NUM_TRIALS + 1):
        lat_ms = []
        retrieved = np.full((len(q_vecs), K), -1, dtype=np.int64)

        cpu_before = get_process_cpu_seconds()
        t_start = time.perf_counter()

        for i in range(len(q_vecs)):
            t0 = time.perf_counter()
            _, ids = index.search(q_vecs[i : i + 1], K, params=params)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            retrieved[i] = ids[0][:K]

        wall_s = time.perf_counter() - t_start
        cpu_after = get_process_cpu_seconds()
        active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
        lat_arr = np.array(lat_ms)
        recall = compute_recall_at_k(retrieved, gt, K)

        rows.append(
            {
                "backend": "faiss",
                "dataset": scale,
                "num_docs": num_docs,
                "trial": trial,
                "index_build_s": index_build_s,
                "p50_ms": float(np.percentile(lat_arr, 50)),
                "p95_ms": float(np.percentile(lat_arr, 95)),
                "p99_ms": float(np.percentile(lat_arr, 99)),
                "qps": len(q_vecs) / wall_s,
                "recall_at_10": recall,
                "active_cpu_pct": active_cpu_pct,
                "faiss_ram_mb": faiss_ram_mb,
                "docker_ram_mb": 0.0,
            }
        )
        print(
            f"[{scale:8s} | trial {trial}/{NUM_TRIALS}] "
            f"p50={np.percentile(lat_arr, 50):.3f}ms  p99={np.percentile(lat_arr, 99):.3f}ms  "
            f"QPS={len(q_vecs)/wall_s:.0f}  Recall@10={recall:.4f}  RAM={faiss_ram_mb:.1f}MB"
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-scale", help="Internal flag to benchmark one scale in isolation.")
    parser.add_argument("--out-csv", help="Internal output CSV path for --single-scale.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.single_scale:
        df = run_single_scale(args.single_scale)
        df.to_csv(args.out_csv, index=False)
        return

    scales = get_scales()
    frames = []
    for scale in scales:
        tmp_csv = RESULTS_DIR / f".tmp_faiss_scale_{scale}.csv"
        try:
            subprocess.run(
                [sys.executable, __file__, "--single-scale", scale, "--out-csv", str(tmp_csv)],
                check=True,
            )
            frames.append(pd.read_csv(tmp_csv))
        finally:
            if tmp_csv.exists():
                tmp_csv.unlink()

    trials_df = pd.concat(frames, ignore_index=True)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "num_docs"],
        metric_cols=[
            "index_build_s",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "qps",
            "recall_at_10",
            "active_cpu_pct",
            "faiss_ram_mb",
            "docker_ram_mb",
        ],
    )

    trials_csv = RESULTS_DIR / "faiss_scale_trials.csv"
    summary_csv = RESULTS_DIR / "faiss_scale_summary.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()
