import os
import sys
import time
from pathlib import Path
import psutil
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from faiss_backend import FaissBackend, DEFAULT_EF_SEARCH, POSTFILTER_K_OVER

DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results" / "faiss"
DATASET_SUFFIX = os.getenv("DATASET_SUFFIX", "full171k")
NUM_TRIALS = int(os.getenv("NUM_TRIALS", "3"))
K = 10

FILTERS = [
    ("unfiltered", None),
    ("50pct", "sel_50pct"),
    ("10pct", "sel_10pct"),
    ("1pct", "sel_1pct"),
]


def compute_recall_at_k(retrieved: np.ndarray, ground_truth: np.ndarray, k: int = K) -> float:
    recalls = []
    for i in range(len(ground_truth)):
        ret_set = {int(x) for x in retrieved[i, :k] if int(x) >= 0}
        gt_set = {int(x) for x in ground_truth[i, :k]}
        recalls.append(len(ret_set.intersection(gt_set)) / float(k))
    return float(np.mean(recalls))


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
    base_mem_mb = process.memory_info().rss / (1024.0 * 1024.0)

    passages_path = DATA_DIR / f"passages_{DATASET_SUFFIX}.npy"
    metadata_path = DATA_DIR / f"metadata_{DATASET_SUFFIX}.parquet"
    queries_path = DATA_DIR / f"queries_{DATASET_SUFFIX}.npy"

    print(f"Starting 3-trial FAISS selectivity benchmark ({DATASET_SUFFIX})...")
    backend = FaissBackend(passages_path, metadata_path, ef_search=DEFAULT_EF_SEARCH)
    ram_mb = process.memory_info().rss / (1024.0 * 1024.0) - base_mem_mb
    print(f"FAISS Index + Metadata RAM delta: {ram_mb:.2f} MB")

    q_vecs = np.ascontiguousarray(np.load(queries_path), dtype=np.float32)

    # Warmup
    for q in q_vecs[:10]:
        backend.search_prefilter(q, filter_col=None, k=K)

    trial_rows = []
    for strategy in ["pre_filter", "post_filter"]:
        for filter_name, filter_col in FILTERS:
            gt = np.load(DATA_DIR / f"gt_top10_{filter_name}_{DATASET_SUFFIX}.npy")

            # Warmup for this strategy/filter
            for q in q_vecs[:10]:
                if strategy == "pre_filter":
                    backend.search_prefilter(q, filter_col=filter_col, k=K)
                else:
                    backend.search_postfilter(q, filter_col=filter_col, k=K, k_over=POSTFILTER_K_OVER)

            for trial in range(1, NUM_TRIALS + 1):
                lat_ms = []
                retrieved = np.full((len(q_vecs), K), -1, dtype=np.int64)

                cpu_before = process.cpu_times()
                t_start = time.perf_counter()

                for i, q in enumerate(q_vecs):
                    t0 = time.perf_counter()
                    if strategy == "pre_filter":
                        ids = backend.search_prefilter(q, filter_col=filter_col, k=K)
                    else:
                        ids = backend.search_postfilter(q, filter_col=filter_col, k=K, k_over=POSTFILTER_K_OVER)
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    retrieved[i, : len(ids)] = ids[:K]

                wall_s = time.perf_counter() - t_start
                cpu_after = process.cpu_times()
                cpu_delta = (cpu_after.user + cpu_after.system) - (cpu_before.user + cpu_before.system)
                active_cpu_pct = (cpu_delta / wall_s) * 100.0 if wall_s > 0 else 0.0
                recall = compute_recall_at_k(retrieved, gt, K)

                lat_arr = np.array(lat_ms)
                trial_rows.append({
                    "backend": "faiss",
                    "dataset": DATASET_SUFFIX,
                    "strategy": strategy,
                    "filter": filter_name,
                    "trial": trial,
                    "p50_ms": float(np.percentile(lat_arr, 50)),
                    "p95_ms": float(np.percentile(lat_arr, 95)),
                    "p99_ms": float(np.percentile(lat_arr, 99)),
                    "qps": len(q_vecs) / wall_s,
                    "recall_at_10": recall,
                    "active_cpu_pct": active_cpu_pct,
                    "index_ram_mb": ram_mb,
                })
                print(
                    f"[{strategy:11s} | {filter_name:10s} | trial {trial}/{NUM_TRIALS}] "
                    f"p50={np.percentile(lat_arr, 50):.3f}ms  p99={np.percentile(lat_arr, 99):.3f}ms  "
                    f"QPS={len(q_vecs)/wall_s:.0f}  Recall@10={recall:.4f}"
                )

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "strategy", "filter"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "recall_at_10", "active_cpu_pct", "index_ram_mb"],
    )

    trials_csv = RESULTS_DIR / f"faiss_selectivity_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"faiss_selectivity_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()