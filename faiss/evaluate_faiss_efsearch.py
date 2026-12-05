import os
import time
from pathlib import Path
import faiss
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results" / "faiss"
DATASET_SUFFIX = os.getenv("DATASET_SUFFIX", "full171k")

HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
EF_SEARCH_VALUES = [10, 25, 50, 100, 200]
FAISS_THREADS = 4
TOP_K = 10
NUM_TRIALS = int(os.getenv("NUM_TRIALS", "3"))


def compute_recall_at_k(retrieved_ids, gt_ids, k=10):
    recalls = []
    for pred, gt in zip(retrieved_ids, gt_ids):
        pred_set = {int(x) for x in pred[:k] if int(x) >= 0}
        gt_set = {int(x) for x in gt[:k]}
        recalls.append(len(pred_set.intersection(gt_set)) / float(k))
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
    faiss.omp_set_num_threads(FAISS_THREADS)

    print(f"Loading {DATASET_SUFFIX} dataset artifacts (FAISS threads={FAISS_THREADS})...")
    corpus_vectors = np.ascontiguousarray(
        np.load(DATA_DIR / f"passages_{DATASET_SUFFIX}.npy"), dtype=np.float32
    )
    query_vectors = np.ascontiguousarray(
        np.load(DATA_DIR / f"queries_{DATASET_SUFFIX}.npy"), dtype=np.float32
    )
    gt_ids = np.load(DATA_DIR / f"gt_top10_unfiltered_{DATASET_SUFFIX}.npy")

    dim = corpus_vectors.shape[1]
    num_docs = corpus_vectors.shape[0]
    num_queries = query_vectors.shape[0]
    print(f"Loaded {num_docs:,} corpus vectors (dim={dim}) and {num_queries} queries.")

    print(f"Building FAISS IndexHNSWFlat (M={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION}, metric=IP)...")
    t_build = time.perf_counter()
    index = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.add(corpus_vectors)
    print(f"HNSW index built in {time.perf_counter() - t_build:.2f}s.\n")

    trial_rows = []
    for ef in EF_SEARCH_VALUES:
        index.hnsw.efSearch = ef

        # Warmup pass
        for i in range(min(15, num_queries)):
            _ = index.search(query_vectors[i : i + 1], TOP_K)

        for trial in range(1, NUM_TRIALS + 1):
            latencies_ms = []
            retrieved_all = np.empty((num_queries, TOP_K), dtype=np.int64)

            total_start = time.perf_counter()
            for i in range(num_queries):
                q = query_vectors[i : i + 1]
                t0 = time.perf_counter()
                _, I = index.search(q, TOP_K)
                t1 = time.perf_counter()
                latencies_ms.append((t1 - t0) * 1000.0)
                retrieved_all[i] = I[0]
            total_elapsed = time.perf_counter() - total_start

            recall = compute_recall_at_k(retrieved_all, gt_ids, k=TOP_K)
            p50 = float(np.percentile(latencies_ms, 50))
            p95 = float(np.percentile(latencies_ms, 95))
            p99 = float(np.percentile(latencies_ms, 99))
            qps = num_queries / total_elapsed

            trial_rows.append({
                "backend": "faiss",
                "dataset": DATASET_SUFFIX,
                "ef_search": ef,
                "trial": trial,
                "p50_ms": p50,
                "p95_ms": p95,
                "p99_ms": p99,
                "qps": qps,
                "recall_at_10": recall,
            })
            print(
                f"[ef_search={ef:3d} | trial {trial}/{NUM_TRIALS}] "
                f"p50={p50:.3f}ms  p99={p99:.3f}ms  QPS={qps:.0f}  Recall@10={recall:.4f}"
            )

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "ef_search"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "recall_at_10"],
    )

    trials_csv = RESULTS_DIR / f"faiss_efsearch_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"faiss_efsearch_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()