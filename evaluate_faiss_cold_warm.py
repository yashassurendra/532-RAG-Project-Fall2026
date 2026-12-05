import gc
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
NUM_TRIALS = int(os.getenv("NUM_TRIALS", "3"))

TEMP_INDEX_PATH = DATA_DIR / f"temp_hnsw_{DATASET_SUFFIX}.index"

HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
EF_SEARCH = 50  # Matches DEFAULT_EF_SEARCH in faiss_backend.py
FAISS_THREADS = 4
TOP_K = 10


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


def run_query_pass(index, query_vectors):
    """Runs all queries sequentially and returns latency stats + QPS."""
    num_queries = query_vectors.shape[0]
    latencies_ms = []

    total_start = time.perf_counter()
    for i in range(num_queries):
        q = query_vectors[i : i + 1]
        t0 = time.perf_counter()
        _, _ = index.search(q, TOP_K)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
    total_elapsed = time.perf_counter() - total_start

    return {
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "qps": num_queries / total_elapsed,
    }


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

    dim = corpus_vectors.shape[1]
    print(f"Loaded {corpus_vectors.shape[0]:,} vectors (dim={dim}) and {query_vectors.shape[0]} queries.")

    # Build once and serialize to disk so cold trials load cleanly from disk
    print(f"Building HNSW index (M={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION}, metric=IP)...")
    t_build = time.perf_counter()
    index = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.add(corpus_vectors)
    faiss.write_index(index, str(TEMP_INDEX_PATH))
    del index, corpus_vectors
    gc.collect()
    print(f"Built & saved temporary index in {time.perf_counter() - t_build:.2f}s.\n")

    trial_rows = []
    for trial in range(1, NUM_TRIALS + 1):
        # --- COLD RUN ---
        t_load0 = time.perf_counter()
        cold_index = faiss.read_index(str(TEMP_INDEX_PATH))
        cold_index.hnsw.efSearch = EF_SEARCH
        load_ms = (time.perf_counter() - t_load0) * 1000.0

        c_stats = run_query_pass(cold_index, query_vectors)
        trial_rows.append({
            "backend": "faiss",
            "dataset": DATASET_SUFFIX,
            "mode": "cold",
            "trial": trial,
            "index_load_ms": load_ms,
            "p50_ms": c_stats["p50_ms"],
            "p95_ms": c_stats["p95_ms"],
            "p99_ms": c_stats["p99_ms"],
            "qps": c_stats["qps"],
        })

        # --- WARM RUN ---
        # Warm up CPU caches with 2 full passes before timing
        _ = run_query_pass(cold_index, query_vectors)
        _ = run_query_pass(cold_index, query_vectors)

        w_stats = run_query_pass(cold_index, query_vectors)
        trial_rows.append({
            "backend": "faiss",
            "dataset": DATASET_SUFFIX,
            "mode": "warm",
            "trial": trial,
            "index_load_ms": 0.0,
            "p50_ms": w_stats["p50_ms"],
            "p95_ms": w_stats["p95_ms"],
            "p99_ms": w_stats["p99_ms"],
            "qps": w_stats["qps"],
        })

        print(
            f"[trial {trial}/{NUM_TRIALS}] "
            f"Cold Load={load_ms:.1f}ms, Cold p99={c_stats['p99_ms']:.3f}ms, QPS={c_stats['qps']:.0f} | "
            f"Warm p99={w_stats['p99_ms']:.3f}ms, QPS={w_stats['qps']:.0f}"
        )

        del cold_index
        gc.collect()

    # Clean up temporary index file
    if TEMP_INDEX_PATH.exists():
        TEMP_INDEX_PATH.unlink()

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "mode"],
        metric_cols=["index_load_ms", "p50_ms", "p95_ms", "p99_ms", "qps"],
    )

    trials_csv = RESULTS_DIR / f"faiss_cold_warm_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"faiss_cold_warm_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()