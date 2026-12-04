import gc
import os
import time
import faiss
import numpy as np
import pandas as pd

# --- Configuration ---
DATA_DIR = os.path.join("data", "processed")
# METRICS_DIR = "metrics"
METRICS_DIR = "results/faiss"
OUTPUT_CSV = os.path.join(METRICS_DIR, "faiss_cold_warm_results.csv")
TEMP_INDEX_PATH = os.path.join(DATA_DIR, "temp_hnsw_100k.index")

HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
EF_SEARCH = 64  # Sweet spot from efSearch sweep (99.4% recall)
TOP_K = 10
NUM_TRIALS = 3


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
        "p50": float(np.percentile(latencies_ms, 50)),
        "p95": float(np.percentile(latencies_ms, 95)),
        "p99": float(np.percentile(latencies_ms, 99)),
        "qps": num_queries / total_elapsed,
    }


def main():
    os.makedirs(METRICS_DIR, exist_ok=True)

    print("Loading 100k dataset artifacts...")
    corpus_vectors = np.ascontiguousarray(
        np.load(os.path.join(DATA_DIR, "passages_100k.npy")), dtype="float32"
    )
    query_vectors = np.ascontiguousarray(
        np.load(os.path.join(DATA_DIR, "queries_100k.npy")), dtype="float32"
    )

    dim = corpus_vectors.shape[1]
    print(f"Loaded {corpus_vectors.shape[0]} vectors (dim={dim}) and {query_vectors.shape[0]} queries.")

    # Build once and serialize to disk so cold trials load cleanly from disk
    print(f"Building HNSW index (M={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION})...")
    index = faiss.IndexHNSWFlat(dim, HNSW_M)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.add(corpus_vectors)
    faiss.write_index(index, TEMP_INDEX_PATH)
    del index, corpus_vectors
    gc.collect()
    print(f"Saved temporary index to {TEMP_INDEX_PATH}\n")

    cold_load_ms, cold_p50, cold_p95, cold_p99, cold_qps = [], [], [], [], []
    warm_p50, warm_p95, warm_p99, warm_qps = [], [], [], []

    for trial in range(1, NUM_TRIALS + 1):
        # --- COLD RUN ---
        t_load0 = time.perf_counter()
        cold_index = faiss.read_index(TEMP_INDEX_PATH)
        cold_index.hnsw.efSearch = EF_SEARCH
        t_load1 = time.perf_counter()
        load_ms = (t_load1 - t_load0) * 1000.0

        c_stats = run_query_pass(cold_index, query_vectors)
        cold_load_ms.append(load_ms)
        cold_p50.append(c_stats["p50"])
        cold_p95.append(c_stats["p95"])
        cold_p99.append(c_stats["p99"])
        cold_qps.append(c_stats["qps"])

        # --- WARM RUN ---
        # Warm up CPU caches with 2 full passes before timing
        _ = run_query_pass(cold_index, query_vectors)
        _ = run_query_pass(cold_index, query_vectors)

        w_stats = run_query_pass(cold_index, query_vectors)
        warm_p50.append(w_stats["p50"])
        warm_p95.append(w_stats["p95"])
        warm_p99.append(w_stats["p99"])
        warm_qps.append(w_stats["qps"])

        print(
            f"Trial {trial}/{NUM_TRIALS} | "
            f"Cold Load={load_ms:.1f}ms, Cold p99={c_stats['p99']:.3f}ms | "
            f"Warm p99={w_stats['p99']:.3f}ms"
        )

        del cold_index
        gc.collect()

    # Clean up temporary index file
    if os.path.exists(TEMP_INDEX_PATH):
        os.remove(TEMP_INDEX_PATH)

    results = [
        {
            "mode": "cold",
            "index_load_ms_median": float(np.median(cold_load_ms)),
            "p50_ms_median": float(np.median(cold_p50)),
            "p95_ms_median": float(np.median(cold_p95)),
            "p99_ms_median": float(np.median(cold_p99)),
            "p99_ms_iqr": float(np.percentile(cold_p99, 75) - np.percentile(cold_p99, 25)),
            "qps_median": float(np.median(cold_qps)),
            "qps_std": float(np.std(cold_qps)),
        },
        {
            "mode": "warm",
            "index_load_ms_median": 0.0,
            "p50_ms_median": float(np.median(warm_p50)),
            "p95_ms_median": float(np.median(warm_p95)),
            "p99_ms_median": float(np.median(warm_p99)),
            "p99_ms_iqr": float(np.percentile(warm_p99, 75) - np.percentile(warm_p99, 25)),
            "qps_median": float(np.median(warm_qps)),
            "qps_std": float(np.std(warm_qps)),
        },
    ]

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved Cold vs. Warm results to {OUTPUT_CSV}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()