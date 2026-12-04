import os
import time
import faiss
import numpy as np
import pandas as pd

# --- Configuration ---
DATA_DIR = os.path.join("data", "processed")
# METRICS_DIR = "metrics"
METRICS_DIR = "results/faiss"
OUTPUT_CSV = os.path.join(METRICS_DIR, "faiss_efsearch_results.csv")

HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
EF_SEARCH_VALUES = [16, 32, 64, 128, 256, 512]
TOP_K = 10
NUM_TRIALS = 3


def compute_recall_at_k(retrieved_ids, gt_ids, k=10):
    """Computes mean Recall@k across all queries."""
    recalls = []
    for pred, gt in zip(retrieved_ids, gt_ids):
        pred_set = set(pred[:k])
        gt_set = set(gt[:k])
        recalls.append(len(pred_set.intersection(gt_set)) / float(k))
    return float(np.mean(recalls))


def main():
    os.makedirs(METRICS_DIR, exist_ok=True)

    print("Loading 100k dataset artifacts...")
    corpus_vectors = np.ascontiguousarray(
        np.load(os.path.join(DATA_DIR, "passages_100k.npy")), dtype="float32"
    )
    query_vectors = np.ascontiguousarray(
        np.load(os.path.join(DATA_DIR, "queries_100k.npy")), dtype="float32"
    )
    gt_ids = np.load(os.path.join(DATA_DIR, "gt_top10_unfiltered_100k.npy"))

    dim = corpus_vectors.shape[1]
    num_docs = corpus_vectors.shape[0]
    num_queries = query_vectors.shape[0]
    print(f"Loaded {num_docs} corpus vectors (dim={dim}) and {num_queries} queries.")

    # Build HNSW index once
    print(f"Building FAISS IndexHNSWFlat (M={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION})...")
    build_start = time.perf_counter()
    index = faiss.IndexHNSWFlat(dim, HNSW_M)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.add(corpus_vectors)
    build_time = time.perf_counter() - build_start
    print(f"HNSW index built in {build_time:.2f}s.\n")

    results = []

    for ef in EF_SEARCH_VALUES:
        index.hnsw.efSearch = ef
        trial_recalls = []
        trial_p50 = []
        trial_p95 = []
        trial_p99 = []
        trial_qps = []

        # Quick warmup pass so cache effects don't skew Trial 1
        _ = index.search(query_vectors[: min(10, num_queries)], TOP_K)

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

            trial_recalls.append(recall)
            trial_p50.append(p50)
            trial_p95.append(p95)
            trial_p99.append(p99)
            trial_qps.append(qps)

        row = {
            "efSearch": ef,
            "recall_at_10_median": float(np.median(trial_recalls)),
            "recall_at_10_std": float(np.std(trial_recalls)),
            "p50_ms_median": float(np.median(trial_p50)),
            "p95_ms_median": float(np.median(trial_p95)),
            "p99_ms_median": float(np.median(trial_p99)),
            "p99_ms_iqr": float(np.percentile(trial_p99, 75) - np.percentile(trial_p99, 25)),
            "qps_median": float(np.median(trial_qps)),
            "qps_std": float(np.std(trial_qps)),
        }
        results.append(row)
        print(
            f"efSearch={ef:<4} | Recall@10={row['recall_at_10_median']:.4f} | "
            f"p50={row['p50_ms_median']:.3f}ms | p99={row['p99_ms_median']:.3f}ms | "
            f"QPS={row['qps_median']:.1f}"
        )

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved efSearch sweep results to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()