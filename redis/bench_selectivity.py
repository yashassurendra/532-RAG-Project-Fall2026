"""
Final Selectivity Benchmark for Redis Stack.
Compares Pre-Filtering (RediSearch native hybrid KNN) vs. Post-Filtering
(unfiltered over-retrieval + client-side metadata filtering) across
100% (unfiltered), 50%, 10%, and 1% selectivity over 3 trials.
"""

import time
import numpy as np
import pandas as pd
from redis.commands.search.query import Query
from redis_config import (
    DATASET_SUFFIX,
    RESULTS_DIR,
    INDEX_NAME,
    VECTOR_FIELD,
    K,
    DEFAULT_EF_RUNTIME,
    NUM_TRIALS,
    get_redis_client,
    load_artifacts,
    load_ground_truth,
    parse_doc_id,
    compute_recall_at_k,
    get_redis_cpu_seconds,
    get_memory_stats,
    summarize_trials,
)

# Number of candidates fetched in post-filtering before applying the metadata mask
POSTFILTER_K_OVER = 100

FILTERS = [
    ("unfiltered", "*", None),
    ("50pct", "(@sel_50pct:{1})", "sel_50pct"),
    ("10pct", "(@sel_10pct:{1})", "sel_10pct"),
    ("1pct", "(@sel_1pct:{1})", "sel_1pct"),
]


def run_prefilter(r, q_vecs, filter_expr: str):
    """Run RediSearch native hybrid pre-filtered KNN for all queries."""
    query_str = f"{filter_expr}=>[KNN {K} @{VECTOR_FIELD} $vec EF_RUNTIME {DEFAULT_EF_RUNTIME} AS score]"
    q = Query(query_str).return_fields("score").sort_by("score").paging(0, K).dialect(2)

    latencies_ms = []
    retrieved = np.full((len(q_vecs), K), -1, dtype=np.int64)

    for i, vec in enumerate(q_vecs):
        t0 = time.perf_counter()
        res = r.ft(INDEX_NAME).search(q, query_params={"vec": vec.tobytes()})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        for j, doc in enumerate(res.docs[:K]):
            retrieved[i, j] = parse_doc_id(doc.id)

    return np.array(latencies_ms), retrieved


def run_postfilter(r, q_vecs, mask: np.ndarray):
    """Fetch unfiltered top-K_OVER from Redis, then filter by metadata mask in Python."""
    k_fetch = K if mask is None else POSTFILTER_K_OVER
    ef_fetch = max(DEFAULT_EF_RUNTIME, k_fetch)
    query_str = f"*=>[KNN {k_fetch} @{VECTOR_FIELD} $vec EF_RUNTIME {ef_fetch} AS score]"
    q = Query(query_str).return_fields("score").sort_by("score").paging(0, k_fetch).dialect(2)

    latencies_ms = []
    retrieved = np.full((len(q_vecs), K), -1, dtype=np.int64)

    for i, vec in enumerate(q_vecs):
        t0 = time.perf_counter()
        res = r.ft(INDEX_NAME).search(q, query_params={"vec": vec.tobytes()})
        kept = []
        for doc in res.docs:
            idx = parse_doc_id(doc.id)
            if mask is None or mask[idx]:
                kept.append(idx)
                if len(kept) == K:
                    break
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        for j, idx in enumerate(kept):
            retrieved[i, j] = idx

    return np.array(latencies_ms), retrieved


def main():
    r = get_redis_client()
    _, q_vecs, meta = load_artifacts(need_passages=False)

    # Warmup pass so HNSW pages and connection buffers are warm
    warmup_q = Query(f"*=>[KNN {K} @{VECTOR_FIELD} $vec EF_RUNTIME {DEFAULT_EF_RUNTIME} AS score]").paging(0, K).dialect(2)
    for vec in q_vecs[:10]:
        r.ft(INDEX_NAME).search(warmup_q, query_params={"vec": vec.tobytes()})

    trial_rows = []
    for strategy in ["pre_filter", "post_filter"]:
        for filter_name, filter_expr, mask_col in FILTERS:
            gt = load_ground_truth(filter_name)
            mask = None if mask_col is None else meta[mask_col].to_numpy(dtype=bool)

            for trial in range(1, NUM_TRIALS + 1):
                cpu_before = get_redis_cpu_seconds(r)
                t_start = time.perf_counter()

                if strategy == "pre_filter":
                    lat_ms, retrieved = run_prefilter(r, q_vecs, filter_expr)
                else:
                    lat_ms, retrieved = run_postfilter(r, q_vecs, mask)

                wall_s = time.perf_counter() - t_start
                cpu_after = get_redis_cpu_seconds(r)
                active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
                redis_ram_mb, docker_ram_mb = get_memory_stats(r)
                recall = compute_recall_at_k(retrieved, gt, K)

                trial_rows.append({
                    "backend": "redis",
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
                    "redis_ram_mb": redis_ram_mb,
                    "docker_ram_mb": docker_ram_mb,
                })
                print(
                    f"[{strategy:11s} | {filter_name:10s} | trial {trial}/{NUM_TRIALS}] "
                    f"p50={np.percentile(lat_ms, 50):.2f}ms  p99={np.percentile(lat_ms, 99):.2f}ms  "
                    f"QPS={len(q_vecs)/wall_s:.0f}  Recall@10={recall:.4f}"
                )

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "strategy", "filter"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "recall_at_10", "active_cpu_pct", "redis_ram_mb", "docker_ram_mb"],
    )

    trials_csv = RESULTS_DIR / f"redis_selectivity_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"redis_selectivity_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()