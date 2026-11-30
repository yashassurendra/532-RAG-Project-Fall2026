"""
Final HNSW efSearch (EF_RUNTIME) Sweep for Redis Stack.
Sweeps EF_RUNTIME across [10, 25, 50, 100, 200] on unfiltered queries over 3 trials
to build the Recall@10 vs. Latency tradeoff curve.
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
    NUM_TRIALS,
    get_redis_client,
    load_artifacts,
    load_ground_truth,
    parse_doc_id,
    compute_recall_at_k,
    get_redis_cpu_seconds,
    summarize_trials,
)

EF_VALUES = [10, 25, 50, 100, 200]


def main():
    r = get_redis_client()
    _, q_vecs, _ = load_artifacts(need_passages=False)
    gt = load_ground_truth("unfiltered")

    # Warmup
    warm_q = Query(f"*=>[KNN {K} @{VECTOR_FIELD} $vec EF_RUNTIME 50 AS score]").paging(0, K).dialect(2)
    for vec in q_vecs[:10]:
        r.ft(INDEX_NAME).search(warm_q, query_params={"vec": vec.tobytes()})

    trial_rows = []
    for ef in EF_VALUES:
        q = (
            Query(f"*=>[KNN {K} @{VECTOR_FIELD} $vec EF_RUNTIME {ef} AS score]")
            .return_fields("score")
            .sort_by("score")
            .paging(0, K)
            .dialect(2)
        )

        for trial in range(1, NUM_TRIALS + 1):
            lat_ms = []
            retrieved = np.full((len(q_vecs), K), -1, dtype=np.int64)

            cpu_before = get_redis_cpu_seconds(r)
            t_start = time.perf_counter()

            for i, vec in enumerate(q_vecs):
                t0 = time.perf_counter()
                res = r.ft(INDEX_NAME).search(q, query_params={"vec": vec.tobytes()})
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                for j, doc in enumerate(res.docs[:K]):
                    retrieved[i, j] = parse_doc_id(doc.id)

            wall_s = time.perf_counter() - t_start
            cpu_after = get_redis_cpu_seconds(r)
            active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
            lat_arr = np.array(lat_ms)
            recall = compute_recall_at_k(retrieved, gt, K)

            trial_rows.append({
                "backend": "redis",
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
                f"p50={np.percentile(lat_arr, 50):.2f}ms  p99={np.percentile(lat_arr, 99):.2f}ms  "
                f"QPS={len(q_vecs)/wall_s:.0f}  Recall@10={recall:.4f}"
            )

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "ef_search"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "recall_at_10", "active_cpu_pct"],
    )

    trials_csv = RESULTS_DIR / f"redis_ef_sweep_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"redis_ef_sweep_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()