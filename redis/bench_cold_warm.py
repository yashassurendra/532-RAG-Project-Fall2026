"""
Final Cold-Start vs. Warm Steady-State Benchmark for Redis Stack.
Measures fresh-connection first-query latency (cold) vs. post-warmup
steady-state latency (warm) over 3 trials for the final comparison table.
"""

import time
import numpy as np
import pandas as pd
import redis
from redis.commands.search.query import Query
from redis_config import (
    DATASET_SUFFIX,
    RESULTS_DIR,
    INDEX_NAME,
    VECTOR_FIELD,
    K,
    DEFAULT_EF_RUNTIME,
    NUM_TRIALS,
    REDIS_HOST,
    REDIS_PORT,
    load_artifacts,
    summarize_trials,
)


def run_pass(r: redis.Redis, q: Query, q_vecs: np.ndarray) -> np.ndarray:
    """Execute all queries sequentially and return per-query latencies in ms."""
    lat_ms = []
    for vec in q_vecs:
        t0 = time.perf_counter()
        r.ft(INDEX_NAME).search(q, query_params={"vec": vec.tobytes()})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    return np.array(lat_ms)


def main():
    _, q_vecs, _ = load_artifacts(need_passages=False)
    q = (
        Query(f"*=>[KNN {K} @{VECTOR_FIELD} $vec EF_RUNTIME {DEFAULT_EF_RUNTIME} AS score]")
        .return_fields("score")
        .sort_by("score")
        .paging(0, K)
        .dialect(2)
    )

    trial_rows = []
    for trial in range(1, NUM_TRIALS + 1):
        # --- COLD PHASE: brand-new TCP connection, zero warmup ---
        cold_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=False)
        t0 = time.perf_counter()
        cold_client.ft(INDEX_NAME).search(q, query_params={"vec": q_vecs[0].tobytes()})
        first_query_ms = (time.perf_counter() - t0) * 1000.0

        cold_lat = run_pass(cold_client, q, q_vecs)
        trial_rows.append({
            "backend": "redis",
            "dataset": DATASET_SUFFIX,
            "state": "cold",
            "trial": trial,
            "first_query_ms": first_query_ms,
            "p50_ms": float(np.percentile(cold_lat, 50)),
            "p95_ms": float(np.percentile(cold_lat, 95)),
            "p99_ms": float(np.percentile(cold_lat, 99)),
            "qps": len(q_vecs) / (np.sum(cold_lat) / 1000.0),
        })

        # --- WARM PHASE: 2 full warmup passes on the same connection, then measure ---
        for _ in range(2):
            run_pass(cold_client, q, q_vecs)

        warm_lat = run_pass(cold_client, q, q_vecs)
        trial_rows.append({
            "backend": "redis",
            "dataset": DATASET_SUFFIX,
            "state": "warm",
            "trial": trial,
            "first_query_ms": float(warm_lat[0]),
            "p50_ms": float(np.percentile(warm_lat, 50)),
            "p95_ms": float(np.percentile(warm_lat, 95)),
            "p99_ms": float(np.percentile(warm_lat, 99)),
            "qps": len(q_vecs) / (np.sum(warm_lat) / 1000.0),
        })

        cold_client.close()
        print(
            f"[trial {trial}/{NUM_TRIALS}] "
            f"COLD first={first_query_ms:.2f}ms p50={np.percentile(cold_lat, 50):.2f}ms | "
            f"WARM p50={np.percentile(warm_lat, 50):.2f}ms p99={np.percentile(warm_lat, 99):.2f}ms"
        )

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "state"],
        metric_cols=["first_query_ms", "p50_ms", "p95_ms", "p99_ms", "qps"],
    )

    trials_csv = RESULTS_DIR / f"redis_cold_warm_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"redis_cold_warm_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()