"""
Final Concurrency Sweep for Redis Stack.
Sweeps [1, 4, 8, 16, 32] concurrent client threads over 3 trials using a
thread-safe Redis ConnectionPool, measuring aggregate QPS, tail latency (p99),
active Redis CPU%, and memory usage.
"""

import time
from concurrent.futures import ThreadPoolExecutor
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
    get_redis_client,
    get_redis_pool,
    load_artifacts,
    get_redis_cpu_seconds,
    get_memory_stats,
    summarize_trials,
)

CLIENT_COUNTS = [1, 4, 8, 16, 32]
QUERIES_PER_CLIENT = 50  # Each thread runs all 50 queries (up to 1,600 total at 32 clients)


def worker_task(pool: redis.ConnectionPool, q_bytes_list: list, query_str: str) -> list:
    """Execute QUERIES_PER_CLIENT searches on a dedicated pooled connection."""
    client = redis.Redis(connection_pool=pool)
    q = Query(query_str).return_fields("score").sort_by("score").paging(0, K).dialect(2)
    latencies = []
    n_vecs = len(q_bytes_list)
    for i in range(QUERIES_PER_CLIENT):
        t0 = time.perf_counter()
        client.ft(INDEX_NAME).search(q, query_params={"vec": q_bytes_list[i % n_vecs]})
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies


def main():
    admin_r = get_redis_client()
    _, q_vecs, _ = load_artifacts(need_passages=False)
    q_bytes_list = [v.tobytes() for v in q_vecs]
    query_str = f"*=>[KNN {K} @{VECTOR_FIELD} $vec EF_RUNTIME {DEFAULT_EF_RUNTIME} AS score]"

    # Warmup
    warm_q = Query(query_str).paging(0, K).dialect(2)
    for qb in q_bytes_list[:10]:
        admin_r.ft(INDEX_NAME).search(warm_q, query_params={"vec": qb})

    trial_rows = []
    for n_clients in CLIENT_COUNTS:
        pool = get_redis_pool(max_connections=n_clients + 4)

        for trial in range(1, NUM_TRIALS + 1):
            cpu_before = get_redis_cpu_seconds(admin_r)
            t_start = time.perf_counter()

            with ThreadPoolExecutor(max_workers=n_clients) as executor:
                futures = [
                    executor.submit(worker_task, pool, q_bytes_list, query_str)
                    for _ in range(n_clients)
                ]
                all_latencies = []
                for f in futures:
                    all_latencies.extend(f.result())

            wall_s = time.perf_counter() - t_start
            cpu_after = get_redis_cpu_seconds(admin_r)
            active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
            redis_ram_mb, docker_ram_mb = get_memory_stats(admin_r)

            lat_arr = np.array(all_latencies)
            total_queries = len(lat_arr)
            qps = total_queries / wall_s

            trial_rows.append({
                "backend": "redis",
                "dataset": DATASET_SUFFIX,
                "clients": n_clients,
                "trial": trial,
                "total_queries": total_queries,
                "p50_ms": float(np.percentile(lat_arr, 50)),
                "p95_ms": float(np.percentile(lat_arr, 95)),
                "p99_ms": float(np.percentile(lat_arr, 99)),
                "qps": qps,
                "active_cpu_pct": active_cpu_pct,
                "redis_ram_mb": redis_ram_mb,
                "docker_ram_mb": docker_ram_mb,
            })
            print(
                f"[clients={n_clients:2d} | trial {trial}/{NUM_TRIALS}] "
                f"QPS={qps:7.1f}  p50={np.percentile(lat_arr, 50):.2f}ms  "
                f"p99={np.percentile(lat_arr, 99):.2f}ms  CPU={active_cpu_pct:.1f}%"
            )

        pool.disconnect()

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "clients"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "active_cpu_pct", "redis_ram_mb", "docker_ram_mb"],
    )

    trials_csv = RESULTS_DIR / f"redis_concurrency_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"redis_concurrency_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()