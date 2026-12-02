"""
Final Concurrency Sweep for PostgreSQL + pgvector.
Sweeps [1, 4, 8, 16, 32] concurrent client threads over 3 trials using a
thread-safe psycopg2 ThreadedConnectionPool, measuring aggregate QPS, tail
latency (p99), active PostgreSQL container CPU%, and memory usage.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postgres_config import (
    DATASET_SUFFIX,
    RESULTS_DIR,
    TABLE_NAME,
    VECTOR_COLUMN,
    K,
    DEFAULT_EF_SEARCH,
    NUM_TRIALS,
    get_postgres_connection,
    get_postgres_pool,
    configure_session,
    load_artifacts,
    vector_literal,
    get_postgres_cpu_seconds,
    get_memory_stats,
    summarize_trials,
)

CLIENT_COUNTS = [1, 4, 8, 16, 32]
QUERIES_PER_CLIENT = 50  # Each thread runs 50 queries (up to 1,600 total at 32 clients)

SQL = f"""
    SELECT row_idx
    FROM {TABLE_NAME}
    ORDER BY {VECTOR_COLUMN} <#> %s::vector
    LIMIT {K}
"""


def worker_task(pool, q_literals: list) -> list:
    """Execute QUERIES_PER_CLIENT searches on a dedicated pooled connection."""
    connection = pool.getconn()
    try:
        latencies = []
        n_vecs = len(q_literals)
        with connection.cursor() as cursor:
            for i in range(QUERIES_PER_CLIENT):
                t0 = time.perf_counter()
                cursor.execute(SQL, (q_literals[i % n_vecs],))
                cursor.fetchall()
                latencies.append((time.perf_counter() - t0) * 1000.0)
        return latencies
    finally:
        pool.putconn(connection)


def prepare_pool(n_clients: int):
    """Open n_clients connections up front and configure each session's HNSW params."""
    pool = get_postgres_pool(max_connections=n_clients + 4)
    conns = [pool.getconn() for _ in range(n_clients)]
    for c in conns:
        c.autocommit = True
        configure_session(c, ef_search=DEFAULT_EF_SEARCH, iterative_scan="off")
    for c in conns:
        pool.putconn(c)
    return pool


def main():
    admin_conn = get_postgres_connection(autocommit=True)
    _, q_vecs, _ = load_artifacts(need_passages=False)
    q_literals = [vector_literal(v) for v in q_vecs]

    trial_rows = []
    try:
        # Warmup
        configure_session(admin_conn, ef_search=DEFAULT_EF_SEARCH, iterative_scan="off")
        with admin_conn.cursor() as cursor:
            for lit in q_literals[:10]:
                cursor.execute(SQL, (lit,))
                cursor.fetchall()

        for n_clients in CLIENT_COUNTS:
            pool = prepare_pool(n_clients)

            try:
                for trial in range(1, NUM_TRIALS + 1):
                    cpu_before = get_postgres_cpu_seconds()
                    t_start = time.perf_counter()

                    with ThreadPoolExecutor(max_workers=n_clients) as executor:
                        futures = [
                            executor.submit(worker_task, pool, q_literals)
                            for _ in range(n_clients)
                        ]
                        all_latencies = []
                        for f in futures:
                            all_latencies.extend(f.result())

                    wall_s = time.perf_counter() - t_start
                    cpu_after = get_postgres_cpu_seconds()
                    active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
                    postgres_ram_mb, docker_ram_mb = get_memory_stats(admin_conn)

                    lat_arr = np.array(all_latencies)
                    total_queries = len(lat_arr)
                    qps = total_queries / wall_s

                    trial_rows.append({
                        "backend": "postgres",
                        "dataset": DATASET_SUFFIX,
                        "clients": n_clients,
                        "trial": trial,
                        "total_queries": total_queries,
                        "p50_ms": float(np.percentile(lat_arr, 50)),
                        "p95_ms": float(np.percentile(lat_arr, 95)),
                        "p99_ms": float(np.percentile(lat_arr, 99)),
                        "qps": qps,
                        "active_cpu_pct": active_cpu_pct,
                        "postgres_ram_mb": postgres_ram_mb,
                        "docker_ram_mb": docker_ram_mb,
                    })
                    print(
                        f"[clients={n_clients:2d} | trial {trial}/{NUM_TRIALS}] "
                        f"QPS={qps:7.1f}  p50={np.percentile(lat_arr, 50):.2f}ms  "
                        f"p99={np.percentile(lat_arr, 99):.2f}ms  CPU={active_cpu_pct:.1f}%"
                    )
            finally:
                pool.closeall()
    finally:
        admin_conn.close()

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "clients"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "active_cpu_pct", "postgres_ram_mb", "docker_ram_mb"],
    )

    trials_csv = RESULTS_DIR / f"postgres_concurrency_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"postgres_concurrency_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()
