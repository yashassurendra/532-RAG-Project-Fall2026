"""
Final Cold-Start vs. Warm Steady-State Benchmark for PostgreSQL + pgvector.
Measures fresh-connection first-query latency (cold) vs. post-warmup
steady-state latency (warm) over 3 trials for the final comparison table.

Like the Redis version (whose client connects lazily on the first command),
first_query_ms for the cold state includes opening the new connection and
setting the session's HNSW parameters.
"""

import sys
import time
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
    configure_session,
    load_artifacts,
    vector_literal,
    summarize_trials,
)

SQL = f"""
    SELECT row_idx
    FROM {TABLE_NAME}
    ORDER BY {VECTOR_COLUMN} <#> %s::vector
    LIMIT {K}
"""


def run_pass(connection, q_literals: list) -> np.ndarray:
    """Execute all queries sequentially and return per-query latencies in ms."""
    lat_ms = []
    with connection.cursor() as cursor:
        for lit in q_literals:
            t0 = time.perf_counter()
            cursor.execute(SQL, (lit,))
            cursor.fetchall()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
    return np.array(lat_ms)


def main():
    _, q_vecs, _ = load_artifacts(need_passages=False)
    q_literals = [vector_literal(v) for v in q_vecs]

    trial_rows = []
    for trial in range(1, NUM_TRIALS + 1):
        # --- COLD PHASE: brand-new connection (fresh backend process), zero warmup ---
        t0 = time.perf_counter()
        cold_conn = get_postgres_connection(autocommit=True)
        configure_session(cold_conn, ef_search=DEFAULT_EF_SEARCH, iterative_scan="off")
        with cold_conn.cursor() as cursor:
            cursor.execute(SQL, (q_literals[0],))
            cursor.fetchall()
        first_query_ms = (time.perf_counter() - t0) * 1000.0

        try:
            cold_lat = run_pass(cold_conn, q_literals)
            trial_rows.append({
                "backend": "postgres",
                "dataset": DATASET_SUFFIX,
                "state": "cold",
                "trial": trial,
                "first_query_ms": first_query_ms,
                "p50_ms": float(np.percentile(cold_lat, 50)),
                "p95_ms": float(np.percentile(cold_lat, 95)),
                "p99_ms": float(np.percentile(cold_lat, 99)),
                "qps": len(q_literals) / (np.sum(cold_lat) / 1000.0),
            })

            # --- WARM PHASE: 2 full warmup passes on the same connection, then measure ---
            for _ in range(2):
                run_pass(cold_conn, q_literals)

            warm_lat = run_pass(cold_conn, q_literals)
            trial_rows.append({
                "backend": "postgres",
                "dataset": DATASET_SUFFIX,
                "state": "warm",
                "trial": trial,
                "first_query_ms": float(warm_lat[0]),
                "p50_ms": float(np.percentile(warm_lat, 50)),
                "p95_ms": float(np.percentile(warm_lat, 95)),
                "p99_ms": float(np.percentile(warm_lat, 99)),
                "qps": len(q_literals) / (np.sum(warm_lat) / 1000.0),
            })
        finally:
            cold_conn.close()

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

    trials_csv = RESULTS_DIR / f"postgres_cold_warm_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"postgres_cold_warm_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()
