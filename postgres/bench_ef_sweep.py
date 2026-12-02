"""
Final HNSW efSearch (hnsw.ef_search) Sweep for PostgreSQL + pgvector.
Sweeps hnsw.ef_search across [10, 25, 50, 100, 200] on unfiltered queries over 3 trials
to build the Recall@10 vs. Latency tradeoff curve.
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
    NUM_TRIALS,
    get_postgres_connection,
    configure_session,
    load_artifacts,
    load_ground_truth,
    vector_literal,
    compute_recall_at_k,
    get_postgres_cpu_seconds,
    summarize_trials,
)

EF_VALUES = [10, 25, 50, 100, 200]

SQL = f"""
    SELECT row_idx
    FROM {TABLE_NAME}
    ORDER BY {VECTOR_COLUMN} <#> %s::vector
    LIMIT {K}
"""


def main():
    connection = get_postgres_connection(autocommit=True)
    _, q_vecs, _ = load_artifacts(need_passages=False)
    q_literals = [vector_literal(v) for v in q_vecs]
    gt = load_ground_truth("unfiltered")

    trial_rows = []
    try:
        # Warmup
        configure_session(connection, ef_search=50, iterative_scan="off")
        with connection.cursor() as cursor:
            for lit in q_literals[:10]:
                cursor.execute(SQL, (lit,))
                cursor.fetchall()

        for ef in EF_VALUES:
            configure_session(connection, ef_search=ef, iterative_scan="off")

            for trial in range(1, NUM_TRIALS + 1):
                lat_ms = []
                retrieved = np.full((len(q_literals), K), -1, dtype=np.int64)

                cpu_before = get_postgres_cpu_seconds()
                t_start = time.perf_counter()

                with connection.cursor() as cursor:
                    for i, lit in enumerate(q_literals):
                        t0 = time.perf_counter()
                        cursor.execute(SQL, (lit,))
                        rows = cursor.fetchall()
                        lat_ms.append((time.perf_counter() - t0) * 1000.0)
                        for j, (row_idx,) in enumerate(rows[:K]):
                            retrieved[i, j] = int(row_idx)

                wall_s = time.perf_counter() - t_start
                cpu_after = get_postgres_cpu_seconds()
                active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
                lat_arr = np.array(lat_ms)
                recall = compute_recall_at_k(retrieved, gt, K)

                trial_rows.append({
                    "backend": "postgres",
                    "dataset": DATASET_SUFFIX,
                    "ef_search": ef,
                    "trial": trial,
                    "p50_ms": float(np.percentile(lat_arr, 50)),
                    "p95_ms": float(np.percentile(lat_arr, 95)),
                    "p99_ms": float(np.percentile(lat_arr, 99)),
                    "qps": len(q_literals) / wall_s,
                    "recall_at_10": recall,
                    "active_cpu_pct": active_cpu_pct,
                })
                print(
                    f"[ef_search={ef:3d} | trial {trial}/{NUM_TRIALS}] "
                    f"p50={np.percentile(lat_arr, 50):.2f}ms  p99={np.percentile(lat_arr, 99):.2f}ms  "
                    f"QPS={len(q_literals)/wall_s:.0f}  Recall@10={recall:.4f}"
                )
    finally:
        connection.close()

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "ef_search"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "recall_at_10", "active_cpu_pct"],
    )

    trials_csv = RESULTS_DIR / f"postgres_ef_sweep_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"postgres_ef_sweep_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()
