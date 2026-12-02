"""
Final Selectivity Benchmark for PostgreSQL + pgvector.
Compares Pre-Filtering (pgvector native filtered HNSW scan with
hnsw.iterative_scan = strict_order) vs. Post-Filtering (unfiltered
over-retrieval + client-side metadata filtering) across 100% (unfiltered),
50%, 10%, and 1% selectivity over 3 trials.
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
    load_ground_truth,
    vector_literal,
    compute_recall_at_k,
    get_postgres_cpu_seconds,
    get_memory_stats,
    summarize_trials,
)

# Number of candidates fetched in post-filtering before applying the metadata mask
POSTFILTER_K_OVER = 100

FILTERS = [
    ("unfiltered", "", None),
    ("50pct", "WHERE sel_50pct = TRUE", "sel_50pct"),
    ("10pct", "WHERE sel_10pct = TRUE", "sel_10pct"),
    ("1pct", "WHERE sel_1pct = TRUE", "sel_1pct"),
]


def knn_sql(where_clause: str, limit: int) -> str:
    return f"""
        SELECT row_idx
        FROM {TABLE_NAME}
        {where_clause}
        ORDER BY {VECTOR_COLUMN} <#> %s::vector
        LIMIT {limit}
    """


def run_prefilter(connection, q_literals: list, where_clause: str):
    """Run pgvector native filtered HNSW KNN (iterative scan) for all queries."""
    configure_session(connection, ef_search=DEFAULT_EF_SEARCH, iterative_scan="strict_order")
    sql = knn_sql(where_clause, K)

    latencies_ms = []
    retrieved = np.full((len(q_literals), K), -1, dtype=np.int64)

    with connection.cursor() as cursor:
        for i, lit in enumerate(q_literals):
            t0 = time.perf_counter()
            cursor.execute(sql, (lit,))
            rows = cursor.fetchall()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            for j, (row_idx,) in enumerate(rows[:K]):
                retrieved[i, j] = int(row_idx)

    return np.array(latencies_ms), retrieved


def run_postfilter(connection, q_literals: list, mask: np.ndarray):
    """Fetch unfiltered top-K_OVER from PostgreSQL, then filter by metadata mask in Python."""
    k_fetch = K if mask is None else POSTFILTER_K_OVER
    ef_fetch = max(DEFAULT_EF_SEARCH, k_fetch)
    # Plain (non-iterative) HNSW scan: returns at most ef_search candidates
    configure_session(connection, ef_search=ef_fetch, iterative_scan="off")
    sql = knn_sql("", k_fetch)

    latencies_ms = []
    retrieved = np.full((len(q_literals), K), -1, dtype=np.int64)

    with connection.cursor() as cursor:
        for i, lit in enumerate(q_literals):
            t0 = time.perf_counter()
            cursor.execute(sql, (lit,))
            rows = cursor.fetchall()
            kept = []
            for (row_idx,) in rows:
                idx = int(row_idx)
                if mask is None or mask[idx]:
                    kept.append(idx)
                    if len(kept) == K:
                        break
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            for j, idx in enumerate(kept):
                retrieved[i, j] = idx

    return np.array(latencies_ms), retrieved


def main():
    connection = get_postgres_connection(autocommit=True)
    _, q_vecs, meta = load_artifacts(need_passages=False)
    # Pre-format vector literals so Python string formatting is not timed
    q_literals = [vector_literal(v) for v in q_vecs]

    try:
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT count(*) FROM {TABLE_NAME}")
            num_docs = int(cursor.fetchone()[0])
        assert num_docs > 0, f"Table '{TABLE_NAME}' is empty! Run load_and_index.py first."
        print(f"Running selectivity benchmark on PostgreSQL ({num_docs:,} passages)...")

        # Warmup pass so HNSW pages and connection buffers are warm
        configure_session(connection)
        with connection.cursor() as cursor:
            for lit in q_literals[:10]:
                cursor.execute(knn_sql("", K), (lit,))
                cursor.fetchall()

        trial_rows = []
        for strategy in ["pre_filter", "post_filter"]:
            for filter_name, where_clause, mask_col in FILTERS:
                gt = load_ground_truth(filter_name)
                mask = None if mask_col is None else meta[mask_col].to_numpy(dtype=bool)

                for trial in range(1, NUM_TRIALS + 1):
                    cpu_before = get_postgres_cpu_seconds()
                    t_start = time.perf_counter()

                    if strategy == "pre_filter":
                        lat_ms, retrieved = run_prefilter(connection, q_literals, where_clause)
                    else:
                        lat_ms, retrieved = run_postfilter(connection, q_literals, mask)

                    wall_s = time.perf_counter() - t_start
                    cpu_after = get_postgres_cpu_seconds()
                    active_cpu_pct = ((cpu_after - cpu_before) / wall_s) * 100.0 if wall_s > 0 else 0.0
                    postgres_ram_mb, docker_ram_mb = get_memory_stats(connection)
                    recall = compute_recall_at_k(retrieved, gt, K)

                    trial_rows.append({
                        "backend": "postgres",
                        "dataset": DATASET_SUFFIX,
                        "strategy": strategy,
                        "filter": filter_name,
                        "trial": trial,
                        "p50_ms": float(np.percentile(lat_ms, 50)),
                        "p95_ms": float(np.percentile(lat_ms, 95)),
                        "p99_ms": float(np.percentile(lat_ms, 99)),
                        "qps": len(q_literals) / wall_s,
                        "recall_at_10": recall,
                        "active_cpu_pct": active_cpu_pct,
                        "postgres_ram_mb": postgres_ram_mb,
                        "docker_ram_mb": docker_ram_mb,
                    })
                    print(
                        f"[{strategy:11s} | {filter_name:10s} | trial {trial}/{NUM_TRIALS}] "
                        f"p50={np.percentile(lat_ms, 50):.2f}ms  p99={np.percentile(lat_ms, 99):.2f}ms  "
                        f"QPS={len(q_literals)/wall_s:.0f}  Recall@10={recall:.4f}"
                    )
    finally:
        connection.close()

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "strategy", "filter"],
        metric_cols=["p50_ms", "p95_ms", "p99_ms", "qps", "recall_at_10", "active_cpu_pct", "postgres_ram_mb", "docker_ram_mb"],
    )

    trials_csv = RESULTS_DIR / f"postgres_selectivity_trials_{DATASET_SUFFIX}.csv"
    summary_csv = RESULTS_DIR / f"postgres_selectivity_summary_{DATASET_SUFFIX}.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()
