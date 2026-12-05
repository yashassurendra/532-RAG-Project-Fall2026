"""
Dataset Scale Sweep for PostgreSQL + pgvector.
Sweeps TREC-COVID subsets [50k, 100k, full171k], recreating the HNSW index at
each scale and measuring build time, memory footprint, query latency, QPS, and
Recall@10 over 3 trials. Leaves the final scale loaded in PostgreSQL when finished.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from psycopg2.extras import execute_values

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_and_index import BATCH_SIZE, create_schema
from postgres_config import (
    DATA_DIR,
    DEFAULT_EF_SEARCH,
    INDEX_NAME,
    K,
    NUM_TRIALS,
    RESULTS_DIR,
    TABLE_NAME,
    VECTOR_COLUMN,
    compute_recall_at_k,
    configure_session,
    get_memory_stats,
    get_postgres_connection,
    get_postgres_cpu_seconds,
    summarize_trials,
    vector_literal,
)

DEFAULT_SCALES = ["50k", "100k", "full171k"]

SQL = f"""
    SELECT row_idx
    FROM {TABLE_NAME}
    ORDER BY {VECTOR_COLUMN} <#> %s::vector
    LIMIT {K}
"""


def get_scales() -> list[str]:
    raw = os.getenv("SCALE_DATASETS")
    return [s.strip() for s in raw.split(",") if s.strip()] if raw else DEFAULT_SCALES


def load_scale_to_postgres(scale: str):
    """Drop/create table, bulk-insert vectors + metadata, and build the HNSW index."""
    passages = np.load(DATA_DIR / f"passages_{scale}.npy").astype(np.float32)
    q_vecs = np.load(DATA_DIR / f"queries_{scale}.npy").astype(np.float32)
    metadata = pd.read_parquet(DATA_DIR / f"metadata_{scale}.parquet")
    gt = np.load(DATA_DIR / f"gt_top10_unfiltered_{scale}.npy")

    connection = get_postgres_connection(autocommit=False)
    try:
        connection.commit()
        create_schema(connection, dim=passages.shape[1])

        start = time.perf_counter()
        insert_sql = f"""
            INSERT INTO {TABLE_NAME} (
                row_idx, doc_id, category, access_group, timestamp,
                selectivity_bucket, sel_50pct, sel_10pct, sel_1pct, {VECTOR_COLUMN}
            ) VALUES %s
        """

        with connection.cursor() as cursor:
            for start_idx in range(0, len(metadata), BATCH_SIZE):
                end_idx = min(start_idx + BATCH_SIZE, len(metadata))
                rows = []
                for i in range(start_idx, end_idx):
                    row = metadata.iloc[i]
                    rows.append(
                        (
                            int(row["row_idx"]),
                            str(row["doc_id"]),
                            str(row["category"]),
                            int(row["access_group"]),
                            int(row["timestamp"]),
                            str(row["selectivity_bucket"]),
                            bool(row["sel_50pct"]),
                            bool(row["sel_10pct"]),
                            bool(row["sel_1pct"]),
                            vector_literal(passages[i]),
                        )
                    )
                execute_values(
                    cursor,
                    insert_sql,
                    rows,
                    page_size=BATCH_SIZE,
                    template="(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
                )
                connection.commit()

        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                CREATE INDEX {INDEX_NAME} ON {TABLE_NAME}
                USING hnsw ({VECTOR_COLUMN} vector_ip_ops)
                WITH (m = 16, ef_construction = 200)
                """
            )
        connection.commit()
        build_time_s = time.perf_counter() - start

        with connection.cursor() as cursor:
            cursor.execute(f"ANALYZE {TABLE_NAME}")
        connection.commit()
    finally:
        connection.close()

    return len(metadata), build_time_s, q_vecs, gt


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scales = get_scales()
    trial_rows = []

    for scale in scales:
        print(f"\n=== PostgreSQL Scale: {scale} ===")
        num_docs, index_build_s, q_vecs, gt = load_scale_to_postgres(scale)
        q_literals = [vector_literal(v) for v in q_vecs]

        connection = get_postgres_connection(autocommit=True)
        try:
            postgres_ram_mb, docker_ram_mb = get_memory_stats(connection)
            print(
                f"Loaded {num_docs:,} docs in {index_build_s:.3f}s "
                f"(pg_buf={postgres_ram_mb:.1f}MB, docker={docker_ram_mb:.1f}MB)"
            )

            configure_session(connection, ef_search=DEFAULT_EF_SEARCH, iterative_scan="off")
            with connection.cursor() as cursor:
                for lit in q_literals[:10]:
                    cursor.execute(SQL, (lit,))
                    cursor.fetchall()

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
                postgres_ram_mb, docker_ram_mb = get_memory_stats(connection)
                lat_arr = np.array(lat_ms)
                recall = compute_recall_at_k(retrieved, gt, K)

                trial_rows.append(
                    {
                        "backend": "postgres",
                        "dataset": scale,
                        "num_docs": num_docs,
                        "trial": trial,
                        "index_build_s": index_build_s,
                        "p50_ms": float(np.percentile(lat_arr, 50)),
                        "p95_ms": float(np.percentile(lat_arr, 95)),
                        "p99_ms": float(np.percentile(lat_arr, 99)),
                        "qps": len(q_literals) / wall_s,
                        "recall_at_10": recall,
                        "active_cpu_pct": active_cpu_pct,
                        "postgres_ram_mb": postgres_ram_mb,
                        "docker_ram_mb": docker_ram_mb,
                    }
                )
                print(
                    f"[{scale:8s} | trial {trial}/{NUM_TRIALS}] "
                    f"p50={np.percentile(lat_arr, 50):.2f}ms  p99={np.percentile(lat_arr, 99):.2f}ms  "
                    f"QPS={len(q_literals)/wall_s:.0f}  Recall@10={recall:.4f}  DockerRAM={docker_ram_mb:.1f}MB"
                )
        finally:
            connection.close()

    trials_df = pd.DataFrame(trial_rows)
    summary_df = summarize_trials(
        trials_df,
        group_cols=["backend", "dataset", "num_docs"],
        metric_cols=[
            "index_build_s",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "qps",
            "recall_at_10",
            "active_cpu_pct",
            "postgres_ram_mb",
            "docker_ram_mb",
        ],
    )

    trials_csv = RESULTS_DIR / "postgres_scale_trials.csv"
    summary_csv = RESULTS_DIR / "postgres_scale_summary.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()
