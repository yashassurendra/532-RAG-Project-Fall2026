"""
Dataset Scale Sweep for Redis Stack.
Sweeps TREC-COVID subsets [50k, 100k, full171k], recreating the HNSW index at
each scale and measuring build time, memory footprint, query latency, QPS, and
Recall@10 over 3 trials. Leaves the final scale loaded in Redis when finished.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from redis.commands.search.query import Query

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_and_index import BATCH_SIZE, create_schema
from redis_config import (
    DATA_DIR,
    DEFAULT_EF_RUNTIME,
    DOC_PREFIX,
    INDEX_NAME,
    K,
    NUM_TRIALS,
    RESULTS_DIR,
    VECTOR_FIELD,
    compute_recall_at_k,
    get_memory_stats,
    get_redis_client,
    get_redis_cpu_seconds,
    parse_doc_id,
    summarize_trials,
)

DEFAULT_SCALES = ["50k", "100k", "full171k"]


def get_scales() -> list[str]:
    raw = os.getenv("SCALE_DATASETS")
    return [s.strip() for s in raw.split(",") if s.strip()] if raw else DEFAULT_SCALES


def load_scale_to_redis(r, scale: str):
    """Drop previous index/data, create schema, and bulk-load a scale dataset."""
    p_vecs = np.load(DATA_DIR / f"passages_{scale}.npy").astype(np.float32)
    q_vecs = np.load(DATA_DIR / f"queries_{scale}.npy").astype(np.float32)
    meta = pd.read_parquet(DATA_DIR / f"metadata_{scale}.parquet")
    gt = np.load(DATA_DIR / f"gt_top10_unfiltered_{scale}.npy")

    r.flushdb()
    create_schema(r, dim=p_vecs.shape[1])
    t0 = time.perf_counter()
    pipe = r.pipeline(transaction=False)

    for i in range(len(meta)):
        row = meta.iloc[i]
        pipe.hset(
            f"{DOC_PREFIX}{int(row['row_idx'])}",
            mapping={
                "row_idx": int(row["row_idx"]),
                "doc_id": str(row["doc_id"]),
                "category": str(row["category"]),
                "access_group": int(row["access_group"]),
                "timestamp": int(row["timestamp"]),
                "selectivity_bucket": str(row["selectivity_bucket"]),
                "sel_50pct": "1" if row["sel_50pct"] else "0",
                "sel_10pct": "1" if row["sel_10pct"] else "0",
                "sel_1pct": "1" if row["sel_1pct"] else "0",
                VECTOR_FIELD: p_vecs[i].tobytes(),
            },
        )
        if (i + 1) % BATCH_SIZE == 0 or (i + 1) == len(meta):
            pipe.execute()

    while True:
        info = r.ft(INDEX_NAME).info()
        indexing_flag = info.get("indexing", info.get(b"indexing", 0))
        if int(indexing_flag) == 0:
            break
        time.sleep(0.05)

    build_time_s = time.perf_counter() - t0
    return len(meta), build_time_s, q_vecs, gt


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r = get_redis_client()
    scales = get_scales()
    trial_rows = []

    q = (
        Query(f"*=>[KNN {K} @{VECTOR_FIELD} $vec EF_RUNTIME {DEFAULT_EF_RUNTIME} AS score]")
        .return_fields("score")
        .sort_by("score")
        .paging(0, K)
        .dialect(2)
    )

    for scale in scales:
        print(f"\n=== Redis Scale: {scale} ===")
        num_docs, index_build_s, q_vecs, gt = load_scale_to_redis(r, scale)
        redis_ram_mb, docker_ram_mb = get_memory_stats(r)
        print(
            f"Loaded {num_docs:,} docs in {index_build_s:.3f}s "
            f"(redis={redis_ram_mb:.1f}MB, docker={docker_ram_mb:.1f}MB)"
        )

        # Warmup
        for vec in q_vecs[:10]:
            r.ft(INDEX_NAME).search(q, query_params={"vec": vec.tobytes()})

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
            redis_ram_mb, docker_ram_mb = get_memory_stats(r)
            lat_arr = np.array(lat_ms)
            recall = compute_recall_at_k(retrieved, gt, K)

            trial_rows.append(
                {
                    "backend": "redis",
                    "dataset": scale,
                    "num_docs": num_docs,
                    "trial": trial,
                    "index_build_s": index_build_s,
                    "p50_ms": float(np.percentile(lat_arr, 50)),
                    "p95_ms": float(np.percentile(lat_arr, 95)),
                    "p99_ms": float(np.percentile(lat_arr, 99)),
                    "qps": len(q_vecs) / wall_s,
                    "recall_at_10": recall,
                    "active_cpu_pct": active_cpu_pct,
                    "redis_ram_mb": redis_ram_mb,
                    "docker_ram_mb": docker_ram_mb,
                }
            )
            print(
                f"[{scale:8s} | trial {trial}/{NUM_TRIALS}] "
                f"p50={np.percentile(lat_arr, 50):.2f}ms  p99={np.percentile(lat_arr, 99):.2f}ms  "
                f"QPS={len(q_vecs)/wall_s:.0f}  Recall@10={recall:.4f}  RAM={redis_ram_mb:.1f}MB"
            )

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
            "redis_ram_mb",
            "docker_ram_mb",
        ],
    )

    trials_csv = RESULTS_DIR / "redis_scale_trials.csv"
    summary_csv = RESULTS_DIR / "redis_scale_summary.csv"
    trials_df.to_csv(trials_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved:\n  {trials_csv}\n  {summary_csv}")


if __name__ == "__main__":
    main()
