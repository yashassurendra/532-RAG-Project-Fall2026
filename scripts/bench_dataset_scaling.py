"""Latency & RAM vs. dataset size (50k / 100k / 250k / 500k) for FAISS, Redis, PostgreSQL.

Protocol (per size x backend x trial, NUM_TRIALS >= 3):
  * every trial runs in a fresh Python process;
  * Redis / PostgreSQL: the backend's container is restarted (clean memory) and
    the OTHER database container is stopped; FAISS runs with both stopped;
  * the index is rebuilt from scratch with the repo's own loader
    (redis/load_and_index.py, postgres/load_and_index.py, faiss_backend.FaissBackend);
  * 10 warm-up queries, then every query is issued once per filter level
    (unfiltered, 50%, 10%, 1%) using the repo's pre-filter search path;
  * RAM is sampled after build and after the query workload.

Outputs (results/scaling/):
  scaling_trials_<prefix>.csv   one row per (size, backend, trial, filter)
  scaling_summary_<prefix>.csv  median / IQR / min / max across trials

Usage:
  python scripts/bench_dataset_scaling.py                 # all sizes/backends
  python scripts/bench_dataset_scaling.py --backends faiss --sizes quora50k
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
OUT_DIR = ROOT_DIR / "results" / "scaling"
CONTAINERS = {"redis": "rag_redis_stack", "postgres": "rag_postgres"}
FILTERS = [("unfiltered", None), ("50pct", "sel_50pct"), ("10pct", "sel_10pct"), ("1pct", "sel_1pct")]
K = 10
# PostgreSQL HNSW build memory, identical for every size so builds stay comparable.
PG_BUILD_ENV = {"PG_MAINTENANCE_WORK_MEM": "2GB", "PG_PARALLEL_MAINT_WORKERS": "0"}


# --------------------------------------------------------------------------- utils
def latency_stats(lat_ms, n_queries, wall_s, retrieved, gt):
    import numpy as np

    recall = float(
        np.mean([len({int(x) for x in r if x >= 0} & {int(x) for x in g}) / K for r, g in zip(retrieved, gt)])
    )
    lat = np.asarray(lat_ms)
    return {
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "mean_ms": float(lat.mean()),
        "qps": n_queries / wall_s,
        "recall_at_10": recall,
    }


def docker(*args, check=True):
    return subprocess.run(["docker", *args], check=check, capture_output=True, text=True)


def wait_healthy(name, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        out = docker("inspect", "-f", "{{.State.Health.Status}}", name, check=False).stdout.strip()
        if out == "healthy":
            return
        time.sleep(1)
    raise RuntimeError(f"{name} not healthy after {timeout}s")


def prepare_containers(backend):
    """Stop the database we are not measuring; restart the one we are."""
    for b, name in CONTAINERS.items():
        if b != backend:
            docker("stop", name, check=False)
    if backend in CONTAINERS:
        docker("restart", CONTAINERS[backend])
        wait_healthy(CONTAINERS[backend])
        time.sleep(3)  # let post-start memory settle before baseline readings


def restore_containers():
    for name in CONTAINERS.values():
        docker("start", name, check=False)
    for name in CONTAINERS.values():
        wait_healthy(name)


# --------------------------------------------------------------------------- workers
def worker_faiss(suffix):
    import numpy as np
    import psutil

    sys.path.insert(0, str(ROOT_DIR / "faiss"))
    from faiss_backend import FaissBackend

    proc = psutil.Process(os.getpid())
    base_mb = proc.memory_info().rss / 2**20
    t0 = time.perf_counter()
    backend = FaissBackend(
        DATA_DIR / f"passages_{suffix}.npy", DATA_DIR / f"metadata_{suffix}.parquet"
    )
    build_s = time.perf_counter() - t0
    ram_build_mb = proc.memory_info().rss / 2**20 - base_mb
    q_vecs = np.ascontiguousarray(np.load(DATA_DIR / f"queries_{suffix}.npy"), dtype=np.float32)
    for q in q_vecs[:10]:
        backend.search_prefilter(q, k=K)

    rows = []
    for fname, col in FILTERS:
        gt = np.load(DATA_DIR / f"gt_top10_{fname}_{suffix}.npy")
        lat, ret = [], np.full((len(q_vecs), K), -1, dtype=np.int64)
        t_start = time.perf_counter()
        for i, q in enumerate(q_vecs):
            t = time.perf_counter()
            ids = backend.search_prefilter(q, filter_col=col, k=K)
            lat.append((time.perf_counter() - t) * 1000)
            ret[i, : len(ids)] = ids[:K]
        rows.append({"filter": fname, **latency_stats(lat, len(q_vecs), time.perf_counter() - t_start, ret, gt)})
    ram_query_mb = proc.memory_info().rss / 2**20 - base_mb
    common = {
        "num_docs": backend.index.ntotal,
        "build_s": build_s,
        "ram_build_mb": ram_build_mb,
        "ram_query_mb": ram_query_mb,
        "ram_metric": "process RSS delta (index + vectors + metadata)",
    }
    return [{**common, **r} for r in rows]


def worker_redis(suffix):
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(ROOT_DIR / "redis"))
    import load_and_index
    import bench_selectivity as bs
    from redis_config import get_redis_client, get_memory_stats, load_artifacts, load_ground_truth

    load_and_index.main()
    build = pd.read_csv(ROOT_DIR / "results" / f"redis_index_build_{suffix}.csv").iloc[0]
    r = get_redis_client()
    _, q_vecs, _ = load_artifacts(need_passages=False)
    exprs = dict((f, e) for f, e, _ in bs.FILTERS)
    bs.run_prefilter(r, q_vecs[:10], "*")  # warm-up

    rows = []
    for fname, _ in FILTERS:
        t_start = time.perf_counter()
        lat, ret = bs.run_prefilter(r, q_vecs, exprs[fname])
        rows.append({"filter": fname, **latency_stats(lat, len(q_vecs), time.perf_counter() - t_start, ret, load_ground_truth(fname))})
    redis_used_mb, docker_mb = get_memory_stats(r)
    common = {
        "num_docs": int(build["num_docs"]),
        "build_s": float(build["index_build_s"]),
        "ram_build_mb": float(build["docker_ram_mb"]),
        "ram_query_mb": docker_mb,
        "engine_ram_mb": redis_used_mb,
        "ram_metric": "container RSS (docker stats); engine_ram = Redis used_memory",
    }
    return [{**common, **r} for r in rows]


def worker_postgres(suffix):
    import pandas as pd

    sys.path.insert(0, str(ROOT_DIR / "postgres"))
    import load_and_index
    import bench_selectivity as bs
    from postgres_config import (
        get_postgres_connection, configure_session, get_memory_stats,
        load_artifacts, load_ground_truth, vector_literal, TABLE_NAME, INDEX_NAME,
    )

    load_and_index.main()
    build = pd.read_csv(ROOT_DIR / "results" / f"postgres_index_build_{suffix}.csv").iloc[0]
    conn = get_postgres_connection(autocommit=True)
    _, q_vecs, _ = load_artifacts(need_passages=False)
    lits = [vector_literal(v) for v in q_vecs]
    wheres = dict((f, w) for f, w, _ in bs.FILTERS)
    configure_session(conn)
    with conn.cursor() as cur:  # warm-up
        for lit in lits[:10]:
            cur.execute(bs.knn_sql("", K), (lit,))
            cur.fetchall()

    rows = []
    for fname, _ in FILTERS:
        t_start = time.perf_counter()
        lat, ret = bs.run_prefilter(conn, lits, wheres[fname])
        rows.append({"filter": fname, **latency_stats(lat, len(lits), time.perf_counter() - t_start, ret, load_ground_truth(fname))})
    buf_mb, docker_mb = get_memory_stats(conn)
    with conn.cursor() as cur:
        cur.execute(f"SELECT pg_relation_size('{INDEX_NAME}'), pg_total_relation_size('{TABLE_NAME}')")
        idx_bytes, total_bytes = cur.fetchone()
    conn.close()
    common = {
        "num_docs": int(build["num_docs"]),
        "build_s": float(build["index_build_s"]),
        "hnsw_index_s": float(build["hnsw_index_s"]),
        "ram_build_mb": float(build["docker_ram_mb"]),
        "ram_query_mb": docker_mb,
        "engine_ram_mb": buf_mb,
        "index_disk_mb": idx_bytes / 2**20,
        "relation_disk_mb": total_bytes / 2**20,
        "ram_metric": "container RSS (docker stats); engine_ram = shared_buffers in use",
    }
    return [{**common, **r} for r in rows]


WORKERS = {"faiss": worker_faiss, "redis": worker_redis, "postgres": worker_postgres}


# --------------------------------------------------------------------------- driver
def summarize(df):
    import numpy as np
    import pandas as pd

    metrics = [c for c in ["p50_ms", "p95_ms", "p99_ms", "mean_ms", "qps", "recall_at_10", "build_s",
                           "hnsw_index_s", "ram_build_mb", "ram_query_mb", "engine_ram_mb",
                           "index_disk_mb", "relation_disk_mb"] if c in df]
    rows = []
    for keys, g in df.groupby(["dataset", "num_docs", "backend", "filter"], sort=False):
        row = dict(zip(["dataset", "num_docs", "backend", "filter"], keys), n_trials=g["trial"].nunique())
        for m in metrics:
            v = g[m].dropna().to_numpy(float)
            if not len(v):
                continue
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            row |= {f"{m}_median": med, f"{m}_q1": q1, f"{m}_q3": q3, f"{m}_iqr": q3 - q1,
                    f"{m}_min": v.min(), f"{m}_max": v.max()}
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["backend", "num_docs", "filter"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="quora")
    ap.add_argument("--sizes", nargs="+", default=None, help="dataset suffixes")
    ap.add_argument("--backends", nargs="+", default=["faiss", "redis", "postgres"])
    ap.add_argument("--trials", type=int, default=int(os.getenv("NUM_TRIALS", "3")))
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--suffix", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:  # child process: one fresh build + measurement
        print("@@RESULT@@" + json.dumps(WORKERS[args.worker](args.suffix)), flush=True)
        return

    import pandas as pd

    sizes = args.sizes or [f"{args.prefix}{n}k" for n in (50, 100, 250, 500)]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trials_csv = OUT_DIR / f"scaling_trials_{args.prefix}.csv"
    df = pd.read_csv(trials_csv) if trials_csv.exists() else pd.DataFrame()
    done = set() if df.empty else set(zip(df["dataset"], df["backend"], df["trial"]))

    try:
        for backend in args.backends:
            for suffix in sizes:
                for trial in range(1, args.trials + 1):
                    if (suffix, backend, trial) in done:
                        print(f"skip {backend} {suffix} trial {trial} (already recorded)")
                        continue
                    print(f"\n=== {backend} | {suffix} | trial {trial}/{args.trials} ===", flush=True)
                    prepare_containers(backend)
                    env = {**os.environ, "DATASET_SUFFIX": suffix, **PG_BUILD_ENV}
                    proc = subprocess.run(
                        [sys.executable, __file__, "--worker", backend, "--suffix", suffix],
                        env=env, cwd=ROOT_DIR, capture_output=True, text=True,
                    )
                    if proc.returncode != 0:
                        print(proc.stdout[-3000:], proc.stderr[-3000:])
                        raise RuntimeError(f"{backend} {suffix} trial {trial} failed")
                    line = next(l for l in proc.stdout.splitlines() if l.startswith("@@RESULT@@"))
                    rows = [{"dataset": suffix, "backend": backend, "trial": trial, **r}
                            for r in json.loads(line[len("@@RESULT@@"):])]
                    for r in rows:
                        print(f"  {r['filter']:10s} p50={r['p50_ms']:.3f}ms p95={r['p95_ms']:.3f}ms "
                              f"qps={r['qps']:.0f} R@10={r['recall_at_10']:.3f} "
                              f"build={r['build_s']:.1f}s ram={r['ram_query_mb']:.0f}MB", flush=True)
                    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
                    df.to_csv(trials_csv, index=False)  # checkpoint after every trial
    finally:
        restore_containers()

    summary = summarize(df)
    summary.to_csv(OUT_DIR / f"scaling_summary_{args.prefix}.csv", index=False)
    print(f"\nSaved {trials_csv}\nSaved {OUT_DIR / f'scaling_summary_{args.prefix}.csv'}")


if __name__ == "__main__":
    main()
