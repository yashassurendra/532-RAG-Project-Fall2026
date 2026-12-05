# PostgreSQL + pgvector

This backend mirrors the Redis workflow: it loads the generated vectors and metadata,
builds an inner-product HNSW index, and benchmarks unfiltered and 50%, 10%, and 1%
filtered top-10 retrieval.

Start PostgreSQL from the repository root:

```sh
docker compose up -d postgres
```

Install the Python dependencies if they are not already available:

```sh
python -m pip install numpy pandas pyarrow psycopg2-binary matplotlib
```

From the repository root, run:

```sh
DATASET_SUFFIX=full171k python postgres/load_and_index.py
DATASET_SUFFIX=full171k python postgres/bench_selectivity.py   # pre/post-filter at 100/50/10/1%
DATASET_SUFFIX=full171k python postgres/bench_ef_sweep.py      # ef_search: 10/25/50/100/200
DATASET_SUFFIX=full171k python postgres/bench_cold_warm.py     # fresh connection vs. warm queries
DATASET_SUFFIX=full171k python postgres/bench_concurrency.py   # 1/4/8/16/32 clients
python postgres/bench_scale.py                                # 50k/100k/full171k
```

Each benchmark runs `NUM_TRIALS` trials (default 3) and writes
`postgres_<bench>_trials_<suffix>.csv` (one row per trial) and
`postgres_<bench>_summary_<suffix>.csv` (median, IQR, std, min, max per group).

- **Pre-filter** is pgvector's native filtered query (`WHERE sel_X = TRUE` with
  `hnsw.iterative_scan = strict_order`). **Post-filter** fetches the unfiltered
  top-100 (`hnsw.ef_search = 100`, iterative scan off) and applies the metadata
  mask in Python.
- `active_cpu_pct` is the `rag_postgres` container's CPU time during the timed
  window divided by wall time, read from the container's cgroup `cpu.stat`.

After running all three backend benchmarks, generate the canonical comparison
figures from the repository root with:

```sh
python plot_final.py --suffix full171k
```

This reads the standardized FAISS, Redis, and PostgreSQL summary CSVs and writes
the final concurrency, selectivity, scale, cold/warm, and efSearch comparison
artifacts to `results/`.

`POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, and
`POSTGRES_PASSWORD` configure the connection. `DATASET_SUFFIX` selects the dataset;
otherwise, the scripts use the most recently modified `passages_*.npy` file.
Results are written to `results/` using the `postgres_*` CSV names consumed by
these plotting scripts.

The PostgreSQL memory metric is the number of used database buffer-cache pages.
Docker memory is sampled from the `rag_postgres` container. The index-build
`docker_cpu_pct` is averaged over the whole load and index build.
