# RAG retrieval storage-engine benchmark

**GitHub Repository:** [https://github.com/yashassurendra/532-RAG-Project-Fall2026](https://github.com/yashassurendra/532-RAG-Project-Fall2026.git)

**Datasets:** [https://github.com/beir-cellar/beir](https://github.com/beir-cellar/beir.git)

This project evaluates Retrieval-Augmented Generation retrieval as a data
systems problem. FAISS HNSW, Redis Stack, and PostgreSQL/pgvector search the
same normalized passage embeddings and synthetic metadata under matched
unfiltered, filtered, concurrent, scale, cold/warm, and HNSW search-effort
workloads.

## Final status

The controlled final evaluation is complete. All three backends were run
sequentially on one Apple M3 Pro host, every search experiment has three trials,
and the generated summaries report median, IQR, standard deviation, minimum,
and maximum.

The final deliverables are:

- concurrency sweep: 1, 4, 8, 16, and 32 clients, 50 queries per client;
- filter selectivity sweep: 100%, 50%, 10%, and 1%, with pre- and post-filtering;
- scale sweep: 50,000, 100,000, and all 171,332 TREC-COVID passages;
- cold-start versus warm steady-state measurements;
- `efSearch` sweep: 10, 25, 50, 100, and 200;
- exact Recall@10 against shared brute-force ground truth;
- final cross-backend figures and a machine-readable cold/warm table.

Generated embeddings are excluded from Git because the arrays exceed GitHub's
100 MB file limit. The scripts, small result CSVs, and figures are included.

## Workload and controls

| Setting | Final value |
|---|---|
| Dataset | BEIR TREC-COVID |
| Passages | 171,332 full set; nested 50k and 100k scale subsets |
| Queries | 50 TREC-COVID test queries |
| Embeddings | `all-MiniLM-L6-v2`, 384-dimensional `float32`, L2-normalized |
| Similarity | Inner product (equivalent to cosine on normalized vectors) |
| Metadata seed | 42 |
| Filters | Nested deterministic 50%, 10%, and 1% boolean masks |
| HNSW construction | `M=16`, `efConstruction=200` |
| Default search | top-10, `efSearch=50` |
| Post-filtering | Retrieve top-100, then apply the metadata mask client-side |
| Trials | 3 per search condition; summaries contain median and spread |
| Compute budget | Databases: 4 CPUs/4 GiB; FAISS: 4 threads/active searches |

FAISS pre-filtering uses `IDSelectorBatch`; Redis uses a native RediSearch
hybrid predicate; PostgreSQL uses a `WHERE` predicate with pgvector strict
iterative scanning. These are the closest native strategies available, but
their internal traversal behavior is not identical.

The recorded final run used:

- Apple M3 Pro MacBook Pro, 11 CPU cores, 18 GB RAM;
- macOS 15.0.1;
- Python 3.12.10 and FAISS 1.16.0;
- Docker Engine 29.3.1 and Docker Compose 5.1.1;
- Redis Stack `7.4.0-v6` and pgvector `0.8.0-pg17` images.

Only the backend under test was active during the database trials.

## Final results

Values below are medians across three trials; bracketed values are IQR. Full
trial and summary data are under `results/`.

### Unfiltered retrieval at `efSearch=50`

| Backend | p99 latency, ms | QPS | Recall@10 |
|---|---:|---:|---:|
| FAISS HNSW | 0.118 [0.001] | 12,422.5 [163.4] | 0.986 [0.000] |
| Redis Stack | 0.607 [0.004] | 1,930.8 [24.8] | 0.990 [0.000] |
| PostgreSQL/pgvector | 2.824 [0.511] | 628.8 [59.0] | 0.998 [0.000] |

FAISS provided the lowest local-process latency. PostgreSQL reached the highest
Recall@10 at the matched default effort, while Redis occupied the middle of the
latency/throughput range.

![HNSW recall versus latency](results/final_ef_sweep_full171k.png)

### Concurrency

| Backend | 1-client QPS | Peak QPS (clients) | 32-client QPS | 32-client p99, ms |
|---|---:|---:|---:|---:|
| FAISS HNSW | 11,196.0 [1,031.4] | 36,356.1 [2,074.1] (8) | 33,574.9 [691.5] | 19.084 [0.535] |
| Redis Stack | 1,034.3 [499.9] | 5,855.6 [893.0] (32) | 5,855.6 [893.0] | 12.107 [8.317] |
| PostgreSQL/pgvector | 519.4 [19.2] | 2,881.5 [133.4] (32) | 2,881.5 [133.4] | 29.485 [4.194] |

FAISS saturated near 8 clients and then lost throughput as contention grew.
Redis and PostgreSQL continued gaining aggregate throughput through 32 clients,
with higher tail latency.

![Concurrency sweep](results/final_concurrency_full171k.png)

### Filter selectivity

The table highlights the hardest 1% predicate; the figure contains every
selectivity level.

| Backend | Pre-filter Recall@10 | Pre-filter p99, ms | Post-filter Recall@10 | Post-filter p99, ms |
|---|---:|---:|---:|---:|
| FAISS HNSW | 0.378 [0.000] | 0.128 [0.004] | 0.108 [0.000] | 0.268 [0.010] |
| Redis Stack | 1.000 [0.000] | 4.406 [1.274] | 0.112 [0.000] | 4.759 [2.196] |
| PostgreSQL/pgvector | 0.984 [0.000] | 37.646 [5.819] | 0.106 [0.000] | 8.999 [0.762] |

At 1% selectivity, Redis and PostgreSQL native pre-filtering preserved recall
but paid backend-specific search cost. FAISS's graph selector was fast but did
not recover enough filtered neighbors. Fixed top-100 post-filtering failed for
all three systems at 1%, demonstrating that an over-retrieval budget must grow
as the predicate becomes more selective.

![Filter selectivity sweep](results/final_selectivity_full171k.png)

### Dataset scale

| Backend | Full-set load + index, s | Full-set p99, ms | Full-set QPS | Engine-reported RAM, MB | Docker RAM, MB |
|---|---:|---:|---:|---:|---:|
| FAISS HNSW | 20.315 | 0.144 [0.009] | 10,805.8 [508.9] | 484.1 | n/a |
| Redis Stack | 91.383 | 1.635 [0.907] | 1,429.5 [424.6] | 798.5 | 891.7 |
| PostgreSQL/pgvector | 240.679 | 6.014 [1.220] | 405.8 [51.0] | 92.5 | 232.3 |

Search passes were repeated three times at each scale. Backend loading and HNSW
construction happened once per scale, so build time is descriptive rather than
a three-build distribution. PostgreSQL's engine value is used buffer-cache
pages, not total process memory; Docker RAM is the more comparable container
footprint.

![Dataset scale sweep](results/final_scale_trec_covid.png)

TREC-COVID contains 171,332 passages, so it cannot produce the originally
proposed 250k and 500k points. The final sweep deliberately stays within one
corpus at 50k, 100k, and 171.3k instead of introducing a different dataset and
confounding scale with corpus distribution.

### Cold versus warm

| Backend | Cold first query, ms | Warm first query, ms | Warm p99, ms |
|---|---:|---:|---:|
| FAISS HNSW | 53.066 [1.544] | 0.070 [0.005] | 0.127 [0.009] |
| Redis Stack | 2.229 [2.818] | 0.524 [0.276] | 1.348 [0.382] |
| PostgreSQL/pgvector | 13.139 [9.827] | 1.204 [0.088] | 2.562 [0.667] |

FAISS cold time includes deserializing the saved index and issuing the first
query. Redis and PostgreSQL cold time includes a fresh client connection plus
the first query against an already running server. This is an operational
cold-start comparison, not an OS page-cache flush.

![Cold versus warm](results/final_cold_warm_full171k.png)

The plotted values are also exported in
[`results/final_cold_warm_table_full171k.csv`](results/final_cold_warm_table_full171k.csv).

## Reproduction

### 1. Install dependencies

Use Python 3.11 or 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the BEIR source files here:

```text
data/trec-covid/corpus.jsonl
data/trec-covid/queries.jsonl
data/trec-covid/qrels/test.tsv
```

### 2. Generate shared artifacts

```sh
python verify_and_test_pipeline.py --num-passages 50000 --suffix 50k
python verify_and_test_pipeline.py --num-passages 100000 --suffix 100k
python verify_and_test_pipeline.py --num-passages 171332 --suffix full171k
```

The explicit `full171k` suffix is necessary: the generator's automatic suffix
for 171,332 would otherwise be `171332`. Each manifest records shapes, query
ordering, file sizes, and SHA-256 hashes.

### 3. Run FAISS

Keep both database containers stopped:

```sh
docker compose stop
DATASET_SUFFIX=full171k python faiss/load_and_index.py
DATASET_SUFFIX=full171k python faiss/bench_selectivity.py
DATASET_SUFFIX=full171k python faiss/bench_ef_sweep.py
DATASET_SUFFIX=full171k python faiss/bench_cold_warm.py
DATASET_SUFFIX=full171k python faiss/bench_concurrency.py
python faiss/bench_scale.py
```

### 4. Run Redis in isolation

```sh
docker compose up -d --wait redis-stack
DATASET_SUFFIX=full171k python redis/load_and_index.py
DATASET_SUFFIX=full171k python redis/bench_selectivity.py
DATASET_SUFFIX=full171k python redis/bench_ef_sweep.py
DATASET_SUFFIX=full171k python redis/bench_cold_warm.py
DATASET_SUFFIX=full171k python redis/bench_concurrency.py
python redis/bench_scale.py
docker compose stop redis-stack
```

### 5. Run PostgreSQL in isolation

```sh
docker compose up -d --wait postgres
DATASET_SUFFIX=full171k python postgres/load_and_index.py
DATASET_SUFFIX=full171k python postgres/bench_selectivity.py
DATASET_SUFFIX=full171k python postgres/bench_ef_sweep.py
DATASET_SUFFIX=full171k python postgres/bench_cold_warm.py
DATASET_SUFFIX=full171k python postgres/bench_concurrency.py
python postgres/bench_scale.py
docker compose stop postgres
```

`SCALE_DATASETS` can override the default `50k,100k,full171k` scale list,
`NUM_TRIALS` can override the default of 3, and `FAISS_THREADS` can override the
default FAISS budget of 4.

### 6. Validate and plot

```sh
python -m unittest discover -s tests -v
python plot_final.py --suffix full171k
```

The benchmark scripts write per-trial CSVs and summary CSVs to `results/`.
Summary columns use `<metric>_median`, `_iqr`, `_std`, `_min`, and `_max`.
The canonical single-host files live directly under `results/` with names such
as `faiss_*_full171k.csv`, `redis_*_full171k.csv`, and
`postgres_*_full171k.csv`. Historical checkpoint data, separate teammate runs,
and alternate plots live under `results/archive/`; they are retained for
provenance but are not used in the final tables when the root-level files are
present. The five `plot_final.py` outputs embedded above are the canonical
final figures.

## Repository layout

```text
faiss/                       FAISS loaders and final benchmark scripts
redis/                       Redis Stack loaders and final benchmark scripts
postgres/                    pgvector loaders and final benchmark scripts
tests/                       Ground-truth unit tests
results/                     Canonical final CSVs and comparison figures
results/archive/             Historical checkpoints and separate teammate runs
docker-compose.yml           Pinned services and resource limits
verify_and_test_pipeline.py  Dataset, metadata, and exact-GT generator
plot_midpoint.py             Legacy 100k checkpoint plots
plot_final.py                Final cross-backend figures and table
GROUND_TRUTH.md              Artifact-generation details
```

## Measurement limitations

- Results are specific to one Apple Silicon host and Docker Desktop's Linux
  virtualization; absolute timings should not be generalized to other hardware.
- The workload contains 50 unique queries. Concurrency clients repeat that
  query set, so it measures engine/client scaling rather than query diversity.
- Matching `M`, construction effort, search effort, metric, and top-k does not
  make the three HNSW implementations internally identical.
- Docker enforced a four-CPU ceiling for Redis and PostgreSQL. Native FAISS was
  configured for four OpenMP threads and at most four simultaneous searches,
  but that software limit is not identical to an OS/container CPU quota; small
  amounts of Python/runtime work remain outside it.
- FAISS RAM is incremental host-process RSS, Redis engine RAM is server-reported
  allocated memory, and PostgreSQL engine RAM is populated shared-buffer pages.
  Docker RSS is also reported for the database containers.
- Redis may retain allocator pages after `FLUSHDB`, so container RSS during the
  scale sweep can remain above current logical index usage.
- Cold/warm trials do not clear the macOS or Docker VM page cache. The setup
  path differs because FAISS is an embedded library while Redis/PostgreSQL are
  persistent servers.
- Backend load/index construction is recorded once per scale; the three-trial
  requirement applies to the timed search conditions.

## Historical and alternate FAISS artifacts

The original midpoint CSVs and figures live under
`results/archive/midpoint_100k/`, and `plot_midpoint.py --suffix 100k` can
regenerate the checkpoint figures there. Teammate-produced full-dataset CSVs
and figures are preserved under `results/archive/teammate_runs/`, while earlier
alternate comparison plots are under `results/archive/alternate_plots/`. None
of these archived files is mixed into the canonical root-level conclusions.

## AI assistance

AI assistance was used for code integration, test generation, path and schema
standardization, debugging, plotting, and documentation. The final work was
reviewed through Python compilation, unit tests, Docker health checks, complete
single-host benchmark runs, CSV schema/range validation, and visual inspection
of every generated figure. Team members remain responsible for reviewing the
implementation and interpreting the results.
