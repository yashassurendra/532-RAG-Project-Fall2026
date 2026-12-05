# Shared ground-truth artifacts

This pipeline creates the single canonical artifact set used by FAISS, Redis,
and PostgreSQL. Ground truth is exact top-10 cosine similarity over normalized
`all-MiniLM-L6-v2` embeddings. Backend search output must be compared using the
shared `row_idx` values in the metadata.

## Setup

Use Python 3.11 or 3.12 and create a virtual environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ground-truth.txt
```

Put the BEIR TREC-COVID files under `data/trec-covid/`:

```text
data/trec-covid/corpus.jsonl
data/trec-covid/queries.jsonl
data/trec-covid/qrels/test.tsv
```

## Quick verification run

```sh
python verify_and_test_pipeline.py --num-passages 1000
```

This writes `test1k` artifacts under `data/processed/`.

## Canonical final datasets

```sh
python verify_and_test_pipeline.py --num-passages 50000 --suffix 50k
python verify_and_test_pipeline.py --num-passages 100000
python verify_and_test_pipeline.py --num-passages 171332 --suffix full171k
```

The explicit `full171k` suffix is required because 171,332 is not divisible by
1,000. Without it, the default suffix would be `171332`, which is not the name
used by the final benchmark scripts.

Each dataset produces:

```text
passages_<suffix>.npy
queries_<suffix>.npy
metadata_<suffix>.parquet
gt_top10_unfiltered_<suffix>.npy
gt_top10_50pct_<suffix>.npy
gt_top10_10pct_<suffix>.npy
gt_top10_1pct_<suffix>.npy
manifest_<suffix>.json
```

The final scale sweep uses the largest three nested TREC-COVID samples: 50,000,
100,000, and all 171,332 passages. TREC-COVID cannot supply the originally
proposed 250,000- and 500,000-passage points, so the final evaluation stays on
one dataset rather than mixing corpus distributions.

Each manifest records the configuration, shapes, file sizes, query ordering,
and SHA-256 checksums. Team members should compare manifests before
benchmarking. Do not commit generated datasets; the passage arrays exceed
GitHub's 100 MB single-file limit.
