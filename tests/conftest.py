"""
Shared fixtures for the FAISS backend unit tests.

Layout assumed (matches the README):

    <repo>/faiss/          benchmark scripts (no __init__.py on purpose)
    <repo>/tests/          this directory

The tests never touch the real data/ or results/ folders. Every test builds a
tiny synthetic dataset in pytest's tmp_path and points the scripts at it.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_DIR = TESTS_DIR.parent
FAISS_DIR = REPO_DIR / "faiss"

# Make `import faiss_config`, `import bench_selectivity`, ... work. The `faiss`
# package itself still resolves to the installed faiss-cpu wheel because the
# local faiss/ folder has no __init__.py.
if str(FAISS_DIR) not in sys.path:
    sys.path.insert(0, str(FAISS_DIR))

# Also expose the repo root (appended, so it can never shadow installed packages) so
# other test files can import root-level modules such as verify_and_test_pipeline.
# Plain `pytest` does not add the root to sys.path; `python -m pytest` does.
if str(REPO_DIR) not in sys.path:
    sys.path.append(str(REPO_DIR))

FILTER_NAMES = ["unfiltered", "50pct", "10pct", "1pct"]
K = 10


# --------------------------------------------------------------------------- #
# Synthetic data helpers
# --------------------------------------------------------------------------- #
def _normalize(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def exact_topk(passages: np.ndarray, queries: np.ndarray, mask=None, k: int = K) -> np.ndarray:
    """Brute-force top-k row indices by inner product, restricted to `mask` if given."""
    scores = queries @ passages.T
    if mask is not None:
        scores = np.where(mask[None, :], scores, -np.inf)
    return np.argsort(-scores, axis=1)[:, :k].astype(np.int64)


def write_dataset(data_dir: Path, suffix: str, n: int = 1000, d: int = 32, nq: int = 10, seed: int = 0):
    """
    Write the same artifact set the real pipeline produces:
      passages_<s>.npy, queries_<s>.npy, metadata_<s>.parquet,
      gt_top10_<filter>_<s>.npy for unfiltered / 50pct / 10pct / 1pct.

    Masks are nested (1% inside 10% inside 50%) like the real seed-42 masks.
    With n=1000 the 1% filter has exactly 10 eligible rows, so every ground
    truth row is a full 10 unique ids.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    passages = _normalize(rng.standard_normal((n, d)))
    queries = _normalize(rng.standard_normal((nq, d)))

    order = rng.permutation(n)
    masks = {}
    for name, frac in [("50pct", 0.50), ("10pct", 0.10), ("1pct", 0.01)]:
        m = np.zeros(n, dtype=bool)
        m[order[: int(n * frac)]] = True
        masks[name] = m

    meta = pd.DataFrame({"row_idx": np.arange(n)})
    for name, m in masks.items():
        meta[f"sel_{name}"] = m

    np.save(data_dir / f"passages_{suffix}.npy", passages)
    np.save(data_dir / f"queries_{suffix}.npy", queries)
    meta.to_parquet(data_dir / f"metadata_{suffix}.parquet")

    all_masks = {"unfiltered": None, **masks}
    for name, m in all_masks.items():
        np.save(data_dir / f"gt_top10_{name}_{suffix}.npy", exact_topk(passages, queries, m))

    return passages, queries, meta, masks


def make_trials(groups: list, metrics: list, n_trials: int = 3, seed: int = 0) -> pd.DataFrame:
    """Per-trial rows for each group dict, with random positive values for each metric."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in groups:
        for t in range(1, n_trials + 1):
            row = dict(g, trial=t)
            for m in metrics:
                row[m] = float(rng.uniform(0.5, 2.0))
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def dataset(tmp_path):
    """A tiny dataset on disk. Returns a simple namespace of paths and arrays."""
    data_dir = tmp_path / "data" / "processed"
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    passages, queries, meta, masks = write_dataset(data_dir, "tiny")

    class DS:
        pass

    ds = DS()
    ds.data_dir, ds.results_dir, ds.suffix = data_dir, results_dir, "tiny"
    ds.passages, ds.queries, ds.meta, ds.masks = passages, queries, meta, masks
    return ds


@pytest.fixture
def point_at(monkeypatch, dataset):
    """
    Return a function that redirects faiss_config and any benchmark modules at the
    tiny dataset (and drops NUM_TRIALS to 2 so tests stay fast).

    The benchmark scripts do `from faiss_config import DATA_DIR, ...`, which copies
    the names into their own namespace, so patching faiss_config alone is not
    enough: each module's own copy has to be patched too.
    """
    import faiss_config

    def _apply(*modules, num_trials: int = 2):
        for target in (faiss_config, *modules):
            for attr, value in [
                ("DATA_DIR", dataset.data_dir),
                ("RESULTS_DIR", dataset.results_dir),
                ("DATASET_SUFFIX", dataset.suffix),
                ("NUM_TRIALS", num_trials),
            ]:
                if hasattr(target, attr):
                    monkeypatch.setattr(target, attr, value)
        return dataset

    return _apply


@pytest.fixture
def mini_repo(tmp_path):
    """
    A throwaway copy of the repo layout for tests that must run a script as a real
    subprocess (scripts anchor ROOT_DIR to their own location):

        <tmp>/faiss/*.py   <tmp>/data/processed/   <tmp>/results/
    """
    root = tmp_path / "mini_repo"
    (root / "faiss").mkdir(parents=True)
    for py in FAISS_DIR.glob("*.py"):
        shutil.copy(py, root / "faiss" / py.name)
    (root / "results").mkdir()
    write_dataset(root / "data" / "processed", "tiny_a", n=1000, seed=1)
    write_dataset(root / "data" / "processed", "tiny_b", n=1000, seed=2)
    return root


@pytest.fixture
def small_index():
    """A 300-vector HNSW index plus its vectors, built through the project's own builder."""
    import faiss_config

    rng = np.random.default_rng(7)
    vecs = _normalize(rng.standard_normal((300, 16)))
    return faiss_config.build_hnsw_index(vecs), vecs