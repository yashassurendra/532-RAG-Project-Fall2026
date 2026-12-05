import faiss
import numpy as np
import pandas as pd

HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
DEFAULT_EF_SEARCH = 50
POSTFILTER_K_OVER = 100
FAISS_THREADS = 4


def _make_id_selector(valid_indices: np.ndarray):
    """Build a FAISS IDSelectorBatch while keeping the backing int64 array alive."""
    ids = np.ascontiguousarray(valid_indices, dtype=np.int64)
    try:
        selector = faiss.IDSelectorBatch(ids)
    except TypeError:
        selector = faiss.IDSelectorBatch(len(ids), faiss.swig_ptr(ids))
    return selector, ids


class FaissBackend:
    def __init__(
        self,
        passages_path,
        metadata_path,
        m: int = HNSW_M,
        ef_construction: int = HNSW_EF_CONSTRUCTION,
        ef_search: int = DEFAULT_EF_SEARCH,
        num_threads: int = FAISS_THREADS,
    ):
        faiss.omp_set_num_threads(num_threads)
        print(f"Loading vectors and metadata into RAM (FAISS threads={num_threads})...")
        self.vectors = np.ascontiguousarray(np.load(passages_path), dtype=np.float32)
        self.metadata = pd.read_parquet(metadata_path)
        self.ef_search = int(ef_search)

        dimension = self.vectors.shape[1]
        self.index = faiss.IndexHNSWFlat(dimension, m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = self.ef_search
        self.index.add(self.vectors)

        # Pre-build in-memory metadata bitmasks and FAISS ID selectors (analogous to Redis TAG / PG indexes)
        self.masks = {}
        self.selectors = {}
        self._selector_refs = {}  # Keep backing NumPy arrays alive for SWIG pointers
        for col in ["sel_50pct", "sel_10pct", "sel_1pct"]:
            if col in self.metadata.columns:
                mask = self.metadata[col].to_numpy(dtype=bool)
                self.masks[col] = mask
                valid_ids = self.metadata.loc[mask, "row_idx"].to_numpy(dtype=np.int64)
                sel, arr_ref = _make_id_selector(valid_ids)
                self.selectors[col] = sel
                self._selector_refs[col] = arr_ref

        print(
            f"FAISS IndexHNSWFlat built: {self.index.ntotal:,} vectors "
            f"(dim={dimension}, M={m}, efConstruction={ef_construction}, metric=IP)."
        )

    def search_prefilter(self, query_vector, filter_col=None, k: int = 10, ef_search: int = None):
        """Native FAISS HNSW pre-filtered search using SearchParametersHNSW + IDSelectorBatch."""
        q = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        params = faiss.SearchParametersHNSW()
        params.efSearch = int(self.ef_search if ef_search is None else ef_search)
        if filter_col is not None:
            params.sel = self.selectors[filter_col]

        _, indices = self.index.search(q, k, params=params)
        return indices[0].astype(np.int64)

    def search_postfilter(
        self,
        query_vector,
        filter_col=None,
        k: int = 10,
        k_over: int = POSTFILTER_K_OVER,
        ef_search: int = None,
    ):
        """Unfiltered top-K_OVER HNSW search followed by in-memory NumPy boolean masking."""
        q = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        base_ef = self.ef_search if ef_search is None else int(ef_search)
        k_fetch = k if filter_col is None else k_over
        ef_fetch = max(base_ef, k_fetch)

        params = faiss.SearchParametersHNSW()
        params.efSearch = ef_fetch
        _, indices = self.index.search(q, k_fetch, params=params)
        row_ids = indices[0]

        if filter_col is None:
            return row_ids[:k].astype(np.int64)

        mask = self.masks[filter_col]
        out = np.full(k, -1, dtype=np.int64)
        j = 0
        for idx in row_ids:
            idx_int = int(idx)
            if idx_int >= 0 and mask[idx_int]:
                out[j] = idx_int
                j += 1
                if j == k:
                    break
        return out

    def search(self, query_vector, filter_dict=None, k: int = 10):
        """Backward-compatible wrapper for concurrency/legacy scripts."""
        filter_col = next(iter(filter_dict.keys())) if filter_dict else None
        return self.search_prefilter(query_vector, filter_col=filter_col, k=k)