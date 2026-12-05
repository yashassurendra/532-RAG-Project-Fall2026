"""
Index builder and serializer for FAISS.
Builds an IndexHNSWFlat (M=16, efConstruction=200, IP metric) from the processed
passage embeddings, writes the index to disk for reuse by all bench_*.py scripts,
and logs build time, RAM, disk size, and active CPU% to results/faiss/.
"""

import sys
import time
from pathlib import Path
import faiss
import pandas as pd

# Ensure local faiss_config is imported cleanly regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faiss_config import (
    DATASET_SUFFIX,
    RESULTS_DIR,
    INDEX_PATH,
    HNSW_M,
    HNSW_EF_CONSTRUCTION,
    DEFAULT_EF_SEARCH,
    FAISS_THREADS,
    configure_faiss_threads,
    load_artifacts,
    get_faiss_stats,
    get_process_ram_mb,
)


def main():
    configure_faiss_threads(FAISS_THREADS)
    ram_baseline_mb = get_process_ram_mb()

    print(f"[1/3] Loading {DATASET_SUFFIX} passages & metadata (FAISS threads={FAISS_THREADS})...")
    p_vecs, _, meta = load_artifacts(need_passages=True)
    dim = p_vecs.shape[1]

    print(
        f"[2/3] Building FAISS IndexHNSWFlat for {len(meta):,} passages "
        f"(dim={dim}, M={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION}, metric=IP)..."
    )
    _, cpu_before_s = get_faiss_stats()
    t0 = time.perf_counter()

    index = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.hnsw.efSearch = DEFAULT_EF_SEARCH
    index.add(p_vecs)

    build_time_s = time.perf_counter() - t0
    ram_after_mb, cpu_after_s = get_faiss_stats()
    faiss_ram_delta_mb = max(0.0, ram_after_mb - ram_baseline_mb)
    active_cpu_pct = ((cpu_after_s - cpu_before_s) / max(build_time_s, 1e-6)) * 100.0

    # Serialize index to disk so bench_*.py scripts load cleanly without rebuilding
    faiss.write_index(index, str(INDEX_PATH))
    index_disk_mb = INDEX_PATH.stat().st_size / (1024.0 * 1024.0)

    build_df = pd.DataFrame(
        [
            {
                "backend": "faiss",
                "dataset": DATASET_SUFFIX,
                "num_docs": len(meta),
                "index_build_s": round(build_time_s, 3),
                "faiss_ram_mb": round(faiss_ram_delta_mb, 2),
                "process_ram_mb": round(ram_after_mb, 2),
                "index_disk_mb": round(index_disk_mb, 2),
                "active_cpu_pct": round(active_cpu_pct, 2),
            }
        ]
    )

    out_csv = RESULTS_DIR / f"faiss_index_build_{DATASET_SUFFIX}.csv"
    build_df.to_csv(out_csv, index=False)
    print("\n[3/3] Index Build Complete:")
    print(build_df.to_string(index=False))
    print(f"Saved index -> {INDEX_PATH}")
    print(f"Saved CSV   -> {out_csv}")


if __name__ == "__main__":
    main()