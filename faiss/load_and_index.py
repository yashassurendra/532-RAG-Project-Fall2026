"""
Index build benchmark for FAISS HNSW.
Loads passage embeddings and metadata, constructs IndexHNSWFlat (M=16,
efConstruction=200, METRIC_INNER_PRODUCT), and logs build time, RAM, and CPU% to results/.
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from faiss_config import (
    DATASET_SUFFIX,
    HNSW_EF_CONSTRUCTION,
    HNSW_M,
    RESULTS_DIR,
    build_hnsw_index,
    get_process_cpu_seconds,
    get_process_rss_mb,
    load_artifacts,
)


def main():
    base_ram_mb = get_process_rss_mb()
    passages, _, meta = load_artifacts(need_passages=True)

    print(
        f"[1/2] Building FAISS IndexHNSWFlat (dim={passages.shape[1]}, "
        f"M={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION}) for {len(meta):,} passages ({DATASET_SUFFIX})..."
    )
    cpu_before_s = get_process_cpu_seconds()
    t0 = time.perf_counter()
    _ = build_hnsw_index(passages)
    build_time_s = time.perf_counter() - t0
    cpu_after_s = get_process_cpu_seconds()

    faiss_ram_mb = max(0.0, get_process_rss_mb() - base_ram_mb)
    active_cpu_pct = ((cpu_after_s - cpu_before_s) / max(build_time_s, 1e-6)) * 100.0

    build_df = pd.DataFrame(
        [
            {
                "backend": "faiss",
                "dataset": DATASET_SUFFIX,
                "num_docs": len(meta),
                "index_build_s": round(build_time_s, 3),
                "faiss_ram_mb": round(faiss_ram_mb, 2),
                "docker_ram_mb": 0.0,
                "docker_cpu_pct": round(active_cpu_pct, 2),
            }
        ]
    )

    out_csv = RESULTS_DIR / f"faiss_index_build_{DATASET_SUFFIX}.csv"
    build_df.to_csv(out_csv, index=False)
    print("\n[2/2] Index Build Complete:")
    print(build_df.to_string(index=False))
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()
