"""Build nested 50k / 100k / 500k artifacts from BEIR Quora for the scaling study.

All sizes come from ONE corpus and ONE embedding pass, and the smaller sets are
strict prefixes of the larger ones (50k ⊂ 100k ⊂ 250k ⊂ 500k). Dataset size is
therefore the only variable that changes between sizes. Each size gets its own
metadata, selectivity masks, and exact top-10 ground truth, produced by the
same functions as verify_and_test_pipeline.py.

Usage (from the repository root):
    python scripts/build_scaling_datasets.py --data-dir data/beir_download/quora
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import verify_and_test_pipeline as vtp  # noqa: E402

SIZES = (50_000, 100_000, 250_000, 500_000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data/beir_download/quora")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "data/processed")
    parser.add_argument("--prefix", default="quora")
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--seed", type=int, default=vtp.DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES),
                        help="Subset of sizes to (re)write; embeddings always cover the largest.")
    parser.add_argument("--reuse-embeddings", action="store_true",
                        help="Slice passages/queries/doc_ids from the existing largest artifact "
                             "instead of re-embedding (identical output, minutes faster).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_size = max(SIZES)

    largest = f"{args.prefix}{max_size // 1000}k"
    if args.reuse_embeddings:
        import pandas as pd

        print(f"[1-3/5] Reusing embeddings and passage order from {largest}")
        passage_vectors = np.load(args.output_dir / f"passages_{largest}.npy")
        query_vectors = np.load(args.output_dir / f"queries_{largest}.npy")
        document_ids = pd.read_parquet(args.output_dir / f"metadata_{largest}.parquet")["doc_id"].tolist()
        query_ids = json.loads((args.output_dir / f"manifest_{largest}.json").read_text())["query_ids"]
    else:
        print(f"[1/5] Loading BEIR data from {args.data_dir}")
        corpus, queries, qrels = vtp.load_beir_dataset(args.data_dir)

        # Deterministic query sample drawn from the judged test queries.
        rng = np.random.default_rng(args.seed)
        judged_qids = sorted((q for q in qrels if q in queries), key=vtp.query_sort_key)
        query_ids = sorted(
            rng.choice(judged_qids, size=args.num_queries, replace=False).tolist(),
            key=vtp.query_sort_key,
        )
        sampled_qrels = {q: qrels[q] for q in query_ids}

        print(f"[2/5] Selecting {max_size:,} passages (judged docs first, then corpus order)")
        document_ids = vtp.select_document_ids(corpus, sampled_qrels, max_size)
        passage_texts = [
            f"{corpus[d].get('title', '')} {corpus[d].get('text', '')}".strip() for d in document_ids
        ]
        query_texts = [queries[q] for q in query_ids]

        print(f"[3/5] Embedding {len(passage_texts):,} passages + {len(query_texts)} queries")
        passage_vectors, query_vectors = vtp.embed_texts(
            passage_texts, query_texts, vtp.DEFAULT_MODEL, None, args.batch_size
        )


    vtp.EXPECTED_QUERY_COUNT = args.num_queries  # validator default assumes TREC-COVID's 50
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for size in sorted(args.sizes):
        suffix = f"{args.prefix}{size // 1000}k"
        print(f"[4/5] {suffix}: metadata, masks, exact ground truth")
        p_vecs = np.ascontiguousarray(passage_vectors[:size])
        ids = document_ids[:size]
        masks = vtp.generate_selectivity_masks(size, args.seed)
        metadata = vtp.build_metadata(ids, masks, args.seed)
        ground_truth = vtp.compute_exact_ground_truth(query_vectors, p_vecs, masks, vtp.DEFAULT_K)
        vtp.validate_artifacts(p_vecs, query_vectors, metadata, masks, ground_truth, vtp.DEFAULT_K)

        paths = {
            "passages": args.output_dir / f"passages_{suffix}.npy",
            "queries": args.output_dir / f"queries_{suffix}.npy",
            "metadata": args.output_dir / f"metadata_{suffix}.parquet",
        }
        np.save(paths["passages"], p_vecs)
        np.save(paths["queries"], query_vectors)
        metadata.to_parquet(paths["metadata"], index=False)
        for name, idx in ground_truth.items():
            path = args.output_dir / f"gt_top{vtp.DEFAULT_K}_{name}_{suffix}.npy"
            np.save(path, idx)
            paths[f"ground_truth_{name}"] = path

        manifest = {
            "schema_version": 1,
            "dataset": "BEIR/quora",
            "nested_prefix_of": f"{args.prefix}{max_size // 1000}k",
            "num_passages": size,
            "num_queries": len(query_ids),
            "embedding_dimension": int(p_vecs.shape[1]),
            "embedding_dtype": str(p_vecs.dtype),
            "normalized": True,
            "model": vtp.DEFAULT_MODEL,
            "seed": args.seed,
            "k": vtp.DEFAULT_K,
            "suffix": suffix,
            "query_ids": query_ids,
            "artifacts": {
                n: {"path": p.name, "bytes": p.stat().st_size, "sha256": vtp.sha256_file(p)}
                for n, p in sorted(paths.items())
            },
        }
        (args.output_dir / f"manifest_{suffix}.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    print("[5/5] All sizes written and validated.")


if __name__ == "__main__":
    main()
