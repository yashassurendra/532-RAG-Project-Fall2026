# Results archive

This directory keeps non-canonical benchmark artifacts for provenance without
cluttering the final result set in the parent `results/` directory.

- `midpoint_100k/` contains the original 100,000-passage checkpoint CSVs and
  figures. Run `python plot_midpoint.py --suffix 100k` from the repository root
  to regenerate its three figures in place.
- `teammate_runs/` contains separately generated FAISS and PostgreSQL results
  that use alternate schemas or execution histories.
- `alternate_plots/` contains earlier comparison figures superseded by the five
  canonical `final_*` figures in the parent directory.

Final reporting and `plot_final.py` use the root-level CSVs in `results/`.
