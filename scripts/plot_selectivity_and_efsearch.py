from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def first_existing(candidates):
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"None of these files exist: {[str(p) for p in candidates]}")


REDIS_SEL = first_existing([RESULTS / "redis_selectivity_summary_full171k.csv"])
PG_SEL = first_existing([
    RESULTS / "postgres_selectivity_summary_full171k.csv",
    RESULTS / "postgres" / "postgres_selectivity_summary_full171k.csv",
])
FAISS_SEL = first_existing([
    RESULTS / "faiss" / "faiss_selectivity_summary_full171k.csv",
    RESULTS / "faiss_selectivity_summary_full171k.csv",
])

REDIS_EF = first_existing([RESULTS / "redis_ef_sweep_summary_full171k.csv"])
PG_EF = first_existing([
    RESULTS / "postgres_ef_sweep_summary_full171k.csv",
    RESULTS / "postgres" / "postgres_ef_sweep_summary_full171k.csv",
])
FAISS_EF = first_existing([
    RESULTS / "faiss" / "faiss_efsearch_summary_full171k.csv",
    RESULTS / "faiss_efsearch_summary_full171k.csv",
])

FILTER_ORDER = ["unfiltered", "50pct", "10pct", "1pct"]
FILTER_LABELS = ["100%\n(Unfiltered)", "50%", "10%", "1%"]
COLORS = {"FAISS": "#1f77b4", "Redis": "#d62728", "Postgres": "#2ca02c"}


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")


def normalize_selectivity(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    mode_col = pick_col(df, ["strategy", "mode", "filter_mode"])
    filt_col = pick_col(df, ["filter", "filter_name", "selectivity", "test_name"])
    rec_col = pick_col(df, ["recall_at_10_median", "recall_10_median", "recall_at_10", "recall_10"])
    p50_col = pick_col(df, ["p50_ms_median", "p50_latency_ms", "p50_ms"])

    p50_med = df[p50_col].astype(float)
    p50_min = df["p50_ms_min"].astype(float) if "p50_ms_min" in df.columns else p50_med
    p50_max = df["p50_ms_max"].astype(float) if "p50_ms_max" in df.columns else p50_med

    return pd.DataFrame({
        "backend": label,
        "mode": df[mode_col].astype(str).str.lower(),
        "filter": df[filt_col].astype(str).str.lower(),
        "recall": df[rec_col].astype(float),
        "p50_ms": p50_med,
        "err_low": np.maximum(0.0, p50_med - p50_min),
        "err_high": np.maximum(0.0, p50_max - p50_med),
    })


def plot_selectivity():
    print(f"Selectivity inputs:\n  FAISS:    {FAISS_SEL}\n  Redis:    {REDIS_SEL}\n  Postgres: {PG_SEL}")
    df = pd.concat([
        normalize_selectivity(FAISS_SEL, "FAISS"),
        normalize_selectivity(REDIS_SEL, "Redis"),
        normalize_selectivity(PG_SEL, "Postgres"),
    ], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3))
    x = np.arange(len(FILTER_ORDER))

    # Panel 1: Recall@10 (Pre-Filter solid, Post-Filter dashed)
    for backend in ["FAISS", "Redis", "Postgres"]:
        for mode, ls, marker, suffix in [
            ("pre_filter", "-", "o", "Pre-Filter"),
            ("post_filter", "--", "s", "Post-Filter"),
        ]:
            sub = df[(df["backend"] == backend) & (df["mode"].str.contains(mode.split("_")[0]))]
            if sub.empty:
                continue
            sub = sub.set_index("filter").reindex(FILTER_ORDER)
            axes[0].plot(
                x, sub["recall"], linestyle=ls, marker=marker, linewidth=2.2,
                color=COLORS[backend], label=f"{backend} ({suffix})"
            )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(FILTER_LABELS)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Recall@10 (3-Trial Median)")
    axes[0].set_title("Recall@10 vs. Filter Selectivity (Pre vs. Post)", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5, loc="lower left")

    # Panel 2: p50 Latency (ms, log scale, asymmetric Min-Max error bars)
    for backend in ["FAISS", "Redis", "Postgres"]:
        for mode, ls, marker, suffix in [
            ("pre_filter", "-", "o", "Pre-Filter"),
            ("post_filter", "--", "s", "Post-Filter"),
        ]:
            sub = df[(df["backend"] == backend) & (df["mode"].str.contains(mode.split("_")[0]))]
            if sub.empty:
                continue
            sub = sub.set_index("filter").reindex(FILTER_ORDER)
            yerr = np.vstack([sub["err_low"].to_numpy(), sub["err_high"].to_numpy()])
            axes[1].errorbar(
                x, sub["p50_ms"], yerr=yerr, linestyle=ls, marker=marker,
                linewidth=2.2, capsize=3, color=COLORS[backend], label=f"{backend} ({suffix})"
            )

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(FILTER_LABELS)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("p50 Latency (ms, log scale)")
    axes[1].set_title("Query Latency vs. Filter Selectivity (Median, Min–Max)", fontweight="bold")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    out_path = RESULTS / "final_selectivity_pre_vs_post.png"
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def normalize_ef(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    ef_col = pick_col(df, ["ef_search", "efSearch", "ef_runtime"])
    rec_col = pick_col(df, ["recall_at_10_median", "recall_10_median", "recall_at_10"])
    p50_col = pick_col(df, ["p50_ms_median", "p50_latency_ms", "p50_ms"])

    p50_med = df[p50_col].astype(float)
    p50_min = df["p50_ms_min"].astype(float) if "p50_ms_min" in df.columns else p50_med
    p50_max = df["p50_ms_max"].astype(float) if "p50_ms_max" in df.columns else p50_med

    return pd.DataFrame({
        "backend": label,
        "ef": df[ef_col].astype(int),
        "recall": df[rec_col].astype(float),
        "p50_ms": p50_med,
        "err_low": np.maximum(0.0, p50_med - p50_min),
        "err_high": np.maximum(0.0, p50_max - p50_med),
    }).sort_values("ef")


def plot_efsearch():
    print(f"efSearch inputs:\n  FAISS:    {FAISS_EF}\n  Redis:    {REDIS_EF}\n  Postgres: {PG_EF}")
    dfs = [
        normalize_ef(FAISS_EF, "FAISS"),
        normalize_ef(REDIS_EF, "Redis"),
        normalize_ef(PG_EF, "Postgres"),
    ]

    # Exact per-point (dx, dy, ha) label placements to eliminate overlaps
    point_offsets = {
        ("FAISS", 10): (7, -4, "left"),
        ("FAISS", 25): (-8, -2, "right"),
        ("FAISS", 50): (-8, 4, "right"),
        ("FAISS", 100): (0, 9, "center"),
        ("FAISS", 200): (0, 9, "center"),
        ("Redis", 10): (7, -4, "left"),
        ("Redis", 25): (7, -6, "left"),
        ("Redis", 50): (4, -13, "left"),
        ("Redis", 100): (0, 9, "center"),
        ("Redis", 200): (6, -13, "left"),
        ("Postgres", 10): (7, -4, "left"),
        ("Postgres", 25): (8, -8, "left"),
        ("Postgres", 50): (8, 6, "left"),
        ("Postgres", 100): (0, 9, "center"),
        ("Postgres", 200): (0, 9, "center"),
    }

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    for df in dfs:
        b = df["backend"].iloc[0]
        xerr = np.vstack([df["err_low"].to_numpy(), df["err_high"].to_numpy()])
        ax.errorbar(
            df["p50_ms"],
            df["recall"],
            xerr=xerr,
            marker="o",
            linewidth=2.3,
            capsize=3,
            elinewidth=1.2,
            color=COLORS[b],
            label=b,
        )
        for _, row in df.iterrows():
            ef_val = int(row["ef"])
            dx, dy, ha = point_offsets.get((b, ef_val), (6, 6, "left"))
            ax.annotate(
                f"ef={ef_val}",
                (row["p50_ms"], row["recall"]),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                fontsize=8,
                color=COLORS[b],
            )

    ax.set_xlabel("p50 Query Latency (ms, 3-Trial Median, Min–Max)")
    ax.set_ylabel("Recall@10 (3-Trial Median)")
    ax.set_title("Recall@10 vs. Latency Pareto Frontier (efSearch Sweep, full171k)", fontweight="bold")
    ax.set_ylim(0.84, 1.02)
    ax.margins(x=0.14)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    plt.tight_layout()
    out_path = RESULTS / "final_efsearch_pareto.png"
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    plot_selectivity()
    plot_efsearch()