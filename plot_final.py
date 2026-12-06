"""Generate the final cross-backend comparison figures and cold/warm table."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
BACKENDS = ["faiss", "redis", "postgres"]
BACKEND_LABELS = {"faiss": "FAISS HNSW", "redis": "Redis Stack", "postgres": "PostgreSQL/pgvector"}
COLORS = {"faiss": "#1f77b4", "redis": "#d62728", "postgres": "#2ca02c"}
FILTERS = ["unfiltered", "50pct", "10pct", "1pct"]
FILTER_LABELS = ["100% (Unfiltered)", "50%", "10%", "1%"]
RAM_COLUMNS = {
    "faiss": "faiss_ram_mb",
    "redis": "redis_ram_mb",
    "postgres": "postgres_ram_mb",
}


def half_iqr_error(values, iqrs, *, positive: bool = False) -> np.ndarray:
    """Return asymmetric error bars centered on the median without crossing zero."""
    centers = np.asarray(values, dtype=float)
    half = np.asarray(iqrs, dtype=float) / 2.0
    floor_factor = 0.999 if positive else 1.0
    lower = np.minimum(half, np.maximum(centers * floor_factor, 0.0))
    return np.vstack((lower, half))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final multi-backend RAG benchmark figures.")
    parser.add_argument("--suffix", default="full171k", help="Dataset suffix for core experiments (default: full171k).")
    return parser.parse_args()


def resolve_csv(filename: str, backend: str) -> Path:
    """Resolve a canonical CSV, with archived teammate output as a fallback."""
    direct = RESULTS_DIR / filename
    if direct.exists():
        return direct
    archived = RESULTS_DIR / "archive" / "teammate_runs" / backend / filename
    if archived.exists():
        return archived
    raise FileNotFoundError(f"Missing result CSV: {direct} (also checked {archived})")


def load_backend_frames(pattern: str) -> pd.DataFrame:
    frames = []
    for backend in BACKENDS:
        path = resolve_csv(pattern.format(backend=backend), backend)
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def plot_concurrency(suffix: str) -> None:
    df = load_backend_frames("{backend}_concurrency_summary_" + suffix + ".csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    for backend in BACKENDS:
        sub = df[df["backend"] == backend].sort_values("clients")
        x = sub["clients"].to_numpy()
        axes[0].errorbar(
            x,
            sub["qps_median"],
            yerr=half_iqr_error(sub["qps_median"], sub["qps_iqr"], positive=True),
            marker="o",
            linewidth=2,
            capsize=4,
            color=COLORS[backend],
            label=BACKEND_LABELS[backend],
        )
        axes[1].errorbar(
            x,
            sub["p99_ms_median"],
            yerr=half_iqr_error(sub["p99_ms_median"], sub["p99_ms_iqr"]),
            marker="s",
            linewidth=2,
            capsize=4,
            color=COLORS[backend],
            label=BACKEND_LABELS[backend],
        )

    axes[0].set_title("Throughput vs. Concurrency")
    axes[0].set_xlabel("Concurrent Clients")
    axes[0].set_ylabel("Aggregate QPS (median ± IQR/2)")
    axes[0].set_ylim(bottom=0)
    axes[1].set_title("Tail Latency (p99) vs. Concurrency")
    axes[1].set_xlabel("Concurrent Clients")
    axes[1].set_ylabel("p99 Latency (ms, median ± IQR/2)")
    axes[1].set_ylim(bottom=0)

    ticks = sorted(df["clients"].unique())
    for ax in axes:
        ax.set_xticks(ticks)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle(f"Concurrency Sweep ({suffix}, 3 trials)")
    fig.tight_layout()
    out = RESULTS_DIR / f"final_concurrency_{suffix}.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def plot_selectivity(suffix: str) -> None:
    df = load_backend_frames("{backend}_selectivity_summary_" + suffix + ".csv")
    x = np.arange(len(FILTERS))
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    strategy_styles = {
        "pre_filter": {"linestyle": "-", "marker": "o", "suffix": "Pre-filter"},
        "post_filter": {"linestyle": "--", "marker": "^", "suffix": "Post-filter"},
    }

    for backend in BACKENDS:
        for strategy, style in strategy_styles.items():
            sub = (
                df[(df["backend"] == backend) & (df["strategy"] == strategy)]
                .set_index("filter")
                .reindex(FILTERS)
            )
            label = f"{BACKEND_LABELS[backend]} ({style['suffix']})"
            axes[0].errorbar(
                x,
                sub["recall_at_10_median"],
                yerr=half_iqr_error(sub["recall_at_10_median"], sub["recall_at_10_iqr"]),
                linestyle=style["linestyle"],
                marker=style["marker"],
                linewidth=2,
                capsize=2,
                color=COLORS[backend],
                label=label,
            )
            axes[1].errorbar(
                x,
                sub["p99_ms_median"],
                yerr=half_iqr_error(sub["p99_ms_median"], sub["p99_ms_iqr"], positive=True),
                linestyle=style["linestyle"],
                marker=style["marker"],
                linewidth=2,
                capsize=2,
                color=COLORS[backend],
                label=label,
            )
            axes[2].errorbar(
                x,
                sub["qps_median"],
                yerr=half_iqr_error(sub["qps_median"], sub["qps_iqr"], positive=True),
                linestyle=style["linestyle"],
                marker=style["marker"],
                linewidth=2,
                capsize=2,
                color=COLORS[backend],
                label=label,
            )

    axes[0].set_title("Recall@10 vs. Filter Selectivity")
    axes[0].set_ylabel("Recall@10 (median)")
    axes[0].set_ylim(0.0, 1.05)

    axes[1].set_title("p99 Latency vs. Filter Selectivity")
    axes[1].set_ylabel("p99 Latency (ms, median)")
    axes[1].set_yscale("log")

    axes[2].set_title("Throughput vs. Filter Selectivity")
    axes[2].set_ylabel("Queries per second (median, log scale)")
    axes[2].set_yscale("log")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(FILTER_LABELS, rotation=12)
        ax.grid(True, linestyle="--", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=True)
    fig.suptitle(f"Filter Selectivity: Pre-Filtering vs. Post-Filtering ({suffix}, 3 trials)")
    fig.tight_layout(rect=[0, 0.14, 1, 0.94])
    out = RESULTS_DIR / f"final_selectivity_{suffix}.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def plot_ef_sweep(suffix: str) -> None:
    df = load_backend_frames("{backend}_ef_sweep_summary_" + suffix + ".csv")
    fig, ax = plt.subplots(figsize=(9.5, 5.8))

    for backend in BACKENDS:
        sub = df[df["backend"] == backend].sort_values("ef_search")
        ax.errorbar(
            sub["p99_ms_median"],
            sub["recall_at_10_median"],
            xerr=half_iqr_error(sub["p99_ms_median"], sub["p99_ms_iqr"], positive=True),
            fmt="-o",
            linewidth=2,
            markersize=6,
            capsize=4,
            color=COLORS[backend],
            label=BACKEND_LABELS[backend],
        )
        for _, row in sub.iterrows():
            ax.annotate(
                f"ef={int(row['ef_search'])}",
                (row["p99_ms_median"], row["recall_at_10_median"]),
                textcoords="offset points",
                xytext=(5, -10),
                fontsize=8,
                color=COLORS[backend],
            )

    ax.set_title(f"HNSW Recall@10 vs. p99 Latency (efSearch Sweep, {suffix}, 3 trials)")
    ax.set_xlabel("p99 Latency (ms, median ± IQR/2)")
    ax.set_ylabel("Recall@10 (median)")
    ax.set_xlim(left=0)
    ax.set_ylim(min(0.84, float(df["recall_at_10_median"].min()) - 0.02), 1.01)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = RESULTS_DIR / f"final_ef_sweep_{suffix}.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def plot_scale() -> None:
    df = load_backend_frames("{backend}_scale_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    for backend in BACKENDS:
        sub = df[df["backend"] == backend].sort_values("num_docs")
        x = sub["num_docs"].to_numpy() / 1000.0
        ram_col = f"{RAM_COLUMNS[backend]}_median"

        axes[0].errorbar(
            x,
            sub["p99_ms_median"],
            yerr=half_iqr_error(sub["p99_ms_median"], sub["p99_ms_iqr"]),
            marker="o",
            linewidth=2,
            capsize=4,
            color=COLORS[backend],
            label=BACKEND_LABELS[backend],
        )
        axes[1].plot(
            x,
            sub[ram_col],
            marker="s",
            linewidth=2,
            color=COLORS[backend],
            label=f"{BACKEND_LABELS[backend]} (Engine)",
        )
        if backend != "faiss" and "docker_ram_mb_median" in sub.columns:
            axes[1].plot(
                x,
                sub["docker_ram_mb_median"],
                marker="^",
                linestyle="--",
                linewidth=1.5,
                color=COLORS[backend],
                alpha=0.8,
                label=f"{BACKEND_LABELS[backend]} (Docker)",
            )
        axes[2].plot(
            x,
            sub["index_build_s_median"],
            marker="D",
            linewidth=2,
            color=COLORS[backend],
            label=BACKEND_LABELS[backend],
        )

    axes[0].set_title("p99 Latency vs. Dataset Size")
    axes[0].set_xlabel("Passages (thousands)")
    axes[0].set_ylabel("p99 Latency (ms, median ± IQR/2)")
    axes[0].set_ylim(bottom=0)

    axes[1].set_title("Memory Footprint vs. Dataset Size")
    axes[1].set_xlabel("Passages (thousands)")
    axes[1].set_ylabel("RAM (MB)")
    axes[1].set_ylim(bottom=0)

    axes[2].set_title("Backend Load + Index Build Time")
    axes[2].set_xlabel("Passages (thousands)")
    axes[2].set_ylabel("Seconds")
    axes[2].set_ylim(bottom=0)

    ticks = sorted((df["num_docs"].unique() / 1000.0).tolist())
    for ax in axes:
        ax.set_xticks(ticks)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle("Dataset Scale Sweep on TREC-COVID (50k, 100k, 171.3k passages, 3 trials)")
    fig.tight_layout()
    out = RESULTS_DIR / "final_scale_trec_covid.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def export_cold_warm(suffix: str) -> None:
    df = load_backend_frames("{backend}_cold_warm_summary_" + suffix + ".csv")
    cols = [
        "backend",
        "dataset",
        "state",
        "n_trials",
        "first_query_ms_median",
        "first_query_ms_iqr",
        "p50_ms_median",
        "p95_ms_median",
        "p99_ms_median",
        "p99_ms_iqr",
        "qps_median",
        "qps_iqr",
    ]
    table = df[cols].copy()
    csv_out = RESULTS_DIR / f"final_cold_warm_table_{suffix}.csv"
    table.to_csv(csv_out, index=False)

    # Bar chart comparing Cold first-query vs Warm first-query & p99
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(BACKENDS))
    width = 0.35

    cold = df[df["state"] == "cold"].set_index("backend").reindex(BACKENDS)
    warm = df[df["state"] == "warm"].set_index("backend").reindex(BACKENDS)

    axes[0].bar(
        x - width / 2,
        cold["first_query_ms_median"],
        width,
        yerr=half_iqr_error(cold["first_query_ms_median"], cold["first_query_ms_iqr"], positive=True),
        capsize=4,
        label="Cold (1st query / load+connect)",
        color="#ff7f0e",
    )
    axes[0].bar(
        x + width / 2,
        warm["first_query_ms_median"],
        width,
        yerr=half_iqr_error(warm["first_query_ms_median"], warm["first_query_ms_iqr"], positive=True),
        capsize=4,
        label="Warm (steady-state query)",
        color="#2ca02c",
    )
    axes[0].set_title("First-Query Latency (Cold vs. Warm)")
    axes[0].set_ylabel("Milliseconds (log scale)")
    axes[0].set_yscale("log")

    axes[1].bar(
        x - width / 2,
        cold["p99_ms_median"],
        width,
        yerr=half_iqr_error(cold["p99_ms_median"], cold["p99_ms_iqr"]),
        capsize=4,
        label="Cold pass p99",
        color="#ff7f0e",
    )
    axes[1].bar(
        x + width / 2,
        warm["p99_ms_median"],
        width,
        yerr=half_iqr_error(warm["p99_ms_median"], warm["p99_ms_iqr"]),
        capsize=4,
        label="Warm pass p99",
        color="#2ca02c",
    )
    axes[1].set_title("Pass Tail Latency p99 (Cold vs. Warm)")
    axes[1].set_ylabel("Milliseconds")

    labels = [BACKEND_LABELS[b] for b in BACKENDS]
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)

    fig.suptitle(f"Cold-Start vs. Warm Steady-State Latency ({suffix}, 3 trials)")
    fig.tight_layout()
    png_out = RESULTS_DIR / f"final_cold_warm_{suffix}.png"
    fig.savefig(png_out, dpi=220)
    plt.close(fig)
    print(f"Saved {csv_out} and {png_out}")


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_concurrency(args.suffix)
    plot_selectivity(args.suffix)
    plot_ef_sweep(args.suffix)
    export_cold_warm(args.suffix)
    plot_scale()


if __name__ == "__main__":
    main()
