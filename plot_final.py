"""Generate the final cross-backend comparison figures and cold/warm table
using the unified slide-ready theme from scripts/plot_all_slides.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"

# --- UNIFIED THEME MATCHING scripts/plot_all_slides.py ---
BACKENDS = ["faiss", "redis", "postgres"]
LABEL = {
    "faiss": "FAISS (In-Process HNSW)",
    "redis": "Redis Stack (In-Memory HNSW)",
    "postgres": "PostgreSQL + pgvector (On-Disk HNSW)",
}
SHORT = {"faiss": "FAISS", "redis": "Redis", "postgres": "pgvector"}
COLOR = {"faiss": "#2563EB", "redis": "#DC2626", "postgres": "#059669"}
MARKER = {"faiss": "o", "redis": "s", "postgres": "D"}

FILTERS = ["unfiltered", "50pct", "10pct", "1pct"]
FILTER_LABELS = ["100%\n(Unfiltered)", "50%", "10%", "1%"]
RAM_COLUMNS = {
    "faiss": "faiss_ram_mb",
    "redis": "redis_ram_mb",
    "postgres": "postgres_ram_mb",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.titlepad": 12,
    "axes.labelsize": 11,
    "axes.labelweight": "medium",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 9.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.25,
})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final multi-backend RAG benchmark figures.")
    parser.add_argument("--suffix", default="full171k", help="Dataset suffix for core experiments (default: full171k).")
    return parser.parse_args()


def resolve_csv(filename: str, backend: str) -> Path:
    """Resolve a canonical CSV, checking backend subdir and archived teammate output as fallbacks."""
    candidates = [
        RESULTS_DIR / filename,
        RESULTS_DIR / backend / filename,
        RESULTS_DIR / "archive" / "teammate_runs" / backend / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing result CSV: {candidates[0]} (also checked {[str(c) for c in candidates[1:]]})")


def load_backend_frames(pattern: str) -> pd.DataFrame:
    frames = []
    for backend in BACKENDS:
        path = resolve_csv(pattern.format(backend=backend), backend)
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def get_err(df: pd.DataFrame, base: str, med: np.ndarray, log_safe: bool = False):
    """Return asymmetric [low, high] error bars preferring min/max, then Q1/Q3, then IQR/2."""
    if f"{base}_min" in df.columns and f"{base}_max" in df.columns:
        low = np.maximum(0.0, med - df[f"{base}_min"].to_numpy(float))
        high = np.maximum(0.0, df[f"{base}_max"].to_numpy(float) - med)
        if log_safe:
            low = np.minimum(low, med * 0.90)
        spread = "Min–Max"
    elif f"{base}_q1" in df.columns and f"{base}_q3" in df.columns:
        low = np.maximum(0.0, med - df[f"{base}_q1"].to_numpy(float))
        high = np.maximum(0.0, df[f"{base}_q3"].to_numpy(float) - med)
        if log_safe:
            low = np.minimum(low, med * 0.90)
        spread = "IQR"
    elif f"{base}_iqr" in df.columns:
        half = np.maximum(0.0, df[f"{base}_iqr"].to_numpy(float) / 2.0)
        low = np.minimum(half, med * 0.90) if log_safe else np.minimum(half, med)
        high = half
        spread = "± IQR/2"
    else:
        low = np.zeros_like(med)
        high = np.zeros_like(med)
        spread = "Median"
    return np.vstack([low, high]), spread


def trial_summary_label(df: pd.DataFrame) -> str:
    """Return '1-Trial' or 'N-Trial Median' matching the CSV's n_trials column."""
    if "n_trials" not in df.columns or df["n_trials"].empty:
        return "3-Trial Median"
    n = int(df["n_trials"].iloc[0])
    return "1-Trial" if n == 1 else f"{n}-Trial Median"


def save_fig(fig: plt.Figure, out: Path) -> None:
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def plot_selectivity(suffix: str) -> None:
    df = load_backend_frames("{backend}_selectivity_summary_" + suffix + ".csv")
    x = np.arange(len(FILTERS))
    fig, (ax_rec, ax_lat) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    spread_used = "Min–Max"
    t_label = trial_summary_label(df)

    for b in BACKENDS:
        bdf = df[df["backend"] == b].copy()
        bdf["strategy"] = bdf["strategy"].astype(str).str.lower()
        bdf["filter"] = bdf["filter"].astype(str).str.lower()

        for mode_key, ls, alpha, lw in [("pre", "-", 1.0, 2.5), ("post", "--", 0.78, 2.0)]:
            sub = bdf[bdf["strategy"].str.contains(mode_key)].set_index("filter").reindex(FILTERS)
            if sub.empty or sub["recall_at_10_median"].isna().all():
                continue

            rec_vals = sub["recall_at_10_median"].to_numpy(float)
            med = sub["p50_ms_median"].to_numpy(float)
            yerr, spread_used = get_err(sub, "p50_ms", med, log_safe=True)

            ax_rec.plot(
                x, rec_vals,
                color=COLOR[b], linestyle=ls, marker=MARKER[b], markersize=7,
                linewidth=lw, alpha=alpha, markeredgecolor="white", markeredgewidth=1.0,
            )
            ax_lat.errorbar(
                x, med, yerr=yerr,
                color=COLOR[b], linestyle=ls, marker=MARKER[b], markersize=7,
                linewidth=lw, alpha=alpha, capsize=3.5, elinewidth=1.3,
                markeredgecolor="white", markeredgewidth=1.0,
            )

    ax_rec.set_xticks(x)
    ax_rec.set_xticklabels(FILTER_LABELS)
    ax_rec.set_ylim(0.0, 1.06)
    ax_rec.set_ylabel(f"Recall@10 ({t_label})")
    ax_rec.set_title("Recall@10 vs. Filter Selectivity")
    ax_rec.grid(True, axis="y")

    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(FILTER_LABELS)
    ax_lat.set_yscale("log")
    ax_lat.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    lat_spread = f" — {spread_used}" if t_label != "1-Trial" else ""
    ax_lat.set_ylabel(f"p50 Latency (ms, log scale{lat_spread})")
    ax_lat.set_title("Query Latency vs. Filter Selectivity")
    ax_lat.grid(True, which="both", axis="y", alpha=0.6)

    handles = [
        Line2D([], [], color=COLOR[b], marker=MARKER[b], lw=2.4, ms=7, label=LABEL[b])
        for b in BACKENDS
    ] + [
        Line2D([], [], color="#334155", ls="-", lw=2.2, label="Pre-Filter (Native / IDSelector)"),
        Line2D([], [], color="#334155", ls="--", lw=2.0, label="Post-Filter (Top-100 + Mask)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_fig(fig, RESULTS_DIR / f"final_selectivity_{suffix}.png")


def plot_ef_sweep(suffix: str) -> None:
    df = load_backend_frames("{backend}_ef_sweep_summary_" + suffix + ".csv")
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    t_label = trial_summary_label(df)

    offsets = {
        ("faiss", 10): (-8, -3, "right"),
        ("faiss", 25): (-8, 0, "right"),
        ("faiss", 50): (-8, 2, "right"),
        ("faiss", 100): (-10, 10, "right"),
        ("faiss", 200): (0, 10, "center"),
        ("redis", 10): (0, -14, "center"),
        ("redis", 25): (10, -12, "left"),
        ("redis", 50): (8, -14, "left"),
        ("redis", 100): (10, -10, "left"),
        ("redis", 200): (10, 2, "left"),
        ("postgres", 10): (0, -15, "center"),
        ("postgres", 25): (10, -4, "left"),
        ("postgres", 50): (0, -15, "center"),
        ("postgres", 100): (0, -15, "center"),
        ("postgres", 200): (0, -15, "center"),
    }

    spread_used = "Min–Max"
    for b in BACKENDS:
        sub = df[df["backend"] == b].sort_values("ef_search")
        x = sub["p99_ms_median"].to_numpy(float)
        y = sub["recall_at_10_median"].to_numpy(float)
        xerr, spread_used = get_err(sub, "p99_ms", x, log_safe=False)

        ax.errorbar(
            x, y, xerr=xerr,
            color=COLOR[b], marker=MARKER[b], markersize=7, linewidth=2.4,
            capsize=3.5, elinewidth=1.3, markeredgecolor="white", markeredgewidth=1.0,
            label=LABEL[b], zorder=3,
        )
        for _, row in sub.iterrows():
            ef = int(row["ef_search"])
            px, py = float(row["p99_ms_median"]), float(row["recall_at_10_median"])
            dx, dy, ha = offsets.get((b, ef), (7, -6, "left"))
            weight = "bold" if ef == 50 else "normal"
            ax.annotate(
                f"ef={ef}", (px, py),
                textcoords="offset points", xytext=(dx, dy), ha=ha,
                fontsize=8.5, fontweight=weight, color=COLOR[b],
            )

    spread_part = f", {spread_used}" if t_label != "1-Trial" else ""
    ax.set_xlabel(f"p99 Query Latency (ms, {t_label}{spread_part})")
    ax.set_ylabel(f"Recall@10 ({t_label})")
    ax.set_title("HNSW Recall@10 vs. p99 Latency (efSearch = 10 → 200)")
    ax.set_ylim(min(0.84, float(df["recall_at_10_median"].min()) - 0.02), 1.015)
    ax.margins(x=0.14)
    ax.grid(True)

    ax.axhline(0.99, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(
        ax.get_xlim()[1] * 0.98, 0.9915, "0.99 Recall target",
        ha="right", va="bottom", fontsize=8.5, color="#64748B",
    )

    ax.legend(loc="lower right")
    fig.tight_layout()
    save_fig(fig, RESULTS_DIR / f"final_ef_sweep_{suffix}.png")


def plot_concurrency(suffix: str) -> None:
    df = load_backend_frames("{backend}_concurrency_summary_" + suffix + ".csv")
    clients = sorted(df["clients"].unique().tolist())
    x = np.arange(len(clients))
    t_label = trial_summary_label(df)

    fig, (ax_qps, ax_p99) = plt.subplots(1, 2, figsize=(13.6, 5.6))
    spread_used = "Min–Max"
    p99_points = {c: [] for c in clients}

    for b in BACKENDS:
        sub = df[df["backend"] == b].set_index("clients").reindex(clients)
        qps = sub["qps_median"].to_numpy(float)
        qps_err, spread_used = get_err(sub, "qps", qps, log_safe=True)
        ax_qps.errorbar(
            x, qps, yerr=qps_err, color=COLOR[b], marker=MARKER[b], markersize=7,
            linewidth=2.4, capsize=3.5, elinewidth=1.3,
            markeredgecolor="white", markeredgewidth=1.0, label=LABEL[b],
        )
        for xi, val in enumerate(qps):
            dy = 9 if b != "postgres" else -14
            ax_qps.annotate(
                f"{val:,.0f}", (xi, val), xytext=(0, dy), textcoords="offset points",
                ha="center", fontsize=8.5, fontweight="bold", color=COLOR[b],
            )

        p99 = sub["p99_ms_median"].to_numpy(float)
        p99_err, _ = get_err(sub, "p99_ms", p99, log_safe=True)
        ax_p99.errorbar(
            x, p99, yerr=p99_err, color=COLOR[b], marker=MARKER[b], markersize=7,
            linewidth=2.4, capsize=3.5, elinewidth=1.3,
            markeredgecolor="white", markeredgewidth=1.0, label=LABEL[b],
        )
        for c, val in zip(clients, p99):
            p99_points[c].append((val, b))

    for xi, c in enumerate(clients):
        pts = sorted(p99_points[c], key=lambda t: t[0])
        for rank, (val, b) in enumerate(pts):
            if rank == 0:
                dy = -14
            elif rank == len(pts) - 1:
                dy = 10
            else:
                hi_gap = np.log10(max(pts[-1][0], 1e-6)) - np.log10(max(val, 1e-6))
                lo_gap = np.log10(max(val, 1e-6)) - np.log10(max(pts[0][0], 1e-6))
                dy = 9 if hi_gap > lo_gap else -14
            ax_p99.annotate(
                f"{val:.1f}", (xi, val), xytext=(0, dy), textcoords="offset points",
                ha="center", fontsize=8.5, fontweight="bold", color=COLOR[b],
            )

    spread_part = f" — {spread_used}" if t_label != "1-Trial" else ""
    ax_qps.set_xticks(x)
    ax_qps.set_xticklabels([str(c) for c in clients])
    ax_qps.set_yscale("log")
    ax_qps.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:g}"))
    ax_qps.set_xlabel("Concurrent Clients")
    ax_qps.set_ylabel(f"Aggregate QPS (log scale{spread_part})")
    ax_qps.set_title("Throughput Scaling vs. Concurrency")
    ax_qps.margins(y=0.22)
    ax_qps.grid(True, which="both", axis="y", alpha=0.6)

    ax_p99.set_xticks(x)
    ax_p99.set_xticklabels([str(c) for c in clients])
    ax_p99.set_yscale("log")
    ax_p99.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_p99.set_xlabel("Concurrent Clients")
    ax_p99.set_ylabel(f"p99 Latency (ms, log scale{spread_part})")
    ax_p99.set_title("Tail Latency (p99) vs. Concurrency")
    ax_p99.margins(y=0.22)
    ax_p99.grid(True, which="both", axis="y", alpha=0.6)

    handles, labels = ax_qps.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.048))
    fig.text(
        0.5, 0.008,
        "QPS = completed queries ÷ wall-clock time across N client threads, including pool and dispatch overhead.",
        ha="center", va="bottom", fontsize=9.2, style="italic", color="#475569",
    )
    save_fig(fig, RESULTS_DIR / f"final_concurrency_{suffix}.png")


def export_cold_warm(suffix: str) -> None:
    df = load_backend_frames("{backend}_cold_warm_summary_" + suffix + ".csv")
    t_label = trial_summary_label(df)
    cols = [
        "backend", "dataset", "state", "n_trials",
        "first_query_ms_median", "first_query_ms_iqr",
        "p50_ms_median", "p95_ms_median", "p99_ms_median", "p99_ms_iqr",
        "qps_median", "qps_iqr",
    ]
    csv_out = RESULTS_DIR / f"final_cold_warm_table_{suffix}.csv"
    df[cols].to_csv(csv_out, index=False)

    cold_med, cold_err_l, cold_err_h = [], [], []
    p50_med, p50_err_l, p50_err_h = [], [], []
    p99_med, p99_err_l, p99_err_h = [], [], []
    faiss_load_ms = None
    spread_used = "Min–Max"

    for b in BACKENDS:
        bdf = df[df["backend"] == b].copy()
        bdf["state"] = bdf["state"].astype(str).str.lower()
        cold_row = bdf[bdf["state"].str.contains("cold")].iloc[[0]]
        warm_row = bdf[bdf["state"].str.contains("warm")].iloc[[0]]

        cm = cold_row["first_query_ms_median"].to_numpy(float)
        ce, spread_used = get_err(cold_row, "first_query_ms", cm)
        w50 = warm_row["p50_ms_median"].to_numpy(float)
        w50e, _ = get_err(warm_row, "p50_ms", w50)
        w99 = warm_row["p99_ms_median"].to_numpy(float)
        w99e, _ = get_err(warm_row, "p99_ms", w99)

        cold_med.append(cm[0]); cold_err_l.append(ce[0, 0]); cold_err_h.append(ce[1, 0])
        p50_med.append(w50[0]); p50_err_l.append(w50e[0, 0]); p50_err_h.append(w50e[1, 0])
        p99_med.append(w99[0]); p99_err_l.append(w99e[0, 0]); p99_err_h.append(w99e[1, 0])

        if b == "faiss" and "index_load_ms_median" in cold_row.columns:
            val = cold_row["index_load_ms_median"].iloc[0]
            if pd.notna(val):
                faiss_load_ms = float(val)

    x = np.arange(len(BACKENDS))
    w = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))
    spread_part = f", {spread_used}" if t_label != "1-Trial" else ""

    b_cold = ax1.bar(
        x - w / 2, cold_med, w, yerr=[cold_err_l, cold_err_h], capsize=4,
        color="#F59E0B", edgecolor="#1E293B", linewidth=0.7, label="Cold (1st Query)",
    )
    b_warm = ax1.bar(
        x + w / 2, p50_med, w, yerr=[p50_err_l, p50_err_h], capsize=4,
        color="#2563EB", edgecolor="#1E293B", linewidth=0.7, label="Warm (Steady-State p50)",
    )
    for bar, hi in zip(b_cold, cold_err_h):
        ax1.annotate(
            f"{bar.get_height():.2f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height() + hi),
            xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9, fontweight="bold",
        )
    for bar, hi in zip(b_warm, p50_err_h):
        ax1.annotate(
            f"{bar.get_height():.2f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height() + hi),
            xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9, fontweight="bold",
        )

    if faiss_load_ms is not None:
        ax1.annotate(
            f"FAISS also incurs a {faiss_load_ms:.1f} ms\none-time file index load",
            xy=(0 - w / 2, cold_med[0] + cold_err_h[0]),
            xytext=(0.15, max(cold_med) * 0.62),
            fontsize=8.8, bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8"),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT[b] for b in BACKENDS])
    ax1.set_ylabel(f"Latency (ms, {t_label}{spread_part})")
    ax1.set_title("Cold First-Query vs. Warm Median Latency")
    ax1.margins(y=0.22)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left")

    b_w50 = ax2.bar(
        x - w / 2, p50_med, w, yerr=[p50_err_l, p50_err_h], capsize=4,
        color="#059669", edgecolor="#1E293B", linewidth=0.7, label="Warm p50 (Median)",
    )
    b_w99 = ax2.bar(
        x + w / 2, p99_med, w, yerr=[p99_err_l, p99_err_h], capsize=4,
        color="#7C3AED", edgecolor="#1E293B", linewidth=0.7, label="Warm p99 (Tail)",
    )
    for bar, hi in zip(b_w50, p50_err_h):
        ax2.annotate(
            f"{bar.get_height():.2f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height() + hi),
            xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9, fontweight="bold",
        )
    for bar, hi in zip(b_w99, p99_err_h):
        ax2.annotate(
            f"{bar.get_height():.2f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height() + hi),
            xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9, fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT[b] for b in BACKENDS])
    ax2.set_ylabel(f"Latency (ms, {t_label}{spread_part})")
    ax2.set_title("Steady-State Warm Latency (p50 vs. p99)")
    ax2.margins(y=0.22)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    png_out = RESULTS_DIR / f"final_cold_warm_{suffix}.png"
    save_fig(fig, png_out)
    print(f"Saved {csv_out}")


def plot_scale() -> None:
    df = load_backend_frames("{backend}_scale_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    t_label = trial_summary_label(df)

    for b in BACKENDS:
        sub = df[df["backend"] == b].sort_values("num_docs")
        x = sub["num_docs"].to_numpy(float) / 1000.0
        ram_col = f"{RAM_COLUMNS[b]}_median"
        p99 = sub["p99_ms_median"].to_numpy(float)
        p99_err, _ = get_err(sub, "p99_ms", p99)

        axes[0].errorbar(
            x, p99, yerr=p99_err, color=COLOR[b], marker=MARKER[b], markersize=7,
            linewidth=2.4, capsize=3.5, elinewidth=1.3,
            markeredgecolor="white", markeredgewidth=1.0, label=LABEL[b],
        )
        axes[1].plot(
            x, sub[ram_col], color=COLOR[b], marker=MARKER[b], markersize=7,
            linewidth=2.4, markeredgecolor="white", markeredgewidth=1.0,
            label=f"{SHORT[b]} (Engine)",
        )
        if b != "faiss" and "docker_ram_mb_median" in sub.columns:
            axes[1].plot(
                x, sub["docker_ram_mb_median"], color=COLOR[b], marker=MARKER[b],
                linestyle="--", markersize=6.5, linewidth=2.0, alpha=0.78,
                markeredgecolor="white", markeredgewidth=1.0, label=f"{SHORT[b]} (Docker)",
            )
        axes[2].plot(
            x, sub["index_build_s_median"], color=COLOR[b], marker=MARKER[b],
            markersize=7, linewidth=2.4, markeredgecolor="white", markeredgewidth=1.0,
            label=LABEL[b],
        )

    axes[0].set_title("p99 Latency vs. Dataset Size")
    axes[0].set_xlabel("Dataset Size (k Passages)")
    axes[0].set_ylabel(f"p99 Latency (ms, {t_label})")
    axes[0].set_ylim(bottom=0)

    axes[1].set_title("Serving RAM vs. Dataset Size")
    axes[1].set_xlabel("Dataset Size (k Passages)")
    axes[1].set_ylabel("Memory (MB)")
    axes[1].set_ylim(bottom=0)

    axes[2].set_title("Load + Index Build Time")
    axes[2].set_xlabel("Dataset Size (k Passages)")
    axes[2].set_ylabel("Seconds")
    axes[2].set_ylim(bottom=0)

    ticks = sorted((df["num_docs"].unique() / 1000.0).tolist())
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}k" for t in ticks])
        ax.grid(True, axis="y")
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, RESULTS_DIR / "final_scale_trec_covid.png")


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