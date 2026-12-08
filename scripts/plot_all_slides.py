"""
Generate all 5 unified, overlap-free, slide-ready figures for COMPSCI 532 from
the root results/ full171k CSVs and results/scaling/scaling_trials_quora.csv.

Outputs (results/slides/):
  - slide08_selectivity.png
  - slide09_ef_sweep.png
  - slide10_scaling.png
  - slide11_concurrency.png
  - slide12_cold_warm.png

Also prints synced numbers for Slides 4-6 (Config Cards), Slide 8 (Selectivity),
Slide 9 (efSearch), Slide 10 (Scaling), Slide 11 (Concurrency), and Slide 12
(Cold-Start vs. Steady-State latency table with Min-Max spread).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "slides"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "full171k"

# --- UNIFIED THEME ACROSS ALL 5 SLIDES ---
BACKENDS = ["faiss", "redis", "postgres"]
LABEL = {
    "faiss": "FAISS (In-Process HNSW)",
    "redis": "Redis Stack (In-Memory HNSW)",
    "postgres": "PostgreSQL + pgvector (On-Disk HNSW)",
}
SHORT = {"faiss": "FAISS", "redis": "Redis", "postgres": "pgvector"}
COLOR = {"faiss": "#2563EB", "redis": "#DC2626", "postgres": "#059669"}
MARKER = {"faiss": "o", "redis": "s", "postgres": "D"}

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


# --- DEFENSIVE CSV HELPERS ---
def pick_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")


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


def fmt_med_range(row: pd.DataFrame, base: str, fmt: str = ".2f", unit: str = "") -> str:
    med = float(row[f"{base}_median"].iloc[0])
    if f"{base}_min" in row.columns and f"{base}_max" in row.columns:
        lo = float(row[f"{base}_min"].iloc[0])
        hi = float(row[f"{base}_max"].iloc[0])
        return f"{med:{fmt}}{unit} [{lo:{fmt}}–{hi:{fmt}}]"
    return f"{med:{fmt}}{unit}"


def save_fig(fig: plt.Figure, filename: str):
    out = OUT_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    print(f"Saved -> {out}")


def load_backend_csvs(stem: str) -> dict[str, pd.DataFrame]:
    dfs = {}
    alt_stems = [stem]
    if stem == "ef_sweep_summary":
        alt_stems.append("efsearch_summary")

    for b in BACKENDS:
        candidates = []
        for s in alt_stems:
            candidates.append(RESULTS / f"{b}_{s}_{SUFFIX}.csv")
            candidates.append(RESULTS / b / f"{b}_{s}_{SUFFIX}.csv")
        found = next((p for p in candidates if p.exists()), None)
        if found is None:
            raise FileNotFoundError(f"Missing CSV for {b}: tried {[str(c) for c in candidates]}")
        dfs[b] = pd.read_csv(found)
    return dfs


# ==============================================================================
# 0. SLIDES 4-6 SYNC: INDEX BUILD & MEMORY FOOTPRINT
# ==============================================================================
def print_config_card_stats():
    print("\n--- SLIDES 4-6 SYNC NUMBERS (Index Build & RAM) ---")
    for b in BACKENDS:
        candidates = [
            RESULTS / f"{b}_index_build_{SUFFIX}.csv",
            RESULTS / b / f"{b}_index_build_{SUFFIX}.csv",
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is not None:
            df = pd.read_csv(path)
            print(f"[{b.upper()}] {df.to_dict(orient='records')[0]}")


# ==============================================================================
# 1. SLIDE 8: FILTER SELECTIVITY (PRE-FILTER VS. POST-FILTER)
# ==============================================================================
def plot_slide08_selectivity():
    dfs = load_backend_csvs("selectivity_summary")
    filter_order = ["unfiltered", "50pct", "10pct", "1pct"]
    filter_labels = ["100%\n(Unfiltered)", "50%", "10%", "1%"]
    x = np.arange(len(filter_order))

    fig, (ax_rec, ax_lat) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    spread_used = "Min–Max"

    print("\n--- SLIDE 8 SYNC NUMBERS (Selectivity: Pre vs. Post, Recall@10 & p50 ms) ---")
    for b in BACKENDS:
        df = dfs[b].copy()
        mode_col = pick_col(df, ["strategy", "mode", "filter_mode"])
        filt_col = pick_col(df, ["filter", "filter_name", "selectivity"])
        rec_col = pick_col(df, ["recall_at_10_median", "recall_10_median", "recall_at_10"])
        p50_col = pick_col(df, ["p50_ms_median", "p50_latency_ms", "p50_ms"])
        p50_base = p50_col.replace("_median", "")

        df[mode_col] = df[mode_col].astype(str).str.lower()
        df[filt_col] = df[filt_col].astype(str).str.lower()

        for mode_key, ls, alpha, lw in [("pre", "-", 1.0, 2.5), ("post", "--", 0.78, 2.0)]:
            sub = df[df[mode_col].str.contains(mode_key)].set_index(filt_col).reindex(filter_order)
            if sub.empty or sub[rec_col].isna().all():
                continue

            rec_vals = sub[rec_col].to_numpy(float)
            med = sub[p50_col].to_numpy(float)
            yerr, spread_used = get_err(sub, p50_base, med, log_safe=True)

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

            parts = [f"{f}: rec={r:.3f}, p50={m:.2f}ms" for f, r, m in zip(filter_order, rec_vals, med)]
            print(f"  {b:8s} ({mode_key:4s}) -> " + " | ".join(parts))

    ax_rec.set_xticks(x)
    ax_rec.set_xticklabels(filter_labels)
    ax_rec.set_ylim(0.0, 1.06)
    ax_rec.set_ylabel("Recall@10 (3-Trial Median)")
    ax_rec.set_title("Recall@10 vs. Filter Selectivity")
    ax_rec.grid(True, axis="y")

    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(filter_labels)
    ax_lat.set_yscale("log")
    ax_lat.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_lat.set_ylabel(f"p50 Latency (ms, log scale — {spread_used})")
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
    save_fig(fig, "slide08_selectivity.png")


# ==============================================================================
# 2. SLIDE 9: EFSEARCH PARETO FRONTIER (OVERLAP-FIXED OFFSETS)
# ==============================================================================
def plot_slide09_ef_sweep():
    dfs = load_backend_csvs("ef_sweep_summary")
    fig, ax = plt.subplots(figsize=(8.8, 5.4))

    # Fixed staggered label offsets (dx, dy, ha) to prevent all FAISS/Redis/Postgres collisions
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
    print("\n--- SLIDE 9 SYNC NUMBERS (efSearch Sweep, p99) ---")
    for b in BACKENDS:
        df = dfs[b].copy()
        ef_col = pick_col(df, ["ef_search", "efSearch", "ef_runtime"])
        rec_col = pick_col(df, ["recall_at_10_median", "recall_10_median"])
        p99_col = pick_col(df, ["p99_ms_median", "p99_latency_ms", "p99_ms"])
        p99_base = p99_col.replace("_median", "")

        df = df.sort_values(ef_col)
        x = df[p99_col].to_numpy(float)
        y = df[rec_col].to_numpy(float)
        xerr, spread_used = get_err(df, p99_base, x, log_safe=False)

        ax.errorbar(
            x, y, xerr=xerr,
            color=COLOR[b], marker=MARKER[b], markersize=7, linewidth=2.4,
            capsize=3.5, elinewidth=1.3, markeredgecolor="white", markeredgewidth=1.0,
            label=LABEL[b], zorder=3,
        )

        for _, row in df.iterrows():
            ef = int(row[ef_col])
            px, py = float(row[p99_col]), float(row[rec_col])
            dx, dy, ha = offsets.get((b, ef), (7, -6, "left"))
            weight = "bold" if ef == 50 else "normal"
            ax.annotate(
                f"ef={ef}", (px, py),
                textcoords="offset points", xytext=(dx, dy), ha=ha,
                fontsize=8.5, fontweight=weight, color=COLOR[b],
            )
            if ef in (10, 25, 50, 100, 200):
                print(f"  {b:8s} ef={ef:3d} -> Recall@10={py:.3f}, p99={px:.3f} ms")

    ax.set_xlabel(f"p99 Query Latency (ms, 3-Trial Median, {spread_used})")
    ax.set_ylabel("Recall@10 (3-Trial Median)")
    ax.set_title("HNSW Recall@10 vs. p99 Latency (efSearch = 10 → 200)")
    ax.set_ylim(0.84, 1.015)
    ax.margins(x=0.14)
    ax.grid(True)

    ax.axhline(0.99, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(
        ax.get_xlim()[1] * 0.98, 0.9915, "0.99 Recall target",
        ha="right", va="bottom", fontsize=8.5, color="#64748B",
    )

    ax.legend(loc="lower right")
    fig.tight_layout()
    save_fig(fig, "slide09_ef_sweep.png")


# ==============================================================================
# 3. SLIDE 10: DATASET SCALING (COMBINED 2-PANEL PNG, RAM + P50/P99 LATENCY)
# ==============================================================================
def plot_slide10_scaling():
    trials_path = RESULTS / "scaling" / "scaling_trials_quora.csv"
    df = pd.read_csv(trials_path)
    sub = df[df["filter"] == "unfiltered"]
    sizes = sorted(sub["num_docs"].unique())

    fig, (ax_ram, ax_lat) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    def style_scaling_ax(ax, ylabel, title):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(sizes))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}k"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlim(sizes[0] / 1.30, sizes[-1] * 1.95)
        ax.set_xlabel("Dataset Size (Passages, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y")

    tail_col = "p99_ms" if "p99_ms" in sub.columns else "p95_ms"
    tail_label = "p99" if tail_col == "p99_ms" else "p95"

    print(f"\n--- SLIDE 10 SYNC NUMBERS (Dataset Scaling, {int(sizes[0]/1000)}k -> {int(sizes[-1]/1000)}k) ---")
    # Left panel: Resident RAM (MB)
    for b in BACKENDS:
        g = sub[sub["backend"] == b]
        agg = g.groupby("num_docs")["ram_query_mb"].agg(["median", "min", "max"]).sort_index()
        x = agg.index.to_numpy(float)
        yerr = [agg["median"] - agg["min"], agg["max"] - agg["median"]]
        ax_ram.errorbar(
            x, agg["median"], yerr=yerr, color=COLOR[b], marker=MARKER[b],
            markersize=7, linewidth=2.4, capsize=3.5, elinewidth=1.4,
            markeredgecolor="white", markeredgewidth=1.0,
        )
        ax_ram.annotate(
            f"{SHORT[b]} ({agg['median'].iloc[-1]:.0f} MB)",
            (x[-1], agg["median"].iloc[-1]), xytext=(8, 0),
            textcoords="offset points", va="center", fontsize=9, fontweight="bold", color=COLOR[b],
        )

        p50_agg = g.groupby("num_docs")["p50_ms"].median().sort_index()
        tail_agg = g.groupby("num_docs")[tail_col].median().sort_index()
        print(
            f"  {b:8s} | RAM: {agg['median'].iloc[0]:.0f} -> {agg['median'].iloc[-1]:.0f} MB "
            f"| p50: {p50_agg.iloc[0]:.2f} -> {p50_agg.iloc[-1]:.2f} ms "
            f"| {tail_label}: {tail_agg.iloc[0]:.2f} -> {tail_agg.iloc[-1]:.2f} ms"
        )

    style_scaling_ax(ax_ram, "Resident Memory While Serving (MB, log scale)", "Serving RAM vs. Dataset Size")

    # Right panel: Unfiltered Query Latency (p50 solid, p99 dashed)
    for b in BACKENDS:
        g = sub[sub["backend"] == b]
        for col, ls, alpha, suffix, dy in [
            ("p50_ms", "-", 1.0, " p50", -5),
            (tail_col, "--", 0.78, f" {tail_label}", 5),
        ]:
            agg = g.groupby("num_docs")[col].agg(["median", "min", "max"]).sort_index()
            x = agg.index.to_numpy(float)
            yerr = [agg["median"] - agg["min"], agg["max"] - agg["median"]]
            ax_lat.errorbar(
                x, agg["median"], yerr=yerr, color=COLOR[b], marker=MARKER[b],
                linestyle=ls, markersize=6.5, linewidth=2.2, alpha=alpha,
                capsize=3.5, elinewidth=1.3, markeredgecolor="white", markeredgewidth=1.0,
            )
            ax_lat.annotate(
                SHORT[b] + suffix,
                (x[-1], agg["median"].iloc[-1]), xytext=(8, dy),
                textcoords="offset points", va="center", fontsize=8.8, color=COLOR[b],
            )

    style_scaling_ax(
        ax_lat,
        "Latency per Top-10 Query (ms, log scale)",
        f"Unfiltered Query Latency (p50 & {tail_label}) vs. Dataset Size",
    )

    handles = [
        Line2D([], [], color=COLOR[b], marker=MARKER[b], lw=2.4, ms=7, label=LABEL[b])
        for b in BACKENDS
    ] + [
        Line2D([], [], color="#334155", ls="-", lw=2.2, label="p50 (Median)"),
        Line2D([], [], color="#334155", ls="--", lw=2.0, label=f"{tail_label} (Tail)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_fig(fig, "slide10_scaling.png")


# ==============================================================================
# 4. SLIDE 11: CONCURRENCY SWEEP (QPS & LOG-SCALE P99 — WITH QPS FOOTNOTE)
# ==============================================================================
def plot_slide11_concurrency():
    dfs = load_backend_csvs("concurrency_summary")
    clients = [1, 4, 8, 16, 32]
    x = np.arange(len(clients))

    fig, (ax_qps, ax_p99) = plt.subplots(1, 2, figsize=(13.6, 5.6))
    spread_used = "Min–Max"
    p99_points = {c: [] for c in clients}

    print("\n--- SLIDE 11 SYNC NUMBERS (Concurrency: QPS, 1c p50, & p99 ms) ---")
    for b in BACKENDS:
        df = dfs[b].copy()
        c_col = pick_col(df, ["clients", "threads", "num_clients"])
        qps_col = pick_col(df, ["qps_median", "qps"])
        p99_col = pick_col(df, ["p99_ms_median", "p99_latency_ms", "p99_ms"])
        p50_col = next((c for c in ["p50_ms_median", "p50_latency_ms", "p50_ms"] if c in df.columns), None)
        df = df.set_index(c_col).reindex(clients)

        qps = df[qps_col].to_numpy(float)
        qps_err, spread_used = get_err(df, qps_col.replace("_median", ""), qps, log_safe=True)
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

        p99 = df[p99_col].to_numpy(float)
        p99_err, _ = get_err(df, p99_col.replace("_median", ""), p99, log_safe=True)
        ax_p99.errorbar(
            x, p99, yerr=p99_err, color=COLOR[b], marker=MARKER[b], markersize=7,
            linewidth=2.4, capsize=3.5, elinewidth=1.3,
            markeredgecolor="white", markeredgewidth=1.0, label=LABEL[b],
        )
        for c, val in zip(clients, p99):
            p99_points[c].append((val, b))

        p50_1c_str = f", p50={df[p50_col].iloc[0]:.2f}ms" if p50_col else ""
        print(
            f"  {b:8s} | 1c: QPS={qps[0]:,.0f}{p50_1c_str}, p99={p99[0]:.2f}ms "
            f"| 16c: QPS={qps[3]:,.0f}, p99={p99[3]:.2f}ms "
            f"| 32c: QPS={qps[4]:,.0f}, p99={p99[4]:.2f}ms"
        )

    # Collision-free annotations in log space on p99 panel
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

    ax_qps.set_xticks(x)
    ax_qps.set_xticklabels([str(c) for c in clients])
    ax_qps.set_yscale("log")
    ax_qps.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:g}"))
    ax_qps.set_xlabel("Concurrent Clients")
    ax_qps.set_ylabel(f"Aggregate QPS (log scale — {spread_used})")
    ax_qps.set_title("Throughput Scaling vs. Concurrency")
    ax_qps.margins(y=0.22)
    ax_qps.grid(True, which="both", axis="y", alpha=0.6)

    ax_p99.set_xticks(x)
    ax_p99.set_xticklabels([str(c) for c in clients])
    ax_p99.set_yscale("log")
    ax_p99.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_p99.set_xlabel("Concurrent Clients")
    ax_p99.set_ylabel(f"p99 Latency (ms, log scale — {spread_used})")
    ax_p99.set_title("Tail Latency (p99) vs. Concurrency")
    ax_p99.margins(y=0.22)
    ax_p99.grid(True, which="both", axis="y", alpha=0.6)

    handles, labels = ax_qps.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.048))
    fig.text(
        0.5,
        0.008,
        "QPS = completed queries ÷ wall-clock time across N client threads, including pool and dispatch overhead.",
        ha="center",
        va="bottom",
        fontsize=9.2,
        style="italic",
        color="#475569",
    )
    save_fig(fig, "slide11_concurrency.png")


# ==============================================================================
# 5. SLIDE 12: COLD-START VS. STEADY-STATE (LATENCY ONLY — NO WARM QPS COLUMN)
# ==============================================================================
def plot_slide12_cold_warm():
    dfs = load_backend_csvs("cold_warm_summary")

    cold_med, cold_err_l, cold_err_h = [], [], []
    p50_med, p50_err_l, p50_err_h = [], [], []
    p99_med, p99_err_l, p99_err_h = [], [], []
    faiss_load_ms = None

    print("\n--- SLIDE 12 SYNC TABLE (Cold-Start vs. Steady-State Latency, Median [Min–Max]) ---")
    print("| Backend | Cold Index Load | Cold 1st Query | Warm p50 | Warm p99 |")
    print("|---|---|---|---|---|")

    for b in BACKENDS:
        df = dfs[b].copy()
        state_col = pick_col(df, ["state", "mode", "phase"])
        df[state_col] = df[state_col].astype(str).str.lower()
        cold_row = df[df[state_col].str.contains("cold")].iloc[[0]]
        warm_row = df[df[state_col].str.contains("warm")].iloc[[0]]

        c_col = pick_col(cold_row, ["first_query_ms_median", "p50_ms_median", "p99_ms_median"])
        c_base = c_col.replace("_median", "")
        w50_col = pick_col(warm_row, ["p50_ms_median"])
        w99_col = pick_col(warm_row, ["p99_ms_median"])

        cm = cold_row[c_col].to_numpy(float)
        ce, _ = get_err(cold_row, c_base, cm)
        w50 = warm_row[w50_col].to_numpy(float)
        w50e, _ = get_err(warm_row, "p50_ms", w50)
        w99 = warm_row[w99_col].to_numpy(float)
        w99e, _ = get_err(warm_row, "p99_ms", w99)

        cold_med.append(cm[0]); cold_err_l.append(ce[0, 0]); cold_err_h.append(ce[1, 0])
        p50_med.append(w50[0]); p50_err_l.append(w50e[0, 0]); p50_err_h.append(w50e[1, 0])
        p99_med.append(w99[0]); p99_err_l.append(w99e[0, 0]); p99_err_h.append(w99e[1, 0])

        load_str = "N/A"
        if b == "faiss" and "index_load_ms_median" in cold_row.columns:
            faiss_load_ms = float(cold_row["index_load_ms_median"].iloc[0])
            load_str = fmt_med_range(cold_row, "index_load_ms", ".1f", " ms")
        elif b == "redis":
            load_str = "N/A (in-memory)"
        elif b == "postgres":
            load_str = "N/A (on-disk)"

        print(
            f"| {SHORT[b]} | {load_str} "
            f"| {fmt_med_range(cold_row, c_base, '.2f', ' ms')} "
            f"| {fmt_med_range(warm_row, 'p50_ms', '.2f', ' ms')} "
            f"| {fmt_med_range(warm_row, 'p99_ms', '.2f', ' ms')} |"
        )

    x = np.arange(len(BACKENDS))
    w = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Left: Cold 1st Query vs Warm p50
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
            f"FAISS also incurs a {faiss_load_ms:.1f} ms\none-time disk index load",
            xy=(0 - w / 2, cold_med[0] + cold_err_h[0]),
            xytext=(0.15, max(cold_med) * 0.62),
            fontsize=8.8, bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8"),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT[b] for b in BACKENDS])
    ax1.set_ylabel("Latency (ms, 3-Trial Median, Min–Max)")
    ax1.set_title("Cold First-Query vs. Warm Median Latency")
    ax1.margins(y=0.22)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left")

    # Right: Warm p50 vs Warm p99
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
    ax2.set_ylabel("Latency (ms, 3-Trial Median, Min–Max)")
    ax2.set_title("Steady-State Warm Latency (p50 vs. p99)")
    ax2.margins(y=0.22)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    save_fig(fig, "slide12_cold_warm.png")


if __name__ == "__main__":
    print_config_card_stats()
    plot_slide08_selectivity()
    plot_slide09_ef_sweep()
    plot_slide10_scaling()
    plot_slide11_concurrency()
    plot_slide12_cold_warm()
    print("\nAll 5 slide figures generated in results/slides/!")