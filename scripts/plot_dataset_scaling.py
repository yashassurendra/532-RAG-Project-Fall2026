"""Plot Latency & RAM vs. dataset size from results/scaling/scaling_trials_<prefix>.csv.

Every point is the MEDIAN over >= 3 independent trials (fresh build each).
Error bars span the min-max of the trial values; the individual trials are
drawn as small dots. The markdown table additionally reports the IQR.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullLocator

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "results" / "scaling"

BACKENDS = ["faiss", "redis", "postgres"]
LABEL = {"faiss": "FAISS (HNSW, in-process)", "redis": "Redis Stack (HNSW)", "postgres": "PostgreSQL / pgvector (HNSW)"}
SHORT = {"faiss": "FAISS", "redis": "Redis", "postgres": "pgvector"}
COLOR = {"faiss": "#257de0", "redis": "#f47230", "postgres": "#00b894"}  # fixed slot order 1-3
MARKER = {"faiss": "o", "redis": "s", "postgres": "D"}  # secondary encoding: never color alone
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SPREAD_NOTE = "Points = median of {n}; bars = min–max across trials; dots = individual trials."

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titleweight": "bold", "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
})


def fmt_size(x, _=None):
    return f"{int(x / 1000)}k"


def style_axis(ax, sizes, ylog=False, ylabel=""):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(sizes))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_size))
    ax.set_xlim(sizes[0] / 1.35, sizes[-1] * 1.9)  # room for direct labels on the right
    if ylog:
        ax.set_yscale("log")
        plain = FuncFormatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(FuncFormatter(
            lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else ""))
        ax.tick_params(axis="y", which="minor", labelsize=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Dataset size (passages, log scale)")
    ax.set_ylabel(ylabel)


def plot_metric(ax, df, metric, filt="unfiltered", label_ends=True, ls="-", suffix="", alpha=1.0):
    sub = df[df["filter"] == filt]
    for b in BACKENDS:
        g = sub[sub["backend"] == b]
        if g.empty or metric not in g or g[metric].isna().all():
            continue
        agg = g.groupby("num_docs")[metric].agg(["median", "min", "max"]).sort_index()
        x = agg.index.to_numpy(float)
        ax.errorbar(x, agg["median"], yerr=[agg["median"] - agg["min"], agg["max"] - agg["median"]],
                    color=COLOR[b], marker=MARKER[b], markersize=7, linewidth=2, capsize=4, linestyle=ls, alpha=alpha,
                    capthick=1.5, elinewidth=1.5, markeredgecolor="white", markeredgewidth=1.2,
                    label=LABEL[b], zorder=3)
        jitter = {1: 0.97, 2: 1.0, 3: 1.03}
        for t, gt in g.groupby("trial"):
            ax.scatter(gt["num_docs"] * jitter.get(int(t), 1.0), gt[metric], s=9, color=COLOR[b],
                       alpha=0.45, linewidths=0, zorder=2)
        if label_ends:
            ax.annotate(SHORT[b] + suffix, (x[-1], agg["median"].iloc[-1]), xytext=(9, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=9)


def finish(fig, title, n, path, handles=None, labels=None):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, SPREAD_NOTE.format(n=n), ha="left", fontsize=9, color=INK2)
    if handles is None:
        handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3 if len(handles) <= 3 else 3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 0.89))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def cell(v, fmt):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return f"{med:{fmt}} [{v.min():{fmt}}–{v.max():{fmt}}], IQR {q3 - q1:{fmt}}"


def write_table(df, path, n):
    lines = [
        "# Latency & RAM vs. dataset size (BEIR Quora, nested 50k ⊂ 100k ⊂ 250k ⊂ 500k)", "",
        f"Each cell: **median [min–max], IQR** across {n} "
        "(fresh process, restarted container, index rebuilt every trial). "
        "Latency = per-query top-10 pre-filter search latency over the query set.", "",
    ]
    for filt in ["unfiltered", "10pct", "1pct"]:
        sub = df[df["filter"] == filt]
        lines += [f"## Filter: {filt}", "",
                  "| Backend | Size | p50 latency (ms) | p95 latency (ms) | QPS | Recall@10 |",
                  "|---|---:|---|---|---|---|"]
        for b in BACKENDS:
            for size, g in sub[sub["backend"] == b].groupby("num_docs"):
                lines.append(
                    f"| {SHORT[b]} | {fmt_size(size)} | {cell(g.p50_ms.to_numpy(), '.3f')} | "
                    f"{cell(g.p95_ms.to_numpy(), '.3f')} | {cell(g.qps.to_numpy(), '.0f')} | "
                    f"{cell(g.recall_at_10.to_numpy(), '.3f')} |")
        lines.append("")
    lines += ["## Memory and build time", "",
              "| Backend | Size | RAM after queries (MB) | Build time (s) | RAM measured as |", "|---|---:|---|---|---|"]
    sub = df[df["filter"] == "unfiltered"]
    for b in BACKENDS:
        for size, g in sub[sub["backend"] == b].groupby("num_docs"):
            lines.append(f"| {SHORT[b]} | {fmt_size(size)} | {cell(g.ram_query_mb.to_numpy(), '.0f')} | "
                         f"{cell(g.build_s.to_numpy(), '.1f')} | {g.ram_metric.iloc[0]} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="quora")
    args = ap.parse_args()
    df = pd.read_csv(OUT_DIR / f"scaling_trials_{args.prefix}.csv")
    sizes = sorted(df["num_docs"].unique())
    counts = df.groupby(["backend", "dataset"])["trial"].nunique()
    n = (f"{counts.max()} trials" if counts.min() == counts.max()
         else f"{counts.max()} trials (partial run: some points have only {counts.min()})")

    from matplotlib.lines import Line2D

    backend_handles = [Line2D([], [], color=COLOR[b], marker=MARKER[b], linewidth=2, markersize=7,
                              markeredgecolor="white") for b in BACKENDS]
    backend_labels = [LABEL[b] for b in BACKENDS]

    # Graph 1: RAM vs dataset size
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    plot_metric(ax, df, "ram_query_mb")
    style_axis(ax, sizes, ylog=True, ylabel="Resident memory while serving (MB, log scale)")
    finish(fig, "RAM vs. dataset size", n, OUT_DIR / f"scaling_ram_{args.prefix}.png",
           backend_handles, backend_labels)

    # Graph 2: latency vs dataset size (p50 solid, p95 dashed; same unit -> one axis)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    plot_metric(ax, df, "p50_ms", suffix=" p50")
    plot_metric(ax, df, "p95_ms", ls="--", suffix=" p95", alpha=0.75)
    style_axis(ax, sizes, ylog=True, ylabel="Latency per top-10 query (ms, log scale)")
    style_handles = [Line2D([], [], color=INK2, linewidth=2, linestyle="-"),
                     Line2D([], [], color=INK2, linewidth=2, linestyle="--")]
    finish(fig, "Query latency vs. dataset size (unfiltered top-10)", n,
           OUT_DIR / f"scaling_latency_{args.prefix}.png",
           backend_handles + style_handles, backend_labels + ["p50 (median)", "p95 (tail)"])

    write_table(df, OUT_DIR / f"scaling_table_{args.prefix}.md", n)


if __name__ == "__main__":
    main()
