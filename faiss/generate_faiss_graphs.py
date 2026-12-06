"""
Regenerate the archived teammate FAISS plots (3-trial medians ± IQR/2)
from the summary CSVs in results/archive/teammate_runs/faiss/.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure local faiss_config is imported cleanly regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faiss_config import (
    DATASET_SUFFIX,
    ROOT_DIR,
    HNSW_M,
    HNSW_EF_CONSTRUCTION,
    DEFAULT_EF_SEARCH,
)

RESULTS_DIR = ROOT_DIR / "results" / "archive" / "teammate_runs" / "faiss"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def annotate_bars(ax, bars, errs, fmt: str):
    """Place value labels cleanly above each bar + error bar."""
    for bar, err in zip(bars, errs):
        h = bar.get_height()
        offset_y = h + (float(err) if np.isfinite(err) else 0.0)
        ax.annotate(
            fmt.format(h),
            (bar.get_x() + bar.get_width() / 2, offset_y),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


# --- 1. FILTER SELECTIVITY GRAPHS (PRE-FILTER VS. POST-FILTER) ---
try:
    df_sel = pd.read_csv(RESULTS_DIR / f"faiss_selectivity_summary_{DATASET_SUFFIX}.csv")
    filter_order = ["unfiltered", "50pct", "10pct", "1pct"]
    pre = df_sel[df_sel["strategy"] == "pre_filter"].set_index("filter").reindex(filter_order)
    post = df_sel[df_sel["strategy"] == "post_filter"].set_index("filter").reindex(filter_order)

    x = np.arange(len(filter_order))
    width = 0.35

    # 1a. QPS by Selectivity
    fig, ax = plt.subplots(figsize=(10, 6))
    pre_err = pre["qps_iqr"].to_numpy() / 2.0
    post_err = post["qps_iqr"].to_numpy() / 2.0
    b1 = ax.bar(x - width / 2, pre["qps_median"], width, yerr=pre_err, capsize=3,
                label="Pre-Filter (IDSelectorBatch)", color="#1f77b4", edgecolor="black")
    b2 = ax.bar(x + width / 2, post["qps_median"], width, yerr=post_err, capsize=3,
                label="Post-Filter (k_over=100)", color="#ff7f0e", edgecolor="black")
    annotate_bars(ax, b1, pre_err, "{:.0f}")
    annotate_bars(ax, b2, post_err, "{:.0f}")
    ax.set_title(f"FAISS QPS by Filter Selectivity: Pre-Filter vs. Post-Filter ({DATASET_SUFFIX})", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(filter_order, fontsize=11)
    ax.set_xlabel("Filter Selectivity", fontsize=12)
    ax.set_ylabel("Queries Per Second (QPS) [Median ± IQR/2]", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend()
    ax.margins(y=0.18)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_selectivity_qps_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    # 1b. p99 Latency by Selectivity
    fig, ax = plt.subplots(figsize=(10, 6))
    pre_err = pre["p99_ms_iqr"].to_numpy() / 2.0
    post_err = post["p99_ms_iqr"].to_numpy() / 2.0
    b1 = ax.bar(x - width / 2, pre["p99_ms_median"], width, yerr=pre_err, capsize=3,
                label="Pre-Filter (IDSelectorBatch)", color="#1f77b4", edgecolor="black")
    b2 = ax.bar(x + width / 2, post["p99_ms_median"], width, yerr=post_err, capsize=3,
                label="Post-Filter (k_over=100)", color="#ff7f0e", edgecolor="black")
    annotate_bars(ax, b1, pre_err, "{:.2f} ms")
    annotate_bars(ax, b2, post_err, "{:.2f} ms")
    ax.set_title(f"FAISS p99 Latency by Filter Selectivity: Pre-Filter vs. Post-Filter ({DATASET_SUFFIX})", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(filter_order, fontsize=11)
    ax.set_xlabel("Filter Selectivity", fontsize=12)
    ax.set_ylabel("p99 Latency (ms) [Median ± IQR/2]", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend()
    ax.margins(y=0.18)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_selectivity_latency_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    # 1c. Recall@10 by Selectivity
    fig, ax = plt.subplots(figsize=(10, 6))
    pre_err = pre["recall_at_10_iqr"].to_numpy() / 2.0
    post_err = post["recall_at_10_iqr"].to_numpy() / 2.0
    b1 = ax.bar(x - width / 2, pre["recall_at_10_median"], width, yerr=pre_err, capsize=3,
                label="Pre-Filter (IDSelectorBatch)", color="#2ca02c", edgecolor="black")
    b2 = ax.bar(x + width / 2, post["recall_at_10_median"], width, yerr=post_err, capsize=3,
                label="Post-Filter (k_over=100)", color="#d62728", edgecolor="black")
    annotate_bars(ax, b1, pre_err, "{:.3f}")
    annotate_bars(ax, b2, post_err, "{:.3f}")
    ax.set_title(f"FAISS Recall@10 by Filter Selectivity: Pre-Filter vs. Post-Filter ({DATASET_SUFFIX})", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(filter_order, fontsize=11)
    ax.set_xlabel("Filter Selectivity", fontsize=12)
    ax.set_ylabel("Recall@10 [Median ± IQR/2]", fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_selectivity_recall_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    print("Filter selectivity graphs generated (QPS, Latency, Recall@10).")
except Exception as e:
    print(f"Skipping filter graphs: {e}")

# --- 2. CONCURRENCY GRAPHS ---
try:
    df_conc = pd.read_csv(RESULTS_DIR / f"faiss_concurrency_summary_{DATASET_SUFFIX}.csv")
    clients_str = df_conc["clients"].astype(str)

    plt.figure(figsize=(10, 6))
    plt.errorbar(
        clients_str,
        df_conc["qps_median"],
        yerr=df_conc["qps_iqr"] / 2.0,
        fmt="-s",
        color="#1f77b4",
        linewidth=2,
        markersize=8,
        capsize=4,
    )
    plt.title(
        f"FAISS Throughput vs. Concurrency ({DATASET_SUFFIX}, M={HNSW_M}, efSearch={DEFAULT_EF_SEARCH})",
        fontsize=13,
    )
    plt.xlabel("Simultaneous Clients", fontsize=12)
    plt.ylabel("Queries Per Second (QPS) [Median ± IQR/2]", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    for i, (val, err) in enumerate(zip(df_conc["qps_median"], df_conc["qps_iqr"] / 2.0)):
        plt.annotate(f"{val:.0f}", (i, val + err), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10)
    plt.margins(y=0.18)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_concurrency_qps_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.errorbar(
        clients_str,
        df_conc["p99_ms_median"],
        yerr=df_conc["p99_ms_iqr"] / 2.0,
        fmt="-o",
        color="#ff7f0e",
        linewidth=2,
        markersize=8,
        capsize=4,
    )
    plt.title(
        f"FAISS Tail Latency (p99) vs. Concurrency ({DATASET_SUFFIX}, M={HNSW_M}, efSearch={DEFAULT_EF_SEARCH})",
        fontsize=13,
    )
    plt.xlabel("Simultaneous Clients", fontsize=12)
    plt.ylabel("p99 Latency (ms) [Median ± IQR/2]", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    for i, (val, err) in enumerate(zip(df_conc["p99_ms_median"], df_conc["p99_ms_iqr"] / 2.0)):
        plt.annotate(f"{val:.2f} ms", (i, val + err), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10)
    plt.margins(y=0.18)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_concurrency_latency_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    print("Concurrency graphs generated.")
except Exception as e:
    print(f"Skipping concurrency graphs: {e}")

# --- 3. EFSEARCH SWEEP (RECALL VS. LATENCY) ---
try:
    df_ef = pd.read_csv(RESULTS_DIR / f"faiss_ef_sweep_summary_{DATASET_SUFFIX}.csv")

    plt.figure(figsize=(9, 6))
    plt.errorbar(
        df_ef["p99_ms_median"],
        df_ef["recall_at_10_median"],
        xerr=df_ef["p99_ms_iqr"] / 2.0,
        fmt="-o",
        color="#1f77b4",
        linewidth=2,
        markersize=7,
        capsize=4,
        label=f"FAISS HNSW (M={HNSW_M}, efC={HNSW_EF_CONSTRUCTION}, IP)",
    )
    for _, row in df_ef.iterrows():
        plt.annotate(
            f"ef={int(row['ef_search'])}",
            (row["p99_ms_median"], row["recall_at_10_median"]),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=9,
        )
    plt.title(f"FAISS HNSW: Recall@10 vs. p99 Latency (efSearch Sweep, {DATASET_SUFFIX})", fontsize=13)
    plt.xlabel("p99 Latency (ms) [Median ± IQR/2]", fontsize=12)
    plt.ylabel("Recall@10 [Median]", fontsize=12)
    plt.ylim(0.88, 1.005)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_ef_sweep_recall_vs_latency_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    print("efSearch Recall vs. Latency graph generated.")
except Exception as e:
    print(f"Skipping efSearch graph: {e}")

# --- 4. COLD VS. WARM LATENCY GRAPH ---
try:
    df_cw = pd.read_csv(RESULTS_DIR / f"faiss_cold_warm_summary_{DATASET_SUFFIX}.csv")

    med_metrics = ["p50_ms_median", "p95_ms_median", "p99_ms_median"]
    iqr_metrics = ["p50_ms_iqr", "p95_ms_iqr", "p99_ms_iqr"]
    labels = ["p50", "p95", "p99"]

    cold_vals = df_cw[df_cw["state"] == "cold"][med_metrics].values.flatten()
    warm_vals = df_cw[df_cw["state"] == "warm"][med_metrics].values.flatten()
    cold_errs = df_cw[df_cw["state"] == "cold"][iqr_metrics].values.flatten() / 2.0
    warm_errs = df_cw[df_cw["state"] == "warm"][iqr_metrics].values.flatten() / 2.0
    cold_load = df_cw[df_cw["state"] == "cold"]["index_load_ms_median"].values[0]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, cold_vals, width, yerr=cold_errs, capsize=3,
                   label="Cold (First Run)", color="#ff7f0e", edgecolor="black")
    bars2 = ax.bar(x + width / 2, warm_vals, width, yerr=warm_errs, capsize=3,
                   label="Warm (Steady-State)", color="#2ca02c", edgecolor="black")
    annotate_bars(ax, bars1, cold_errs, "{:.3f} ms")
    annotate_bars(ax, bars2, warm_errs, "{:.3f} ms")

    ax.set_title(
        f"FAISS HNSW: Cold vs. Warm Query Latency (M={HNSW_M}, efSearch={DEFAULT_EF_SEARCH}, {DATASET_SUFFIX})\n"
        f"(Cold Index Load Time: {cold_load:.1f} ms)",
        fontsize=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Query Latency (ms) [Median ± IQR/2]", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend()
    ax.margins(y=0.18)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_cold_warm_latency_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    print("Cold vs. Warm graph generated.")
except Exception as e:
    print(f"Skipping Cold vs. Warm graph: {e}")
