import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
RESULTS_DIR = ROOT_DIR / "results" / "faiss"
DATASET_SUFFIX = os.getenv("DATASET_SUFFIX", "full171k")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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
    b1 = ax.bar(x - width / 2, pre["qps_median"], width, label="Pre-Filter (IDSelectorBatch)", color="#1f77b4", edgecolor="black")
    b2 = ax.bar(x + width / 2, post["qps_median"], width, label="Post-Filter (k_over=100)", color="#ff7f0e", edgecolor="black")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_title(f"FAISS QPS by Filter Selectivity: Pre-Filter vs. Post-Filter ({DATASET_SUFFIX})", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(filter_order, fontsize=11)
    ax.set_xlabel("Filter Selectivity", fontsize=12)
    ax.set_ylabel("Queries Per Second (QPS) [Median]", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend()
    ax.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_selectivity_qps_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    # 1b. p99 Latency by Selectivity
    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - width / 2, pre["p99_ms_median"], width, label="Pre-Filter (IDSelectorBatch)", color="#1f77b4", edgecolor="black")
    b2 = ax.bar(x + width / 2, post["p99_ms_median"], width, label="Post-Filter (k_over=100)", color="#ff7f0e", edgecolor="black")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f} ms", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_title(f"FAISS p99 Latency by Filter Selectivity: Pre-Filter vs. Post-Filter ({DATASET_SUFFIX})", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(filter_order, fontsize=11)
    ax.set_xlabel("Filter Selectivity", fontsize=12)
    ax.set_ylabel("p99 Latency (ms) [Median]", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend()
    ax.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_selectivity_latency_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    # 1c. Recall@10 by Selectivity
    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - width / 2, pre["recall_at_10_median"], width, label="Pre-Filter (IDSelectorBatch)", color="#2ca02c", edgecolor="black")
    b2 = ax.bar(x + width / 2, post["recall_at_10_median"], width, label="Post-Filter (k_over=100)", color="#d62728", edgecolor="black")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_title(f"FAISS Recall@10 by Filter Selectivity: Pre-Filter vs. Post-Filter ({DATASET_SUFFIX})", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(filter_order, fontsize=11)
    ax.set_xlabel("Filter Selectivity", fontsize=12)
    ax.set_ylabel("Recall@10 [Median]", fontsize=12)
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
    threads_str = df_conc["threads"].astype(str)

    plt.figure(figsize=(10, 6))
    plt.plot(threads_str, df_conc["qps_median"], marker="s", linestyle="-", color="#1f77b4", linewidth=2, markersize=8)
    plt.title(f"FAISS Throughput vs. Concurrency ({DATASET_SUFFIX}, M=16, efSearch=50)", fontsize=13)
    plt.xlabel("Simultaneous Clients (Threads)", fontsize=12)
    plt.ylabel("Queries Per Second (QPS) [Median]", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    for i, val in enumerate(df_conc["qps_median"]):
        plt.annotate(f"{val:.0f}", (i, val), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10)
    plt.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_concurrency_qps_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(threads_str, df_conc["p99_ms_median"], marker="o", linestyle="-", color="#ff7f0e", linewidth=2, markersize=8)
    plt.title(f"FAISS Tail Latency (p99) vs. Concurrency ({DATASET_SUFFIX}, M=16, efSearch=50)", fontsize=13)
    plt.xlabel("Simultaneous Clients (Threads)", fontsize=12)
    plt.ylabel("p99 Latency (ms) [Median]", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    for i, val in enumerate(df_conc["p99_ms_median"]):
        plt.annotate(f"{val:.2f} ms", (i, val), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10)
    plt.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_concurrency_latency_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    print("Concurrency graphs generated.")
except Exception as e:
    print(f"Skipping concurrency graphs: {e}")

# --- 3. EFSEARCH SWEEP (RECALL VS. LATENCY) ---
try:
    df_ef = pd.read_csv(RESULTS_DIR / f"faiss_efsearch_summary_{DATASET_SUFFIX}.csv")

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
        label="FAISS HNSW (M=16, efC=200, IP)",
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
    plt.savefig(RESULTS_DIR / f"faiss_efsearch_recall_vs_latency_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    print("efSearch Recall vs. Latency graph generated.")
except Exception as e:
    print(f"Skipping efSearch graph: {e}")

# --- 4. COLD VS. WARM LATENCY GRAPH ---
try:
    df_cw = pd.read_csv(RESULTS_DIR / f"faiss_cold_warm_summary_{DATASET_SUFFIX}.csv")

    metrics = ["p50_ms_median", "p95_ms_median", "p99_ms_median"]
    labels = ["p50", "p95", "p99"]

    cold_vals = df_cw[df_cw["mode"] == "cold"][metrics].values.flatten()
    warm_vals = df_cw[df_cw["mode"] == "warm"][metrics].values.flatten()
    cold_load = df_cw[df_cw["mode"] == "cold"]["index_load_ms_median"].values[0]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, cold_vals, width, label="Cold (First Run)", color="#ff7f0e", edgecolor="black")
    bars2 = ax.bar(x + width / 2, warm_vals, width, label="Warm (Steady-State)", color="#2ca02c", edgecolor="black")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f} ms",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title(
        f"FAISS HNSW: Cold vs. Warm Query Latency (M=16, efSearch=50, {DATASET_SUFFIX})\n"
        f"(Cold Index Load Time: {cold_load:.1f} ms)",
        fontsize=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Query Latency (ms) [Median]", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend()
    ax.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"faiss_cold_warm_latency_{DATASET_SUFFIX}.png", dpi=300)
    plt.close()

    print("Cold vs. Warm graph generated.")
except Exception as e:
    print(f"Skipping Cold vs. Warm graph: {e}")