# import os
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# os.makedirs('graphs', exist_ok=True)

# # --- 1. FILTER SELECTIVITY GRAPHS ---
# try:
#     df_filter = pd.read_csv('metrics/faiss_benchmark_results.csv')

#     plt.figure(figsize=(10, 6))
#     bars = plt.bar(df_filter['test_name'], df_filter['qps'], color='skyblue', edgecolor='black')
#     plt.title('Queries Per Second (QPS) by Filter Selectivity (FAISS)', fontsize=14)
#     plt.xlabel('Filter Selectivity', fontsize=12)
#     plt.ylabel('Queries Per Second (QPS)', fontsize=12)
#     plt.grid(axis='y', linestyle='--', alpha=0.7)
#     for bar in bars:
#         yval = bar.get_height()
#         plt.text(bar.get_x() + bar.get_width()/2, yval + (yval*0.02), round(yval, 2), ha='center', va='bottom', fontsize=10)
#     plt.margins(y=0.15)
#     plt.tight_layout()
#     plt.savefig('graphs/qps_chart_100k.png')
#     plt.close()

#     plt.figure(figsize=(10, 6))
#     plt.plot(df_filter['test_name'], df_filter['p99_latency_ms'], marker='o', linestyle='-', color='red', markersize=8)
#     plt.title('p99 Latency by Filter Selectivity (FAISS)', fontsize=14)
#     plt.xlabel('Filter Selectivity', fontsize=12)
#     plt.ylabel('p99 Latency (ms)', fontsize=12)
#     plt.grid(True, linestyle='--', alpha=0.7)
#     for i, txt in enumerate(df_filter['p99_latency_ms']):
#         plt.text(i, txt + (txt*0.02), round(txt, 2), ha='center', va='bottom', fontsize=10)
#     plt.margins(y=0.15)
#     plt.tight_layout()
#     plt.savefig('graphs/latency_chart_100k.png')
#     plt.close()

#     print("Filter selectivity graphs generated.")
# except Exception as e:
#     print(f"Skipping filter graphs: {e}")

# # --- 2. CONCURRENCY GRAPHS ---
# try:
#     df_conc = pd.read_csv('metrics/faiss_concurrency_results.csv')

#     plt.figure(figsize=(10, 6))
#     plt.plot(df_conc['threads'].astype(str), df_conc['qps'], marker='s', linestyle='-', color='blue', markersize=8)
#     plt.title('FAISS Throughput vs. Concurrency', fontsize=14)
#     plt.xlabel('Simultaneous Clients (Threads)', fontsize=12)
#     plt.ylabel('Queries Per Second (QPS)', fontsize=12)
#     plt.grid(True, linestyle='--', alpha=0.7)
#     for i, txt in enumerate(df_conc['qps']):
#         plt.text(i, txt + 0.5, round(txt, 2), ha='center', va='bottom', fontsize=10)
#     plt.margins(y=0.15)
#     plt.tight_layout()
#     plt.savefig('graphs/concurrency_qps.png')
#     plt.close()

#     plt.figure(figsize=(10, 6))
#     plt.plot(df_conc['threads'].astype(str), df_conc['p99_latency_ms'], marker='o', linestyle='-', color='darkorange', markersize=8)
#     plt.title('FAISS Tail Latency (p99) vs. Concurrency', fontsize=14)
#     plt.xlabel('Simultaneous Clients (Threads)', fontsize=12)
#     plt.ylabel('p99 Latency (ms)', fontsize=12)
#     plt.grid(True, linestyle='--', alpha=0.7)
#     for i, txt in enumerate(df_conc['p99_latency_ms']):
#         plt.text(i, txt + 5, round(txt, 2), ha='center', va='bottom', fontsize=10)
#     plt.margins(y=0.15)
#     plt.tight_layout()
#     plt.savefig('graphs/concurrency_latency.png')
#     plt.close()

#     print("Concurrency graphs generated.")
# except Exception as e:
#     print(f"Skipping concurrency graphs: {e}")

# # --- 3. EFSEARCH SWEEP (RECALL VS. LATENCY) ---
# try:
#     df_ef = pd.read_csv('metrics/faiss_efsearch_results.csv')

#     plt.figure(figsize=(9, 6))
#     plt.errorbar(
#         df_ef['p99_ms_median'],
#         df_ef['recall_at_10_median'],
#         xerr=df_ef['p99_ms_iqr'] / 2.0,
#         fmt='-o',
#         color='#1f77b4',
#         linewidth=2,
#         markersize=7,
#         capsize=4,
#         label='FAISS HNSW (M=32, efC=200)'
#     )
#     for _, row in df_ef.iterrows():
#         plt.annotate(
#             f"ef={int(row['efSearch'])}",
#             (row['p99_ms_median'], row['recall_at_10_median']),
#             textcoords='offset points',
#             xytext=(6, -12),
#             fontsize=9
#         )
#     plt.title('FAISS HNSW: Recall@10 vs. p99 Latency (efSearch Sweep, 3 Trials)', fontsize=14)
#     plt.xlabel('p99 Latency (ms) [Median ± IQR/2]', fontsize=12)
#     plt.ylabel('Recall@10 (Median)', fontsize=12)
#     plt.ylim(0.95, 1.005)
#     plt.grid(True, linestyle='--', alpha=0.7)
#     plt.legend(loc='lower right')
#     plt.tight_layout()
#     plt.savefig('graphs/faiss_efsearch_recall_vs_latency.png', dpi=300)
#     plt.close()

#     print("efSearch Recall vs. Latency graph generated.")
# except Exception as e:
#     print(f"Skipping efSearch graph: {e}")

# # --- 4. COLD VS. WARM LATENCY GRAPH ---
# try:
#     df_cw = pd.read_csv('metrics/faiss_cold_warm_results.csv')

#     metrics = ['p50_ms_median', 'p95_ms_median', 'p99_ms_median']
#     labels = ['p50', 'p95', 'p99']

#     cold_vals = df_cw[df_cw['mode'] == 'cold'][metrics].values.flatten()
#     warm_vals = df_cw[df_cw['mode'] == 'warm'][metrics].values.flatten()
#     cold_load = df_cw[df_cw['mode'] == 'cold']['index_load_ms_median'].values[0]

#     x = np.arange(len(labels))
#     width = 0.35

#     fig, ax = plt.subplots(figsize=(8, 5))
#     bars1 = ax.bar(x - width/2, cold_vals, width, label='Cold (First Run)', color='#ff7f0e', edgecolor='black')
#     bars2 = ax.bar(x + width/2, warm_vals, width, label='Warm (Steady-State)', color='#2ca02c', edgecolor='black')

#     for bars in (bars1, bars2):
#         for bar in bars:
#             h = bar.get_height()
#             ax.annotate(
#                 f"{h:.3f} ms",
#                 xy=(bar.get_x() + bar.get_width()/2, h),
#                 xytext=(0, 4),
#                 textcoords='offset points',
#                 ha='center',
#                 va='bottom',
#                 fontsize=9
#             )

#     ax.set_title(
#         f"FAISS HNSW: Cold vs. Warm Query Latency (efSearch=64, 3 Trials)\n"
#         f"(Cold Index Load Time: {cold_load:.1f} ms)",
#         fontsize=13
#     )
#     ax.set_xticks(x)
#     ax.set_xticklabels(labels, fontsize=11)
#     ax.set_ylabel('Query Latency (ms) [Median]', fontsize=12)
#     ax.grid(axis='y', linestyle='--', alpha=0.7)
#     ax.legend()
#     plt.tight_layout()
#     plt.savefig('graphs/faiss_cold_vs_warm_latency.png', dpi=300)
#     plt.close()

#     print("Cold vs. Warm graph generated.")
# except Exception as e:
#     print(f"Skipping Cold vs. Warm graph: {e}")
# ---------------------------------------------------------------------------------------------------

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = 'results/faiss'
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- 1. FILTER SELECTIVITY GRAPHS ---
try:
    df_filter = pd.read_csv(f'{RESULTS_DIR}/faiss_benchmark_results.csv')

    plt.figure(figsize=(10, 6))
    bars = plt.bar(df_filter['test_name'], df_filter['qps'], color='skyblue', edgecolor='black')
    plt.title('Queries Per Second (QPS) by Filter Selectivity (FAISS)', fontsize=14)
    plt.xlabel('Filter Selectivity', fontsize=12)
    plt.ylabel('Queries Per Second (QPS)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + (yval*0.02), round(yval, 2), ha='center', va='bottom', fontsize=10)
    plt.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/qps_chart_100k.png')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(df_filter['test_name'], df_filter['p99_latency_ms'], marker='o', linestyle='-', color='red', markersize=8)
    plt.title('p99 Latency by Filter Selectivity (FAISS)', fontsize=14)
    plt.xlabel('Filter Selectivity', fontsize=12)
    plt.ylabel('p99 Latency (ms)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    for i, txt in enumerate(df_filter['p99_latency_ms']):
        plt.text(i, txt + (txt*0.02), round(txt, 2), ha='center', va='bottom', fontsize=10)
    plt.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/latency_chart_100k.png')
    plt.close()

    print("Filter selectivity graphs generated.")
except Exception as e:
    print(f"Skipping filter graphs: {e}")

# --- 2. CONCURRENCY GRAPHS ---
try:
    df_conc = pd.read_csv(f'{RESULTS_DIR}/faiss_concurrency_results.csv')

    plt.figure(figsize=(10, 6))
    plt.plot(df_conc['threads'].astype(str), df_conc['qps'], marker='s', linestyle='-', color='blue', markersize=8)
    plt.title('FAISS Throughput vs. Concurrency', fontsize=14)
    plt.xlabel('Simultaneous Clients (Threads)', fontsize=12)
    plt.ylabel('Queries Per Second (QPS)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    for i, txt in enumerate(df_conc['qps']):
        plt.text(i, txt + 0.5, round(txt, 2), ha='center', va='bottom', fontsize=10)
    plt.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/concurrency_qps.png')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(df_conc['threads'].astype(str), df_conc['p99_latency_ms'], marker='o', linestyle='-', color='darkorange', markersize=8)
    plt.title('FAISS Tail Latency (p99) vs. Concurrency', fontsize=14)
    plt.xlabel('Simultaneous Clients (Threads)', fontsize=12)
    plt.ylabel('p99 Latency (ms)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    for i, txt in enumerate(df_conc['p99_latency_ms']):
        plt.text(i, txt + 5, round(txt, 2), ha='center', va='bottom', fontsize=10)
    plt.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/concurrency_latency.png')
    plt.close()

    print("Concurrency graphs generated.")
except Exception as e:
    print(f"Skipping concurrency graphs: {e}")

# --- 3. EFSEARCH SWEEP (RECALL VS. LATENCY) ---
try:
    df_ef = pd.read_csv(f'{RESULTS_DIR}/faiss_efsearch_results.csv')

    plt.figure(figsize=(9, 6))
    plt.errorbar(
        df_ef['p99_ms_median'],
        df_ef['recall_at_10_median'],
        xerr=df_ef['p99_ms_iqr'] / 2.0,
        fmt='-o',
        color='#1f77b4',
        linewidth=2,
        markersize=7,
        capsize=4,
        label='FAISS HNSW (M=32, efC=200)'
    )
    for _, row in df_ef.iterrows():
        plt.annotate(
            f"ef={int(row['efSearch'])}",
            (row['p99_ms_median'], row['recall_at_10_median']),
            textcoords='offset points',
            xytext=(6, -12),
            fontsize=9
        )
    plt.title('FAISS HNSW: Recall@10 vs. p99 Latency (efSearch Sweep, 3 Trials)', fontsize=14)
    plt.xlabel('p99 Latency (ms) [Median ± IQR/2]', fontsize=12)
    plt.ylabel('Recall@10 (Median)', fontsize=12)
    plt.ylim(0.95, 1.005)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/faiss_efsearch_recall_vs_latency.png', dpi=300)
    plt.close()

    print("efSearch Recall vs. Latency graph generated.")
except Exception as e:
    print(f"Skipping efSearch graph: {e}")

# --- 4. COLD VS. WARM LATENCY GRAPH ---
try:
    df_cw = pd.read_csv(f'{RESULTS_DIR}/faiss_cold_warm_results.csv')

    metrics = ['p50_ms_median', 'p95_ms_median', 'p99_ms_median']
    labels = ['p50', 'p95', 'p99']

    cold_vals = df_cw[df_cw['mode'] == 'cold'][metrics].values.flatten()
    warm_vals = df_cw[df_cw['mode'] == 'warm'][metrics].values.flatten()
    cold_load = df_cw[df_cw['mode'] == 'cold']['index_load_ms_median'].values[0]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, cold_vals, width, label='Cold (First Run)', color='#ff7f0e', edgecolor='black')
    bars2 = ax.bar(x + width/2, warm_vals, width, label='Warm (Steady-State)', color='#2ca02c', edgecolor='black')

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f} ms",
                xy=(bar.get_x() + bar.get_width()/2, h),
                xytext=(0, 4),
                textcoords='offset points',
                ha='center',
                va='bottom',
                fontsize=9
            )

    ax.set_title(
        f"FAISS HNSW: Cold vs. Warm Query Latency (efSearch=64, 3 Trials)\n"
        f"(Cold Index Load Time: {cold_load:.1f} ms)",
        fontsize=13
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Query Latency (ms) [Median]', fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/faiss_cold_vs_warm_latency.png', dpi=300)
    plt.close()

    print("Cold vs. Warm graph generated.")
except Exception as e:
    print(f"Skipping Cold vs. Warm graph: {e}")