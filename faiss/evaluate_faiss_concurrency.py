import os
import time
import psutil
import numpy as np
import pandas as pd
import concurrent.futures
from faiss_backend import FaissBackend

NUM_TRIALS = 3

def main():
    # --- 1. SETUP PATHS ---
    # os.makedirs("metrics", exist_ok=True)
    os.makedirs("results/faiss", exist_ok=True)
    
    data_dir = "data/processed/"
    passages_path = data_dir + "passages_100k.npy"
    metadata_path = data_dir + "metadata_100k.parquet"
    queries_path = data_dir + "queries_100k.npy"
    
    # results_output_path = "metrics/faiss_concurrency_results.csv"
    results_output_path = "results/faiss/faiss_concurrency_results.csv"

    # --- 2. LOAD ENGINE ---
    print("Loading FAISS engine for 3-trial concurrency stress test...")
    backend = FaissBackend(passages_path, metadata_path)
    query_vectors = np.load(queries_path)
    
    # --- 3. CONCURRENCY SWEEP CONFIGURATION ---
    concurrency_levels = [1, 4, 8, 16, 32]
    all_results = []

    def run_query(q_vec):
        start = time.perf_counter()
        backend.search(q_vec, filter_dict=None, k=10)
        end = time.perf_counter()
        return (end - start) * 1000

    # --- 4. RUN 3-TRIAL STRESS TEST ---
    for threads in concurrency_levels:
        print(f"\nSimulating {threads} simultaneous client(s) ({NUM_TRIALS} trials)...")

        # Brief warmup pass
        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as executor:
            _ = list(executor.map(run_query, query_vectors[:min(5, len(query_vectors))]))

        trial_qps = []
        trial_p50 = []
        trial_p95 = []
        trial_p99 = []
        trial_cpu = []

        for trial in range(1, NUM_TRIALS + 1):
            psutil.cpu_percent(interval=None)
            start_total = time.perf_counter()

            with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as executor:
                latencies = list(executor.map(run_query, query_vectors))

            end_total = time.perf_counter()
            cpu_usage = psutil.cpu_percent(interval=None)

            p50 = np.percentile(latencies, 50)
            p95 = np.percentile(latencies, 95)
            p99 = np.percentile(latencies, 99)

            total_time_s = end_total - start_total
            qps = len(query_vectors) / total_time_s

            trial_qps.append(qps)
            trial_p50.append(p50)
            trial_p95.append(p95)
            trial_p99.append(p99)
            trial_cpu.append(cpu_usage)

        # --- 5. AGGREGATE MEDIANS & SPREAD ---
        med_qps = float(np.median(trial_qps))
        std_qps = float(np.std(trial_qps))
        med_p50 = float(np.median(trial_p50))
        iqr_p50 = float(np.percentile(trial_p50, 75) - np.percentile(trial_p50, 25))
        med_p95 = float(np.median(trial_p95))
        med_p99 = float(np.median(trial_p99))
        iqr_p99 = float(np.percentile(trial_p99, 75) - np.percentile(trial_p99, 25))
        med_cpu = float(np.median(trial_cpu))

        print(f"  QPS (median ± std): {med_qps:.2f} ± {std_qps:.2f}")
        print(f"  p99 Lat. (med/IQR): {med_p99:.2f} ms (IQR: {iqr_p99:.2f} ms)")
        print(f"  CPU Usage (median): {med_cpu:.1f}%")

        all_results.append({
            "threads": threads,
            "qps": med_qps,
            "qps_std": std_qps,
            "p50_latency_ms": med_p50,
            "p50_latency_iqr_ms": iqr_p50,
            "p95_latency_ms": med_p95,
            "p99_latency_ms": med_p99,
            "p99_latency_iqr_ms": iqr_p99,
            "cpu_percent": med_cpu
        })

    # --- 6. EXPORT RESULTS ---
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(results_output_path, index=False)
    print(f"\n3-trial concurrency sweep complete! Results saved to: {results_output_path}")

if __name__ == "__main__":
    main()