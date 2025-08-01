import time
import importlib
import statistics
from pathlib import Path
from tabulate import tabulate

# Which scripts to benchmark
IMPLEMENTATIONS = {
    "CPU (Single-Thread)": "pipeline_CPU_single",
    "CPU (Multi-Core)": "pipeline_CPU_parallel",
    "GPU (CuPy)": "pipeline_GPU"
}

DATA_DIR = Path("data")

# How many runs to average
NUM_RUNS = 3

def run_module(module_name: str):
    """Run the module's main() function and return execution time."""
    mod = importlib.import_module(module_name)
    start = time.perf_counter()
    mod.main()  # Must have a main() function in the module
    end = time.perf_counter()
    return end - start

def main():
    if not any(DATA_DIR.iterdir()):
        print(f"No images found in {DATA_DIR}. Please add sample images.")
        return

    results = []
    for label, module_name in IMPLEMENTATIONS.items():
        print(f"\nBenchmarking {label}...")
        times = []
        for i in range(NUM_RUNS):
            print(f"  Run {i+1}/{NUM_RUNS}...")
            t = run_module(module_name)
            times.append(t)
        avg_time = statistics.mean(times)
        std_dev = statistics.stdev(times) if len(times) > 1 else 0
        results.append([label, f"{avg_time:.2f}", f"{std_dev:.2f}"])

    print("\nBenchmark Results:")
    print(tabulate(results, headers=["Implementation", "Avg Time (s)", "Std Dev (s)"], tablefmt="github"))

if __name__ == "__main__":
    main()
