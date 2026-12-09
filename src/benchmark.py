"""
Benchmark module for the Job Scheduling Problem Solver.

This module evaluates scheduling algorithms on three problem sizes.
Temporary scheduling methods are included for testing until the real
Backtracking, Genetic, and Memetic algorithms are ready.
"""

import copy
import time
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from backtracking import solve_backtracking
from genetic import solve_genetic
from memetic import solve_memetic

from core import (
    generate_instance,
    validate_instance,
    validate_schedule,
    build_result
)


# ---------------------------------------------------------
# 1. Benchmark configuration
# ---------------------------------------------------------

NUM_RUNS = 10

PROBLEM_SIZES = {
    "Small (3x3)": (3, 3),
    "Medium (6x6)": (6, 6),
    "Large (10x10)": (10, 10)
}

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


# ---------------------------------------------------------
# 2. Temporary scheduling methods
# ---------------------------------------------------------

def temporary_scheduler(instance, strategy):
    """
    Create a valid schedule using a simple priority-based method.

    This function is temporary and is not a replacement for the
    actual Backtracking, Genetic, or Memetic algorithms.
    """

    num_jobs = instance["num_jobs"]
    jobs = instance["jobs"]

    next_operation = [0] * num_jobs
    job_available = [0] * num_jobs
    machine_available = [0] * instance["num_machines"]

    schedule = []
    total_operations = sum(len(job) for job in jobs)

    for _ in range(total_operations):

        candidates = []

        # Find the next unscheduled operation of every available job.
        for job_index in range(num_jobs):

            operation_index = next_operation[job_index]

            if operation_index < len(jobs[job_index]):

                operation = jobs[job_index][operation_index]

                machine = operation["machine"]
                processing_time = operation["processing_time"]

                remaining_work = sum(
                    op["processing_time"]
                    for op in jobs[job_index][operation_index:]
                )

                if strategy == "SPT":
                    priority = (processing_time, job_index)

                elif strategy == "LPT":
                    priority = (-processing_time, job_index)

                else:
                    priority = (-remaining_work, processing_time, job_index)

                candidates.append((
                    priority,
                    job_index,
                    operation_index,
                    machine,
                    processing_time
                ))

        # Select the operation with the highest priority.
        selected = min(candidates, key=lambda item: item[0])

        _, job_index, operation_index, machine, processing_time = selected

        # An operation can start only when both its job and machine are ready.
        start_time = max(
            job_available[job_index],
            machine_available[machine]
        )

        end_time = start_time + processing_time

        schedule.append({
            "job": job_index,
            "operation": operation_index,
            "machine": machine,
            "start_time": start_time,
            "end_time": end_time
        })

        # Update the availability times.
        job_available[job_index] = end_time
        machine_available[machine] = end_time

        next_operation[job_index] += 1

    return build_result(
        algorithm_name=f"Temporary {strategy}",
        schedule=schedule,
        runtime_ms=0,
        iterations=total_operations,
        history=[]
    )


def temporary_backtracking(instance):
    """Temporary placeholder for the Backtracking algorithm."""
    return temporary_scheduler(instance, "SPT")


def temporary_genetic(instance):
    """Temporary placeholder for the Genetic Algorithm."""
    return temporary_scheduler(instance, "LPT")
def temporary_memetic(instance):
    """Temporary placeholder for the Memetic Algorithm."""
    return temporary_scheduler(instance, "WORKLOAD")


# ---------------------------------------------------------
# 3. Algorithms list
# ---------------------------------------------------------

ALGORITHMS = {
    "Backtracking": solve_backtracking,
    "Genetic Algorithm": solve_genetic,
    "Memetic Algorithm": solve_memetic
}


# ---------------------------------------------------------
# 4. Run one algorithm and measure its performance
# ---------------------------------------------------------
def measure_algorithm(algorithm, instance):
    """
    Measure runtime and peak memory in separate executions.

    The runtime measurement does not use tracemalloc.
    Memory usage is measured in a separate execution.
    """

    try:
        # First execution: measure runtime only.
        start_time = time.perf_counter()

        runtime_result = algorithm(copy.deepcopy(instance))

        end_time = time.perf_counter()

        runtime_ms = (end_time - start_time) * 1000

        # Validate the schedule returned by the algorithm.
        if not isinstance(runtime_result, dict):
            raise ValueError("Algorithm must return a dictionary.")

        if "schedule" not in runtime_result:
            raise ValueError("Algorithm result has no schedule.")

        validate_schedule(instance, runtime_result["schedule"])

        makespan = runtime_result["makespan"]

        # Second execution: measure memory only.
        tracemalloc.start()

        try:
            memory_result = algorithm(copy.deepcopy(instance))

            current_memory, peak_memory = tracemalloc.get_traced_memory()

            memory_mb = peak_memory / (1024 * 1024)

            if not isinstance(memory_result, dict):
                raise ValueError("Algorithm returned an invalid result.")

            validate_schedule(instance, memory_result["schedule"])

        finally:
            tracemalloc.stop()

        return {
            "success": True,
            "makespan": makespan,
            "runtime_ms": runtime_ms,
            "memory_mb": memory_mb,
            "iterations": runtime_result.get("iterations", 0),
            "error": ""
        }

    except Exception as error:

        return {
            "success": False,
            "makespan": None,
            "runtime_ms": None,
            "memory_mb": None,
            "iterations": 0,
            "error": str(error)
        }


# ---------------------------------------------------------
# 5. Calculate statistical measurements
# ---------------------------------------------------------

def calculate_statistics(values):
    """
    Calculate Mean, Median, Standard Deviation, Best, and Worst.

    Missing values from unsuccessful runs are ignored.
    """

    valid_values = pd.Series(values).dropna()

    if valid_values.empty:
        return {
            "Mean": None,
            "Median": None,
            "Std Dev": None,
            "Best": None,
            "Worst": None
        }

    return {
        "Mean": valid_values.mean(),
        "Median": valid_values.median(),
        "Std Dev": valid_values.std(),
        "Best": valid_values.min(),
        "Worst": valid_values.max()
    }


# ---------------------------------------------------------
# 6. Run the complete benchmark
# ---------------------------------------------------------

def run_benchmark():
    """
    Test every algorithm 10 times on each of the three problem sizes.

    The same generated instance is passed to every algorithm during
    a particular run to make the comparison fair.
    """

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    summary_rows = []

    print("Starting benchmark...")
    print(f"Runs per algorithm and problem size: {NUM_RUNS}")

    for size_name, dimensions in PROBLEM_SIZES.items():

        num_jobs, num_machines = dimensions

        print(f"\nTesting {size_name}...")

        # Store measurements separately for each algorithm.
        algorithm_results = {
            algorithm_name: []
            for algorithm_name in ALGORITHMS
        }

        for run_number in range(NUM_RUNS):

            # Generate one reproducible instance for this run.
            seed = num_jobs * 10000 + run_number
            instance = generate_instance(
                num_jobs,
                num_machines,
                seed=seed
            )

            validate_instance(instance)

            for algorithm_name, algorithm_function in ALGORITHMS.items():

                measurement = measure_algorithm(
                    algorithm_function,
                    instance
                )

                measurement["algorithm"] = algorithm_name
                measurement["problem_size"] = size_name
                measurement["run"] = run_number + 1

                algorithm_results[algorithm_name].append(measurement)
                all_results.append(measurement)

                status = "Success" if measurement["success"] else "Failed"

                print(
                    f"{algorithm_name} | "
                    f"Run {run_number + 1}/{NUM_RUNS} | "
                    f"{status}"
                )

        # Calculate the statistics for each algorithm.
        for algorithm_name, measurements in algorithm_results.items():

            successful_runs = [
                item for item in measurements if item["success"]
            ]

            makespan_stats = calculate_statistics([
                item["makespan"] for item in measurements
            ])

            runtime_stats = calculate_statistics([
                item["runtime_ms"] for item in measurements
            ])

            memory_stats = calculate_statistics([
                item["memory_mb"] for item in measurements
            ])

            success_rate = (
                len(successful_runs) / NUM_RUNS
            ) * 100

            summary = {
                "Problem Size": size_name,
                "Algorithm": algorithm_name,
                "Successful Runs": len(successful_runs),
                "Total Runs": NUM_RUNS,
                "Success Rate (%)": success_rate
            }

            # Add Makespan statistics.
            for metric, value in makespan_stats.items():
                summary[f"Makespan {metric}"] = value

            # Add Runtime statistics.
            for metric, value in runtime_stats.items():
                summary[f"Runtime (ms) {metric}"] = value

            # Add Memory statistics.
            for metric, value in memory_stats.items():
                summary[f"Memory (MB) {metric}"] = value

            summary_rows.append(summary)

    # -----------------------------------------------------
    # 7. Save benchmark results to CSV
    # -----------------------------------------------------

    summary_df = pd.DataFrame(summary_rows)

    csv_path = DATA_DIR / "benchmark_results.csv"

    summary_df.to_csv(csv_path, index=False)

    print("\nCSV file saved:")
    print(csv_path)

    # -----------------------------------------------------
    # 8. Generate comparison graphs
    # -----------------------------------------------------

    create_graphs(summary_df)

    print("\nBenchmark completed successfully!")
    print(f"Results folder: {DATA_DIR}")


# ---------------------------------------------------------
# 9. Create comparison graphs
# ---------------------------------------------------------

def create_graphs(summary_df):
    """
    Create and save three comparison graphs at 300 DPI:
    runtime, memory usage, and solution quality.
    """

    graph_settings = [
        {
            "column": "Runtime (ms) Mean",
            "title": "Average Runtime vs Problem Size",
            "ylabel": "Mean Runtime (ms)",
            "filename": "runtime_comparison.png"
        },
        {
            "column": "Memory (MB) Mean",
            "title": "Average Memory Usage vs Problem Size",
            "ylabel": "Mean Memory (MB)",
            "filename": "memory_comparison.png"
        },
        {
            "column": "Makespan Mean",
            "title": "Average Solution Quality vs Problem Size",
            "ylabel": "Mean Makespan (lower is better)",
            "filename": "makespan_comparison.png"
        }
    ]

    size_order = list(PROBLEM_SIZES.keys())
    for settings in graph_settings:

        plt.figure(figsize=(9, 5))

        for algorithm_name in ALGORITHMS:

            algorithm_data = summary_df[
                summary_df["Algorithm"] == algorithm_name
            ]

            algorithm_data = (
                algorithm_data
                .set_index("Problem Size")
                .reindex(size_order)
            )

            plt.plot(
                size_order,
                algorithm_data[settings["column"]],
                marker="o",
                label=algorithm_name
            )

        plt.title(settings["title"])
        plt.xlabel("Problem Size")
        plt.ylabel(settings["ylabel"])
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        graph_path = DATA_DIR / settings["filename"]

        plt.savefig(
            graph_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Graph saved: {graph_path}")


# ---------------------------------------------------------
# 10. Program entry point
# ---------------------------------------------------------

if __name__ == "__main__":
    run_benchmark()