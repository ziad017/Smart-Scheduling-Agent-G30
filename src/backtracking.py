"""
Exact Backtracking Search solver with Branch-and-Bound pruning
for the Job Shop Scheduling Problem (JSSP).
"""

import time
from core import validate_instance, build_result


def solve_backtracking(instance, timeout_seconds=5.0):
    """
    Solve a JSSP instance to proven optimality using Backtracking Search
    with admissible lower-bound pruning and a safety timeout.

    Args:
        instance (dict): Validated JSSP instance.
        timeout_seconds (float): Maximum execution time before raising TimeoutError.

    Returns:
        dict: Standardized result dictionary from core.build_result.
    """
    validate_instance(instance)

    start_time = time.perf_counter()
    num_jobs = instance["num_jobs"]
    num_machines = instance["num_machines"]
    jobs = instance["jobs"]
    total_operations = sum(len(job) for job in jobs)

    # Precompute remaining processing time suffixes for each job (for fast lower bounds)
    job_remaining_work = []
    for job in jobs:
        suffix = [0] * (len(job) + 1)
        for idx in range(len(job) - 1, -1, -1):
            suffix[idx] = suffix[idx + 1] + int(job[idx]["processing_time"])
        job_remaining_work.append(suffix)

    # Initial total remaining work per machine
    initial_machine_work = [0] * num_machines
    for job in jobs:
        for op in job:
            initial_machine_work[int(op["machine"])] += int(op["processing_time"])

    best_makespan = float("inf")
    best_schedule = None
    nodes_explored = 0
    history = []

    next_op = [0] * num_jobs
    job_available = [0] * num_jobs
    machine_available = [0] * num_machines
    machine_rem_work = list(initial_machine_work)
    current_schedule = []

    def dfs(scheduled_count, current_max_end):
        nonlocal best_makespan, best_schedule, nodes_explored

        nodes_explored += 1

        # Check timeout periodically every 1024 nodes
        if (nodes_explored & 1023) == 0:
            if (time.perf_counter() - start_time) > timeout_seconds:
                raise TimeoutError(
                    f"Backtracking exceeded timeout of {timeout_seconds}s"
                )

        # Base case: all operations scheduled
        if scheduled_count == total_operations:
            if current_max_end < best_makespan:
                best_makespan = current_max_end
                best_schedule = [dict(op) for op in current_schedule]
                history.append({
                    "nodes_explored": nodes_explored,
                    "best_makespan": int(best_makespan)
                })
            return

        # Compute admissible lower bound for pruning
        lower_bound = current_max_end
        for j in range(num_jobs):
            if next_op[j] < len(jobs[j]):
                job_lb = job_available[j] + job_remaining_work[j][next_op[j]]
                if job_lb > lower_bound:
                    lower_bound = job_lb

        for m in range(num_machines):
            if machine_rem_work[m] > 0:
                mach_lb = machine_available[m] + machine_rem_work[m]
                if mach_lb > lower_bound:
                    lower_bound = mach_lb

        # Prune branch if it cannot beat the incumbent best makespan
        if lower_bound >= best_makespan:
            return

        # Gather ready operations and order them by Earliest Completion Time (ECT)
        candidates = []
        for j in range(num_jobs):
            op_idx = next_op[j]
            if op_idx < len(jobs[j]):
                op_data = jobs[j][op_idx]
                m = int(op_data["machine"])
                p_time = int(op_data["processing_time"])
                est = max(job_available[j], machine_available[m])
                ect = est + p_time
                candidates.append((ect, p_time, j, op_idx, m, est))

        candidates.sort(key=lambda item: (item[0], item[1]))

        for ect, p_time, j, op_idx, m, est in candidates:
            if ect >= best_makespan:
                continue

            prev_job_avail = job_available[j]
            prev_mach_avail = machine_available[m]

            # Apply state transition
            next_op[j] += 1
            job_available[j] = ect
            machine_available[m] = ect
            machine_rem_work[m] -= p_time
            current_schedule.append({
                "job": int(j),
                "operation": int(op_idx),
                "machine": int(m),
                "start_time": int(est),
                "end_time": int(ect)
            })

            next_max = ect if ect > current_max_end else current_max_end
            dfs(scheduled_count + 1, next_max)

            # Backtrack (undo state transition)
            current_schedule.pop()
            machine_rem_work[m] += p_time
            machine_available[m] = prev_mach_avail
            job_available[j] = prev_job_avail
            next_op[j] -= 1

    dfs(0, 0)

    runtime_ms = (time.perf_counter() - start_time) * 1000

    return build_result(
        algorithm_name="Backtracking",
        schedule=best_schedule if best_schedule is not None else [],
        runtime_ms=round(runtime_ms, 3),
        iterations=nodes_explored,
        history=history
    )