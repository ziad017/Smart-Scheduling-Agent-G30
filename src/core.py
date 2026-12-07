import random


def validate_instance(instance):
    """
    Validate a Job Shop Scheduling Problem instance.

    Args:
        instance (dict): Problem data containing jobs and machines.

    Returns:
        bool: True if the instance is valid.

    Raises:
        ValueError: If the instance contains invalid data.
    """
    if not isinstance(instance, dict):
        raise ValueError("Instance must be a dictionary")

    required_keys = ["num_jobs", "num_machines", "jobs"]

    for key in required_keys:
        if key not in instance:
            raise ValueError(f"Missing {key}")

    num_jobs = instance["num_jobs"]
    num_machines = instance["num_machines"]
    jobs = instance["jobs"]

    if type(num_jobs) is not int or num_jobs <= 0:
        raise ValueError("Number of jobs must be positive")

    if type(num_machines) is not int or num_machines <= 0:
        raise ValueError("Number of machines must be positive")

    if not isinstance(jobs, list) or len(jobs) != num_jobs:
        raise ValueError("Jobs data does not match num_jobs")

    for job in jobs:
        if not isinstance(job, list) or not job:
            raise ValueError("Each job must contain operations")

        for operation in job:
            if not isinstance(operation, dict):
                raise ValueError("Invalid operation format")

            if "machine" not in operation or "processing_time" not in operation:
                raise ValueError("Missing operation information")

            machine = operation["machine"]
            processing_time = operation["processing_time"]

            if type(machine) is not int or not 0 <= machine < num_machines:
                raise ValueError("Invalid machine number")

            if type(processing_time) is not int or processing_time <= 0:
                raise ValueError("Invalid processing time")

    return True


def calculate_makespan(schedule):
    """
    Calculate the makespan of a schedule.

    Args:
        schedule (list): Scheduled operations.

    Returns:
        int or float: Completion time of the schedule.
    """
    if not schedule:
        return 0

    return max(operation["end_time"] for operation in schedule)


def build_result(
    algorithm_name,
    schedule,
    runtime_ms,
    iterations=0,
    history=None
):
    """
    Create a standardized result for a scheduling algorithm.

    Args:
        algorithm_name (str): Name of the algorithm.
        schedule (list): Generated schedule.
        runtime_ms (float): Execution time in milliseconds.
        iterations (int): Number of iterations or search steps.
        history (list): Progress history during execution.

    Returns:
        dict: Standardized algorithm result.
    """
    return {
        "algorithm": algorithm_name,
        "schedule": schedule,
        "makespan": calculate_makespan(schedule),
        "runtime_ms": runtime_ms,
        "iterations": iterations,
        "history": history if history is not None else []
    }


def validate_schedule(instance, schedule):
    """
    Verify that a schedule satisfies the JSP constraints.

    Checks operation completeness, machine availability,
    job precedence, machine assignment, and processing times.

    Args:
        instance (dict): Original problem instance.
        schedule (list): Generated schedule.

    Returns:
        bool: True if the schedule is valid.

    Raises:
        ValueError: If any scheduling constraint is violated.
    """
    validate_instance(instance)

    if not isinstance(schedule, list):
        raise ValueError("Schedule must be a list")

    num_jobs = instance["num_jobs"]
    num_machines = instance["num_machines"]
    jobs = instance["jobs"]

    expected_operations = sum(len(job) for job in jobs)

    if len(schedule) != expected_operations:
        raise ValueError("Schedule does not contain all operations")

    seen_operations = set()
    machine_intervals = {m: [] for m in range(num_machines)}
    job_operations = {j: {} for j in range(num_jobs)}
    for operation in schedule:
        required_keys = [
            "job",
            "operation",
            "machine",
            "start_time",
            "end_time"
        ]

        if not isinstance(operation, dict):
            raise ValueError("Invalid schedule operation")

        if not all(key in operation for key in required_keys):
            raise ValueError("Missing schedule information")

        job = operation["job"]
        op_index = operation["operation"]
        machine = operation["machine"]
        start = operation["start_time"]
        end = operation["end_time"]

        if type(job) is not int or not 0 <= job < num_jobs:
            raise ValueError("Invalid job number")

        if type(op_index) is not int or not 0 <= op_index < len(jobs[job]):
            raise ValueError("Invalid operation number")

        if type(machine) is not int or not 0 <= machine < num_machines:
            raise ValueError("Invalid machine number")

        if (
            type(start) not in (int, float)
            or type(end) not in (int, float)
            or start < 0
            or end <= start
        ):
            raise ValueError("Invalid operation time")

        expected = jobs[job][op_index]

        if machine != expected["machine"]:
            raise ValueError("Operation assigned to wrong machine")

        if end - start != expected["processing_time"]:
            raise ValueError("Incorrect processing time")

        operation_id = (job, op_index)

        if operation_id in seen_operations:
            raise ValueError("Duplicate operation")

        seen_operations.add(operation_id)
        job_operations[job][op_index] = operation
        machine_intervals[machine].append((start, end))

    for job in range(num_jobs):
        for op_index in range(1, len(jobs[job])):
            previous = job_operations[job][op_index - 1]
            current = job_operations[job][op_index]

            if current["start_time"] < previous["end_time"]:
                raise ValueError("Job precedence violation")

    for intervals in machine_intervals.values():
        intervals.sort()

        for i in range(1, len(intervals)):
            if intervals[i][0] < intervals[i - 1][1]:
                raise ValueError("Machine overlap detected")

    return True


def generate_instance(num_jobs, num_machines, seed=None):
    """
    Generate a random Job Shop Scheduling Problem instance.

    Args:
        num_jobs (int): Number of jobs.
        num_machines (int): Number of machines.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        dict: Generated problem instance.
    """
    if type(num_jobs) is not int or num_jobs <= 0:
        raise ValueError("Number of jobs must be positive")

    if type(num_machines) is not int or num_machines <= 0:
        raise ValueError("Number of machines must be positive")

    rng = random.Random(seed)

    jobs = []

    for _ in range(num_jobs):
        machine_order = list(range(num_machines))
        rng.shuffle(machine_order)

        operations = []

        for machine in machine_order:
            operations.append({
                "machine": machine,
                "processing_time": rng.randint(1, 10)
            })

        jobs.append(operations)

    instance = {
        "num_jobs": num_jobs,
        "num_machines": num_machines,
        "jobs": jobs
    }

    return instance