"""
Genetic Algorithm (GA) solver for the Job Shop Scheduling Problem (JSSP)
using operation-based encoding and Precedence Preserving Crossover (POX).
"""

import random
import time
from core import validate_instance, calculate_makespan, build_result


def decode_chromosome(instance, chromosome):
    """
    Decode an operation-based job permutation into a valid semi-active schedule.

    Args:
        instance (dict): JSSP problem instance.
        chromosome (list[int]): Sequence of job indices.

    Returns:
        list[dict]: Validated schedule operations.
    """
    num_jobs = instance["num_jobs"]
    num_machines = instance["num_machines"]
    jobs = instance["jobs"]

    next_op = [0] * num_jobs
    job_available = [0] * num_jobs
    machine_available = [0] * num_machines
    schedule = []

    for job_idx in chromosome:
        op_idx = next_op[job_idx]
        op_data = jobs[job_idx][op_idx]
        machine = int(op_data["machine"])
        p_time = int(op_data["processing_time"])

        start_time = max(job_available[job_idx], machine_available[machine])
        end_time = start_time + p_time

        schedule.append({
            "job": int(job_idx),
            "operation": int(op_idx),
            "machine": int(machine),
            "start_time": int(start_time),
            "end_time": int(end_time)
        })

        job_available[job_idx] = end_time
        machine_available[machine] = end_time
        next_op[job_idx] += 1

    return schedule


def pox_crossover(parent1, parent2, num_jobs, rng):
    """
    Precedence Preserving Order-based Crossover (POX) for operation-based chromosomes.
    Guarantees valid operation counts without requiring repair.
    """
    all_jobs = list(range(num_jobs))
    subset_size = rng.randint(1, max(1, num_jobs - 1))
    job_subset = set(rng.sample(all_jobs, subset_size))

    child = [None] * len(parent1)
    p2_remaining = [gene for gene in parent2 if gene not in job_subset]
    p2_iter = iter(p2_remaining)

    for idx, gene in enumerate(parent1):
        if gene in job_subset:
            child[idx] = gene
        else:
            child[idx] = next(p2_iter)

    return child


def swap_mutation(chromosome, rng):
    """Swap two positions belonging to different jobs in the chromosome."""
    mutated = list(chromosome)
    length = len(mutated)
    if length < 2:
        return mutated

    idx1, idx2 = rng.sample(range(length), 2)
    mutated[idx1], mutated[idx2] = mutated[idx2], mutated[idx1]
    return mutated


def solve_genetic(
    instance,
    population_size=60,
    generations=120,
    crossover_rate=0.85,
    mutation_rate=0.20,
    tournament_size=3,
    elitism_count=2,
    seed=None
):
    """
    Solve a JSSP instance using a Genetic Algorithm.

    Args:
        instance (dict): Validated JSSP instance.
        population_size (int): Number of chromosomes per generation.
        generations (int): Number of evolutionary generations.
        crossover_rate (float): Probability of applying POX crossover.
        mutation_rate (float): Probability of applying swap mutation.
        tournament_size (int): Number of candidates in tournament selection.
        elitism_count (int): Top individuals preserved unchanged each generation.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        dict: Standardized result dictionary from core.build_result.
    """
    validate_instance(instance)

    start_time = time.perf_counter()
    rng = random.Random(seed)
    num_jobs = instance["num_jobs"]
    jobs = instance["jobs"]

    # Base chromosome containing job_idx repeated len(jobs[job_idx]) times
    base_chromosome = []
    for job_idx in range(num_jobs):
        base_chromosome.extend([job_idx] * len(jobs[job_idx]))

    # Initialize random population
    population = []
    for _ in range(population_size):
        chrom = list(base_chromosome)
        rng.shuffle(chrom)
        population.append(chrom)

    best_chromosome = None
    best_schedule = None
    best_makespan = float("inf")
    history = []

    def evaluate_population(pop):
        nonlocal best_chromosome, best_schedule, best_makespan
        evaluated = []
        for chrom in pop:
            sched = decode_chromosome(instance, chrom)
            ms = calculate_makespan(sched)
            evaluated.append((ms, chrom, sched))
            if ms < best_makespan:
                best_makespan = ms
                best_chromosome = list(chrom)
                best_schedule = sched
        evaluated.sort(key=lambda item: item[0])
        return evaluated

    def tournament_select(evaluated_pop):
        competitors = rng.sample(
            evaluated_pop,
            min(tournament_size, len(evaluated_pop))
        )
        winner = min(competitors, key=lambda item: item[0])
        return list(winner[1])

    evaluated_pop = evaluate_population(population)
    history.append({"generation": 0, "best_makespan": int(best_makespan)})

    for gen in range(1, generations + 1):
        # Elitism: carry top individuals directly
        next_population = [
            list(evaluated_pop[i][1])
            for i in range(min(elitism_count, population_size))
        ]

        while len(next_population) < population_size:
            parent1 = tournament_select(evaluated_pop)
            parent2 = tournament_select(evaluated_pop)

            if rng.random() < crossover_rate and num_jobs > 1:
                child = pox_crossover(parent1, parent2, num_jobs, rng)
            else:
                child = list(parent1)

            if rng.random() < mutation_rate:
                child = swap_mutation(child, rng)

            next_population.append(child)

        evaluated_pop = evaluate_population(next_population)

        if gen % 10 == 0 or gen == generations:
            history.append({
                "generation": gen,
                "best_makespan": int(best_makespan)
            })

    runtime_ms = (time.perf_counter() - start_time) * 1000

    return build_result(
        algorithm_name="Genetic Algorithm",
        schedule=best_schedule if best_schedule is not None else [],
        runtime_ms=round(runtime_ms, 3),
        iterations=generations,
        history=history
    )