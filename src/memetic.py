"""
Memetic Algorithm (MA) solver for the Job Shop Scheduling Problem (JSSP),
hybridizing a Genetic Algorithm with neighborhood local search refinement.
"""

import random
import time
from core import validate_instance, calculate_makespan, build_result
from genetic import decode_chromosome, pox_crossover, swap_mutation


def local_search(instance, chromosome, current_makespan, steps, rng):
    """
    Iterative neighborhood swap hill-climbing (Lamarckian refinement).
    Tests random pairwise swaps of different jobs and retains improving moves.
    """
    best_chrom = list(chromosome)
    best_ms = current_makespan
    length = len(best_chrom)

    if length < 2:
        return best_chrom, best_ms

    for _ in range(steps):
        idx1, idx2 = rng.sample(range(length), 2)
        if best_chrom[idx1] == best_chrom[idx2]:
            continue

        # Apply candidate swap
        best_chrom[idx1], best_chrom[idx2] = best_chrom[idx2], best_chrom[idx1]
        candidate_sched = decode_chromosome(instance, best_chrom)
        candidate_ms = calculate_makespan(candidate_sched)

        if candidate_ms < best_ms:
            best_ms = candidate_ms
        else:
            # Revert swap if no improvement
            best_chrom[idx1], best_chrom[idx2] = best_chrom[idx2], best_chrom[idx1]

    return best_chrom, best_ms


def solve_memetic(
    instance,
    population_size=50,
    generations=100,
    crossover_rate=0.85,
    mutation_rate=0.20,
    tournament_size=3,
    elitism_count=2,
    local_search_top_k=5,
    local_search_steps=15,
    seed=None
):
    """
    Solve a JSSP instance using a Memetic Algorithm (GA + Local Search).

    Args:
        instance (dict): Validated JSSP instance.
        population_size (int): Number of chromosomes per generation.
        generations (int): Number of evolutionary generations.
        crossover_rate (float): Probability of applying POX crossover.
        mutation_rate (float): Probability of applying swap mutation.
        tournament_size (int): Candidates per tournament selection.
        elitism_count (int): Top individuals preserved each generation.
        local_search_top_k (int): Top individuals refined via local search per generation.
        local_search_steps (int): Neighborhood swap trials per local search call.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        dict: Standardized result dictionary from core.build_result.
    """
    validate_instance(instance)

    start_time = time.perf_counter()
    rng = random.Random(seed)
    num_jobs = instance["num_jobs"]
    jobs = instance["jobs"]

    base_chromosome = []
    for job_idx in range(num_jobs):
        base_chromosome.extend([job_idx] * len(jobs[job_idx]))

    population = []
    for _ in range(population_size):
        chrom = list(base_chromosome)
        rng.shuffle(chrom)
        population.append(chrom)

    best_schedule = None
    best_makespan = float("inf")
    history = []

    def evaluate_and_refine(pop):
        nonlocal best_schedule, best_makespan
        evaluated = []

        for chrom in pop:
            sched = decode_chromosome(instance, chrom)
            ms = calculate_makespan(sched)
            evaluated.append([ms, chrom, sched])

        evaluated.sort(key=lambda item: item[0])

        # Apply local search refinement to the top-k individuals
        refine_count = min(local_search_top_k, len(evaluated))
        for i in range(refine_count):
            refined_chrom, refined_ms = local_search(
                instance,
                evaluated[i][1],
                evaluated[i][0],
                local_search_steps,
                rng
            )
            if refined_ms < evaluated[i][0]:
                evaluated[i][0] = refined_ms
                evaluated[i][1] = refined_chrom
                evaluated[i][2] = decode_chromosome(instance, refined_chrom)

        evaluated.sort(key=lambda item: item[0])

        if evaluated[0][0] < best_makespan:
            best_makespan = evaluated[0][0]
            best_schedule = evaluated[0][2]

        return evaluated

    def tournament_select(evaluated_pop):
        competitors = rng.sample(
            evaluated_pop,
            min(tournament_size, len(evaluated_pop))
        )
        winner = min(competitors, key=lambda item: item[0])
        return list(winner[1])

    evaluated_pop = evaluate_and_refine(population)
    history.append({"generation": 0, "best_makespan": int(best_makespan)})

    for gen in range(1, generations + 1):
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

        evaluated_pop = evaluate_and_refine(next_population)

        if gen % 10 == 0 or gen == generations:
            history.append({
                "generation": gen,
                "best_makespan": int(best_makespan)
            })

    runtime_ms = (time.perf_counter() - start_time) * 1000

    return build_result(
        algorithm_name="Memetic Algorithm",
        schedule=best_schedule if best_schedule is not None else [],
        runtime_ms=round(runtime_ms, 3),
        iterations=generations,
        history=history
    )