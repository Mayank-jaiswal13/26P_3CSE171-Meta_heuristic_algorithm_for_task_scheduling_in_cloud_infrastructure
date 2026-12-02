"""Genetic Algorithm scheduler."""

from __future__ import annotations

import random
from typing import Sequence

from ..models import ScheduleMetrics, Task, VM, evaluate_schedule
from ._operators import Assignment, _crossover, _mutate, _random_candidate, _tournament
from .baselines import fcfs, longest_first


def _score(
    tasks: Sequence[Task],
    vms: Sequence[VM],
    candidate: Sequence[int],
    weights: tuple[float, float, float],
) -> ScheduleMetrics:
    return evaluate_schedule(tasks, vms, candidate, weights)


def genetic_algorithm(
    tasks: Sequence[Task],
    vms: Sequence[VM],
    config,  # SearchConfig — imported lazily to avoid circular import
    seed: int = 0,
) -> Assignment:
    rng = random.Random(seed)
    task_count = len(tasks)
    vm_count = len(vms)

    # Effective mutation rate: default 1/T if config.mutation_rate is sentinel -1.0,
    # else honour the explicitly set value.
    effective_mutation_rate = (
        1.0 / task_count if config.mutation_rate < 0 else config.mutation_rate
    )

    population = [_random_candidate(task_count, vm_count, rng) for _ in range(config.population_size)]
    # Seed slot 0 with FCFS, slot 1 (if available) with longest-first greedy
    population[0] = fcfs(tasks, vms)
    if config.population_size > 1:
        population[1] = longest_first(tasks, vms)

    best = min(population, key=lambda c: _score(tasks, vms, c, config.weights).fitness)[:]

    for _ in range(config.iterations):
        scores = [_score(tasks, vms, c, config.weights).fitness for c in population]
        ranked = sorted(range(len(population)), key=lambda i: scores[i])
        next_population = [population[i][:] for i in ranked[:2]]  # elitism
        while len(next_population) < config.population_size:
            parent1 = _tournament(population, scores, rng)
            parent2 = _tournament(population, scores, rng)
            if rng.random() < config.crossover_rate:
                child1, child2 = _crossover(parent1, parent2, rng, config.crossover_type)
            else:
                child1, child2 = parent1, parent2
            _mutate(child1, vm_count, effective_mutation_rate, rng)
            _mutate(child2, vm_count, effective_mutation_rate, rng)
            next_population.extend((child1, child2))
        population = next_population[:config.population_size]
        candidate = min(population, key=lambda c: _score(tasks, vms, c, config.weights).fitness)
        if _score(tasks, vms, candidate, config.weights).fitness < _score(tasks, vms, best, config.weights).fitness:
            best = candidate[:]
    return best
