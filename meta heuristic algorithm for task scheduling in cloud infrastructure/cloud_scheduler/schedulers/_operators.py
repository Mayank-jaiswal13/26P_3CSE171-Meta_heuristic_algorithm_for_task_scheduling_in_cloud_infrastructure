"""Shared GA/PSO operators used by both genetic_algorithm and hybrid_ga_pso."""

from __future__ import annotations

import random
from typing import Sequence

Assignment = list[int]


def _random_candidate(task_count: int, vm_count: int, rng: random.Random) -> Assignment:
    return [rng.randrange(vm_count) for _ in range(task_count)]


def _tournament(
    population: list[Assignment], scores: list[float], rng: random.Random, size: int = 3
) -> Assignment:
    contestants = rng.sample(range(len(population)), min(size, len(population)))
    return population[min(contestants, key=lambda i: scores[i])][:]


def _crossover(
    a: Assignment, b: Assignment, rng: random.Random, crossover_type: str = "single_point"
) -> tuple[Assignment, Assignment]:
    """Return two children from parents a and b.

    crossover_type:
      "single_point" - classic single cut point (original behaviour).
      "uniform"      - each gene independently drawn from parent 1 or 2.
    """
    if len(a) < 2:
        return a[:], b[:]
    if crossover_type == "uniform":
        child1: Assignment = []
        child2: Assignment = []
        for g1, g2 in zip(a, b):
            if rng.random() < 0.5:
                child1.append(g1)
                child2.append(g2)
            else:
                child1.append(g2)
                child2.append(g1)
        return child1, child2
    # default: single_point
    cut = rng.randrange(1, len(a))
    return a[:cut] + b[cut:], b[:cut] + a[cut:]


def _mutate(
    candidate: Assignment, vm_count: int, rate: float, rng: random.Random
) -> None:
    for i in range(len(candidate)):
        if rng.random() < rate:
            candidate[i] = rng.randrange(vm_count)
