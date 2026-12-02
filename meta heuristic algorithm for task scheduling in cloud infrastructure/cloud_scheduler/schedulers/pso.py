"""Continuous-space Particle Swarm Optimization scheduler."""

from __future__ import annotations

import random
from typing import Callable, Sequence

from ..models import ScheduleMetrics, Task, VM, evaluate_schedule
from .baselines import fcfs

Assignment = list[int]


def _score(
    tasks: Sequence[Task],
    vms: Sequence[VM],
    candidate: Sequence[int],
    weights: tuple[float, float, float],
) -> ScheduleMetrics:
    return evaluate_schedule(tasks, vms, candidate, weights)


def _decode(position: Sequence[float], vm_count: int) -> Assignment:
    return [min(vm_count - 1, max(0, int(value * vm_count))) for value in position]


def _pso_search(
    tasks: Sequence[Task], vms: Sequence[VM], config, seed: int
) -> Assignment:
    rng = random.Random(seed)
    count, dimensions = config.population_size, len(tasks)
    positions = [[rng.random() for _ in range(dimensions)] for _ in range(count)]
    velocities = [[rng.uniform(-0.2, 0.2) for _ in range(dimensions)] for _ in range(count)]
    positions[0] = [(i + 0.5) / len(vms) for i in fcfs(tasks, vms)]
    personal_best = [p[:] for p in positions]
    fitness: Callable[[Sequence[float]], float] = (
        lambda p: _score(tasks, vms, _decode(p, len(vms)), config.weights).fitness
    )
    personal_scores = [fitness(p) for p in personal_best]
    global_best = personal_best[min(range(count), key=lambda i: personal_scores[i])][:]
    global_score = fitness(global_best)

    for _ in range(config.iterations):
        for particle in range(count):
            for dimension in range(dimensions):
                r1, r2 = rng.random(), rng.random()
                velocities[particle][dimension] = (
                    config.inertia * velocities[particle][dimension]
                    + config.cognitive * r1 * (personal_best[particle][dimension] - positions[particle][dimension])
                    + config.social * r2 * (global_best[dimension] - positions[particle][dimension])
                )
                positions[particle][dimension] = min(
                    0.999999, max(0.0, positions[particle][dimension] + velocities[particle][dimension])
                )

            current_score = fitness(positions[particle])
            if current_score < personal_scores[particle]:
                personal_best[particle] = positions[particle][:]
                personal_scores[particle] = current_score
                if current_score < global_score:
                    global_best, global_score = positions[particle][:], current_score

    return _decode(global_best, len(vms))


def particle_swarm(
    tasks: Sequence[Task], vms: Sequence[VM], config, seed: int = 0
) -> Assignment:
    return _pso_search(tasks, vms, config, seed)
