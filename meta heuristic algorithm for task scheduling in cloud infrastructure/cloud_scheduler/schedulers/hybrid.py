"""Hybrid GA-PSO scheduler with discrete categorical PSO, stagnation-triggered GA,
incremental local search (Step 4), and Pareto front generation."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from statistics import pstdev
from typing import Sequence

from ..models import Task, VM, ScheduleMetrics, evaluate_schedule
from ._operators import Assignment, _crossover, _mutate, _random_candidate
from .baselines import fcfs, longest_first, round_robin


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _score(
    tasks: Sequence[Task],
    vms: Sequence[VM],
    candidate: Sequence[int],
    weights: tuple[float, float, float],
) -> ScheduleMetrics:
    return evaluate_schedule(tasks, vms, candidate, weights)


def _min_min(tasks: Sequence[Task], vms: Sequence[VM]) -> Assignment:
    """Construct a heterogeneous-workload seed using the classic Min-Min rule."""
    loads = [0.0] * len(vms)
    assignment = [-1] * len(tasks)
    remaining = set(range(len(tasks)))
    while remaining:
        best_task = -1
        best_vm = -1
        best_finish = float("inf")
        for task_index in remaining:
            task = tasks[task_index]
            for vm_index, vm in enumerate(vms):
                finish = loads[vm_index] + task.length_mi / vm.mips
                if finish < best_finish:
                    best_task, best_vm, best_finish = task_index, vm_index, finish
        assignment[best_task] = best_vm
        loads[best_vm] = best_finish
        remaining.remove(best_task)
    return assignment


def _categorical_sample(logits: Sequence[float], rng: random.Random, temperature: float = 1.0) -> int:
    """Sample a VM category from numerically stable softmax probabilities."""
    peak = max(logits)
    weights = [math.exp(max(-60.0, (value - peak) / temperature)) for value in logits]
    return rng.choices(range(len(weights)), weights=weights, k=1)[0]


# ---------------------------------------------------------------------------
# Step 4: Incremental local search
# ---------------------------------------------------------------------------

def _build_loads(tasks: Sequence[Task], vms: Sequence[VM], candidate: Sequence[int]) -> list[float]:
    loads = [0.0] * len(vms)
    for task_i, vm_j in enumerate(candidate):
        loads[vm_j] += tasks[task_i].length_mi / vms[vm_j].mips
    return loads


def _incremental_fitness(
    loads: list[float],
    vms: Sequence[VM],
    weights: tuple[float, float, float],
    tasks: Sequence[Task],
) -> float:
    """Compute fitness from pre-built loads list; O(V) instead of O(T).

    Uses the energy identity:
      E = sum_j (P_max_j - P_idle_j) * C_j + M * sum_j P_idle_j
    which avoids a full O(T) re-scan.
    """
    makespan = max(loads)
    n = len(loads)
    imbalance = pstdev(loads) if n > 1 else 0.0

    # Energy via identity: E_j = P_max_j * C_j + P_idle_j * (M - C_j)
    # summed: E = sum_j[(P_max_j - P_idle_j)*C_j] + M * sum_j P_idle_j
    sum_idle = sum(vm.idle_power_w for vm in vms)
    energy = sum((vm.max_power_w - vm.idle_power_w) * c for vm, c in zip(vms, loads)) + makespan * sum_idle

    min_mips = min(vm.mips for vm in vms)
    serial_bound = sum(t.length_mi / min_mips for t in tasks)
    energy_bound = sum(vm.max_power_w * serial_bound for vm in vms)

    weight_total = sum(weights)
    m_n = makespan / serial_bound
    s_n = imbalance / serial_bound
    e_n = energy / energy_bound if energy_bound else 0.0
    return (weights[0] * m_n + weights[1] * s_n + weights[2] * e_n) / weight_total


def _local_improve(
    tasks: Sequence[Task],
    vms: Sequence[VM],
    candidate: Assignment,
    weights: tuple[float, float, float],
    incremental: bool = True,
) -> Assignment:
    """Apply deterministic best-improvement VM moves until a full pass stalls.

    When incremental=True (default), uses O(V) incremental fitness evaluation
    instead of a full O(T) evaluate_schedule call.  The old path (incremental=False)
    is kept as a fallback and produces identical results.
    """
    best = candidate[:]

    if not incremental:
        # Legacy path: full evaluate_schedule every trial move
        best_score = _score(tasks, vms, best, weights).fitness
        improved = True
        while improved:
            improved = False
            for task_index in range(len(tasks)):
                original_vm = best[task_index]
                task_best_vm = original_vm
                task_best_score = best_score
                for vm_index in range(len(vms)):
                    if vm_index == original_vm:
                        continue
                    trial = best[:]
                    trial[task_index] = vm_index
                    trial_score = _score(tasks, vms, trial, weights).fitness
                    if trial_score + 1e-12 < task_best_score:
                        task_best_vm, task_best_score = vm_index, trial_score
                if task_best_vm != original_vm:
                    best[task_index] = task_best_vm
                    best_score = task_best_score
                    improved = True
        return best

    # Incremental path: maintain loads list, update only C_a and C_b on each trial
    loads = _build_loads(tasks, vms, best)
    best_score = _incremental_fitness(loads, vms, weights, tasks)

    improved = True
    while improved:
        improved = False
        for task_index in range(len(tasks)):
            vm_a = best[task_index]
            exec_time = tasks[task_index].length_mi / vms[vm_a].mips
            task_best_vm = vm_a
            task_best_score = best_score

            for vm_b in range(len(vms)):
                if vm_b == vm_a:
                    continue
                # Temporarily update loads
                exec_b = tasks[task_index].length_mi / vms[vm_b].mips
                loads[vm_a] -= exec_time
                loads[vm_b] += exec_b
                trial_score = _incremental_fitness(loads, vms, weights, tasks)
                # Restore
                loads[vm_a] += exec_time
                loads[vm_b] -= exec_b

                if trial_score + 1e-12 < task_best_score:
                    task_best_vm = vm_b
                    task_best_score = trial_score

            if task_best_vm != vm_a:
                exec_b2 = tasks[task_index].length_mi / vms[task_best_vm].mips
                loads[vm_a] -= exec_time
                loads[task_best_vm] += exec_b2
                best[task_index] = task_best_vm
                best_score = task_best_score
                improved = True

    return best


# ---------------------------------------------------------------------------
# Step 5: Min-max fitness mode
# ---------------------------------------------------------------------------

def _minmax_fitness(
    tasks: Sequence[Task],
    vms: Sequence[VM],
    candidate: Sequence[int],
    weights: tuple[float, float, float],
    anchors: list[tuple[float, float, float]],
) -> float:
    """Fitness using min-max normalisation across anchor schedules."""
    m = evaluate_schedule(tasks, vms, candidate, weights)
    objs = (m.makespan_seconds, m.load_imbalance_seconds, m.energy_proxy_joules)

    result = 0.0
    weight_total = sum(weights)
    for k, (w, f_k) in enumerate(zip(weights, objs)):
        bests = [a[k] for a in anchors]
        worsts = [a[k] for a in anchors]
        best_k = min(bests)
        worst_k = max(worsts)
        f_norm = (f_k - best_k) / (worst_k - best_k + 1e-12)
        result += w * f_norm
    return result / weight_total


def _build_anchors(
    tasks: Sequence[Task], vms: Sequence[VM], weights: tuple[float, float, float]
) -> list[tuple[float, float, float]]:
    """Build cheap anchor schedules: greedy + 3 single-objective hill-climbs."""
    seed_sched = fcfs(tasks, vms)
    anchor_schedules = [seed_sched]
    for single_weights in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]:
        improved = _local_improve(tasks, vms, seed_sched[:], single_weights, incremental=True)
        anchor_schedules.append(improved)

    result = []
    for sched in anchor_schedules:
        m = evaluate_schedule(tasks, vms, sched, weights)
        result.append((m.makespan_seconds, m.load_imbalance_seconds, m.energy_proxy_joules))
    return result


# ---------------------------------------------------------------------------
# Core hybrid search
# ---------------------------------------------------------------------------

def _hybrid_discrete_search(
    tasks: Sequence[Task], vms: Sequence[VM], config, seed: int
) -> Assignment:
    """Discrete categorical PSO with stagnation-triggered GA and local refinement."""
    rng = random.Random(seed)
    particle_count, task_count, vm_count = config.population_size, len(tasks), len(vms)

    effective_mutation_rate = (
        1.0 / task_count if config.mutation_rate < 0 else config.mutation_rate
    )

    # Build anchors once if minmax mode
    anchors: list[tuple[float, float, float]] | None = None
    if config.fitness_mode == "minmax":
        anchors = _build_anchors(tasks, vms, config.weights)

    def score(candidate: Sequence[int]) -> float:
        if anchors is not None:
            return _minmax_fitness(tasks, vms, candidate, config.weights, anchors)
        return _score(tasks, vms, candidate, config.weights).fitness

    positions = [_random_candidate(task_count, vm_count, rng) for _ in range(particle_count)]
    # Seeds: FCFS, Min-Min, Round Robin, Longest-First (slot 3 if available)
    seed_schedules = [
        fcfs(tasks, vms),
        _min_min(tasks, vms),
        round_robin(tasks, vms),
        longest_first(tasks, vms),
    ]
    for index, assignment in enumerate(seed_schedules[:particle_count]):
        positions[index] = assignment[:]

    velocities = [[[0.0] * vm_count for _ in range(task_count)] for _ in range(particle_count)]
    personal_best = [position[:] for position in positions]
    personal_scores = [score(position) for position in positions]
    global_index = min(range(particle_count), key=lambda i: personal_scores[i])
    global_best = personal_best[global_index][:]
    global_score = personal_scores[global_index]
    stale_iterations = 0

    for _ in range(config.iterations):
        improved_global = False
        for particle in range(particle_count):
            current = positions[particle]
            for task_index in range(task_count):
                current_vm = current[task_index]
                personal_vm = personal_best[particle][task_index]
                global_vm = global_best[task_index]
                logits = velocities[particle][task_index]
                for vm_index in range(vm_count):
                    current_bit = 1.0 if vm_index == current_vm else 0.0
                    personal_bit = 1.0 if vm_index == personal_vm else 0.0
                    global_bit = 1.0 if vm_index == global_vm else 0.0
                    logits[vm_index] = max(-6.0, min(6.0,
                        config.inertia * logits[vm_index]
                        + config.cognitive * rng.random() * (personal_bit - current_bit)
                        + config.social * rng.random() * (global_bit - current_bit)
                        + 2.0 * current_bit
                    ))
                current[task_index] = _categorical_sample(logits, rng)

            current_score = score(current)
            if current_score < personal_scores[particle]:
                personal_best[particle] = current[:]
                personal_scores[particle] = current_score
                if current_score < global_score:
                    global_best, global_score = current[:], current_score
                    improved_global = True

        stale_iterations = 0 if improved_global else stale_iterations + 1

        if stale_iterations >= config.hybrid_interval:
            ranked = sorted(range(particle_count), key=lambda i: score(positions[i]))
            parent_pool = ranked[:max(2, particle_count // 3)]
            children: list[Assignment] = []
            child_target = max(2, particle_count // 3)
            while len(children) < child_target:
                parent1 = positions[rng.choice(parent_pool)]
                parent2 = positions[rng.choice(parent_pool)]
                if rng.random() < config.crossover_rate:
                    child, _ = _crossover(parent1, parent2, rng, config.crossover_type)
                else:
                    child = parent1[:]
                _mutate(child, vm_count, effective_mutation_rate, rng)
                children.append(child)

            worst_first = sorted(range(particle_count), key=lambda i: score(positions[i]), reverse=True)
            for particle, child in zip(worst_first, children):
                child_score = score(child)
                if child_score < score(positions[particle]):
                    positions[particle] = child
                    if child_score < personal_scores[particle]:
                        personal_best[particle] = child[:]
                        personal_scores[particle] = child_score
                    if child_score < global_score:
                        global_best, global_score = child[:], child_score
            stale_iterations = 0

    refined = _local_improve(tasks, vms, global_best, config.weights, incremental=True)
    return refined


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def hybrid_ga_pso(
    tasks: Sequence[Task], vms: Sequence[VM], config, seed: int = 0
) -> Assignment:
    return _hybrid_discrete_search(tasks, vms, config, seed)


def hybrid_ga_pso_pareto(
    tasks: Sequence[Task], vms: Sequence[VM], config, seed: int = 0
) -> list[Assignment]:
    """Return a non-dominated set found by hybrid searches with diverse objectives."""
    objective_weights = dict.fromkeys((
        config.weights,
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ))
    candidates: dict[tuple[int, ...], tuple[Assignment, tuple[float, float, float]]] = {}

    for run_index, weights in enumerate(objective_weights):
        run_config = replace(config, weights=weights)
        assignment = _hybrid_discrete_search(tasks, vms, run_config, seed + run_index)
        metrics = evaluate_schedule(tasks, vms, assignment, weights)
        objectives = (
            metrics.makespan_seconds,
            metrics.load_imbalance_seconds,
            metrics.energy_proxy_joules,
        )
        candidates[tuple(assignment)] = assignment, objectives

    pareto_front: list[tuple[Assignment, tuple[float, float, float]]] = []
    for candidate, objectives in candidates.values():
        dominated = any(
            all(other <= value for other, value in zip(other_objectives, objectives))
            and any(other < value for other, value in zip(other_objectives, objectives))
            for _, other_objectives in candidates.values()
        )
        if not dominated:
            pareto_front.append((candidate, objectives))

    return [assignment for assignment, _ in pareto_front]
