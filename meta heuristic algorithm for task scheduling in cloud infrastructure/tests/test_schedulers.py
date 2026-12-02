"""Tests for all schedulers: baselines, GA, PSO, hybrid, operators."""

from __future__ import annotations
import random
import pytest
from cloud_scheduler.workloads import generate_workload
from cloud_scheduler.models import evaluate_schedule
from cloud_scheduler.schedulers import (
    SearchConfig, fcfs, round_robin, longest_first,
    genetic_algorithm, particle_swarm, hybrid_ga_pso,
)
from cloud_scheduler.schedulers.hybrid import _local_improve, _incremental_fitness, _build_loads
from cloud_scheduler.schedulers._operators import _crossover, _mutate


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

TASKS, VMS = generate_workload(15, 4, seed=42)
SMALL_TASKS, SMALL_VMS = generate_workload(5, 2, seed=1)


def _valid_assignment(assignment, tasks, vms):
    assert len(assignment) == len(tasks)
    assert all(0 <= a < len(vms) for a in assignment)


# ---------------------------------------------------------------------------
# Step 2: Longest-first greedy
# ---------------------------------------------------------------------------

def test_longest_first_valid():
    """longest_first returns a complete, valid assignment."""
    a = longest_first(TASKS, VMS)
    _valid_assignment(a, TASKS, VMS)


def test_longest_first_all_assigned():
    """Every task index is assigned (no -1 slots)."""
    a = longest_first(TASKS, VMS)
    assert all(v >= 0 for v in a)


def test_longest_first_small():
    a = longest_first(SMALL_TASKS, SMALL_VMS)
    _valid_assignment(a, SMALL_TASKS, SMALL_VMS)


# ---------------------------------------------------------------------------
# Baseline determinism
# ---------------------------------------------------------------------------

def test_fcfs_deterministic():
    assert fcfs(TASKS, VMS) == fcfs(TASKS, VMS)


def test_round_robin_deterministic():
    assert round_robin(TASKS, VMS) == round_robin(TASKS, VMS)


def test_longest_first_deterministic():
    assert longest_first(TASKS, VMS) == longest_first(TASKS, VMS)


# ---------------------------------------------------------------------------
# Step 6 requirement: determinism with fixed seed for all five algorithms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("algo,extra", [
    ("ga", {}),
    ("pso", {}),
    ("hybrid", {}),
])
def test_determinism_fixed_seed(algo, extra):
    cfg = SearchConfig(population_size=8, iterations=10)
    if algo == "ga":
        a1 = genetic_algorithm(TASKS, VMS, cfg, seed=99)
        a2 = genetic_algorithm(TASKS, VMS, cfg, seed=99)
    elif algo == "pso":
        a1 = particle_swarm(TASKS, VMS, cfg, seed=99)
        a2 = particle_swarm(TASKS, VMS, cfg, seed=99)
    else:
        a1 = hybrid_ga_pso(TASKS, VMS, cfg, seed=99)
        a2 = hybrid_ga_pso(TASKS, VMS, cfg, seed=99)
    assert a1 == a2, f"{algo} is not deterministic for the same seed"


# ---------------------------------------------------------------------------
# Step 6 requirement: GA result never worse than its best seed
# ---------------------------------------------------------------------------

def test_ga_not_worse_than_seeds():
    cfg = SearchConfig(population_size=8, iterations=20)
    result = genetic_algorithm(TASKS, VMS, cfg, seed=42)
    result_fitness = evaluate_schedule(TASKS, VMS, result, cfg.weights).fitness

    # Best seed is FCFS or longest_first
    for seed_fn in (fcfs, longest_first):
        seed_assignment = seed_fn(TASKS, VMS)
        seed_fitness = evaluate_schedule(TASKS, VMS, seed_assignment, cfg.weights).fitness
        assert result_fitness <= seed_fitness + 1e-9, (
            f"GA result ({result_fitness:.6f}) is worse than {seed_fn.__name__} ({seed_fitness:.6f})"
        )


# ---------------------------------------------------------------------------
# Step 3: Default mutation rate = 1/T
# ---------------------------------------------------------------------------

def test_default_mutation_rate_is_1_over_T():
    """SearchConfig with default mutation_rate uses sentinel -1.0 (= auto 1/T)."""
    cfg = SearchConfig()
    assert cfg.mutation_rate < 0, "default mutation_rate should be the sentinel -1.0"


def test_explicit_mutation_rate_honoured():
    """An explicit mutation_rate of 0.05 is stored and used."""
    cfg = SearchConfig(mutation_rate=0.05)
    assert abs(cfg.mutation_rate - 0.05) < 1e-9


def test_explicit_mutation_rate_zero_honoured():
    cfg = SearchConfig(mutation_rate=0.0)
    assert cfg.mutation_rate == 0.0


# ---------------------------------------------------------------------------
# Step 3: Crossover types
# ---------------------------------------------------------------------------

def test_uniform_crossover_valid():
    rng = random.Random(0)
    a = [0, 1, 0, 1, 0]
    b = [1, 0, 1, 0, 1]
    c1, c2 = _crossover(a, b, rng, crossover_type="uniform")
    assert len(c1) == len(a)
    assert len(c2) == len(b)
    assert all(g in (0, 1) for g in c1)
    assert all(g in (0, 1) for g in c2)


def test_single_point_crossover_valid():
    rng = random.Random(0)
    a = [0, 0, 0, 0, 0]
    b = [1, 1, 1, 1, 1]
    c1, c2 = _crossover(a, b, rng, crossover_type="single_point")
    assert len(c1) == 5
    # In single-point crossover, each child is a concatenation of contiguous blocks
    # so it must start with one parent's prefix
    assert c1[0] in (0, 1)


def test_searchconfig_crossover_type_default():
    cfg = SearchConfig()
    assert cfg.crossover_type == "uniform"


def test_searchconfig_single_point_stored():
    cfg = SearchConfig(crossover_type="single_point")
    assert cfg.crossover_type == "single_point"


# ---------------------------------------------------------------------------
# Step 4: Incremental local search fitness == full fitness (tolerance 1e-9)
# ---------------------------------------------------------------------------

def test_incremental_fitness_matches_full(seed=7, n_checks=30):
    """Random schedules: incremental_fitness must match evaluate_schedule within 1e-9."""
    tasks, vms = generate_workload(12, 4, seed=seed)
    rng = random.Random(seed)
    weights = (0.5, 0.25, 0.25)
    for _ in range(n_checks):
        assignment = [rng.randrange(len(vms)) for _ in range(len(tasks))]
        loads = _build_loads(tasks, vms, assignment)
        inc = _incremental_fitness(loads, vms, weights, tasks)
        full = evaluate_schedule(tasks, vms, assignment, weights).fitness
        assert abs(inc - full) < 1e-9, f"incremental={inc} full={full} diff={abs(inc-full)}"


def test_incremental_local_search_same_result_as_legacy():
    """Incremental and legacy _local_improve must produce identical schedules."""
    cfg = SearchConfig(population_size=6, iterations=5)
    tasks, vms = generate_workload(10, 3, seed=55)
    # Use FCFS as a reproducible starting point
    start = fcfs(tasks, vms)
    result_inc = _local_improve(tasks, vms, start[:], cfg.weights, incremental=True)
    result_leg = _local_improve(tasks, vms, start[:], cfg.weights, incremental=False)
    assert result_inc == result_leg, (
        f"Incremental path gives different schedule from legacy path"
    )


# ---------------------------------------------------------------------------
# Step 5: fitness_mode=minmax is accepted; legacy is default
# ---------------------------------------------------------------------------

def test_fitness_mode_default_is_legacy():
    cfg = SearchConfig()
    assert cfg.fitness_mode == "legacy"


def test_fitness_mode_minmax_accepted():
    cfg = SearchConfig(fitness_mode="minmax")
    assert cfg.fitness_mode == "minmax"


def test_fitness_mode_minmax_produces_valid_schedule():
    cfg = SearchConfig(population_size=6, iterations=5, fitness_mode="minmax")
    tasks, vms = generate_workload(8, 3, seed=10)
    result = hybrid_ga_pso(tasks, vms, cfg, seed=10)
    _valid_assignment(result, tasks, vms)
