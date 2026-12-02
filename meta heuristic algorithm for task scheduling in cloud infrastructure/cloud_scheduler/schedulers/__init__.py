"""Schedulers sub-package: SearchConfig, baselines, GA, PSO, hybrid GA-PSO.

All public names from the original cloud_scheduler/schedulers.py are preserved
so that existing imports remain backward compatible:

    from cloud_scheduler.schedulers import SearchConfig
    from cloud_scheduler.schedulers import fcfs, round_robin, ...
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .baselines import fcfs, round_robin, longest_first
from .ga import genetic_algorithm
from .pso import particle_swarm
from .hybrid import hybrid_ga_pso, hybrid_ga_pso_pareto, _local_improve, _min_min
from ._operators import Assignment, _crossover, _mutate, _random_candidate, _tournament


_SENTINEL_MUTATION_RATE = -1.0  # signals "use 1/T default"


@dataclass(frozen=True)
class SearchConfig:
    """Configuration for all search-based schedulers.

    New fields (Step 3, 5) have defaults so all old call sites keep working:
      crossover_type : "uniform" (default) | "single_point"
      mutation_rate  : set to -1.0 (default) to auto-derive 1/T per gene;
                       any value in [0, 1] is used as-is.
      fitness_mode   : "legacy" (default) | "minmax"
    """
    population_size: int = 30
    iterations: int = 100
    crossover_rate: float = 0.8
    mutation_rate: float = _SENTINEL_MUTATION_RATE  # -1.0 → auto 1/T
    inertia: float = 0.7
    cognitive: float = 1.4
    social: float = 1.4
    hybrid_interval: int = 10
    weights: tuple[float, float, float] = (0.5, 0.25, 0.25)
    crossover_type: str = "uniform"       # Step 3
    fitness_mode: str = "legacy"          # Step 5

    def __post_init__(self) -> None:
        if self.population_size < 4 or self.iterations < 1:
            raise ValueError("population_size must be >= 4 and iterations must be >= 1")
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError("crossover_rate must be between 0 and 1")
        # mutation_rate: -1 is the sentinel, any explicit value must be [0,1]
        if self.mutation_rate != _SENTINEL_MUTATION_RATE and not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must be between 0 and 1 (or -1 for auto 1/T)")
        if self.hybrid_interval < 1:
            raise ValueError("hybrid_interval must be >= 1")
        if len(self.weights) != 3 or any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
            raise ValueError("weights must contain three non-negative values with a positive sum")
        if self.inertia < 0 or self.cognitive < 0 or self.social < 0:
            raise ValueError("PSO inertia and acceleration coefficients must be non-negative")
        if self.crossover_type not in ("uniform", "single_point"):
            raise ValueError("crossover_type must be 'uniform' or 'single_point'")
        if self.fitness_mode not in ("legacy", "minmax"):
            raise ValueError("fitness_mode must be 'legacy' or 'minmax'")


# Re-export _score for any internal code that might import it from schedulers
def _score(tasks, vms, candidate, weights):
    from ..models import evaluate_schedule
    return evaluate_schedule(tasks, vms, candidate, weights)


__all__ = [
    "SearchConfig",
    "Assignment",
    "fcfs",
    "round_robin",
    "longest_first",
    "genetic_algorithm",
    "particle_swarm",
    "hybrid_ga_pso",
    "hybrid_ga_pso_pareto",
    "_local_improve",
    "_min_min",
    "_crossover",
    "_mutate",
    "_random_candidate",
    "_tournament",
    "_score",
]
