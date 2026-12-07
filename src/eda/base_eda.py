"""
Shared Base Class for Estimation of Distribution Algorithms (EDA)
Shared Base Class: Enforces evaluation budget, reproducibility seeding, and per-iteration CSV logging

Manages:
- Population sizing (N) and truncation selection cutoff (M = round(tau * N))
- Unified evaluation budget tracking via the mask evaluator
- Random state management via np.random.Generator (PCG64)
- Consistent per-iteration CSV logging with columns:
  [iteration, evaluations_used, best_so_far_fitness, elapsed_time_sec]
"""

import os
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd



class BaseEDA(ABC):
    """
    Abstract Base Class for Estimation of Distribution Algorithms (EDA).
    """

    def __init__(
        self,
        problem,
        pop_size: int = 100,
        selection_ratio: float = 0.3,
        max_evals: Optional[int] = None,
        seed: int = 42,
        log_filepath: Optional[str] = None,
        elitism: bool = True,
        repair_fn=None,
        init_probs: Optional[np.ndarray] = None,
    ):
        """Initialize Variables"""

        self.problem = problem
        self.pop_size = pop_size
        self.selection_ratio = selection_ratio
        self.max_evals = max_evals if max_evals is not None else problem.max_evals
        self.problem.max_evals = self.max_evals
        self.seed = seed
        self.log_filepath = log_filepath
        self.elitism = elitism
        self.repair_fn = repair_fn
        self.init_probs = None if init_probs is None else np.array(init_probs, dtype=float, copy=True)
        if self.init_probs is not None and (
            self.init_probs.shape != (problem.num_nodes,)
            or not np.all((0 <= self.init_probs) & (self.init_probs <= 1))
        ):
            raise ValueError("init_probs must contain one probability in [0, 1] per variable")

        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.history: List[Dict[str, Any]] = []

        self.hook_best_fitness = -np.inf
        self.hook_best_solution: Optional[np.ndarray] = None

    def initialize_distribution(self) -> np.ndarray:
        if self.init_probs is not None:
            return self.init_probs.copy()
        return np.full(self.problem.num_nodes, 0.5, dtype=np.float64)

    def sample_population(self, p: np.ndarray, count: int) -> np.ndarray:
        random_matrix = self.rng.random(size=(count, self.problem.num_nodes))
        population = (random_matrix < p).astype(np.int32)
        return population

    def population_size_for_generation(self, available: int) -> int:
        return available

    def repair_population(self, population, first=0):
        if self.repair_fn is not None:
            for row in range(first, len(population)):
                population[row] = self.repair_fn(population[row], self.rng)

    def apply_boundary_clamping(self, p: np.ndarray) -> np.ndarray:
        """
        Applies boundary clamping to [1/n, 1 - 1/n] to prevent
        premature probabilistic collapse to 0.0 or 1.0.
        """
        n = max(
            # A single-unit search has a degenerate interval.
            2,
            self.problem.num_nodes,
        )
        lower = 1.0 / n
        upper = 1.0 - lower
        return np.clip(p, lower, upper)

    @abstractmethod
    def update_distribution(
        self,
        selected_individuals: np.ndarray,
        current_p: np.ndarray,
        iteration: int,
    ) -> np.ndarray:
        """
        Subclass-specific probability model update M(t+1).
        Must return the updated probability vector.
        """
        pass

    def post_evaluation_hook(
        self,
        population: np.ndarray,
        fitnesses: np.ndarray,
        selected_individuals: np.ndarray,
        iteration: int,
        start_time: float,
    ) -> np.ndarray:
        """
        Optional hook for conditional algorithms
        polish selected elites.
        """
        return selected_individuals

    def run(self) -> Dict[str, Any]:
        """
        Executes the EDA optimization loop until max_evals is strictly reached.
        """
        self.problem.reset_eval_count()
        self.history = []
        self.hook_best_fitness = -np.inf
        self.hook_best_solution = None
        start_time = time.perf_counter()

        p = self.initialize_distribution()
        best_so_far_fitness = -np.inf
        best_so_far_solution: Optional[np.ndarray] = None
        iteration = 0

        while not self.problem.budget_exhausted:
            iteration += 1
            remaining = self.problem.remaining_evals
            current_batch_size = self.population_size_for_generation(min(self.pop_size, remaining))
            if current_batch_size <= 0:
                break

            # 1. Sample candidate population
            population = self.sample_population(p, current_batch_size)
            self.repair_population(population, int(self.elitism and best_so_far_solution is not None))
            if self.elitism and best_so_far_solution is not None:
                population[0] = best_so_far_solution

            # 2. Vectorized evaluation
            fitnesses = self.problem.evaluate_batch(population)

            # 3. Update global best
            gen_best_idx = int(np.argmax(fitnesses))
            gen_best_fit = fitnesses[gen_best_idx]
            if gen_best_fit > best_so_far_fitness:
                best_so_far_fitness = gen_best_fit
                best_so_far_solution = population[gen_best_idx].copy()

            # 4. Truncation Selection
            # Select top M individuals
            M = max(1, int(round(self.selection_ratio * current_batch_size)))
            ranked_indices = np.argsort(-fitnesses)  # descending order
            selected_indices = ranked_indices[:M]
            selected_individuals = population[selected_indices]

            # 5. Hybrid Hook (e.g., local search polish)
            selected_individuals = self.post_evaluation_hook(
                population=population,
                fitnesses=fitnesses,
                selected_individuals=selected_individuals,
                iteration=iteration,
                start_time=start_time,
            )

            # Check if hook improved best-so-far
            if self.hook_best_fitness > best_so_far_fitness:
                best_so_far_fitness = self.hook_best_fitness
                best_so_far_solution = self.hook_best_solution.copy()

            # 6. Update probability distribution M(t+1)
            p = self.update_distribution(selected_individuals, p, iteration)

            # 7. Log per-iteration state
            elapsed = time.perf_counter() - start_time
            self.history.append(
                {
                    "iteration": iteration,
                    "evaluations_used": self.problem.eval_count,
                    "best_so_far_fitness": best_so_far_fitness,
                    "elapsed_time_sec": elapsed,
                }
            )

        total_elapsed = time.perf_counter() - start_time

        # Save per-run CSV log
        if self.log_filepath:
            os.makedirs(
                os.path.dirname(os.path.abspath(self.log_filepath)), exist_ok=True
            )
            df_history = pd.DataFrame(self.history)
            df_history.to_csv(self.log_filepath, index=False)

        return {
            "algorithm": self.__class__.__name__,
            "instance": self.problem.instance_name,
            "seed": self.seed,
            "best_fitness": best_so_far_fitness,
            "best_solution": best_so_far_solution,
            "evaluations_used": self.problem.eval_count,
            "iterations": iteration,
            "elapsed_time_sec": total_elapsed,
            "history": pd.DataFrame(self.history),
        }
