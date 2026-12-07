"""
Population-Based Incremental Learning (PBIL)
File: src/eda/pbil.py

PBIL combines competitive learning with genetic representations.
It maintains a persistent central probability vector p_t and performs
incremental exponential updates:
    p_{t+1} = (1 - alpha) * p_t + alpha * x_mean

Includes:
- Configurable learning rate alpha (default: 0.15)
- Exploratory probability mutation (mutation_prob, mutation_shift)
- Boundary clamping to [1/n, 1 - 1/n]
"""

from typing import Optional
import numpy as np

from src.eda.base_eda import BaseEDA


class PBIL(BaseEDA):
    """
    Population-Based Incremental Learning (PBIL) algorithm for structural masks.
    """

    def __init__(
        self,
        problem,
        pop_size: int = 100,
        selection_ratio: float = 0.3,
        learning_rate: float = 0.15,
        mutation_prob: float = 0.02,
        mutation_shift: float = 0.05,
        max_evals: Optional[int] = None,
        seed: int = 42,
        log_filepath: Optional[str] = None,
        elitism: bool = True,
        repair_fn=None,
        init_probs: Optional[np.ndarray] = None,
    ):
        """
        Initialize the PBIL optimizer.

        Args:
            problem: Structural mask problem.
            pop_size: Number of candidate solutions sampled per generation (N).
            selection_ratio: Truncation selection ratio tau (top M = round(tau * N) elites).
            learning_rate: Step size alpha in (0, 1] weighting elite sample mean vs. memory.
            mutation_prob: Probability of mutating an individual gene's probability.
            mutation_shift: Magnitude of shift applied during probability mutation.
            max_evals: Strict upper limit of allowed objective function evaluations.
            seed: Pseudorandom generator seed for reproducibility (PCG64).
            log_filepath: Optional CSV path to save per-iteration run history.
        """
        super().__init__(
            problem=problem,
            pop_size=pop_size,
            selection_ratio=selection_ratio,
            max_evals=max_evals,
            seed=seed,
            log_filepath=log_filepath,
            elitism=elitism,
            repair_fn=repair_fn,
            init_probs=init_probs,
        )
        self.learning_rate = learning_rate
        self.mutation_prob = mutation_prob
        self.mutation_shift = mutation_shift

    def update_distribution(
        self,
        selected_individuals: np.ndarray,
        current_p: np.ndarray,
        iteration: int,
    ) -> np.ndarray:
        """Update the probabilities from the selected elite masks."""
        x_mean = np.mean(selected_individuals, axis=0)

        # Incremental smooth update
        new_p = (1.0 - self.learning_rate) * current_p + self.learning_rate * x_mean

        # Exploratory probability mutation
        if self.mutation_prob > 0:
            mutate_mask = (
                self.rng.random(size=self.problem.num_nodes) < self.mutation_prob
            )
            if np.any(mutate_mask):
                mut_targets = self.rng.integers(
                    0, 2, size=self.problem.num_nodes
                ).astype(np.float64)
                new_p[mutate_mask] = (
                    new_p[mutate_mask] * (1.0 - self.mutation_shift)
                    + mut_targets[mutate_mask] * self.mutation_shift
                )

        # Boundary clamping
        clamped_p = self.apply_boundary_clamping(new_p)
        return clamped_p
