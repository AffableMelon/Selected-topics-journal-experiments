"""
Univariate Marginal Distribution Algorithm (UMDA)

UMDA is a univariate EDA that assumes independence between decision variables:
P(x) = prod_{i=1}^n P(x_i).

In each generation:
1. Select top M elite individuals via truncation selection.
2. Estimate marginal probabilities:
   p_{t+1}(x_i = 1) = (1 / M) * sum_{k=1}^M x_i^(k)
3. Apply boundary / Laplace clamping to [1/n, 1 - 1/n] to prevent premature convergence.
"""

from typing import Optional
import numpy as np

from src.eda.base_eda import BaseEDA


class UMDA(BaseEDA):
    """
    Univariate Marginal Distribution Algorithm (UMDA) with boundary clamping.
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

    def update_distribution(
        self,
        selected_individuals: np.ndarray,
        current_p: np.ndarray,
        iteration: int,
    ) -> np.ndarray:
        """
        Updates the marginal probability vector as the mean of the selected population:
        p_{t+1}(x_i = 1) = (1 / M) * sum_{k=1}^M x_i^(k)
        followed by Laplace boundary clamping to [1/n, 1 - 1/n].
        """
        # Selected individuals shape: (M, n)
        # Compute column-wise mean
        new_p = np.mean(selected_individuals, axis=0)

        # Apply boundary clamping
        clamped_p = self.apply_boundary_clamping(new_p)
        return clamped_p
