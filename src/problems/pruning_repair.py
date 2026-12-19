import numpy as np

from src.eda.binary_budget import (
    budget_swap,
    knapsack_project_binary,
    min_bank_counts,
    project_binary,
)


class PruningRepair:
    def __init__(self, problem, saliency: np.ndarray | None = None, min_bank_ratio: float = 0.05):
        self.problem = problem
        raw_saliency = problem.saliency if saliency is None else np.asarray(saliency, dtype=np.float64)
        if raw_saliency.shape != (problem.dim,):
            raise ValueError(f"Expected saliency of shape ({problem.dim},), got {raw_saliency.shape}")
        self.raw_saliency = np.maximum(raw_saliency, 0.0)
        self.min_bank_ratio = float(min_bank_ratio)
        self.barrier = min_bank_counts(problem.layout, problem.flops_cap, min_ratio=self.min_bank_ratio)
        self.saliency = np.empty(problem.dim)
        for bank in problem.layout.banks:
            order = np.argsort(self.raw_saliency[bank], kind="stable")
            ranks = np.empty(len(order))
            ranks[order] = np.linspace(0, 1, len(order))
            self.saliency[bank] = ranks

    @property
    def init_probs(self):
        return np.clip(self.saliency, 0.2, 0.8)

    def project(self, mask, priority):
        mask = self.problem.binary_mask(mask)
        return project_binary(mask, self.problem.layout, priority, self.problem.flops_cap)

    def knapsack_project(self, mask, values):
        mask = self.problem.binary_mask(mask)
        return knapsack_project_binary(
            mask,
            self.problem.layout,
            values,
            self.problem.flops_cap,
            min_ratio=self.min_bank_ratio,
        )

    def random_repair(self, mask, rng):
        return self.project(mask, rng.random(self.problem.dim))

    def saliency_guided_repair(self, mask, rng):
        priority = 4.0 * self.saliency + rng.gumbel(size=self.problem.dim)
        return self.project(mask, priority)

    def knapsack_random_repair(self, mask, rng):
        # Uniform stochastic values projected via fractional 0-1 Knapsack + hard barrier
        return self.knapsack_project(mask, 1.0 + rng.random(self.problem.dim))

    def knapsack_saliency_repair(self, mask, rng):
        # Positive saliency values with Gumbel noise projected via fractional 0-1 Knapsack + hard barrier
        values = np.exp(np.clip(2.0 * self.saliency + 0.5 * rng.gumbel(size=self.problem.dim), -10.0, 10.0))
        return self.knapsack_project(mask, values)

    def swap(self, mask, rng):
        return budget_swap(mask, self.problem.layout, self.problem.flops_cap, rng)

    def barrier_swap(self, mask, rng):
        """Budget-feasible 1-for-1 swap respecting the hard layer-collapse barrier."""
        layout = self.problem.layout
        cap = self.problem.flops_cap
        banks = layout.bank_ids
        counts = layout.counts(mask)
        inactive = np.flatnonzero(mask == 0)
        if not inactive.size:
            return None
        inactive_banks = banks[inactive]
        active = np.flatnonzero(mask == 1)
        for bank in rng.permutation(np.flatnonzero(counts)):
            available = inactive_banks == bank
            if counts[bank] > int(self.barrier[bank]):
                reduced = counts.copy()
                reduced[bank] -= 1
                affordable = layout.addition_costs(reduced) <= cap - layout.cost(reduced)
                available |= affordable[inactive_banks]
            if available.any():
                removed = rng.choice(active[banks[active] == bank])
                added = rng.choice(inactive[available])
                out = mask.copy()
                out[removed], out[added] = 0, 1
                return out
        return None
