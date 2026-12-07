import numpy as np

from src.eda.binary_budget import budget_swap, project_binary


class PruningRepair:
    def __init__(self, problem):
        self.problem = problem
        self.saliency = np.empty(problem.dim)
        for bank in problem.layout.banks:
            order = np.argsort(problem.saliency[bank], kind="stable")
            ranks = np.empty(len(order))
            ranks[order] = np.linspace(0, 1, len(order))
            self.saliency[bank] = ranks

    @property
    def init_probs(self):
        return np.clip(self.saliency, 0.2, 0.8)

    def project(self, mask, priority):
        mask = self.problem.binary_mask(mask)
        return project_binary(mask, self.problem.layout, priority, self.problem.flops_cap)

    def random_repair(self, mask, rng):
        return self.project(mask, rng.random(self.problem.dim))

    def saliency_guided_repair(self, mask, rng):
        priority = 4.0 * self.saliency + rng.gumbel(size=self.problem.dim)
        return self.project(mask, priority)

    def swap(self, mask, rng):
        return budget_swap(mask, self.problem.layout, self.problem.flops_cap, rng)
