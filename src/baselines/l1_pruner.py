import time

import numpy as np
import pandas as pd

from src.problems.pruning_repair import PruningRepair


class L1Pruner:
    """Rank units within each bank and apply a uniform retention ratio."""

    def __init__(self, problem, seed=42):
        self.problem = problem
        self.seed = seed

    def run(self):
        problem = self.problem
        problem.reset_eval_count()
        started = time.perf_counter()
        repair = PruningRepair(problem)
        layout = problem.layout
        orders = [bank[np.argsort(-problem.saliency[bank], kind="stable")] for bank in layout.banks]
        denominator = int(max(layout.widths))
        low, high = 0, denominator
        while low < high:
            mid = (low + high + 1) // 2
            counts = np.maximum(1, (layout.widths * mid) // denominator)
            if layout.cost(counts) <= problem.flops_cap:
                low = mid
            else:
                high = mid - 1
        mask = np.zeros(problem.dim, dtype=np.int32)
        for order in orders:
            mask[order[:max(1, len(order) * low // denominator)]] = 1
        mask = repair.project(mask, repair.saliency)
        fitness = problem.evaluate_single(mask)
        elapsed = time.perf_counter() - started
        history = pd.DataFrame([{
            "iteration": 1, "evaluations_used": problem.eval_count,
            "best_so_far_fitness": fitness, "elapsed_time_sec": elapsed,
        }])
        return {
            "algorithm": type(self).__name__, "instance": problem.instance_name,
            "seed": self.seed, "best_fitness": fitness, "best_solution": mask,
            "evaluations_used": problem.eval_count, "iterations": 1,
            "elapsed_time_sec": elapsed, "history": history,
        }
