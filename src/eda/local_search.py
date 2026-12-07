from fractions import Fraction
from numbers import Integral, Real

import numpy as np


class FixedGenerationSwapMixin:
    """Reserve a generation slot for evaluating a feasible swap."""

    def __init__(self, *args, ls_top_k: int = 3,
                 ls_budget_fraction: float = 0.2,
                 ls_max_scans_per_generation: int = 3, neighborhood_fn=None, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(ls_top_k, bool) or not isinstance(ls_top_k, Integral) or ls_top_k < 0:
            raise ValueError("ls_top_k must be a non-negative integer")
        self.ls_top_k = int(ls_top_k)
        self.neighborhood_fn = neighborhood_fn
        if not callable(neighborhood_fn):
            raise ValueError("A feasible-swap generator is required")
        if (isinstance(ls_budget_fraction, bool) or not isinstance(ls_budget_fraction, Real)
                or not 0 <= ls_budget_fraction < 1):
            raise ValueError("ls_budget_fraction must be at least 0 and less than 1")
        if (isinstance(ls_max_scans_per_generation, bool)
                or not isinstance(ls_max_scans_per_generation, Integral)
                or ls_max_scans_per_generation < 1):
            raise ValueError("ls_max_scans_per_generation must be a positive integer")
        self.ls_budget_fraction = float(ls_budget_fraction)
        self.ls_max_scans_per_generation = int(ls_max_scans_per_generation)
        self._ls_fraction = Fraction(str(self.ls_budget_fraction))
        self._reset_local_search_budget()

    def _reset_local_search_budget(self):
        fraction = self._ls_fraction
        self.ls_budget_limit = self.max_evals * fraction.numerator // fraction.denominator
        self.ls_evals_used = 0
        self.ls_scans = 0
        self.ls_improving_flips = 0
        self.ls_generations = 0

    def local_search_usage(self):
        return {
            "budget_limit": self.ls_budget_limit,
            "evaluations_used": self.ls_evals_used,
            "population_evaluations": self.problem.eval_count - self.ls_evals_used,
            "scans": self.ls_scans,
            "improving_flips": self.ls_improving_flips,
            "generations": self.ls_generations,
        }

    def run(self):
        self._reset_local_search_budget()
        result = super().run()
        result["local_search"] = self.local_search_usage()
        return result

    def _scans_available(self):
        # Release allowance only as the EDA evaluates candidates. LS spending
        # never earns more allowance for itself; unspent allowance carries over.
        fraction = self._ls_fraction
        population_evals = self.problem.eval_count - self.ls_evals_used
        released = population_evals * fraction.numerator // (fraction.denominator - fraction.numerator)
        available = max(0, min(self.ls_budget_limit, released) - self.ls_evals_used)
        return min(self.ls_max_scans_per_generation, available, self.problem.remaining_evals)

    def _search_neighbors(self, elites, elite_fitness, scans_left):
        evaluations_before = self.ls_evals_used
        for index in range(min(self.ls_top_k, len(elites), scans_left)):
            neighbor = self.neighborhood_fn(elites[index], self.rng)
            if neighbor is None:
                continue
            fitness = self.problem.evaluate_single(neighbor)
            self.ls_evals_used += 1
            self.ls_scans += 1
            if fitness > elite_fitness[index]:
                self.ls_improving_flips += 1
                elite_fitness[index] = fitness
                elites[index] = neighbor
                if fitness > self.hook_best_fitness:
                    self.hook_best_fitness = fitness
                    self.hook_best_solution = neighbor.copy()
        self.ls_generations += int(self.ls_evals_used > evaluations_before)
        return elites

    def population_size_for_generation(self, available):
        self._reserved = min(self.ls_top_k, self.ls_max_scans_per_generation, available - 1)
        return available - self._reserved

    def sample_population(self, p, count):
        self._generation_probs = p
        return super().sample_population(p, count)

    def post_evaluation_hook(self, population, fitnesses, selected_individuals,
                             iteration, start_time):
        elites = selected_individuals.copy()
        scores = fitnesses[np.argsort(-fitnesses)[:len(elites)]]
        count_before = self.problem.eval_count
        self._search_neighbors(elites, scores, min(self._reserved, self._scans_available()))
        remaining = self._reserved - (self.problem.eval_count - count_before)
        if remaining == 0:
            return elites
        extra = self.sample_population(self._generation_probs, remaining)
        self.repair_population(extra)
        extra_scores = self.problem.evaluate_batch(extra)
        winner = int(np.argmax(extra_scores))
        if extra_scores[winner] > self.hook_best_fitness:
            self.hook_best_fitness = extra_scores[winner]
            self.hook_best_solution = extra[winner].copy()
        ranked = np.argsort(-np.concatenate((scores, extra_scores)))[:len(elites)]
        return np.concatenate((elites, extra))[ranked]
