import numpy as np

from src.eda.local_search import FixedGenerationSwapMixin
from src.eda.pbil import PBIL
from src.eda.umda import UMDA


class PBIL_Swap(FixedGenerationSwapMixin, PBIL):
    pass


class UMDA_Swap(FixedGenerationSwapMixin, UMDA):
    pass


class PBIL_DE(PBIL):
    """PBIL hybridized with Binary Differential Evolution (DE/rand/1/bin)."""

    def __init__(
        self,
        *args,
        de_fraction: float = 0.4,
        de_F: float = 0.5,
        de_CR: float = 0.7,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not 0.0 < de_fraction < 1.0:
            raise ValueError("de_fraction must be in (0, 1)")
        self.de_fraction = float(de_fraction)
        self.de_F = float(de_F)
        self.de_CR = float(de_CR)
        self._archive_pop: np.ndarray | None = None
        self._archive_fit: np.ndarray | None = None
        self._de_reserved = 0
        self.de_trials = 0
        self.de_improvements = 0

    def run(self):
        self._archive_pop = None
        self._archive_fit = None
        self._de_reserved = 0
        self.de_trials = 0
        self.de_improvements = 0
        result = super().run()
        result["de_hybrid"] = {
            "de_trials": self.de_trials,
            "de_improvements": self.de_improvements,
        }
        return result

    def population_size_for_generation(self, available: int) -> int:
        if self._archive_pop is None or len(self._archive_pop) < 4 or available < 4:
            self._de_reserved = 0
            return available
        self._de_reserved = min(
            max(1, int(round(self.de_fraction * available))),
            available - 2,
        )
        return available - self._de_reserved

    def _update_archive(self, population: np.ndarray, fitnesses: np.ndarray) -> None:
        if self._archive_pop is None:
            self._archive_pop = population.copy()
            self._archive_fit = fitnesses.copy()
            return
        merged_pop = np.concatenate((self._archive_pop, population), axis=0)
        merged_fit = np.concatenate((self._archive_fit, fitnesses), axis=0)
        keep = np.argsort(-merged_fit)[: self.pop_size]
        self._archive_pop = merged_pop[keep].copy()
        self._archive_fit = merged_fit[keep].copy()

    def post_evaluation_hook(
        self,
        population: np.ndarray,
        fitnesses: np.ndarray,
        selected_individuals: np.ndarray,
        iteration: int,
        start_time: float,
    ) -> np.ndarray:
        self._update_archive(population, fitnesses)
        m = min(self._de_reserved, self.problem.remaining_evals)
        if m <= 0 or self._archive_pop is None or len(self._archive_pop) < 4:
            return selected_individuals

        n_arch = len(self._archive_pop)
        dim = self.problem.num_nodes
        targets = self.rng.permutation(n_arch)
        if m > n_arch:
            targets = np.resize(targets, m)
        else:
            targets = targets[:m]

        trials = np.empty((m, dim), dtype=np.int32)
        for k, target_idx in enumerate(targets):
            pool = np.delete(np.arange(n_arch), int(target_idx))
            r1, r2, r3 = self.rng.choice(pool, size=3, replace=False)
            diff = self._archive_pop[r2] != self._archive_pop[r3]
            flip = diff & (self.rng.random(dim) < self.de_F)
            mutant = self._archive_pop[r1] ^ flip.astype(np.int32)

            cross = self.rng.random(dim) < self.de_CR
            cross[int(self.rng.integers(dim))] = True
            trials[k] = np.where(cross, mutant, self._archive_pop[int(target_idx)])

        self.repair_population(trials, 0)
        trial_fits = self.problem.evaluate_batch(trials)
        self.de_trials += len(trial_fits)

        for k, target_idx in enumerate(targets[: len(trial_fits)]):
            tf = float(trial_fits[k])
            t_idx = int(target_idx)
            if tf >= float(self._archive_fit[t_idx]):
                if tf > float(self._archive_fit[t_idx]):
                    self.de_improvements += 1
                self._archive_pop[t_idx] = trials[k].copy()
                self._archive_fit[t_idx] = tf
            if tf > self.hook_best_fitness:
                self.hook_best_fitness = tf
                self.hook_best_solution = trials[k].copy()

        combined_pop = np.concatenate((population, trials), axis=0)
        combined_fit = np.concatenate((fitnesses, trial_fits), axis=0)
        elites_idx = np.argsort(-combined_fit)[: len(selected_individuals)]
        return combined_pop[elites_idx]


class PBIL_SA(PBIL):
    """PBIL hybridized with Simulated Annealing (SA) elite refinement."""

    def __init__(
        self,
        *args,
        sa_steps_per_generation: int = 4,
        sa_t0: float = 1.0,
        sa_cooling: float = 0.90,
        sa_t_min: float = 1e-3,
        neighborhood_fn=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sa_steps_per_generation = int(sa_steps_per_generation)
        self.sa_t0 = float(sa_t0)
        self.sa_cooling = float(sa_cooling)
        self.sa_t_min = float(sa_t_min)
        self.neighborhood_fn = neighborhood_fn
        self._sa_temp = self.sa_t0
        self._sa_reserved = 0
        self.sa_steps = 0
        self.sa_accepts = 0
        self.sa_improvements = 0

    def run(self):
        self._sa_temp = self.sa_t0
        self._sa_reserved = 0
        self.sa_steps = 0
        self.sa_accepts = 0
        self.sa_improvements = 0
        result = super().run()
        result["sa_hybrid"] = {
            "sa_steps": self.sa_steps,
            "sa_accepts": self.sa_accepts,
            "sa_improvements": self.sa_improvements,
        }
        return result

    def population_size_for_generation(self, available: int) -> int:
        if available < 4 or self.sa_steps_per_generation <= 0:
            self._sa_reserved = 0
            return available
        self._sa_reserved = min(self.sa_steps_per_generation, available - 2)
        return available - self._sa_reserved

    def _propose_neighbor(self, mask: np.ndarray) -> np.ndarray | None:
        if callable(self.neighborhood_fn):
            cand = self.neighborhood_fn(mask, self.rng)
            if cand is not None:
                return cand
        if self.repair_fn is not None:
            perturbed = mask.copy()
            flips = self.rng.choice(len(perturbed), size=min(4, len(perturbed)), replace=False)
            perturbed[flips] ^= 1
            return self.repair_fn(perturbed, self.rng)
        return None

    def post_evaluation_hook(
        self,
        population: np.ndarray,
        fitnesses: np.ndarray,
        selected_individuals: np.ndarray,
        iteration: int,
        start_time: float,
    ) -> np.ndarray:
        steps = min(self._sa_reserved, self.problem.remaining_evals)
        if steps <= 0:
            return selected_individuals

        best_idx = int(np.argmax(fitnesses))
        curr = population[best_idx].copy()
        curr_fit = float(fitnesses[best_idx])
        if self.hook_best_solution is not None and self.hook_best_fitness > curr_fit:
            curr = self.hook_best_solution.copy()
            curr_fit = float(self.hook_best_fitness)

        sa_pool = []
        sa_fits = []
        for _ in range(steps):
            if self.problem.remaining_evals <= 0:
                break
            cand = self._propose_neighbor(curr)
            if cand is None:
                continue
            cand_fit = float(self.problem.evaluate_single(cand))
            if not np.isfinite(cand_fit):
                continue
            self.sa_steps += 1
            delta = cand_fit - curr_fit
            accept = delta >= 0.0
            if not accept:
                prob = float(np.exp(np.clip(delta / max(self._sa_temp, self.sa_t_min), -50.0, 0.0)))
                accept = bool(self.rng.random() < prob)
            if accept:
                self.sa_accepts += 1
                curr = cand.copy()
                curr_fit = cand_fit
                sa_pool.append(curr)
                sa_fits.append(curr_fit)
            if cand_fit > self.hook_best_fitness:
                self.sa_improvements += 1
                self.hook_best_fitness = cand_fit
                self.hook_best_solution = cand.copy()

        self._sa_temp = max(self.sa_t_min, self._sa_temp * self.sa_cooling)
        if not sa_pool:
            return selected_individuals

        elite_scores = fitnesses[np.argsort(-fitnesses)[: len(selected_individuals)]]
        comb_pop = np.concatenate((selected_individuals, np.asarray(sa_pool, dtype=np.int32)), axis=0)
        comb_fit = np.concatenate((elite_scores, np.asarray(sa_fits, dtype=np.float64)), axis=0)
        top_idx = np.argsort(-comb_fit)[: len(selected_individuals)]
        return comb_pop[top_idx]
