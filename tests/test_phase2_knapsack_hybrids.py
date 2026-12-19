"""Pure-NumPy unit tests for Phase 2 Knapsack projection, collapse barrier, and DE/SA hybrids."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from src.eda.binary_budget import (
    _removal_savings,
    budget_swap,
    knapsack_project_binary,
    min_bank_counts,
)


class _FakeLayout:
    """Coupled quadratic FLOPs layout matching PruningLayout semantics for NumPy tests."""

    def __init__(self, bank_widths: list[int]):
        self.banks = []
        offset = 0
        for w in bank_widths:
            self.banks.append(np.arange(offset, offset + w))
            offset += w
        self.dim = offset
        self.widths = np.asarray(bank_widths, dtype=np.int64)
        self.bank_ids = np.repeat(np.arange(len(bank_widths)), bank_widths)
        # Couple adjacent banks plus a self-quadratic term on bank 1 and fixed linear terms.
        self._terms = [
            (0, -1, 120),
            (0, 1, 18),
            (1, 1, 25),
            (1, 2, 14),
            (2, -1, 95),
            (2, 3, 20),
            (3, -1, 150),
        ]
        self.left = np.array([t[0] for t in self._terms], dtype=np.int64)
        self.right = np.array([t[1] for t in self._terms], dtype=np.int64)
        self._flops = np.array([t[2] for t in self._terms], dtype=np.int64)

        self.fan_in = np.zeros((len(bank_widths), len(bank_widths)), dtype=np.int64)
        self.fixed_marginal = np.zeros(len(bank_widths), dtype=np.int64)
        for left, right, coef in self._terms:
            if left >= 0 and right >= 0:
                self.fan_in[left, right] += coef
                self.fan_in[right, left] += coef
            elif max(left, right) >= 0:
                self.fixed_marginal[max(left, right)] += coef
        self.fixed_marginal += self.fan_in.diagonal() // 2

    def counts(self, mask: np.ndarray) -> np.ndarray:
        return np.bincount(self.bank_ids[mask == 1], minlength=len(self.banks))

    def cost(self, counts: np.ndarray) -> int:
        widths = np.append(counts, 1)
        return int(self._flops @ (widths[self.left] * widths[self.right]))

    def addition_costs(self, counts: np.ndarray) -> np.ndarray:
        return self.fixed_marginal + self.fan_in @ counts


class _FakeProblem:
    def __init__(self, layout: _FakeLayout, values: np.ndarray, cap: int, max_evals: int = 80):
        self.layout = layout
        self.num_nodes = layout.dim
        self.dim = layout.dim
        self.flops_cap = cap
        self.max_evals = max_evals
        self.eval_count = 0
        self.values = values
        self.instance_name = "fake_knapsack"

    @property
    def remaining_evals(self) -> int:
        return max(0, self.max_evals - self.eval_count)

    @property
    def budget_exhausted(self) -> bool:
        return self.remaining_evals == 0

    def reset_eval_count(self) -> None:
        self.eval_count = 0

    def evaluate_batch(self, population: np.ndarray) -> np.ndarray:
        scores = np.full(len(population), -np.inf, dtype=np.float64)
        for i, mask in enumerate(population[: self.remaining_evals]):
            self.eval_count += 1
            counts = self.layout.counts(mask)
            assert np.all(counts >= 1)
            assert self.layout.cost(counts) <= self.flops_cap
            scores[i] = float(mask @ self.values)
        return scores

    def evaluate_single(self, x: np.ndarray) -> float:
        return float(self.evaluate_batch(np.expand_dims(x, axis=0))[0])


def test_removal_savings_exactness():
    layout = _FakeLayout([16, 12, 20, 10])
    counts = np.array([10, 7, 14, 6], dtype=np.int64)
    savings = _removal_savings(layout, counts)
    for b in range(len(counts)):
        reduced = counts.copy()
        reduced[b] -= 1
        assert savings[b] == layout.cost(counts) - layout.cost(reduced)


def test_knapsack_projection_enforces_cap_barrier_and_maximality():
    layout = _FakeLayout([24, 16, 32, 20])
    full_cost = layout.cost(layout.widths)
    cap = int(0.30 * full_cost)  # 70% FLOPs reduction regime
    barrier = min_bank_counts(layout, cap, min_ratio=0.10)
    assert layout.cost(barrier) <= cap
    assert np.all(barrier >= np.array([3, 2, 4, 2]))

    rng = np.random.default_rng(123)
    values = rng.uniform(0.1, 5.0, size=layout.dim)
    for density in (0.0, 0.05, 0.4, 0.9, 1.0):
        init = (rng.random(layout.dim) < density).astype(np.int32)
        proj = knapsack_project_binary(init, layout, values, cap, min_ratio=0.10)
        counts = layout.counts(proj)
        assert np.all(counts >= barrier)
        assert layout.cost(counts) <= cap
        # Verify maximal 0-1 packing: no single inactive unit can still fit
        add_costs = layout.addition_costs(counts)
        if np.any(counts < layout.widths):
            cheapest = add_costs[counts < layout.widths].min()
            assert layout.cost(counts) + cheapest > cap


def test_pbil_de_and_pbil_sa_hybrids_respect_budget_without_pandas(monkeypatch):
    # Provide lightweight stub for pandas if not installed in local test env
    if "pandas" not in sys.modules:
        fake_pd = types.ModuleType("pandas")
        fake_pd.DataFrame = lambda rows, columns=None: rows
        monkeypatch.setitem(sys.modules, "pandas", fake_pd)

    from src.eda.hybrids import PBIL_DE, PBIL_SA

    layout = _FakeLayout([20, 16, 20, 16])
    cap = int(0.35 * layout.cost(layout.widths))
    rng = np.random.default_rng(7)
    values = rng.uniform(0.2, 3.0, size=layout.dim)

    def repair_fn(mask, r):
        noisy = values * np.exp(0.2 * r.standard_normal(layout.dim))
        return knapsack_project_binary(mask, layout, noisy, cap, min_ratio=0.05)

    def swap_fn(mask, r):
        return budget_swap(mask, layout, cap, r)

    for cls, kwargs in (
        (PBIL_DE, {"de_fraction": 0.4, "de_F": 0.5, "de_CR": 0.7}),
        (PBIL_SA, {"sa_steps_per_generation": 4, "sa_t0": 1.0, "sa_cooling": 0.9, "neighborhood_fn": swap_fn}),
    ):
        problem = _FakeProblem(layout, values, cap, max_evals=80)
        opt = cls(
            problem,
            pop_size=16,
            selection_ratio=0.3,
            max_evals=80,
            seed=11,
            repair_fn=repair_fn,
            **kwargs,
        )
        res = opt.run()
        assert res["evaluations_used"] == 80
        assert np.isfinite(res["best_fitness"])
        best = res["best_solution"]
        assert layout.cost(layout.counts(best)) <= cap
        assert np.all(layout.counts(best) >= min_bank_counts(layout, cap, min_ratio=0.05))


def test_modified_python_modules_parse_cleanly():
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "src/eda/binary_budget.py",
        root / "src/eda/hybrids.py",
        root / "src/problems/pruning_repair.py",
        root / "src/problems/pruning_search.py",
        root / "revision_experiments/baselines.py",
        root / "revision_experiments/second_order_saliency.py",
        root / "revision_experiments/soft_penalty_problem.py",
        root / "revision_experiments/ablation_variants.py",
        root / "revision_experiments/stage1_search_and_masks.py",
        root / "revision_experiments/stage2_recover_and_eval.py",
        root / "revision_experiments/analyze_results.py",
        root / "tests/test_revision_pipeline.py",
    ]
    for path in targets:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
