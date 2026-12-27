"""Registry and factory for Experiment A methods and Experiment B ablation variants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from revision_experiments.baselines import (
    FPGMPruner,
    LAMPPruner,
    RandomLayerPruner,
    TaylorDepGraphPruner,
)
from src.eda.hybrids import PBIL_DE, PBIL_SA, PBIL_Swap
from src.eda.pbil import PBIL
from src.problems.pruning_repair import PruningRepair


EXP_A_METHODS = (
    "sg_pbil_ls",
    "random_pruning",
    "fpgm",
    "taylor_depgraph",
    "lamp",
)

EXP_B_METHODS = (
    "ablation_a_standard_pbil",
    "ablation_b_pbil_hard_repair",
    "ablation_c_saliency_pbil_soft",
    "ablation_d_full_sg_pbil_ls",
)

EXP_C_METHODS = (
    "pbil_de",
    "pbil_sa",
)

ALL_METHODS = EXP_A_METHODS + EXP_B_METHODS + EXP_C_METHODS


@dataclass(frozen=True)
class MethodSpec:
    name: str
    label: str
    kind: str  # "eda" or "baseline"
    enforce_hard_cap: bool = True
    saliency_prior: bool = False
    hard_repair: bool = True
    guided_repair: bool = True
    hybrid: str = "none"  # "none", "swap", "de", "sa"
    deterministic_mask: bool = False
    two_sided_penalty: bool = False
    budget_centered_prior: bool = False


METHOD_SPECS: dict[str, MethodSpec] = {
    "sg_pbil_ls": MethodSpec(
        name="sg_pbil_ls",
        label="SG-PBIL-LS",
        kind="eda",
        enforce_hard_cap=True,
        saliency_prior=True,
        hard_repair=True,
        guided_repair=True,
        hybrid="swap",
    ),
    "random_pruning": MethodSpec(
        name="random_pruning",
        label="Random Layer Pruning",
        kind="baseline",
        enforce_hard_cap=True,
        deterministic_mask=False,
    ),
    "fpgm": MethodSpec(
        name="fpgm",
        label="FPGM",
        kind="baseline",
        enforce_hard_cap=True,
        deterministic_mask=True,
    ),
    "taylor_depgraph": MethodSpec(
        name="taylor_depgraph",
        label="Taylor / DepGraph",
        kind="baseline",
        enforce_hard_cap=True,
        deterministic_mask=True,
    ),
    "lamp": MethodSpec(
        name="lamp",
        label="LAMP",
        kind="baseline",
        enforce_hard_cap=True,
        deterministic_mask=True,
    ),
    "ablation_a_standard_pbil": MethodSpec(
        name="ablation_a_standard_pbil",
        label="(a) Standard PBIL (Two-Sided Soft Penalty)",
        kind="eda",
        enforce_hard_cap=False,
        saliency_prior=False,
        hard_repair=False,
        guided_repair=False,
        hybrid="none",
        two_sided_penalty=True,
        budget_centered_prior=True,
    ),
    "ablation_b_pbil_hard_repair": MethodSpec(
        name="ablation_b_pbil_hard_repair",
        label="(b) PBIL + Hard Knapsack Repair",
        kind="eda",
        enforce_hard_cap=True,
        saliency_prior=False,
        hard_repair=True,
        guided_repair=False,
        hybrid="swap",
    ),
    "ablation_c_saliency_pbil_soft": MethodSpec(
        name="ablation_c_saliency_pbil_soft",
        label="(c) Fisher-Saliency PBIL (Two-Sided Soft)",
        kind="eda",
        enforce_hard_cap=False,
        saliency_prior=True,
        hard_repair=False,
        guided_repair=False,
        hybrid="none",
        two_sided_penalty=True,
        budget_centered_prior=True,
    ),
    "ablation_d_full_sg_pbil_ls": MethodSpec(
        name="ablation_d_full_sg_pbil_ls",
        label="(d) Full Fisher-SG-PBIL + Knapsack",
        kind="eda",
        enforce_hard_cap=True,
        saliency_prior=True,
        hard_repair=True,
        guided_repair=True,
        hybrid="swap",
    ),
    "pbil_de": MethodSpec(
        name="pbil_de",
        label="PBIL + DE/rand/1/bin",
        kind="eda",
        enforce_hard_cap=True,
        saliency_prior=True,
        hard_repair=True,
        guided_repair=True,
        hybrid="de",
    ),
    "pbil_sa": MethodSpec(
        name="pbil_sa",
        label="PBIL + SA",
        kind="eda",
        enforce_hard_cap=True,
        saliency_prior=True,
        hard_repair=True,
        guided_repair=True,
        hybrid="sa",
    ),
}


def resolve_methods(method_arg: str) -> list[str]:
    if method_arg == "all":
        return list(ALL_METHODS)
    if method_arg == "exp_a":
        return list(EXP_A_METHODS)
    if method_arg == "exp_b":
        return list(EXP_B_METHODS)
    if method_arg == "exp_c":
        return list(EXP_C_METHODS)
    items = [m.strip() for m in method_arg.split(",") if m.strip()]
    for m in items:
        if m not in METHOD_SPECS:
            raise ValueError(f"Unknown method {m!r}; valid: {sorted(METHOD_SPECS)}")
    return items


def filter_active_methods(
    methods: list[str],
    target: float,
    target_arg: str,
    ablation_target: float,
    hybrid_target: float,
) -> list[str]:
    """Filter methods applicable to `target` when `--target all` is active."""
    active: list[str] = []
    for m in methods:
        if target_arg == "all":
            if m in EXP_B_METHODS and not np.isclose(target, ablation_target):
                continue
            if m in EXP_C_METHODS and target < hybrid_target - 1e-6:
                continue
        active.append(m)
    return active


def budget_centered_probs(
    layout,
    target_flops: int,
    base_probs: np.ndarray | None = None,
    *,
    low: float = 0.05,
    high: float = 0.95,
) -> np.ndarray:
    """Shift/scale initial Bernoulli probabilities so E[FLOPs(Bernoulli(p))] matches target_flops."""
    bank_ids = layout.bank_ids
    n_banks = len(layout.banks)

    def _expected_flops(probs: np.ndarray) -> float:
        mean_counts = np.bincount(bank_ids, weights=probs, minlength=n_banks)
        return float(layout._lookup(mean_counts, layout._flops))

    if base_probs is None:
        lo, hi = float(low), float(high)
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if _expected_flops(np.full(layout.dim, mid, dtype=np.float64)) < target_flops:
                lo = mid
            else:
                hi = mid
        return np.full(layout.dim, 0.5 * (lo + hi), dtype=np.float64)

    base = np.asarray(base_probs, dtype=np.float64)
    lo, hi = -0.5, 0.5
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        cand = np.clip(base + mid, low, high)
        if _expected_flops(cand) < target_flops:
            lo = mid
        else:
            hi = mid
    return np.clip(base + 0.5 * (lo + hi), low, high)


def run_method_search(
    method_name: str,
    problem,
    repair: PruningRepair,
    search_cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Execute one search or baseline mask selection seed and return standardized results."""
    spec = METHOD_SPECS[method_name]
    problem.enforce_hard_cap = spec.enforce_hard_cap
    if hasattr(problem, "two_sided_penalty"):
        problem.two_sided_penalty = spec.two_sided_penalty

    if spec.kind == "baseline":
        baseline_map = {
            "random_pruning": RandomLayerPruner,
            "fpgm": FPGMPruner,
            "taylor_depgraph": TaylorDepGraphPruner,
            "lamp": LAMPPruner,
        }
        res = baseline_map[method_name](problem, seed=seed).run()
        unconstrained = res["best_solution"].copy()
        final_mask = unconstrained.copy()
        return {
            **res,
            "unconstrained_best_mask": unconstrained,
            "final_mask": final_mask,
            "unconstrained_flops": int(problem.flops(unconstrained)),
            "unconstrained_violates_cap": False,
            "unconstrained_empty_banks": 0,
            "unconstrained_violation_ratio": 0.0,
            "was_projected_at_end": False,
            "feasibility": problem.feasibility_summary(),
            "eval_records": list(problem.eval_records),
        }

    init_probs = repair.init_probs if spec.saliency_prior else None
    if spec.budget_centered_prior:
        init_probs = budget_centered_probs(problem.layout, problem.flops_cap, init_probs)
    if not spec.hard_repair:
        repair_fn = None
    elif spec.guided_repair:
        repair_fn = repair.knapsack_saliency_repair
    else:
        repair_fn = repair.knapsack_random_repair

    common_kwargs = {
        "pop_size": int(search_cfg["pop_size"]),
        "selection_ratio": float(search_cfg["selection_ratio"]),
        "learning_rate": float(search_cfg["learning_rate"]),
        "mutation_prob": float(search_cfg["mutation_prob"]),
        "mutation_shift": float(search_cfg["mutation_shift"]),
        "max_evals": int(search_cfg["max_evals"]),
        "seed": int(seed),
        "elitism": True,
        "repair_fn": repair_fn,
        "init_probs": init_probs,
    }
    if spec.hybrid == "swap":
        optimizer = PBIL_Swap(
            problem,
            ls_top_k=int(search_cfg["ls_top_k"]),
            ls_budget_fraction=float(search_cfg["ls_budget_fraction"]),
            ls_max_scans_per_generation=int(search_cfg["ls_max_scans_per_generation"]),
            neighborhood_fn=repair.barrier_swap,
            **common_kwargs,
        )
    elif spec.hybrid == "de":
        optimizer = PBIL_DE(
            problem,
            de_fraction=float(search_cfg.get("de_fraction", 0.4)),
            de_F=float(search_cfg.get("de_F", 0.5)),
            de_CR=float(search_cfg.get("de_CR", 0.7)),
            **common_kwargs,
        )
    elif spec.hybrid == "sa":
        optimizer = PBIL_SA(
            problem,
            sa_steps_per_generation=int(search_cfg.get("sa_steps_per_generation", 4)),
            sa_t0=float(search_cfg.get("sa_t0", 1.0)),
            sa_cooling=float(search_cfg.get("sa_cooling", 0.9)),
            sa_t_min=float(search_cfg.get("sa_t_min", 1e-3)),
            neighborhood_fn=repair.barrier_swap,
            **common_kwargs,
        )
    else:
        optimizer = PBIL(problem, **common_kwargs)

    res = optimizer.run()
    unconstrained = res["best_solution"].copy()
    unconstrained_counts = problem.layout.counts(unconstrained)
    unconstrained_flops = int(problem.layout.cost(unconstrained_counts))
    empty_banks = int(np.sum(unconstrained_counts == 0))
    barrier_violations = int(np.sum(unconstrained_counts < repair.barrier))
    violates_cap = bool(unconstrained_flops > problem.flops_cap)
    under_budget = bool(
        spec.two_sided_penalty and unconstrained_flops < int(round(0.98 * problem.flops_cap))
    )
    violation_ratio = float(max(0.0, (unconstrained_flops / float(problem.flops_cap)) - 1.0))

    if violates_cap or under_budget or empty_banks > 0 or barrier_violations > 0:
        proj_rng = np.random.Generator(np.random.PCG64(int(seed) * 1009 + 7919))
        final_mask = repair.knapsack_random_repair(unconstrained, proj_rng)
        was_projected = True
    else:
        final_mask = unconstrained.copy()
        was_projected = False

    return {
        **res,
        "algorithm": method_name,
        "deterministic_mask": False,
        "unconstrained_best_mask": unconstrained,
        "final_mask": final_mask,
        "unconstrained_flops": unconstrained_flops,
        "unconstrained_violates_cap": violates_cap,
        "unconstrained_empty_banks": empty_banks,
        "unconstrained_violation_ratio": violation_ratio,
        "was_projected_at_end": was_projected,
        "feasibility": problem.feasibility_summary(),
        "eval_records": list(problem.eval_records),
    }
