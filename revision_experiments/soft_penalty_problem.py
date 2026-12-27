"""Masked pruning problem supporting both strict hard-cap and soft-penalty evaluation."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from src.problems.pruning_search import MaskedPruningProblem, class_logits


class RevisionPruningProblem(MaskedPruningProblem):
    """Extends MaskedPruningProblem with soft-penalty fitness and feasibility telemetry.

    When `enforce_hard_cap=True` (default): behaves identically to `MaskedPruningProblem`,
    rejecting infeasible masks and tracking 100% feasibility.
    When `enforce_hard_cap=False` (for soft-penalty ablations (a) and (c)):
    computes f_soft(m) = f(m) - gamma * max(0, F(m) / (rho * F_0) - 1) without
    crashing on cap violations, while recording exact budget/structural feasibility rates
    and unconstrained best masks.
    """

    def __init__(
        self,
        *args,
        enforce_hard_cap: bool = True,
        soft_penalty_gamma: float = 100.0,
        two_sided_penalty: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.enforce_hard_cap = bool(enforce_hard_cap)
        self.soft_penalty_gamma = float(soft_penalty_gamma)
        self.two_sided_penalty = bool(two_sided_penalty)
        self.reset_eval_count()

    def reset_eval_count(self):
        super().reset_eval_count()
        self.budget_feasible_evals = 0
        self.structural_feasible_evals = 0
        self.eval_records: list[dict[str, float | int | bool]] = []
        self.best_unconstrained_fitness = -np.inf
        self.best_unconstrained_raw_fitness = -np.inf
        self.best_unconstrained_mask: np.ndarray | None = None
        self.best_unconstrained_flops: int | None = None

    @torch.no_grad()
    def evaluate_batch(self, population):
        if not self._active:
            with self.masked_search():
                return self.evaluate_batch(population)

        scores = np.full(len(population), -np.inf, dtype=np.float64)
        for index, raw_mask in enumerate(population[: self.remaining_evals]):
            self.eval_count += 1
            mask = self.binary_mask(raw_mask)
            counts = self.layout.counts(mask)
            flops = int(self.layout.cost(counts))
            budget_ok = flops <= self.flops_cap
            struct_ok = bool(np.all(counts > 0) and budget_ok)

            if self.enforce_hard_cap and not struct_ok:
                self.infeasible_evals += 1
                raise ValueError("Search proposed an empty structural bank or exceeded the FLOPs cap")

            if budget_ok:
                self.budget_feasible_evals += 1
            if struct_ok:
                self.structural_feasible_evals += 1
            if not struct_ok:
                self.infeasible_evals += 1

            self.set_mask(mask)
            with self._autocast():
                self.recalibrate_batchnorm(self.model, batches=min(1, len(self.calibration_batches)))
                hits = torch.zeros((), dtype=torch.long, device=self.device)
                loss = torch.zeros((), device=self.device)
                size = 0
                for images, labels in self.validation_batches:
                    logits = class_logits(self.model(images), self.class_indices)
                    hits += (logits.argmax(1) == labels).sum()
                    loss += F.cross_entropy(logits, labels, reduction="sum")
                    size += labels.numel()
                if not size:
                    raise ValueError("Search requires validation images")
                raw_score = float((100 * hits - 0.01 * loss).div(size).item())
                nonfinite_forward = not np.isfinite(raw_score)
                if nonfinite_forward:
                    if self.enforce_hard_cap:
                        raise FloatingPointError("The masked forward produced a nonfinite search score")
                    # Unrepaired soft-penalty searches can sample collapsed/fp16-overflowing masks;
                    # penalize instead of aborting multi-hour runs.
                    raw_score = -1e4

            if self.enforce_hard_cap:
                penalized_score = raw_score
            else:
                rel_diff = (flops / float(self.flops_cap)) - 1.0
                violation = abs(rel_diff) if self.two_sided_penalty else max(0.0, rel_diff)
                penalized_score = raw_score - self.soft_penalty_gamma * violation

            scores[index] = penalized_score
            self.eval_records.append({
                "eval_idx": int(self.eval_count),
                "raw_fitness": raw_score,
                "penalized_fitness": penalized_score,
                "flops": flops,
                "budget_feasible": bool(budget_ok),
                "structural_feasible": bool(struct_ok),
                "nonfinite_forward": bool(nonfinite_forward),
            })
            if penalized_score > self.best_unconstrained_fitness:
                self.best_unconstrained_fitness = penalized_score
                self.best_unconstrained_raw_fitness = raw_score
                self.best_unconstrained_mask = mask.copy()
                self.best_unconstrained_flops = flops

        return scores

    def feasibility_summary(self) -> dict[str, Any]:
        used = max(1, int(self.eval_count))
        return {
            "evaluations_used": int(self.eval_count),
            "budget_feasible_evaluations": int(self.budget_feasible_evals),
            "structural_feasible_evaluations": int(self.structural_feasible_evals),
            "infeasible_evaluations": int(self.infeasible_evals),
            "budget_feasibility_rate_pct": 100.0 * self.budget_feasible_evals / used,
            "structural_feasibility_rate_pct": 100.0 * self.structural_feasible_evals / used,
        }
