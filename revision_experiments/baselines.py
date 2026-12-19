"""Structural pruning baselines adapted to PruningLayout coupled groups."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.eda.binary_budget import project_binary
from src.problems.pruning_repair import PruningRepair
from src.problems.pruning_search import class_logits


def _uniform_ratio_keep_mask(problem, unit_scores: np.ndarray, seed: int) -> np.ndarray:
    """Select an approximately uniform retention ratio per bank under flops_cap, then project."""
    layout = problem.layout
    orders = [bank[np.argsort(-unit_scores[bank], kind="stable")] for bank in layout.banks]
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
        keep_n = max(1, (len(order) * low) // denominator)
        mask[order[:keep_n]] = 1
    return project_binary(mask, layout, unit_scores, problem.flops_cap)


def _rank_within_banks(layout, scores: np.ndarray) -> np.ndarray:
    ranked = np.empty(layout.dim, dtype=np.float64)
    for bank in layout.banks:
        order = np.argsort(scores[bank], kind="stable")
        vals = np.empty(len(order), dtype=np.float64)
        vals[order] = np.linspace(0.0, 1.0, len(order))
        ranked[bank] = vals
    return ranked


class RandomLayerPruner:
    """Uniform / random layer pruning repaired to the exact FLOPs cap."""

    def __init__(self, problem, seed: int = 42):
        self.problem = problem
        self.seed = int(seed)

    def run(self) -> dict[str, Any]:
        problem = self.problem
        problem.reset_eval_count()
        started = time.perf_counter()
        rng = np.random.Generator(np.random.PCG64(self.seed))
        random_scores = rng.random(problem.dim)
        mask = _uniform_ratio_keep_mask(problem, random_scores, self.seed)
        fitness = problem.evaluate_single(mask)
        elapsed = time.perf_counter() - started
        history = pd.DataFrame([
            {
                "iteration": 1,
                "evaluations_used": problem.eval_count,
                "best_so_far_fitness": fitness,
                "elapsed_time_sec": elapsed,
            }
        ])
        return {
            "algorithm": "random_pruning",
            "instance": problem.instance_name,
            "seed": self.seed,
            "best_fitness": float(fitness),
            "best_solution": mask,
            "evaluations_used": int(problem.eval_count),
            "iterations": 1,
            "elapsed_time_sec": float(elapsed),
            "history": history,
            "deterministic_mask": False,
        }


class FPGMPruner:
    """Filter Pruning via Geometric Median (He et al., CVPR 2019) on coupled groups."""

    def __init__(self, problem, seed: int = 42):
        self.problem = problem
        self.seed = int(seed)

    @torch.no_grad()
    def compute_scores(self) -> np.ndarray:
        layout = self.problem.layout
        model = self.problem.model
        scores = np.zeros(layout.dim, dtype=np.float64)

        producers_by_bank: dict[int, list[torch.Tensor]] = {i: [] for i in range(len(layout.banks))}
        for spec in layout.layers:
            if spec.output_bank is None:
                continue
            layer = model.get_submodule(spec.name)
            if isinstance(layer, nn.BatchNorm2d):
                continue
            bank = layout.banks[spec.output_bank]
            w = layer.weight.detach().float().reshape(spec.repeats, len(bank), -1)
            w = w.permute(1, 0, 2).reshape(len(bank), -1)
            norm = float(w.norm().item())
            if norm > 0:
                w = w / norm
            producers_by_bank[spec.output_bank].append(w.cpu())

        for bank_idx, bank in enumerate(layout.banks):
            parts = producers_by_bank[bank_idx]
            if not parts:
                scores[bank] = 1.0
                continue
            mat = torch.cat(parts, dim=1)
            # Sum of Euclidean distances to all other filters in the coupled group;
            # units farthest from the geometric median carry highest uniqueness score.
            dist = torch.cdist(mat, mat, p=2)
            bank_scores = dist.sum(dim=1).numpy()
            scores[bank] = bank_scores / max(float(bank_scores.mean()), 1e-12)
        return _rank_within_banks(layout, scores)

    def run(self) -> dict[str, Any]:
        problem = self.problem
        problem.reset_eval_count()
        started = time.perf_counter()
        scores = self.compute_scores()
        mask = _uniform_ratio_keep_mask(problem, scores, self.seed)
        fitness = problem.evaluate_single(mask)
        elapsed = time.perf_counter() - started
        history = pd.DataFrame([
            {
                "iteration": 1,
                "evaluations_used": problem.eval_count,
                "best_so_far_fitness": fitness,
                "elapsed_time_sec": elapsed,
            }
        ])
        return {
            "algorithm": "fpgm",
            "instance": problem.instance_name,
            "seed": self.seed,
            "best_fitness": float(fitness),
            "best_solution": mask,
            "evaluations_used": int(problem.eval_count),
            "iterations": 1,
            "elapsed_time_sec": float(elapsed),
            "history": history,
            "deterministic_mask": True,
        }


class TaylorDepGraphPruner:
    """First-order Taylor importance accumulated across coupled dependency groups."""

    def __init__(self, problem, seed: int = 42):
        self.problem = problem
        self.seed = int(seed)

    def compute_scores(self) -> np.ndarray:
        problem = self.problem
        layout = problem.layout
        model = problem.model
        if not problem.calibration_batches:
            raise ValueError("TaylorDepGraphPruner requires calibration batches")

        prev_training = model.training
        prev_grads = [p.requires_grad for p in model.parameters()]
        prev_bypass = getattr(problem, "_bypass_gates", False)
        scores = np.zeros(layout.dim, dtype=np.float64)

        try:
            problem._bypass_gates = True
            if getattr(problem, "_active", False):
                problem.set_mask(problem.full_mask())
            model.eval()
            model.requires_grad_(True)
            model.zero_grad(set_to_none=True)

            total_samples = 0
            for images, labels in problem.calibration_batches:
                logits = class_logits(model(images.float()), problem.class_indices)
                loss = F.cross_entropy(logits, labels, reduction="sum")
                loss.backward()
                total_samples += int(labels.numel())

            scale = 1.0 / max(1, total_samples)
            with torch.no_grad():
                for spec in layout.layers:
                    layer = model.get_submodule(spec.name)
                    if isinstance(layer, nn.BatchNorm2d):
                        if spec.output_bank is not None and layer.affine:
                            bank = layout.banks[spec.output_bank]
                            if layer.weight is not None and layer.weight.grad is not None:
                                wg = (layer.weight * layer.weight.grad).abs().float().cpu().numpy()
                                scores[bank] += wg * scale
                            if layer.bias is not None and layer.bias.grad is not None:
                                bg = (layer.bias * layer.bias.grad).abs().float().cpu().numpy()
                                scores[bank] += bg * scale
                        continue

                    if layer.weight.grad is None:
                        continue
                    wg_tensor = (layer.weight * layer.weight.grad).abs().float()

                    if spec.output_bank is not None:
                        bank = layout.banks[spec.output_bank]
                        out_contrib = (
                            wg_tensor.reshape(spec.repeats, len(bank), -1)
                            .sum(dim=(0, 2))
                            .cpu()
                            .numpy()
                        )
                        scores[bank] += out_contrib * scale
                        if layer.bias is not None and layer.bias.grad is not None:
                            bg = (
                                (layer.bias * layer.bias.grad)
                                .abs()
                                .float()
                                .reshape(spec.repeats, len(bank), -1)
                                .sum(dim=(0, 2))
                                .cpu()
                                .numpy()
                            )
                            scores[bank] += bg * scale

                    if spec.input_bank is not None:
                        bank = layout.banks[spec.input_bank]
                        in_contrib = (
                            wg_tensor.reshape(wg_tensor.shape[0], len(bank), spec.unit_width, -1)
                            .sum(dim=(0, 2, 3))
                            .cpu()
                            .numpy()
                        )
                        scores[bank] += in_contrib * scale
        finally:
            problem._bypass_gates = prev_bypass
            model.zero_grad(set_to_none=True)
            for p, req in zip(model.parameters(), prev_grads):
                p.requires_grad_(req)
            model.train(prev_training)

        return scores

    def run(self) -> dict[str, Any]:
        problem = self.problem
        problem.reset_eval_count()
        started = time.perf_counter()
        scores = self.compute_scores()
        mask = project_binary(
            np.ones(problem.dim, dtype=np.int32),
            problem.layout,
            scores,
            problem.flops_cap,
        )
        fitness = problem.evaluate_single(mask)
        elapsed = time.perf_counter() - started
        history = pd.DataFrame([
            {
                "iteration": 1,
                "evaluations_used": problem.eval_count,
                "best_so_far_fitness": fitness,
                "elapsed_time_sec": elapsed,
            }
        ])
        return {
            "algorithm": "taylor_depgraph",
            "instance": problem.instance_name,
            "seed": self.seed,
            "best_fitness": float(fitness),
            "best_solution": mask,
            "evaluations_used": int(problem.eval_count),
            "iterations": 1,
            "elapsed_time_sec": float(elapsed),
            "history": history,
            "deterministic_mask": True,
        }


class LAMPPruner:
    """Layer-Adaptive Magnitude-based Pruning (Lee et al., ICLR 2021) on coupled groups."""

    def __init__(self, problem, seed: int = 42):
        self.problem = problem
        self.seed = int(seed)

    @torch.no_grad()
    def compute_scores(self) -> np.ndarray:
        layout = self.problem.layout
        model = self.problem.model
        unit_energy = np.zeros(layout.dim, dtype=np.float64)

        for spec in layout.layers:
            if spec.output_bank is None:
                continue
            layer = model.get_submodule(spec.name)
            if isinstance(layer, nn.BatchNorm2d):
                continue
            bank = layout.banks[spec.output_bank]
            w_sq = (
                layer.weight.detach()
                .float()
                .pow(2)
                .reshape(spec.repeats, len(bank), -1)
                .sum(dim=(0, 2))
                .cpu()
                .numpy()
            )
            unit_energy[bank] += w_sq

        lamp_scores = np.zeros(layout.dim, dtype=np.float64)
        for bank in layout.banks:
            m = unit_energy[bank]
            order = np.argsort(m, kind="stable")
            sorted_m = m[order]
            rev_cumsum = np.cumsum(sorted_m[::-1])[::-1]
            lamp_sorted = sorted_m / np.maximum(rev_cumsum, 1e-12)
            lamp_scores[bank[order]] = lamp_sorted
        return lamp_scores

    def run(self) -> dict[str, Any]:
        problem = self.problem
        problem.reset_eval_count()
        started = time.perf_counter()
        scores = self.compute_scores()
        mask = project_binary(
            np.ones(problem.dim, dtype=np.int32),
            problem.layout,
            scores,
            problem.flops_cap,
        )
        fitness = problem.evaluate_single(mask)
        elapsed = time.perf_counter() - started
        history = pd.DataFrame([
            {
                "iteration": 1,
                "evaluations_used": problem.eval_count,
                "best_so_far_fitness": fitness,
                "elapsed_time_sec": elapsed,
            }
        ])
        return {
            "algorithm": "lamp",
            "instance": problem.instance_name,
            "seed": self.seed,
            "best_fitness": float(fitness),
            "best_solution": mask,
            "evaluations_used": int(problem.eval_count),
            "iterations": 1,
            "elapsed_time_sec": float(elapsed),
            "history": history,
            "deterministic_mask": True,
        }
