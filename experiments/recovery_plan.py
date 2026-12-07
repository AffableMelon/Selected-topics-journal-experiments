"""Torch-free pieces of the Stage 2 recovery: plan loading, bookkeeping and the P4 table."""

import json
import math
from copy import deepcopy
from pathlib import Path

from experiments.p_conditions import (
    ARCH_LABELS, FAMILIES, P4_MAX_DROP_PP, P4_MIN_FLOPS_REDUCTION_PCT,
)


ARCHS = ("resnet50", "deit_small")
SMOKE_KEYS = ("round_epochs", "monitor_images", "calibration_images", "steps_per_epoch",
              "validation_sample_limit")


def load_plan(path, smoke=False):
    plan = json.loads(Path(path).read_text())
    if smoke:
        plan = deepcopy(plan)
        for key in SMOKE_KEYS:
            plan[key] = plan["smoke"][key]
    validate(plan)
    return plan


def validate(plan):
    if plan["start_from"] not in ("pretrained", "headline"):
        raise ValueError("start_from must be 'pretrained' or 'headline'")
    if plan["round_epochs"] < 1 or plan["batch_per_gpu"] < 1:
        raise ValueError("round_epochs and batch_per_gpu must be positive")
    if set(plan["architectures"]) != set(ARCHS):
        raise ValueError(f"The plan needs a recipe for {', '.join(ARCHS)}")
    for arch, recipe in plan["architectures"].items():
        if recipe["optimizer"] not in ("sgd", "adamw"):
            raise ValueError(f"{arch}: optimizer must be sgd or adamw")
    distill = plan["distillation"]
    if not 0 <= distill["alpha"] <= 1 or distill["temperature"] <= 0:
        raise ValueError("Distillation needs alpha in [0, 1] and a positive temperature")


def identity(plan):
    """Settings that fix a Stage 2 run. Changing any of them needs a new output folder."""
    return {key: value for key, value in plan.items() if key != "smoke"}


def scaled_lr(base, world_size, batch_per_gpu, reference_batch):
    """Linear learning-rate scaling from the reference global batch."""
    return base * world_size * batch_per_gpu / reference_batch


def cell(arch, target):
    return f"{arch}_{round(100 * target)}"


def round_paths(output, arch, number):
    directory = Path(output) / arch
    stem = f"round_{number:02}"
    return {
        "directory": directory,
        "weights": directory / f"{stem}.pt",
        "state": directory / f"{stem}.state.pt",
        "train": directory / f"{stem}_train.json",
        "result": directory / f"{stem}_result.json",
    }


def p4_met(delta, reduction):
    return delta >= -P4_MAX_DROP_PP and reduction >= P4_MIN_FLOPS_REDUCTION_PCT


def cumulative_epochs(prior_epochs, round_epochs):
    """Epochs of training the reported model has seen, counting the starting point."""
    return prior_epochs + sum(round_epochs)


def summary_rows(results):
    """One row per evaluated round; the last round of each architecture decides P4."""
    rows = []
    latest = {}
    for result in sorted(results, key=lambda row: (ARCHS.index(row["architecture"]), row["round"])):
        latest[result["architecture"]] = result["round"]
    for result in sorted(results, key=lambda row: (ARCHS.index(row["architecture"]), row["round"])):
        arch = result["architecture"]
        rows.append({
            "Architecture": ARCH_LABELS[arch], "Family": FAMILIES[arch], "Round": result["round"],
            "Training epochs": round(result["cumulative_epochs"], 2),
            "Dense Top-1 (%)": result["dense_top1_pct"], "Pruned Top-1 (%)": result["pruned_top1_pct"],
            "ΔTop-1 (pp)": result["delta_top1_pp"], "FLOPs ↓ (%)": result["flops_reduction_pct"],
            "Speed-up (×)": result["speedup"],
            "P4": "Met" if p4_met(result["delta_top1_pp"], result["flops_reduction_pct"]) else "Not met",
            "Decides P4": result["round"] == latest[arch],
        })
    return rows


def overall_p4(rows):
    deciding = {row["Architecture"]: row["P4"] for row in rows if row["Decides P4"]}
    if set(deciding) != {ARCH_LABELS[arch] for arch in ARCHS}:
        return "Pending"
    return "Met" if all(status == "Met" for status in deciding.values()) else "Not met"


def markdown_table(rows):
    if not rows:
        return "_No evaluated rounds yet._"
    columns = list(rows[0])

    def show(value):
        if isinstance(value, bool):
            return "yes" if value else ""
        if isinstance(value, float):
            return f"{value:.2f}" if math.isfinite(value) else "—"
        return str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    lines += ["| " + " | ".join(show(row[column]) for column in columns) + " |" for row in rows]
    return "\n".join(lines)
