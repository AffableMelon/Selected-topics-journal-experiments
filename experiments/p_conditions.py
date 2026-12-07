"""Score the review's desirable properties P1-P5 from completed logs, not from claims.

P1  derivative-free mask search      P2  ImageNet-1k scale with ResNet-50 or ViT
P3  hard budget enforced in search   P4  <= 1.0 pp Top-1 drop at >= 40% FLOPs reduction,
P5  CNN and ViT families                 on every architecture family, on ImageNet-1k
"""

import csv
import math
from pathlib import Path
from statistics import mean


P4_MAX_DROP_PP = 1.0
P4_MIN_FLOPS_REDUCTION_PCT = 40.0
FAMILIES = {"resnet50": "CNN", "deit_small": "ViT"}
ARCH_LABELS = {"resnet50": "ResNet-50", "deit_small": "DeiT-Small"}
LITERATURE = Path(__file__).resolve().parent / "configs" / "literature_imagenet.csv"


def select_headline_seed(fitness_by_seed):
    """Pick the mask with the highest proxy search fitness; ties go to the lowest seed.

    Selection never looks at validation accuracy, so the headline Top-1 stays a held-out score.
    """
    if not fitness_by_seed:
        raise ValueError("No completed search seeds to select from")
    best = max(fitness_by_seed.values())
    return min(seed for seed, value in fitness_by_seed.items() if value == best)


def p4_target(config):
    """The FLOPs target whose cells carry the P4 claim."""
    if "p4_target" in config:
        return config["p4_target"]
    eligible = [t for t in config["target_reductions"] if 100 * t >= P4_MIN_FLOPS_REDUCTION_PCT]
    return min(eligible) if eligible else max(config["target_reductions"])


def cell_name(arch, target):
    return f"{arch}_{round(100 * target)}"


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def p4_evidence(config, logs, proposed, headline):
    """One row per architecture: the P4 measurement and whether it passes."""
    target = p4_target(config)
    rows = []
    for arch in config["architectures"]:
        record = headline.get(arch)
        if record is not None:
            delta, reduction = record["delta_top1_pp"], record["flops_reduction_pct"]
            source = f"headline recovery, seed {record['selected_seed']:02} mask"
            top1, dense = record["pruned_top1_pct"], record["dense_top1_pct"]
        else:
            runs = [row for row in logs.get((cell_name(arch, target), proposed), {}).values()
                    if _finite(row.get("pruned_top1_pct"))]
            if not runs:
                rows.append({"Architecture": ARCH_LABELS.get(arch, arch),
                             "Family": FAMILIES.get(arch, "?"), "Source": "pending",
                             "Dense Top-1 (%)": None, "Pruned Top-1 (%)": None,
                             "ΔTop-1 (pp)": None, "FLOPs ↓ (%)": None, "P4": "Pending"})
                continue
            delta = mean(row["delta_top1_pp"] for row in runs)
            reduction = mean(row["flops_reduction_pct"] for row in runs)
            top1 = mean(row["pruned_top1_pct"] for row in runs)
            dense = mean(row["dense_top1_pct"] for row in runs)
            source = f"comparison recovery, mean of {len(runs)} seeds"
        passed = delta >= -P4_MAX_DROP_PP and reduction >= P4_MIN_FLOPS_REDUCTION_PCT
        rows.append({"Architecture": ARCH_LABELS.get(arch, arch), "Family": FAMILIES.get(arch, "?"),
                     "Source": source, "Dense Top-1 (%)": dense, "Pruned Top-1 (%)": top1,
                     "ΔTop-1 (pp)": delta, "FLOPs ↓ (%)": reduction,
                     "P4": "Met" if passed else "Not met"})
    return rows


def evaluate(config, dataset, logs, proposed, headline, derivative_free):
    """Return the P1-P5 rows (Property, Status, Evidence) and the per-family P4 rows."""
    records = [row for runs in logs.values() for row in runs.values()]
    imagenet = dataset.get("name") == "imagenet1k"
    scored = dataset.get("validation_images_scored")
    archs = list(config["architectures"])
    dims = {}
    for (cell, _), runs in logs.items():
        for row in runs.values():
            dims.setdefault(cell.rsplit("_", 1)[0], len(row["final_mask"]))
    rows = []

    rows.append({
        "Property": "P1 Derivative-free mask search",
        "Status": "Met" if derivative_free else "Not met",
        "Evidence": ("Masks are sampled from a PBIL probability vector updated with elite "
                     "statistics. Fitness is a forward pass under torch.no_grad, and the prior "
                     "uses weight magnitudes, not gradients. Gradients are used only to recover "
                     "the fixed mask after search." if derivative_free else
                     "The proposed optimizer is not a population-based estimation-of-distribution method."),
    })

    dim_text = ", ".join(f"{ARCH_LABELS.get(a, a)} {dims[a]:,} units" for a in archs if a in dims)
    p2 = imagenet and scored == 50_000 and bool({"resnet50", "deit_small"} & set(archs))
    rows.append({
        "Property": "P2 High-dimensional scalability",
        "Status": "Met" if p2 else "Not met",
        "Evidence": (f"Search over full structural masks ({dim_text or 'no completed runs'}). "
                     f"Accuracy scored on {scored:,} images of "
                     f"{'ImageNet-1k (all 1,000 classes)' if imagenet else dataset.get('name', 'Imagenette')}."
                     if scored else "No dataset record."),
    })

    checked = records + list(headline.values())
    violations = sum(1 for row in checked if row.get("constraint_violations", 0)
                     or row["flops"] > row["flops_cap"]
                     or row.get("feasible_evaluations", 0) != row.get("evaluations_used", 0))
    executed = sum(row.get("evaluations_used", 0) for row in records if not row.get("l1_search_reused"))
    rows.append({
        "Property": "P3 Explicit hard-budget constraint handling",
        "Status": "Met" if records and not violations else ("Pending" if not records else "Not met"),
        "Evidence": (f"Saliency-guided repair projects every candidate under the FLOPs cap before "
                     f"scoring, and the evaluator rejects any infeasible mask. {executed:,} executed "
                     f"search evaluations, {violations} cap violations."),
    })

    family_rows = p4_evidence(config, logs, proposed, headline)
    statuses = [row["P4"] for row in family_rows]
    detail = "; ".join(
        f"{row['Architecture']}: " + ("pending" if row["P4"] == "Pending" else
                                      f"Δ {row['ΔTop-1 (pp)']:+.2f} pp at {row['FLOPs ↓ (%)']:.1f}% "
                                      f"FLOPs ↓ ({row['Source']})")
        for row in family_rows)
    if not imagenet:
        p4 = "Not met"
        detail = f"Measured on {dataset.get('name', 'Imagenette')}; P4 is defined on ImageNet-1k. " + detail
    elif "Pending" in statuses:
        p4 = "Pending"
    else:
        p4 = "Met" if all(status == "Met" for status in statuses) else "Not met"
    rows.append({"Property": "P4 SOTA accuracy preservation", "Status": p4,
                 "Evidence": f"Threshold Δ ≥ -{P4_MAX_DROP_PP} pp at ≥ {P4_MIN_FLOPS_REDUCTION_PCT:.0f}% "
                             f"FLOPs reduction on every family. {detail}."})

    measured = {FAMILIES.get(row_arch) for row_arch in archs
                if headline.get(row_arch) is not None or any(
                    _finite(row.get("pruned_top1_pct"))
                    for (cell, _), runs in logs.items() if cell.rsplit("_", 1)[0] == row_arch
                    for row in runs.values())}
    p5 = {"CNN", "ViT"} <= measured
    rows.append({
        "Property": "P5 Cross-architecture generality",
        "Status": "Met" if p5 else ("Pending" if {"CNN", "ViT"} <= {FAMILIES.get(a) for a in archs}
                                    else "Not met"),
        "Evidence": ("The same binary optimizer, repair operator and recovery recipe ran on a CNN "
                     "(ResNet-50) and a ViT (DeiT-Small), each physically pruned before recovery "
                     "and timing." if p5 else "Recovered measurements are missing for one family."),
    })
    return rows, family_rows


def read_literature(path=LITERATURE):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("base_top1", "pruned_top1", "delta_pp", "flops_reduction_pct"):
            row[key] = float(row[key])
    return rows


def plot_p4_frontier(points, destination, literature=LITERATURE):
    """Redraw the review's Fig. 2 with this experiment's points added.

    ``points`` holds dicts with family ('CNN'/'ViT'), label, delta, reduction and kind
    ('headline' or 'comparison').
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reference = read_literature(literature)
    panels = (("CNN", "ResNet-50 · ImageNet-1k"), ("ViT", "ViT / DeiT · ImageNet-1k"))
    with plt.rc_context({"svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 9}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
        for ax, (family, title) in zip(axes, panels):
            ax.fill_between([P4_MIN_FLOPS_REDUCTION_PCT, 85], -P4_MAX_DROP_PP, 1.5,
                            color="#13624D", alpha=0.08, lw=0)
            ax.axhline(-P4_MAX_DROP_PP, color="#13624D", lw=0.8, ls="--")
            ax.axvline(P4_MIN_FLOPS_REDUCTION_PCT, color="#13624D", lw=0.8, ls="--")
            for row in reference:
                if row["family"] != family:
                    continue
                marker = "^" if row["strand"] == "DF" else "o"
                ax.scatter(row["flops_reduction_pct"], row["delta_pp"], marker=marker, s=34,
                           color="#8A949B", edgecolor="#5F676D", lw=0.6, zorder=2)
                ax.annotate(row["method"], (row["flops_reduction_pct"], row["delta_pp"]),
                            xytext=(4, 3), textcoords="offset points", fontsize=7, color="#5F676D")
            for point in points:
                if point["family"] != family:
                    continue
                headline = point["kind"] == "headline"
                ax.scatter(point["reduction"], point["delta"], marker="*" if headline else "P",
                           s=170 if headline else 70, color="#13624D" if headline else "#3B6DB0",
                           edgecolor="#0B2E25", lw=0.7, zorder=4)
                ax.annotate(point["label"], (point["reduction"], point["delta"]),
                            xytext=(5, -11), textcoords="offset points", fontsize=8,
                            fontweight="bold", color="#0B2E25")
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_xlim(30, 85)
            ax.set_xlabel("FLOPs reduction (%)")
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        lows = [row["delta_pp"] for row in reference] + [p["delta"] for p in points]
        axes[0].set_ylim(min(-4.2, min(lows) - 0.3), 1.5)
        axes[0].set_ylabel("Top-1 change vs. unpruned (pp)")
        fig.suptitle("P4 region (≤ 1 pp drop at ≥ 40% FLOPs ↓): literature vs. this experiment",
                     fontweight="bold")
        handles = [
            plt.Line2D([], [], marker="^", ls="", color="#8A949B", label="Derivative-free (review)"),
            plt.Line2D([], [], marker="o", ls="", color="#8A949B", label="Non-population baseline (review)"),
            plt.Line2D([], [], marker="*", ls="", ms=12, color="#13624D", label="Ours · headline recovery"),
            plt.Line2D([], [], marker="P", ls="", ms=8, color="#3B6DB0", label="Ours · comparison recovery (mean)"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination)
        plt.close(fig)
