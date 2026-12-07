"""Generate the final tables, statistical tests, and SVG figures from completed logs."""

import argparse
import itertools
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.stats import paired_wilcoxon, stepwise_trajectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.p_conditions import (
    FAMILIES, P4_MAX_DROP_PP, P4_MIN_FLOPS_REDUCTION_PCT, cell_name, evaluate, p4_target,
    plot_p4_frontier,
)
from experiments.benchmark_io import parse_seeds
from experiments.run_final_benchmark import (
    CONFIG, IMAGENET_CONFIG, OUTPUT, PROPOSED, SMOKE_OUTPUT, VARIANTS, completed_record,
    load_json, run_identity,
)
from src.eda.base_eda import BaseEDA


LABELS = {
    PROPOSED: "SG-PBIL-LS", "guided_umda_ls": "SG-UMDA-LS", "l1_pruner": "L1",
    "V1_no_prior": "V1 · No prior", "V2_no_guided_repair": "V2 · Random repair",
    "V3_no_local_search": "V3 · No swaps",
}
COLORS = dict(zip(LABELS, ("#13624D", "#3B6DB0", "#B76613", "#92703D", "#7A4AA1", "#B54B76",
                          "#5F7376", "#242A30", "#3485A7", "#9A633B", "#8274A8")))
LONG_CELL_LABELS = {"resnet50": "ResNet-50", "deit_small": "DeiT-Small"}


def expect_runs(config):
    cells = [f"{arch}_{round(reduction * 100)}" for arch in config["architectures"]
             for reduction in config["target_reductions"]]
    if config["smoke_test"] and "colab" in config:
        algorithms = list(config["algorithms"])
    elif config["smoke_test"]:
        algorithms = config["smoke"]["algorithms"]
    else:
        algorithms = [*config["algorithms"], *config["ablations"]]
    return cells, algorithms, parse_seeds(config["seeds"])


def dataset_name(manifest):
    return manifest.get("dataset", {}).get("name") or manifest["config"].get("dataset", "imagenette")


def read_headline(output, manifest):
    """Headline (long-recovery) records written by the Colab/Kaggle runner's final suite."""
    config = manifest["config"]
    if "colab" not in config:
        return {}
    from experiments.run_colab_benchmark import completed_final_record

    signature = run_identity(manifest)
    target = p4_target(config)
    found = {}
    for arch in config["architectures"]:
        cell = cell_name(arch, target)
        for path in sorted((output / "final" / cell).glob("*.json")):
            record = load_json(path)
            if completed_final_record(record, signature, cell, path.stem):
                found[(arch, path.stem)] = record
    return found


def read_results(output, manifest):
    config = manifest["config"]
    signature = run_identity(manifest)
    cells, algorithms, seeds = expect_runs(config)
    validate = completed_record
    if "colab" in config:
        from experiments.run_colab_benchmark import completed_colab_record

        validate = completed_colab_record
    logs = {}
    failed = []
    for cell, algo, seed in itertools.product(cells, algorithms, seeds):
        path = output / "logs" / cell / algo / f"seed_{seed:02}.json"
        row = load_json(path)
        if not validate(row, signature, cell, algo, seed, config):
            failed.append(path.relative_to(output))
            continue
        logs.setdefault((cell, algo), {})[seed] = row
    if failed:
        sample = ", ".join(map(str, failed[:4]))
        raise ValueError(f"{len(failed)} expected logs are missing or invalid, including {sample}")
    return cells, algorithms, logs


def _paired_seeds(candidate, reference, field):
    return [seed for seed in sorted(candidate.keys() & reference.keys())
            if pd.notna(candidate[seed][field]) and pd.notna(reference[seed][field])]


def _pairwise(candidate, reference, field):
    seeds = _paired_seeds(candidate, reference, field)
    differences = [candidate[seed][field] - reference[seed][field] for seed in seeds]
    return paired_wilcoxon(np.round(differences, 10))


def _holm(values):
    raw = np.asarray(values, dtype=float)
    adjusted = np.full(raw.shape, np.nan)
    order = np.flatnonzero(np.isfinite(raw))
    order = order[np.argsort(raw[order])]
    corrected = np.maximum.accumulate((len(order) - np.arange(len(order))) * raw[order])
    adjusted[order] = np.minimum(1.0, corrected)
    return adjusted


def _stats(runs):
    data = pd.DataFrame(runs.values())
    return {
        "Runs": len(data), "Candidates/run": int(data["evaluations_used"].iloc[0]),
        "Recovered runs": data["pruned_top1_pct"].count(),
        "Mean fitness": data["best_fitness"].mean(), "SD fitness": data["best_fitness"].std(),
        "Best fitness": data["best_fitness"].max(),
        "Dense Top-1 (%)": data["dense_top1_pct"].mean(),
        "Pruned Top-1 (%)": data["pruned_top1_pct"].mean(),
        "ΔTop-1 (pp)": data["delta_top1_pp"].mean(),
        "SD ΔTop-1 (pp)": data["delta_top1_pp"].std(),
        "FLOPs ↓ (%)": data["flops_reduction_pct"].mean(),
        "Params ↓ (%)": data["parameter_reduction_pct"].mean(),
        "Dense latency (ms/batch)": data["dense_latency_ms"].mean(),
        "Pruned latency (ms/batch)": data["pruned_latency_ms"].mean(),
        "Measured speed-up (×)": data["speedup"].mean(),
        "Mean search time (s)": data["search_seconds"].mean(),
    }


def tables(cells, algorithms, logs, config):
    main_rows, ablation_rows = [], []
    for cell in cells:
        full = logs[cell, PROPOSED]
        full_top1 = np.mean([row["pruned_top1_pct"] for row in full.values()
                            if pd.notna(row["pruned_top1_pct"])])
        full_fitness = np.mean([row["best_fitness"] for row in full.values()])
        for algo in algorithms:
            runs = logs[cell, algo]
            stats = _stats(runs)
            paired = {
                "Paired seeds": len(full.keys() & runs.keys()) if algo != PROPOSED else 0,
                "Top-1 paired seeds": len(_paired_seeds(full, runs, "pruned_top1_pct"))
                if algo != PROPOSED else 0,
                "Top-1 Wilcoxon p": _pairwise(full, runs, "pruned_top1_pct") if algo != PROPOSED else np.nan,
                "Fitness Wilcoxon p": _pairwise(full, runs, "best_fitness") if algo != PROPOSED else np.nan,
            }
            if algo in config["algorithms"]:
                main_rows.append({"Cell": cell, "Algorithm": algo, **stats, **paired})
            if algo == PROPOSED or algo in config["ablations"]:
                loss = full_top1 - stats["Pruned Top-1 (%)"]
                ablation_rows.append({
                    "Cell": cell, "Variant": "Full_SG_PBIL_LS" if algo == PROPOSED else algo, **stats,
                    "Fitness loss vs Full": full_fitness - stats["Mean fitness"],
                    "Top-1 loss vs Full (pp)": loss,
                    "Relative Top-1 degradation vs Full (%)": 100 * loss / full_top1 if full_top1 > 0 else np.nan,
                    **paired,
                })
    main, ablation = pd.DataFrame(main_rows), pd.DataFrame(ablation_rows)
    for frame in (main, ablation):
        frame["Top-1 Holm p"] = _holm(frame["Top-1 Wilcoxon p"])
        frame["Fitness Holm p"] = _holm(frame["Fitness Wilcoxon p"])
    return main, ablation


def _cell_label(cell):
    arch, reduction = cell.rsplit("_", 1)
    return f"{LONG_CELL_LABELS[arch]} · {reduction}% FLOPs target"


def _plot_grid(cells, title):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    for ax, cell in zip(axes.flat, cells):
        ax.set_title(_cell_label(cell), loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(cells):]:
        ax.set_visible(False)
    return fig, axes.flat


def _boxplot(ax, algorithms, runs):
    artists = ax.boxplot([runs[algo] for algo in algorithms], patch_artist=True, widths=0.52,
                         medianprops={"color": "#161C21", "linewidth": 1.6},
                         flierprops={"markersize": 3, "alpha": 0.65})
    for box, algo in zip(artists["boxes"], algorithms):
        box.set_facecolor(COLORS[algo])
        box.set_alpha(0.45)
    ax.set_xticks(range(1, len(algorithms) + 1), [LABELS[algo] for algo in algorithms],
                  rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Post-recovery Top-1 (%)")


def figures(cells, algorithms, logs, config, destination, suffix):
    destination.mkdir(parents=True, exist_ok=True)
    main = [algo for algo in algorithms if algo in config["algorithms"]]
    ablation = [algo for algo in algorithms if algo == PROPOSED or algo in config["ablations"]]
    with plt.rc_context({"svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 9}):
        fig, axes = _plot_grid(cells, "Best-so-far proxy fitness by charged evaluation")
        for ax, cell in zip(axes, cells):
            for algo in main:
                results = logs[cell, algo].values()
                traces = [{"df": pd.DataFrame(record["trajectory"])} for record in results]
                x, mean, std = stepwise_trajectory(traces, "evaluations_used")
                if algo == "l1_pruner":
                    ax.axhline(mean[0], color=COLORS[algo], ls=":", label=LABELS[algo])
                else:
                    ax.step(x, mean, where="post", color=COLORS[algo], label=LABELS[algo],
                            lw=2.4 if algo == PROPOSED else 1.4)
                    ax.fill_between(x, mean - std, mean + std, step="post", color=COLORS[algo], alpha=0.11)
            ax.set_xlim(1, config["max_evals"])
            ax.set_xlabel("Charged evaluations")
            ax.set_ylabel("Search fitness (higher is better)")
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
        fig.savefig(destination / f"convergence_{suffix}.svg")
        plt.close(fig)

        for name, methods, title in (
            (f"boxplots_top1_{suffix}", main, "Post-recovery accuracy across seeds"),
            ("ablation_comparison", ablation, "Component ablation · post-recovery accuracy"),
        ):
            fig, axes = _plot_grid(cells, title)
            for ax, cell in zip(axes, cells):
                _boxplot(ax, methods, {algo: [r["pruned_top1_pct"] for r in logs[cell, algo].values()
                                              if pd.notna(r["pruned_top1_pct"])]
                                       for algo in methods})
            fig.savefig(destination / f"{name}.svg")
            plt.close(fig)


def _markdown(table):
    def display(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.4g}"
        return str(value)

    headers = list(table.columns)
    rows = [headers, ["---"] * len(headers)]
    rows += [[display(value) for value in row] for row in table.itertuples(index=False, name=None)]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _dense_records(output, config):
    """Seed-01 dense references, saved either at the root or under the per-GPU folder."""
    found = {}
    for arch in config["architectures"]:
        candidates = [output / "dense" / arch / "seed_01.json",
                      *sorted(output.glob(f"devices/*/dense/{arch}/seed_01.json"))]
        for path in candidates:
            record = load_json(path)
            if record:
                found[arch] = record
                break
    return found


def p_condition_tables(manifest, logs, headline):
    config = manifest["config"]
    dataset = {**manifest.get("dataset", {}), "name": dataset_name(manifest)}
    proposed_headline = {arch: row for (arch, algo), row in headline.items() if algo == PROPOSED}
    derivative_free = issubclass(VARIANTS[PROPOSED].optimizer, BaseEDA)
    rows, family = evaluate(config, dataset, logs, PROPOSED, proposed_headline, derivative_free)
    return pd.DataFrame(rows), pd.DataFrame(family)


def headline_table(headline):
    rows = []
    for (arch, algo), row in sorted(headline.items()):
        rows.append({
            "Cell": row["cell"], "Algorithm": algo, "Selected seed": row["selected_seed"],
            "Search fitness": row["best_fitness"], "Dense Top-1 (%)": row["dense_top1_pct"],
            "Pruned Top-1 (%)": row["pruned_top1_pct"], "ΔTop-1 (pp)": row["delta_top1_pp"],
            "FLOPs ↓ (%)": row["flops_reduction_pct"], "Params ↓ (%)": row["parameter_reduction_pct"],
            "Measured speed-up (×)": row["speedup"],
            "Recovery images": row["training"]["images_per_epoch"] * row["training"]["epochs"],
            "Recovery (h)": row["recovery_seconds"] / 3600,
        })
    return pd.DataFrame(rows)


def frontier_points(cells, logs, headline, config):
    target = p4_target(config)
    points = []
    for (arch, algo), row in headline.items():
        points.append({"family": FAMILIES.get(arch, "?"), "kind": "headline",
                       "label": f"{LABELS[algo]} ({LONG_CELL_LABELS[arch]})",
                       "delta": row["delta_top1_pp"], "reduction": row["flops_reduction_pct"]})
    for cell in cells:
        arch, _ = cell.rsplit("_", 1)
        runs = [row for row in logs.get((cell, PROPOSED), {}).values() if pd.notna(row["pruned_top1_pct"])]
        if runs and (cell != cell_name(arch, target) or (arch, PROPOSED) not in headline):
            points.append({"family": FAMILIES.get(arch, "?"), "kind": "comparison",
                           "label": f"{LABELS[PROPOSED]} ({LONG_CELL_LABELS[arch]})",
                           "delta": float(np.mean([row["delta_top1_pp"] for row in runs])),
                           "reduction": float(np.mean([row["flops_reduction_pct"] for row in runs]))})
    return points


def _combined_peak(records):
    values = [peak for record in records for peak in
              (record.get("peak_gpu", {}), record.get("peak_gpu_search", {}),
               record.get("peak_gpu_recovery_and_inference", {})) if peak is not None]
    return {key: max((peak[key] for peak in values if peak.get(key) is not None), default=None)
            for key in ("allocated_mib", "reserved_mib")}


def _runtime_projection(logs, manifest, dense, headline=None):
    """Scale smoke timings to the full workload, assuming constant per-step and per-image costs."""
    observed = manifest["config"]
    full = load_json(IMAGENET_CONFIG if dataset_name(manifest) == "imagenet1k" else CONFIG)
    if PROPOSED not in {algo for _, algo in logs}:
        return None
    dataset = manifest["dataset"]
    images = dataset.get("recovery_images") or {}
    scored = dataset["validation_images_scored"]
    latency_scale = sum(full["latency"].values()) / sum(observed["latency"].values())
    seeds = len(parse_seeds(full["seeds"]))
    recovered = full.get("recovery_seeds",
                         observed["colab"]["recovery_seeds"] if "colab" in observed else seeds)
    recovered = min(seeds, recovered)
    targets = len(full["target_reductions"])

    def full_steps(tier):
        per_class = full[tier].get("images_per_class")
        count = per_class * full["num_classes"] if per_class else images.get(tier, dataset["train_images"])
        return math.ceil(count / full["batch_size"]) * full[tier]["epochs"]

    def recovery_cost(run, tier="recovery"):
        steps = (run.get("training") or {}).get("optimizer_steps")
        train = run["recovery_seconds"] * full_steps(tier) / steps if steps else 0.0
        return (train + run["validation_seconds"] * full["validation_images"] / scored
                + run["latency_seconds"] * latency_scale + run.get("physical_build_seconds", 0))

    def search_cost(run):
        return run.get("search_seconds", 0) * full["max_evals"] / max(1, run.get("evaluations_used", 1))

    result = dict(main_hours=0.0, ablation_hours=0.0, headline_hours=0.0)
    main_methods = observed["algorithms"] if "colab" in observed else full["algorithms"]
    for arch in full["architectures"]:
        by_method = {algo: records[min(records)] for (cell, algo), records in logs.items()
                     if cell.rsplit("_", 1)[0] == arch}
        if PROPOSED not in by_method or arch not in dense:
            return None
        reference = by_method[PROPOSED]
        for name, methods in (("main_hours", main_methods), ("ablation_hours", full["ablations"])):
            seconds = 0.0
            for algo in methods:
                run = by_method.get(algo, reference)
                search = run.get("search_seconds", 0) if algo == "l1_pruner" else seeds * search_cost(run)
                seconds += targets * (search + recovered * recovery_cost(run))
            result[name] += seconds / 3600
        result["main_hours"] += max(1, recovered) * recovery_cost(dense[arch]) / 3600
        record = (headline or {}).get((arch, PROPOSED))
        if record and "final_recovery" in full:
            result["headline_hours"] += recovery_cost(record, "final_recovery") / 3600
    return result


def smoke_requirements(config, dense, peak):
    if not config["smoke_test"]:
        return []
    failures = []
    floor = config["smoke"]["dense_top1_floor_pct"]
    for arch in config["architectures"]:
        record = dense.get(arch)
        if (not record or min(record["top1_pct"], record["pretrained_top1_pct"]) < floor):
            failures.append(f"{LONG_CELL_LABELS[arch]} dense Top-1 fell below the {floor}% floor or is missing.")
    if config["device"] != "cuda" or peak["reserved_mib"] is None:
        failures.append("CUDA access and peak VRAM remain unverified by this CPU smoke test.")
    elif peak["reserved_mib"] >= config["smoke"]["gpu_peak_limit_mib"]:
        failures.append(f"Peak reserved memory reached {peak['reserved_mib']:.0f} MiB.")
    return failures


def report(output, manifest, cells, logs, main, ablation, suffix, headline=None):
    config = manifest["config"]
    headline = headline or {}
    imagenet = dataset_name(manifest) == "imagenet1k"
    data_label = "ImageNet-1k" if imagenet else "Imagenette"
    flat = [r for runs in logs.values() for r in runs.values()]
    proposed = main[main["Algorithm"] == PROPOSED]
    dense = _dense_records(output, config)
    peak = _combined_peak([*flat, *dense.values()])
    smoke_failures = smoke_requirements(config, dense, peak)
    winners = main.loc[main.groupby("Cell", sort=False)["Pruned Top-1 (%)"].idxmax(),
                       ["Cell", "Algorithm", "Pruned Top-1 (%)"]]
    comparisons = main["Top-1 Holm p"].dropna()
    passed_proxy = int(((proposed["ΔTop-1 (pp)"] >= -P4_MAX_DROP_PP)
                        & (proposed["FLOPs ↓ (%)"] >= P4_MIN_FLOPS_REDUCTION_PCT)).sum())
    p_table, p4_rows = p_condition_tables(manifest, logs, headline)
    title = "Assignment 2 structural pruning · seed-01 smoke verification" if config["smoke_test"] else "Assignment 2 final experimental summary"
    line = [
        f"# {title}", "",
        f"Validated {len(flat)} run logs across {len(cells)} cells on {config['device'].upper()}. "
        f"Each stochastic run used {config['max_evals']} charged evaluations. "
        + (f"Recovered accuracy covers {manifest['dataset']['validation_images_scored']:,} images of the "
           "official ImageNet-1k validation split, scored with all 1,000 logits. Search fitness used "
           f"{config['search_images']:,} training images only. Pruned models were recovered by "
           "distilling the unpruned checkpoint with seed-matched AdamW and a cosine schedule, and "
           "ΔTop-1 is measured against that unpruned checkpoint." if imagenet else
           f"The recovery scores cover {manifest['dataset']['validation_images_scored']:,} held-out "
           "Imagenette images using the ten mapped logits. Dense and pruned models used the same "
           "seed-matched AdamW and cosine schedule with effective batches of 64."), "",
    ]
    if config["smoke_test"]:
        line += ["These are smoke measurements using reduced search, recovery, and latency schedules. "
                 "Full-seed inference is pending.", ""]
    if "colab" in config:
        recovered = config["colab"]["recovery_seeds"]
        gpu_names = ", ".join(sorted({row["runtime"]["gpu"] for row in flat}))
        line += [
            f"Search statistics and paired fitness tests use all {len(parse_seeds(config['seeds']))} "
            "seeds. Recovered Top-1, "
            f"accuracy boxplots, and latency use seeds 01–{recovered:02}. Later seeds carry "
            "missing recovery values. Ablations use the same recovery cohort.", "",
            f"GPU hardware in these runs includes {gpu_names}. Each speed-up pairs dense and "
            "pruned timing on the same device type and software build.", "",
        ]
    line += ["## RQ1 · Search quality and recovered accuracy", "",
             _markdown(proposed[["Cell", "Mean fitness", "SD fitness", "Dense Top-1 (%)",
                                 "Pruned Top-1 (%)", "ΔTop-1 (pp)"]]), "",
             "The highest observed mean recovered Top-1 in each cell is shown below.", "",
             _markdown(winners), "",
             "Paired p-values test recovered Top-1 and search fitness separately. Holm adjustment "
             "covers the cell-wise comparisons within each table and outcome. L1 selects one "
             "deterministic mask per cell and recovers it with each training seed.", "",
             (f"{(comparisons < 0.05).sum()} of {len(comparisons)} main paired Top-1 comparisons "
              "had a Holm-adjusted p-value below 0.05." if len(comparisons) else
              "Paired significance estimates require at least two seeds."), "",
             "## RQ2 · Hard-budget compression and deployment cost", ""]
    count = sum(row["evaluations_used"] for row in flat if not row["l1_search_reused"])
    line += [f"All {count:,} executed search evaluations respected their structural FLOPs caps. "
             "Theoretical FLOPs count two operations per MAC in convolutions, linear layers and "
             "attention matrix products. Timing uses median synchronized latency after physical pruning.", "",
             _markdown(proposed[["Cell", "FLOPs ↓ (%)", "Params ↓ (%)", "Dense latency (ms/batch)",
                                 "Pruned latency (ms/batch)", "Measured speed-up (×)", "Mean search time (s)"]]), ""]
    if peak["allocated_mib"] is not None:
        line += [f"Peak PyTorch CUDA memory was {peak['allocated_mib']:.0f} MiB allocated and "
                 f"{peak['reserved_mib']:.0f} MiB reserved.", ""]
    line += ["## RQ3 · Component contributions", "",
             _markdown(ablation[["Cell", "Variant", "Top-1 loss vs Full (pp)",
                                 "Relative Top-1 degradation vs Full (%)", "Top-1 Holm p"]]), "",
             "## RQ4 · Cross-architecture transfer", "",
             "The same binary optimizer and repair interface ran on both the CNN and Transformer. "
             f"With matched short recovery, the proposed method met the 1.0 pp and 40% thresholds on "
             f"{data_label} in {passed_proxy} of {len(proposed)} cells.", ""]
    if headline:
        line += ["## Headline recovery", "",
                 "Each architecture's headline mask is the proposed method's highest search-fitness "
                 "seed. Validation images played no part in that choice. The mask was then recovered "
                 "with the longer distillation schedule.", "",
                 _markdown(headline_table(headline)), ""]
    line += ["## P1–P5 · Desirable properties", "",
             _markdown(p_table[["Property", "Status"]]), "",
             *(f"- **{row.Property.split()[0]}** {row.Evidence}" for row in p_table.itertuples()), "",
             "Per-family P4 evidence:", "", _markdown(p4_rows), ""]
    if config["smoke_test"]:
        baseline = ", ".join(f"{LONG_CELL_LABELS[arch]} {row['pretrained_top1_pct']:.2f}%"
                             for arch, row in dense.items())
        estimate = _runtime_projection(logs, manifest, dense, headline)
        line += ["## Smoke measurements and runtime projection", "",
                 f"Dense pretrained Top-1 was {baseline}. Summed measured per-seed pipeline time was "
                 f"{sum(row['total_seconds'] for row in flat):.1f} s, plus dense reference preparation.", ""]
        if smoke_failures:
            line += [*(f"- {failure}" for failure in smoke_failures), ""]
        else:
            limit = config["smoke"]["gpu_peak_limit_mib"] / 1024
            line += [f"Both dense accuracy checks passed, and peak reserved CUDA memory stayed below {limit:.1f} GiB.", ""]
        if estimate:
            headline_text = (f", and **{estimate['headline_hours']:.1f} h headline recovery**"
                             if estimate["headline_hours"] else "")
            line += [f"Projected on the smoked device at the full workload: **{estimate['main_hours']:.1f} h main** "
                     f"and **{estimate['ablation_hours']:.1f} h incremental ablations**{headline_text}. The estimate "
                     "scales search by evaluation count, recovery by optimizer steps, scoring by validation size, "
                     "and latency by warmups and samples. Unmeasured variants use the proposed method's timing. "
                     "Full-epoch throughput, the second FLOPs target, and the effect of the larger search budget "
                     "were extrapolated.", ""]
    line += [f"[P1–P5 table](tables/p_conditions_{suffix}.csv) · "
             f"[P4 frontier](plots/p4_frontier.svg) · "
             f"[Main table](tables/main_benchmark_{suffix}.csv) · "
             f"[Ablation table](tables/ablation_{suffix}.csv) · "
             f"[Convergence](plots/convergence_{suffix}.svg) · "
             f"[Accuracy boxplots](plots/boxplots_top1_{suffix}.svg) · "
             "[Ablation plot](plots/ablation_comparison.svg)", ""]
    (output / "FINAL_EXPERIMENT_SUMMARY.md").write_text("\n".join(line))
    destination = output / "tables"
    destination.mkdir(parents=True, exist_ok=True)
    p_table.to_csv(destination / f"p_conditions_{suffix}.csv", index=False)
    p4_rows.to_csv(destination / f"p4_evidence_{suffix}.csv", index=False)
    return smoke_failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    output = (args.output or (SMOKE_OUTPUT if args.smoke_test else OUTPUT)).resolve()
    manifest = load_json(output / "settings.json")
    if not manifest or (args.smoke_test and not manifest["config"]["smoke_test"]):
        raise SystemExit(f"Compatible settings were not found in {output}")
    cells, algorithms, logs = read_results(output, manifest)
    config = manifest["config"]
    suffix = "smoke" if config["smoke_test"] else f"{len(parse_seeds(config['seeds']))}runs"
    headline = read_headline(output, manifest)
    main_table, ablation_table = tables(cells, algorithms, logs, config)
    destination = output / "tables"
    destination.mkdir(parents=True, exist_ok=True)
    named = [("main_benchmark", main_table), ("ablation", ablation_table)]
    if headline:
        named.append(("headline", headline_table(headline)))
    for name, table in named:
        table.to_csv(destination / f"{name}_{suffix}.csv", index=False)
        (destination / f"{name}_{suffix}.md").write_text(_markdown(table) + "\n")
    figures(cells, algorithms, logs, config, output / "plots", suffix)
    plot_p4_frontier(frontier_points(cells, logs, headline, config), output / "plots" / "p4_frontier.svg")
    failures = report(output, manifest, cells, logs, main_table, ablation_table, suffix, headline)
    print(f"Analyzed {sum(map(len, logs.values()))} complete run logs at {output}")
    if failures:
        raise SystemExit(" ".join(failures))


if __name__ == "__main__":
    main()
