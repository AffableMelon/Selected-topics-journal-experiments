"""Validate a merged ImageNet results directory and regenerate tables and SVGs."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from experiments import analyze_final_benchmark as analysis
from experiments.p_conditions import plot_p4_frontier
from experiments.recovery_plan import summary_rows
from experiments.run_colab_benchmark import completed_colab_record, completed_final_record, run_identity

ROOT = Path(__file__).resolve().parents[1]
CELLS = ("resnet50_45", "deit_small_45")
MAIN = ("guided_pbil_ls", "guided_umda_ls")
L1 = "l1_pruner"
ABLATIONS = ("V1_no_prior", "V2_no_guided_repair", "V3_no_local_search")
METHODS = (*MAIN, *ABLATIONS, L1)
MASK_LENGTH = {"resnet50_45": 11392, "deit_small_45": 18504}


def read(path):
    return json.loads(path.read_text())


def expected_search_seeds(method):
    return list(range(1, 11 if method in ABLATIONS else 31))


def load_records(root):
    assert_manifest = read(root / "manifests/stage1.json")
    manifest_paths = sorted((root / "manifests").glob("*.json"))
    manifests = {}
    checkpoints = {arch: row["sha256"] for arch, row in assert_manifest["checkpoints"].items()}
    for path in manifest_paths:
        manifest = read(path)
        config = manifest["config"]
        core = ("dataset", "split_seed", "target_reductions", "pop_size", "selection_ratio",
                "recovery", "max_evals", "search_images", "calibration_images", "validation_images")
        if (any(config[key] != assert_manifest["config"][key] for key in core)
                or manifest["dataset"] != assert_manifest["dataset"]
                or {arch: row["sha256"] for arch, row in manifest["checkpoints"].items()} != checkpoints
                or any(manifest[key] != assert_manifest[key]
                       for key in ("implementation_sha256", "colab_implementation_sha256"))):
            raise ValueError(f"Incompatible protocol: {path}")
        manifests[run_identity(manifest)] = manifest

    logs = {}
    for cell in CELLS:
        for method in METHODS:
            files = sorted((root / "logs" / cell / method).glob("seed_*.json"))
            records = {}
            for path in files:
                row = read(path)
                seed = int(path.stem.split("_")[-1])
                signature = row["run_identity"]
                manifest = manifests.get(signature)
                if (not manifest or len(row["final_mask"]) != MASK_LENGTH[cell]
                        or not completed_colab_record(row, signature, cell, method, seed, manifest["config"])):
                    raise ValueError(f"Invalid record: {path}")
                expected_recovered = method == L1 or seed <= 3
                if row["post_recovery_measured"] != expected_recovered:
                    raise ValueError(f"Unexpected recovery cohort: {path}")
                records[seed] = row
            if list(records) != expected_search_seeds(method):
                raise ValueError(f"Unexpected seed coverage for {cell}/{method}: {list(records)}")
            if method == L1 and len({bytes(row["final_mask"]) for row in records.values()}) != 1:
                raise ValueError(f"{cell}: expected one deterministic L1 mask")
            logs[cell, method] = records
    return assert_manifest["config"], manifests, logs


def recovery_results(root, manifests, logs):
    extended, headlines = [], {}
    for cell in CELLS:
        arch = cell.rsplit("_", 1)[0]
        headline_path = root / "final" / cell / "guided_pbil_ls.json"
        headline = read(headline_path)
        original = {seed: logs[cell, MAIN[0]][seed] for seed in range(1, 11)}
        winning_seed = max(original, key=lambda seed: original[seed]["best_fitness"])
        mask = original[winning_seed]["final_mask"]
        signature = headline["run_identity"]
        if (signature not in manifests or headline["seeds_considered"] != list(original)
                or not completed_final_record(headline, signature, cell, MAIN[0], winning_seed,
                                              mask, headline["settings"])):
            raise ValueError(f"Invalid headline record: {headline_path}")
        setup = read(root / "extended" / arch / "settings.json")
        result = read(root / "extended" / arch / "round_01_result.json")
        if (setup["stage1_run_identity"] != signature or setup["selected_seed"] != winning_seed
                or setup["mask_sha256"] != hashlib.sha256(bytes(mask)).hexdigest()
                or result["selected_seed"] != winning_seed or result["architecture"] != arch
                or result["validation_images"] != 50000 or result["cumulative_epochs"] != 10
                or result["flops_reduction_pct"] != headline["flops_reduction_pct"]):
            raise ValueError(f"Extended recovery provenance mismatch for {cell}")
        headlines[(arch, MAIN[0])] = headline
        extended.append(result)
    return analysis.headline_table(headlines), pd.DataFrame(summary_rows(extended))


def baseline_tables(logs):
    summary, paired = [], []
    for cell in CELLS:
        l1 = logs[cell, L1]
        stats = pd.Series(row["pruned_top1_pct"] for row in l1.values())
        summary.append({"cell": cell, "recovery_runs": len(stats), "distinct_masks": 1,
                        "mean_top1_pct": stats.mean(), "sd_top1_pp": stats.std(),
                        "best_top1_pct": stats.max(), "flops_reduction_pct": l1[1]["flops_reduction_pct"]})
        for method in MAIN:
            reference = logs[cell, method]
            seeds = analysis._paired_seeds(reference, l1, "pruned_top1_pct")
            other = pd.Series(reference[seed]["pruned_top1_pct"] for seed in seeds)
            baseline = pd.Series(l1[seed]["pruned_top1_pct"] for seed in seeds)
            paired.append({"cell": cell, "method": method, "matched_recovery_runs": len(seeds),
                           "method_top1_pct": other.mean(), "l1_top1_pct": baseline.mean(),
                           "method_minus_l1_pp": (other - baseline).mean(),
                           "wilcoxon_p": analysis._pairwise(reference, l1, "pruned_top1_pct")})
    table = pd.DataFrame(paired)
    table["holm_p"] = analysis._holm(table["wilcoxon_p"])
    return pd.DataFrame(summary), table


def observed_fitness_gaps(logs):
    """Relative shortfall from the strongest recorded proxy score in each cell."""
    rows = []
    for cell in CELLS:
        scores = {
            method: [row["best_fitness"] for row in logs[cell, method].values()
                     if not row.get("l1_search_reused", False)]
            for method in (*MAIN, L1)
        }
        reference_method = max(scores, key=lambda method: max(scores[method]))
        reference = max(scores[reference_method])
        if reference <= 0:
            raise ValueError(f"Relative fitness gap requires a positive reference score for {cell}")
        for method, values in scores.items():
            fitness = pd.Series(values, dtype=float)
            rows.append({"cell": cell, "method": method, "search_scores": len(fitness),
                         "reference_method": reference_method, "best_observed_fitness": reference,
                         "mean_fitness": fitness.mean(), "best_method_fitness": fitness.max(),
                         "mean_gap_pct": 100 * (reference - fitness.mean()) / reference,
                         "best_gap_pct": 100 * (reference - fitness.max()) / reference})
    return pd.DataFrame(rows)


def report(root, output, plots=True):
    config, manifests, logs = load_records(root)
    main, _ = analysis.tables(CELLS, MAIN, logs, config)
    ablation_logs = {
        (cell, method): {seed: row for seed, row in logs[cell, method].items() if seed <= 10}
        for cell in CELLS for method in (MAIN[0], *ABLATIONS)
    }
    _, ablations = analysis.tables(CELLS, (MAIN[0], *ABLATIONS), ablation_logs, config)
    headline, extended = recovery_results(root, manifests, logs)
    l1_summary, l1_matched = baseline_tables(logs)
    coverage, unified = [], []
    for (cell, method), records in logs.items():
        coverage.append({"cell": cell, "method": method, "records": len(records),
                         "distinct_masks": len({bytes(row["final_mask"]) for row in records.values()}),
                         "recovered_runs": sum(row["post_recovery_measured"] for row in records.values()),
                         "candidate_evaluations": sum(row["evaluations_used"] for row in records.values()
                                                      if not row.get("l1_search_reused", False))})
        for seed, row in records.items():
            fields = ("run_identity", "evaluations_used", "feasible_evaluations", "constraint_violations",
                      "best_fitness", "dense_top1_pct", "pruned_top1_pct", "delta_top1_pp", "speedup",
                      "flops_reduction_pct", "parameter_reduction_pct", "search_seconds",
                      "post_recovery_measured", "l1_search_reused")
            unified.append({"cell": cell, "method": method, "seed": seed,
                            **{field: row.get(field) for field in fields}})
    coverage = pd.DataFrame(coverage)
    outputs = {"main_benchmark": main, "ablations": ablations, "headline": headline,
               "extended_recovery": extended, "l1_summary": l1_summary, "l1_matched": l1_matched,
               "coverage": coverage, "all_runs": pd.DataFrame(unified),
               "observed_fitness_gaps": observed_fitness_gaps(logs)}
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, table in outputs.items():
        table.to_csv(tables / f"{name}.csv", index=False)
    if plots:
        plots_dir = output / "plots"
        analysis.figures(CELLS, (*MAIN, *ABLATIONS), logs, config, plots_dir, "30seeds")
        (plots_dir / "boxplots_top1_30seeds.svg").replace(plots_dir / "boxplots_top1_3_recovered_seeds.svg")
        points = [
            {"family": family, "label": label, "kind": kind,
             "delta": row["ΔTop-1 (pp)"], "reduction": row["FLOPs ↓ (%)"]}
            for kind, family, label, row in [
                *[("comparison", family, "PBIL (1 epoch, mean)", main.loc[
                    (main["Cell"] == cell) & (main["Algorithm"] == MAIN[0])
                ].iloc[0]) for cell, family in zip(CELLS, ("CNN", "ViT"))],
                *[("headline", row["Family"], "PBIL (10 epochs)", row)
                  for row in extended.to_dict("records")],
            ]
        ]
        plot_p4_frontier(points, output / "plots/p4_frontier.svg")
    count = coverage.loc[coverage["method"] != L1, "candidate_evaluations"].sum()
    print(f"Validated {len(unified)} records. {count:,} main and ablation evaluations respected the FLOPs cap.")
    print(f"Tables: {tables}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    report(args.input, args.output or args.input, plots=not args.no_plots)
