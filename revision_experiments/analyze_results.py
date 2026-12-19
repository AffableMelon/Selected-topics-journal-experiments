"""Statistical analysis, Win/Tie/Loss tables, and LaTeX table generator for revision experiments."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from revision_experiments.ablation_variants import (
    EXP_A_METHODS,
    EXP_B_METHODS,
    EXP_C_METHODS,
    METHOD_SPECS,
)
from revision_experiments.manifest_utils import (
    atomic_write_json,
    atomic_write_text,
    cell_name,
    load_json_safe,
    verify_stage_manifest,
)
from src.utils.stats import paired_wilcoxon


def holm_bonferroni(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni step-down correction while preserving NaN positions."""
    raw = np.asarray(p_values, dtype=float)
    adjusted = np.full(raw.shape, np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(raw))
    if valid.size == 0:
        return adjusted
    order = valid[np.argsort(raw[valid], kind="mergesort")]
    m = len(order)
    scaled = (m - np.arange(m)) * raw[order]
    corrected = np.minimum(1.0, np.maximum.accumulate(scaled))
    adjusted[order] = corrected
    return adjusted


def load_stage2_records(stage2_dirs: list[Path], *, verify_manifests: bool = True) -> list[dict[str, Any]]:
    """Verify Stage 2 manifests and merge per-seed records without silent duplicates."""
    seen: dict[tuple[str, str, int], dict[str, Any]] = {}
    for directory in stage2_dirs:
        directory = Path(directory).resolve()
        if verify_manifests:
            verify_stage_manifest(directory, "stage2_manifest.sha256")
        results_root = directory / "results"
        if not results_root.is_dir():
            continue
        for json_path in sorted(results_root.glob("*/*/seed_*.json")):
            rec = load_json_safe(json_path)
            if not rec:
                raise RuntimeError(f"Invalid JSON record: {json_path}")
            key = (str(rec["cell"]), str(rec["method"]), int(rec["seed"]))
            if key in seen:
                if seen[key].get("final_mask_sha256") != rec.get("final_mask_sha256") or not np.isclose(
                    seen[key]["pruned_top1_pct"], rec["pruned_top1_pct"]
                ):
                    raise RuntimeError(f"Conflicting duplicate Stage 2 record for {key}")
                continue
            seen[key] = rec
    return list(seen.values())


def _mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, sd


def _paired_wilcoxon_metric(
    cand_by_seed: dict[int, dict[str, Any]],
    ref_by_seed: dict[int, dict[str, Any]],
    field: str,
) -> tuple[int, float, float]:
    common = sorted(cand_by_seed.keys() & ref_by_seed.keys())
    if len(common) < 2:
        return len(common), float("nan"), float("nan")
    diffs = np.asarray(
        [float(cand_by_seed[s][field]) - float(ref_by_seed[s][field]) for s in common],
        dtype=float,
    )
    pval = paired_wilcoxon(np.round(diffs, 10))
    return len(common), float(pval), float(np.mean(diffs))


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if np.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _format_pm(mean: float | None, sd: float | None, decimals: int = 2) -> str:
    if mean is None or not np.isfinite(mean):
        return "--"
    sd_val = 0.0 if (sd is None or not np.isfinite(sd)) else float(sd)
    return f"{mean:.{decimals}f} $\\pm$ {sd_val:.{decimals}f}"


def _format_p(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.4f}"


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _aggregate_method_rows(records: list[dict[str, Any]]) -> dict[str, Any]:
    top1_m, top1_sd = _mean_sd([r["pruned_top1_pct"] for r in records])
    top5_m, top5_sd = _mean_sd([r["pruned_top5_pct"] for r in records])
    d_top1_m, d_top1_sd = _mean_sd([r["dense_top1_pct"] for r in records])
    d_top5_m, d_top5_sd = _mean_sd([r["dense_top5_pct"] for r in records])
    delta1_m, delta1_sd = _mean_sd([r["delta_top1_pp"] for r in records])
    delta5_m, delta5_sd = _mean_sd([r["delta_top5_pp"] for r in records])
    gflops_m, gflops_sd = _mean_sd([r["gflops"] for r in records])
    fred_m, fred_sd = _mean_sd([r["flops_reduction_pct"] for r in records])
    params_m, params_sd = _mean_sd([r["parameters_m"] for r in records])
    pred_m, pred_sd = _mean_sd([r["parameter_reduction_pct"] for r in records])
    lat_m, lat_sd = _mean_sd([r["pruned_latency_ms"] for r in records])
    dlat_m, _ = _mean_sd([r["dense_latency_ms"] for r in records])
    spd_m, spd_sd = _mean_sd([r["speedup"] for r in records])
    feas_m, feas_sd = _mean_sd([r["budget_feasibility_rate_pct"] for r in records])
    sfeas_m, sfeas_sd = _mean_sd([r["structural_feasibility_rate_pct"] for r in records])
    viol_rate = 100.0 * float(np.mean([1.0 if r["unconstrained_violates_cap"] else 0.0 for r in records]))
    viol_ratio_m, viol_ratio_sd = _mean_sd([100.0 * r["unconstrained_violation_ratio"] for r in records])

    return {
        "n_seeds": len(records),
        "dense_top1_mean": d_top1_m,
        "dense_top1_sd": d_top1_sd,
        "dense_top5_mean": d_top5_m,
        "dense_top5_sd": d_top5_sd,
        "top1_mean": top1_m,
        "top1_sd": top1_sd,
        "top5_mean": top5_m,
        "top5_sd": top5_sd,
        "delta_top1_mean": delta1_m,
        "delta_top1_sd": delta1_sd,
        "delta_top5_mean": delta5_m,
        "delta_top5_sd": delta5_sd,
        "gflops_mean": gflops_m,
        "gflops_sd": gflops_sd,
        "flops_reduction_mean": fred_m,
        "flops_reduction_sd": fred_sd,
        "params_m_mean": params_m,
        "params_m_sd": params_sd,
        "params_reduction_mean": pred_m,
        "params_reduction_sd": pred_sd,
        "dense_latency_ms": dlat_m,
        "latency_ms_mean": lat_m,
        "latency_ms_sd": lat_sd,
        "speedup_mean": spd_m,
        "speedup_sd": spd_sd,
        "budget_feasibility_mean": feas_m,
        "budget_feasibility_sd": feas_sd,
        "structural_feasibility_mean": sfeas_m,
        "structural_feasibility_sd": sfeas_sd,
        "unconstrained_violation_rate_pct": viol_rate,
        "unconstrained_excess_pct_mean": viol_ratio_m,
        "unconstrained_excess_pct_sd": viol_ratio_sd,
    }


def _summarize_against_reference(
    grouped: dict[tuple[str, str], dict[int, dict[str, Any]]],
    cells: list[str],
    methods: tuple[str, ...],
    ref_method: str,
    *,
    expected_seeds: int | None,
    ref_suffix: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell in cells:
        ref_by_seed = grouped.get((cell, ref_method), {})
        cell_rows: list[dict[str, Any]] = []
        raw_pvals: list[float] = []
        raw_indices: list[int] = []
        for method in methods:
            by_seed = grouped.get((cell, method), {})
            if not by_seed:
                continue
            agg = _aggregate_method_rows(list(by_seed.values()))
            if expected_seeds is not None and agg["n_seeds"] != expected_seeds:
                raise RuntimeError(f"Expected {expected_seeds} seeds for ({cell}, {method}), got {agg['n_seeds']}")
            sample_rec = next(iter(by_seed.values()))
            if method == ref_method or not ref_by_seed:
                n_paired, pval, mean_diff = 0, float("nan"), float("nan")
            else:
                n_paired, pval, mean_diff = _paired_wilcoxon_metric(ref_by_seed, by_seed, "pruned_top1_pct")
            row = {
                "cell": cell,
                "architecture": sample_rec["architecture"],
                "target_reduction": sample_rec["target_reduction"],
                "variant": method,
                "variant_label": METHOD_SPECS[method].label,
                **agg,
                f"paired_seeds_vs_{ref_suffix}": n_paired,
                f"top1_gain_{ref_suffix}_minus_variant_pp": mean_diff,
                f"wilcoxon_p_vs_{ref_suffix}": pval,
                f"holm_p_vs_{ref_suffix}": float("nan"),
            }
            if np.isfinite(pval):
                raw_indices.append(len(cell_rows))
                raw_pvals.append(pval)
            cell_rows.append(row)
        if raw_pvals:
            holm_vals = holm_bonferroni(raw_pvals)
            for idx, hp in zip(raw_indices, holm_vals):
                cell_rows[idx][f"holm_p_vs_{ref_suffix}"] = float(hp)
        rows.extend(cell_rows)
    return rows


def analyze_all(
    records: list[dict[str, Any]],
    output_dir: Path,
    *,
    expected_seeds: int | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Group by (cell, method) -> {seed: record}
    grouped: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for rec in records:
        grouped.setdefault((str(rec["cell"]), str(rec["method"])), {})[int(rec["seed"])] = rec

    # 1. Tidy per-seed CSV
    per_seed_fields = [
        "dataset", "architecture", "target_reduction", "cell", "method", "seed",
        "dense_top1_pct", "dense_top5_pct", "pruned_top1_pct", "pruned_top5_pct",
        "delta_top1_pp", "delta_top5_pp", "base_gflops", "gflops", "flops_reduction_pct",
        "base_parameters_m", "parameters_m", "parameter_reduction_pct",
        "dense_latency_ms", "pruned_latency_ms", "speedup",
        "budget_feasibility_rate_pct", "structural_feasibility_rate_pct",
        "unconstrained_violates_cap", "unconstrained_violation_ratio", "was_projected_at_end",
        "best_fitness", "evaluations_used", "search_seconds", "recovery_seconds",
    ]
    sorted_records = sorted(records, key=lambda r: (r["cell"], r["method"], int(r["seed"])))
    _write_csv(output_dir / "per_seed_all.csv", sorted_records, per_seed_fields)

    # 2. Experiment A Summary & Statistical Tests
    exp_a_cells = sorted({
        str(r["cell"]) for r in records if r["method"] in EXP_A_METHODS
    })
    exp_a_rows: list[dict[str, Any]] = []
    wtl_records: list[dict[str, Any]] = []

    for cell in exp_a_cells:
        ref_by_seed = grouped.get((cell, "sg_pbil_ls"), {})
        cell_rows: list[dict[str, Any]] = []
        raw_pvals: list[float] = []
        raw_indices: list[int] = []

        for method in EXP_A_METHODS:
            by_seed = grouped.get((cell, method), {})
            if not by_seed:
                continue
            agg = _aggregate_method_rows(list(by_seed.values()))
            if expected_seeds is not None and agg["n_seeds"] != expected_seeds:
                raise RuntimeError(f"Expected {expected_seeds} seeds for ({cell}, {method}), got {agg['n_seeds']}")

            sample_rec = next(iter(by_seed.values()))
            if method == "sg_pbil_ls" or not ref_by_seed:
                n_paired, pval, mean_diff = 0, float("nan"), float("nan")
            else:
                n_paired, pval, mean_diff = _paired_wilcoxon_metric(ref_by_seed, by_seed, "pruned_top1_pct")

            row = {
                "cell": cell,
                "architecture": sample_rec["architecture"],
                "target_reduction": sample_rec["target_reduction"],
                "method": method,
                "method_label": METHOD_SPECS[method].label,
                **agg,
                "paired_seeds_vs_sg_pbil_ls": n_paired,
                "top1_diff_sg_minus_method_pp": mean_diff,
                "wilcoxon_p_vs_sg_pbil_ls": pval,
                "holm_p_cell": float("nan"),
                "holm_p_global": float("nan"),
            }
            if np.isfinite(pval):
                raw_indices.append(len(cell_rows))
                raw_pvals.append(pval)
            cell_rows.append(row)

        if raw_pvals:
            holm_cell = holm_bonferroni(raw_pvals)
            for idx, hp in zip(raw_indices, holm_cell):
                cell_rows[idx]["holm_p_cell"] = float(hp)
        exp_a_rows.extend(cell_rows)

    # Global Holm-Bonferroni across all Exp A comparisons
    global_idx = [i for i, r in enumerate(exp_a_rows) if np.isfinite(r["wilcoxon_p_vs_sg_pbil_ls"])]
    if global_idx:
        holm_glob = holm_bonferroni([exp_a_rows[i]["wilcoxon_p_vs_sg_pbil_ls"] for i in global_idx])
        for i, hp in zip(global_idx, holm_glob):
            exp_a_rows[i]["holm_p_global"] = float(hp)

    # Win / Tie / Loss summary across all (Architecture x FLOPs Target) cells
    for method in EXP_A_METHODS:
        if method == "sg_pbil_ls":
            continue
        w_raw = t_raw = l_raw = 0
        w_holm = t_holm = l_holm = 0
        for row in exp_a_rows:
            if row["method"] != method:
                continue
            p_raw = row["wilcoxon_p_vs_sg_pbil_ls"]
            p_holm = row["holm_p_cell"]
            diff = row["top1_diff_sg_minus_method_pp"]
            if np.isfinite(p_raw) and p_raw < 0.05:
                if diff > 0:
                    w_raw += 1
                elif diff < 0:
                    l_raw += 1
                else:
                    t_raw += 1
            else:
                t_raw += 1

            if np.isfinite(p_holm) and p_holm < 0.05:
                if diff > 0:
                    w_holm += 1
                elif diff < 0:
                    l_holm += 1
                else:
                    t_holm += 1
            else:
                t_holm += 1

        wtl_records.append({
            "baseline": method,
            "baseline_label": METHOD_SPECS[method].label,
            "cells_compared": w_raw + t_raw + l_raw,
            "wins_raw_p05": w_raw,
            "ties_raw_p05": t_raw,
            "losses_raw_p05": l_raw,
            "wtl_raw": f"{w_raw}/{t_raw}/{l_raw}",
            "wins_holm_p05": w_holm,
            "ties_holm_p05": t_holm,
            "losses_holm_p05": l_holm,
            "wtl_holm": f"{w_holm}/{t_holm}/{l_holm}",
        })

    if exp_a_rows:
        _write_csv(output_dir / "summary_exp_a.csv", exp_a_rows, list(exp_a_rows[0].keys()))
    if wtl_records:
        _write_csv(output_dir / "win_tie_loss.csv", wtl_records, list(wtl_records[0].keys()))

    # 3. Experiment B 4-Row Ablation Summary & Statistical Tests
    exp_b_cells = sorted({
        str(r["cell"]) for r in records if r["method"] in EXP_B_METHODS
    })
    exp_b_rows = _summarize_against_reference(
        grouped,
        exp_b_cells,
        EXP_B_METHODS,
        "ablation_d_full_sg_pbil_ls",
        expected_seeds=expected_seeds,
        ref_suffix="full",
    )
    if exp_b_rows:
        _write_csv(output_dir / "summary_exp_b.csv", exp_b_rows, list(exp_b_rows[0].keys()))

    # 4. Experiment C: Optional Hybridization Ablation (PBIL + DE/SA at >= 70% FLOPs reduction)
    exp_c_cells = sorted({
        str(r["cell"])
        for r in records
        if r["method"] in EXP_C_METHODS and float(r["target_reduction"]) >= 0.70 - 1e-6
    })
    exp_c_rows = _summarize_against_reference(
        grouped,
        exp_c_cells,
        ("sg_pbil_ls",) + EXP_C_METHODS,
        "sg_pbil_ls",
        expected_seeds=expected_seeds,
        ref_suffix="sg",
    )
    if exp_c_rows:
        _write_csv(output_dir / "summary_exp_c_hybrid.csv", exp_c_rows, list(exp_c_rows[0].keys()))

    # 5. Generate LaTeX Tables
    atomic_write_text(output_dir / "summary_exp_a.tex", _render_exp_a_latex(exp_a_rows))
    atomic_write_text(output_dir / "summary_exp_b.tex", _render_exp_b_latex(exp_b_rows))
    if exp_c_rows:
        atomic_write_text(output_dir / "summary_exp_c_hybrid.tex", _render_exp_c_latex(exp_c_rows))
    atomic_write_text(output_dir / "win_tie_loss.tex", _render_wtl_latex(wtl_records))

    report = _sanitize_json({
        "total_records": len(records),
        "exp_a_cells": exp_a_cells,
        "exp_b_cells": exp_b_cells,
        "exp_c_cells": exp_c_cells,
        "exp_a_summary": exp_a_rows,
        "exp_b_summary": exp_b_rows,
        "exp_c_hybrid_summary": exp_c_rows,
        "win_tie_loss": wtl_records,
    })
    atomic_write_json(output_dir / "stats_report.json", report, indent=2)
    atomic_write_text(output_dir / "summary_report.md", _render_markdown_summary(report))
    return report


def _render_exp_a_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        "% Experiment A: SOTA Structural Pruning Benchmark on CIFAR-100 (Mean +/- SD)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{CIFAR-100 structural pruning benchmark across 15 seeds (Mean $\\pm$ SD). "
        "Wilcoxon $p$-values compare each baseline against SG-PBIL-LS (Holm-Bonferroni corrected within cell).}",
        "\\label{tab:cifar100_exp_a}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "Cell & Method & Top-1 (\\%) & Top-5 (\\%) & FLOPs (G) & FLOPs $\\downarrow$ (\\%) & Params (M) & Params $\\downarrow$ (\\%) & Latency (ms) & Holm $p$ \\\\",
        "\\midrule",
    ]
    prev_cell = None
    for r in rows:
        if prev_cell is not None and r["cell"] != prev_cell:
            lines.append("\\midrule")
        prev_cell = r["cell"]
        cell_disp = r["cell"].replace("_", "\\_")
        lines.append(
            f"{cell_disp} & {r['method_label']} & "
            f"{_format_pm(r['top1_mean'], r['top1_sd'])} & "
            f"{_format_pm(r['top5_mean'], r['top5_sd'])} & "
            f"{_format_pm(r['gflops_mean'], r['gflops_sd'], 3)} & "
            f"{_format_pm(r['flops_reduction_mean'], r['flops_reduction_sd'], 2)} & "
            f"{_format_pm(r['params_m_mean'], r['params_m_sd'], 2)} & "
            f"{_format_pm(r['params_reduction_mean'], r['params_reduction_sd'], 2)} & "
            f"{_format_pm(r['latency_ms_mean'], r['latency_ms_sd'], 2)} & "
            f"{_format_p(r['holm_p_cell'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}", ""])
    return "\n".join(lines)


def _render_exp_b_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        "% Experiment B: Soft-Penalty vs. Hard-Repair 4-Row Ablation (Mean +/- SD)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Component ablation at 50\\% FLOPs reduction on CIFAR-100 across 15 seeds (Mean $\\pm$ SD).}",
        "\\label{tab:cifar100_exp_b}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Cell & Variant & Top-1 (\\%) & Top-5 (\\%) & FLOPs (G) & Params (M) & Feas. Rate (\\%) & Unconstr. Viol. (\\%) & Holm $p$ vs (d) \\\\",
        "\\midrule",
    ]
    prev_cell = None
    for r in rows:
        if prev_cell is not None and r["cell"] != prev_cell:
            lines.append("\\midrule")
        prev_cell = r["cell"]
        cell_disp = r["cell"].replace("_", "\\_")
        lines.append(
            f"{cell_disp} & {r['variant_label']} & "
            f"{_format_pm(r['top1_mean'], r['top1_sd'])} & "
            f"{_format_pm(r['top5_mean'], r['top5_sd'])} & "
            f"{_format_pm(r['gflops_mean'], r['gflops_sd'], 3)} & "
            f"{_format_pm(r['params_m_mean'], r['params_m_sd'], 2)} & "
            f"{_format_pm(r['budget_feasibility_mean'], r['budget_feasibility_sd'], 1)} & "
            f"{r['unconstrained_violation_rate_pct']:.1f} & "
            f"{_format_p(r['holm_p_vs_full'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}", ""])
    return "\n".join(lines)


def _render_exp_c_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        "% Experiment C: Hybridization Ablation (PBIL + DE/rand/1/bin vs SA at >=70% FLOPs Reduction)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Hybridization ablation at $\\ge 70\\%$ FLOPs reduction on CIFAR-100 across 15 seeds (Mean $\\pm$ SD). "
        "Wilcoxon $p$-values compare each hybrid against SG-PBIL-LS (Holm-Bonferroni corrected within cell).}",
        "\\label{tab:cifar100_exp_c_hybrid}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Cell & Variant & Top-1 (\\%) & Top-5 (\\%) & FLOPs (G) & Params (M) & Latency (ms) & $\\Delta$ Top-1 vs SG (pp) & Holm $p$ \\\\",
        "\\midrule",
    ]
    prev_cell = None
    for r in rows:
        if prev_cell is not None and r["cell"] != prev_cell:
            lines.append("\\midrule")
        prev_cell = r["cell"]
        cell_disp = r["cell"].replace("_", "\\_")
        gain = r["top1_gain_sg_minus_variant_pp"]
        gain_str = f"{-gain:+.2f}" if gain is not None and np.isfinite(gain) else "--"
        lines.append(
            f"{cell_disp} & {r['variant_label']} & "
            f"{_format_pm(r['top1_mean'], r['top1_sd'])} & "
            f"{_format_pm(r['top5_mean'], r['top5_sd'])} & "
            f"{_format_pm(r['gflops_mean'], r['gflops_sd'], 3)} & "
            f"{_format_pm(r['params_m_mean'], r['params_m_sd'], 2)} & "
            f"{_format_pm(r['latency_ms_mean'], r['latency_ms_sd'], 2)} & "
            f"{gain_str} & "
            f"{_format_p(r['holm_p_vs_sg'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}", ""])
    return "\n".join(lines)


def _render_wtl_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        "% Win / Tie / Loss Summary Table (SG-PBIL-LS vs Baselines, Wilcoxon p < 0.05)",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Win / Tie / Loss (+/=/$-$) of SG-PBIL-LS against each baseline across all (Architecture $\\times$ FLOPs Target) cells at Wilcoxon $p < 0.05$.}",
        "\\label{tab:cifar100_wtl}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Baseline & Cells & W/T/L (Raw $p<0.05$) & W/T/L (Holm $p<0.05$) \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['baseline_label']} & {r['cells_compared']} & {r['wtl_raw']} & {r['wtl_holm']} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def _render_markdown_summary(report: dict[str, Any]) -> str:
    lines = ["# Revision Experiments Statistical Summary", ""]
    lines.append(f"Total verified per-seed records: **{report['total_records']}**")
    lines.append("")
    if report["win_tie_loss"]:
        lines.append("## Win / Tie / Loss (SG-PBIL-LS vs Baselines, p < 0.05)")
        lines.append("| Baseline | Cells | W/T/L (Raw) | W/T/L (Holm) |")
        lines.append("|---|---:|---|---|")
        for r in report["win_tie_loss"]:
            lines.append(f"| {r['baseline_label']} | {r['cells_compared']} | {r['wtl_raw']} | {r['wtl_holm']} |")
        lines.append("")
    if report["exp_b_summary"]:
        lines.append("## Experiment B: 4-Row Component Ablation")
        lines.append("| Cell | Variant | Top-1 (%) | Feas. Rate (%) | Unconstr. Viol. (%) | Holm p |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for r in report["exp_b_summary"]:
            hp = r["holm_p_vs_full"]
            hp_str = f"{hp:.4g}" if hp is not None and np.isfinite(hp) else "--"
            lines.append(
                f"| {r['cell']} | {r['variant_label']} | {r['top1_mean']:.2f} ± {r['top1_sd']:.2f} | "
                f"{r['budget_feasibility_mean']:.1f} | {r['unconstrained_violation_rate_pct']:.1f} | "
                f"{hp_str} |"
            )
        lines.append("")
    if report.get("exp_c_hybrid_summary"):
        lines.append("## Experiment C: Hybridization Ablation (>=70% FLOPs Reduction)")
        lines.append("| Cell | Variant | Top-1 (%) | Top-5 (%) | Latency (ms) | Holm p vs SG |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for r in report["exp_c_hybrid_summary"]:
            hp = r["holm_p_vs_sg"]
            hp_str = f"{hp:.4g}" if hp is not None and np.isfinite(hp) else "--"
            lines.append(
                f"| {r['cell']} | {r['variant_label']} | {r['top1_mean']:.2f} ± {r['top1_sd']:.2f} | "
                f"{r['top5_mean']:.2f} ± {r['top5_sd']:.2f} | {r['latency_ms_mean']:.2f} ± {r['latency_ms_sd']:.2f} | "
                f"{hp_str} |"
            )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/revision/stage3"))
    parser.add_argument("--expected-seeds", type=int, default=None)
    parser.add_argument("--skip-manifest-check", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    records = load_stage2_records(args.stage2_dirs, verify_manifests=not args.skip_manifest_check)
    if not records:
        raise RuntimeError("No Stage 2 records found")
    report = analyze_all(records, args.output_dir, expected_seeds=args.expected_seeds)
    print(f"Analyzed {report['total_records']} records -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
