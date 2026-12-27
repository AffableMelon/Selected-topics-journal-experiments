"""Stage 1: Resumable, SHA-256 verified search & mask generation across seeds/methods/targets."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from revision_experiments.ablation_variants import (
    METHOD_SPECS,
    filter_active_methods,
    resolve_methods,
    run_method_search,
)
from revision_experiments.second_order_saliency import compute_second_order_fisher_saliency
from revision_experiments.cifar100_protocol import (
    NUM_CLASSES,
    load_cifar100_datasets,
    load_dense_cifar100_model,
    make_proxy_batches,
)
from revision_experiments.manifest_utils import (
    atomic_write_json,
    atomic_write_text,
    cell_name,
    collect_environment_info,
    load_config,
    load_json_safe,
    parse_manifest,
    parse_seeds,
    revision_implementation_digest,
    sha256_bytes,
    sha256_file,
    verify_stage_manifest,
    write_stage_manifest,
)
from revision_experiments.soft_penalty_problem import RevisionPruningProblem
from src.problems.pruning import ARCHITECTURES
from src.problems.pruning_repair import PruningRepair


TRACE_COLUMNS = ("iteration", "evaluations_used", "best_so_far_fitness", "elapsed_time_sec")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Verified Stage 0 directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/revision/stage1"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--arch", default="all", help="resnet50, deit_small, or all.")
    parser.add_argument("--target", default="all", help="0.30, 0.50, 0.70, or all.")
    parser.add_argument(
        "--method",
        default="all",
        help="exp_a, exp_b, exp_c, all, or comma-separated method names.",
    )
    parser.add_argument("--seeds", default=None, help="Seed spec e.g. '1-15', '1-5', '6-10'.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--synthetic-data", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def _resolve_archs(arg: str, config: dict) -> list[str]:
    if arg == "all":
        return list(config["architectures"])
    items = [a.strip() for a in arg.split(",") if a.strip()]
    for a in items:
        if a not in ARCHITECTURES:
            raise ValueError(f"Unknown arch {a!r}")
    return items


def _resolve_targets(arg: str, config: dict) -> list[float]:
    if arg == "all":
        return [float(t) for t in config["target_reductions"]]
    return [float(t.strip()) for t in arg.split(",") if t.strip()]


def _valid_stage1_record(
    path: Path,
    output_dir: Path,
    existing_manifest: dict[str, str] | None,
    *,
    cell: str,
    method: str,
    seed: int,
    stage0_splits_sha: str,
    dense_ckpt_sha: str,
    expected_evals: int,
) -> dict | None:
    if not path.is_file():
        return None
    if existing_manifest is not None:
        rel = path.relative_to(output_dir).as_posix()
        expected_sha = existing_manifest.get(rel)
        if expected_sha is not None and sha256_file(path) != expected_sha:
            return None
    rec = load_json_safe(path)
    if not rec:
        return None
    checks = {
        "cell": cell,
        "method": method,
        "seed": seed,
        "stage0_splits_sha256": stage0_splits_sha,
        "dense_checkpoint_sha256": dense_ckpt_sha,
        "evaluations_used": expected_evals,
    }
    if any(rec.get(k) != v for k, v in checks.items()):
        return None
    mask = rec.get("final_mask")
    if not isinstance(mask, list) or not mask:
        return None
    if sha256_bytes(np.asarray(mask, dtype=np.uint8).tobytes()) != rec.get("final_mask_sha256"):
        return None
    return rec


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify Stage 0 manifest before trusting any Stage 0 artifacts
    verify_stage_manifest(input_dir, "stage0_manifest.sha256")
    stage0_meta = load_json_safe(input_dir / "stage0_meta.json")
    if not stage0_meta:
        raise RuntimeError(f"Missing stage0_meta.json in {input_dir}")
    splits = load_json_safe(input_dir / "splits.json")
    if not splits:
        raise RuntimeError(f"Missing splits.json in {input_dir}")
    stage0_splits_sha = sha256_file(input_dir / "splits.json")

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    synthetic_data = bool(args.synthetic_data or stage0_meta.get("synthetic_data", False))
    data_root = (args.data_root or Path(stage0_meta.get("data_root", "outputs/revision/data"))).resolve()
    ds = load_cifar100_datasets(
        data_root,
        input_size=int(config["input_size"]),
        download=not synthetic_data,
        synthetic_data=synthetic_data,
    )
    train_eval = ds["train_eval"]

    search_cfg = dict(config["search"])
    if args.smoke_test:
        smoke = config["smoke"]
        search_cfg["max_evals"] = int(smoke["max_evals"])
        search_cfg["pop_size"] = int(smoke["pop_size"])

    archs = _resolve_archs(args.arch, config)
    targets = _resolve_targets(args.target, config)
    methods = resolve_methods(args.method)
    seeds = parse_seeds(args.seeds or (config["smoke"]["seeds"] if args.smoke_test else config["seeds"]))
    ablation_target = float(config.get("ablation_target_reduction", 0.50))
    hybrid_target = float(config.get("hybrid_target_reduction", 0.70))

    existing_manifest = None
    manifest_file = output_dir / "stage1_manifest.sha256"
    if manifest_file.is_file() and not args.force:
        existing_manifest = parse_manifest(manifest_file)

    deadline = (time.monotonic() + 60.0 * args.max_minutes) if args.max_minutes else None
    stopped_early = False

    for arch in archs:
        dense_ckpt_path = input_dir / f"dense_{arch}.pt"
        dense_metrics = load_json_safe(input_dir / f"dense_{arch}_metrics.json")
        if not dense_ckpt_path.is_file() or not dense_metrics:
            raise FileNotFoundError(f"Missing dense checkpoint or metrics for {arch} in {input_dir}")
        dense_ckpt_sha = sha256_file(dense_ckpt_path)
        dense_model = load_dense_cifar100_model(dense_ckpt_path, arch, device=device)

        cal_batches = make_proxy_batches(
            train_eval,
            splits["calibration_indices"],
            int(config["batch_size"]),
            arch,
            device,
        )
        search_batches = make_proxy_batches(
            train_eval,
            splits["search_indices"],
            int(config["batch_size"]),
            arch,
            device,
        )

        fisher_saliency: np.ndarray | None = None
        for target in targets:
            cell = cell_name(arch, target)
            active_methods = filter_active_methods(
                methods, target, args.target, ablation_target, hybrid_target
            )
            if not active_methods:
                continue

            problem = RevisionPruningProblem(
                arch,
                target,
                cal_batches,
                search_batches,
                model=dense_model,
                class_indices=torch.arange(NUM_CLASSES, device=device),
                max_evals=int(search_cfg["max_evals"]),
                device=device,
                input_size=int(config["input_size"]),
                soft_penalty_gamma=float(search_cfg.get("soft_penalty_gamma", 100.0)),
            )
            if fisher_saliency is None:
                fisher_saliency = compute_second_order_fisher_saliency(
                    problem,
                    max_batches=search_cfg.get("fisher_calibration_batches"),
                )
            repair = PruningRepair(
                problem,
                saliency=fisher_saliency,
                min_bank_ratio=float(search_cfg.get("min_bank_ratio", 0.05)),
            )
            deterministic_cache: dict[str, dict] = {}

            for method in active_methods:
                spec = METHOD_SPECS[method]
                expected_evals = 1 if spec.kind == "baseline" else int(search_cfg["max_evals"])

                for seed in seeds:
                    if deadline is not None and time.monotonic() >= deadline:
                        stopped_early = True
                        break

                    out_json = output_dir / "masks" / cell / method / f"seed_{seed:02d}.json"
                    out_csv = out_json.with_suffix(".csv")
                    cached = None if args.force else _valid_stage1_record(
                        out_json,
                        output_dir,
                        existing_manifest,
                        cell=cell,
                        method=method,
                        seed=seed,
                        stage0_splits_sha=stage0_splits_sha,
                        dense_ckpt_sha=dense_ckpt_sha,
                        expected_evals=expected_evals,
                    )
                    if cached is not None:
                        if spec.deterministic_mask and method not in deterministic_cache:
                            deterministic_cache[method] = {
                                "best_solution": np.asarray(cached["final_mask"], dtype=np.int32),
                                "final_mask": np.asarray(cached["final_mask"], dtype=np.int32),
                                "unconstrained_best_mask": np.asarray(cached["unconstrained_best_mask"], dtype=np.int32),
                                "best_fitness": cached["best_fitness"],
                                "evaluations_used": cached["evaluations_used"],
                                "elapsed_time_sec": cached["search_seconds"],
                                "history": pd.DataFrame(cached["trajectory"]),
                                "unconstrained_flops": cached["unconstrained_flops"],
                                "unconstrained_violates_cap": cached["unconstrained_violates_cap"],
                                "unconstrained_empty_banks": cached["unconstrained_empty_banks"],
                                "unconstrained_violation_ratio": cached["unconstrained_violation_ratio"],
                                "was_projected_at_end": cached["was_projected_at_end"],
                                "feasibility": {
                                    "evaluations_used": cached["evaluations_used"],
                                    "budget_feasible_evaluations": cached["budget_feasible_evaluations"],
                                    "structural_feasible_evaluations": cached["structural_feasible_evaluations"],
                                    "infeasible_evaluations": cached["infeasible_evaluations"],
                                    "budget_feasibility_rate_pct": cached["budget_feasibility_rate_pct"],
                                    "structural_feasibility_rate_pct": cached["structural_feasibility_rate_pct"],
                                },
                            }
                        continue

                    if spec.deterministic_mask and method in deterministic_cache:
                        res = deterministic_cache[method]
                        reused = True
                    else:
                        with problem.masked_search():
                            res = run_method_search(method, problem, repair, search_cfg, seed)
                        reused = False
                        if spec.deterministic_mask:
                            deterministic_cache[method] = res

                    final_mask = np.asarray(res["final_mask"], dtype=np.int32)
                    unconstrained_mask = np.asarray(res["unconstrained_best_mask"], dtype=np.int32)
                    flops = int(problem.flops(final_mask))
                    params = int(problem.parameter_count(final_mask))
                    if flops > problem.flops_cap or np.any(problem.layout.counts(final_mask) == 0):
                        raise RuntimeError(f"Final mask for {cell}/{method}/seed_{seed} violated hard cap or bank constraint")

                    feas = res["feasibility"]
                    trajectory = res["history"][list(TRACE_COLUMNS)].to_dict("records")
                    record = {
                        "schema_version": 1,
                        "stage": "stage1",
                        "dataset": "cifar100",
                        "architecture": arch,
                        "target_reduction": float(target),
                        "cell": cell,
                        "method": method,
                        "method_label": spec.label,
                        "seed": int(seed),
                        "stage0_splits_sha256": stage0_splits_sha,
                        "dense_checkpoint_sha256": dense_ckpt_sha,
                        "smoke_test": bool(args.smoke_test),
                        "deterministic_mask": bool(spec.deterministic_mask),
                        "search_reused": bool(reused),
                        "enforce_hard_cap": bool(spec.enforce_hard_cap),
                        "two_sided_penalty": bool(spec.two_sided_penalty),
                        "budget_centered_prior": bool(spec.budget_centered_prior),
                        "soft_penalty_gamma": float(search_cfg.get("soft_penalty_gamma", 100.0)),
                        "evaluations_used": int(res["evaluations_used"]),
                        "budget_feasible_evaluations": int(feas["budget_feasible_evaluations"]),
                        "structural_feasible_evaluations": int(feas["structural_feasible_evaluations"]),
                        "infeasible_evaluations": int(feas["infeasible_evaluations"]),
                        "budget_feasibility_rate_pct": float(feas["budget_feasibility_rate_pct"]),
                        "structural_feasibility_rate_pct": float(feas["structural_feasibility_rate_pct"]),
                        "best_fitness": float(res["best_fitness"]),
                        "search_seconds": float(res["elapsed_time_sec"]),
                        "base_flops": int(problem.base_flops),
                        "flops_cap": int(problem.flops_cap),
                        "flops": flops,
                        "gflops": flops / 1e9,
                        "flops_reduction_pct": 100.0 * (1.0 - flops / problem.base_flops),
                        "base_parameters": int(problem.base_parameters),
                        "parameters": params,
                        "parameters_m": params / 1e6,
                        "parameter_reduction_pct": 100.0 * (1.0 - params / problem.base_parameters),
                        "unconstrained_flops": int(res["unconstrained_flops"]),
                        "unconstrained_violates_cap": bool(res["unconstrained_violates_cap"]),
                        "unconstrained_empty_banks": int(res["unconstrained_empty_banks"]),
                        "unconstrained_violation_ratio": float(res["unconstrained_violation_ratio"]),
                        "was_projected_at_end": bool(res["was_projected_at_end"]),
                        "final_mask": final_mask.tolist(),
                        "final_mask_sha256": sha256_bytes(final_mask.astype(np.uint8).tobytes()),
                        "unconstrained_best_mask": unconstrained_mask.tolist(),
                        "trajectory": trajectory,
                    }
                    atomic_write_json(out_json, record)
                    csv_text = pd.DataFrame(trajectory, columns=list(TRACE_COLUMNS)).to_csv(index=False)
                    atomic_write_text(out_csv, csv_text)
                    print(
                        f"[Stage 1] {cell} | {method} | seed={seed:02d} | "
                        f"fit={record['best_fitness']:.2f} | "
                        f"FLOPs↓={record['flops_reduction_pct']:.2f}% | "
                        f"feas={record['budget_feasibility_rate_pct']:.1f}% | "
                        f"unconstrained_viol={record['unconstrained_violates_cap']} | "
                        f"{record['search_seconds']:.1f}s",
                        flush=True,
                    )
                if stopped_early:
                    break
            del problem, repair
            if stopped_early:
                break
        del dense_model, cal_batches, search_batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if stopped_early:
            break

    meta = {
        "stage": "stage1_search_and_masks",
        "dataset": "cifar100",
        "smoke_test": bool(args.smoke_test),
        "synthetic_data": bool(synthetic_data),
        "data_root": str(data_root),
        "stage0_splits_sha256": stage0_splits_sha,
        "search_config": search_cfg,
        "stopped_early": bool(stopped_early),
        "implementation_sha256": revision_implementation_digest(),
        "environment": collect_environment_info(device),
    }
    manifest_path = write_stage_manifest(
        output_dir,
        "stage1_manifest.sha256",
        meta_name="stage1_meta.json",
        metadata=meta,
    )
    print(f"[Stage 1] Complete (stopped_early={stopped_early}). Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
