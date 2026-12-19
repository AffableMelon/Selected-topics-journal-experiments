"""Stage 2: Resumable physical pruning, recovery fine-tuning, and T4 latency/accuracy evaluation."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from revision_experiments.ablation_variants import filter_active_methods, resolve_methods
from revision_experiments.cifar100_protocol import (
    NUM_CLASSES,
    evaluate_top1_top5,
    load_cifar100_datasets,
    load_dense_cifar100_model,
    make_proxy_batches,
    measure_latency_ms,
    recover_pruned_cifar100,
)
from revision_experiments.manifest_utils import (
    atomic_write_json,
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
from src.problems.pruning import ARCHITECTURES, StructuralPruningProblem


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage0-dir", type=Path, required=True, help="Verified Stage 0 directory.")
    parser.add_argument(
        "--stage1-dir",
        type=Path,
        nargs="+",
        required=True,
        help="One or more verified Stage 1 directories.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/revision/stage2"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--arch", default="all", help="resnet50, deit_small, or all.")
    parser.add_argument("--target", default="all", help="0.30, 0.50, 0.70, or all.")
    parser.add_argument("--method", default="all", help="exp_a, exp_b, exp_c, all, or comma-separated.")
    parser.add_argument("--seeds", default=None, help="Seed spec e.g. '1-15', '1-5'.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--synthetic-data", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def _index_stage1_masks(stage1_dirs: list[Path]) -> dict[tuple[str, str, int], tuple[Path, dict]]:
    indexed: dict[tuple[str, str, int], tuple[Path, dict]] = {}
    for s1_dir in stage1_dirs:
        s1_dir = s1_dir.resolve()
        verify_stage_manifest(s1_dir, "stage1_manifest.sha256")
        masks_root = s1_dir / "masks"
        if not masks_root.is_dir():
            continue
        for json_path in sorted(masks_root.glob("*/*/seed_*.json")):
            rec = load_json_safe(json_path)
            if not rec:
                continue
            key = (str(rec["cell"]), str(rec["method"]), int(rec["seed"]))
            if key in indexed:
                existing_rec = indexed[key][1]
                if existing_rec.get("final_mask_sha256") != rec.get("final_mask_sha256"):
                    raise RuntimeError(f"Conflicting duplicate Stage 1 mask for {key}")
                continue
            indexed[key] = (json_path, rec)
    return indexed


def _valid_stage2_record(
    path: Path,
    output_dir: Path,
    existing_manifest: dict[str, str] | None,
    *,
    cell: str,
    method: str,
    seed: int,
    stage1_mask_sha: str,
) -> bool:
    if not path.is_file():
        return False
    if existing_manifest is not None:
        rel = path.relative_to(output_dir).as_posix()
        expected = existing_manifest.get(rel)
        if expected is not None and sha256_file(path) != expected:
            return False
    rec = load_json_safe(path)
    if not rec:
        return False
    return (
        rec.get("cell") == cell
        and rec.get("method") == method
        and rec.get("seed") == seed
        and rec.get("final_mask_sha256") == stage1_mask_sha
        and isinstance(rec.get("pruned_top1_pct"), (int, float))
        and isinstance(rec.get("pruned_latency_ms"), (int, float))
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    stage0_dir = args.stage0_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    verify_stage_manifest(stage0_dir, "stage0_manifest.sha256")
    stage0_meta = load_json_safe(stage0_dir / "stage0_meta.json")
    splits = load_json_safe(stage0_dir / "splits.json")
    if not stage0_meta or not splits:
        raise RuntimeError(f"Invalid Stage 0 metadata/splits in {stage0_dir}")
    stage0_splits_sha = sha256_file(stage0_dir / "splits.json")

    stage1_index = _index_stage1_masks(args.stage1_dir)
    if not stage1_index:
        raise RuntimeError("No Stage 1 masks found across provided --stage1-dir paths")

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
        crop_scale=tuple(config["recovery"]["crop_scale"]),
        download=not synthetic_data,
        synthetic_data=synthetic_data,
    )
    train_eval = ds["train_eval"]
    train_aug = ds["train_aug"]
    test_ds = ds["test"]

    smoke = config["smoke"]
    eval_limit = int(smoke["eval_batch_limit"]) if args.smoke_test else None
    lat_cfg = config["latency"]
    lat_batch = int(smoke["latency_batch_size"]) if args.smoke_test else int(lat_cfg["batch_size"])
    lat_warm = int(smoke["latency_warmup"]) if args.smoke_test else int(lat_cfg["warmup"])
    lat_timed = int(smoke["latency_timed"]) if args.smoke_test else int(lat_cfg["timed"])

    test_loader = DataLoader(
        test_ds,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=0 if args.smoke_test else int(config["recovery"].get("num_workers", 2)),
        pin_memory=bool(device.type == "cuda"),
    )

    archs = list(config["architectures"]) if args.arch == "all" else [a.strip() for a in args.arch.split(",")]
    for a in archs:
        if a not in ARCHITECTURES:
            raise ValueError(f"Unknown arch {a!r}")
    targets = (
        [float(t) for t in config["target_reductions"]]
        if args.target == "all"
        else [float(t.strip()) for t in args.target.split(",")]
    )
    methods = resolve_methods(args.method)
    seeds = parse_seeds(args.seeds or (smoke["seeds"] if args.smoke_test else config["seeds"]))
    ablation_target = float(config.get("ablation_target_reduction", 0.50))
    hybrid_target = float(config.get("hybrid_target_reduction", 0.70))

    existing_manifest = None
    manifest_file = output_dir / "stage2_manifest.sha256"
    if manifest_file.is_file() and not args.force:
        existing_manifest = parse_manifest(manifest_file)

    deadline = (time.monotonic() + 60.0 * args.max_minutes) if args.max_minutes else None
    stopped_early = False

    for arch in archs:
        dense_ckpt_path = stage0_dir / f"dense_{arch}.pt"
        dense_metrics_s0 = load_json_safe(stage0_dir / f"dense_{arch}_metrics.json")
        if not dense_ckpt_path.is_file() or not dense_metrics_s0:
            raise FileNotFoundError(f"Missing dense {arch} files in {stage0_dir}")
        dense_ckpt_sha = sha256_file(dense_ckpt_path)
        teacher_model = load_dense_cifar100_model(dense_ckpt_path, arch, device=device)
        if arch == "resnet50":
            teacher_model.to(memory_format=torch.channels_last)
        teacher_model.requires_grad_(False).eval()

        # Measure dense baseline latency on this exact device for strictly matched speedup
        dense_ref_path = output_dir / f"dense_eval_{arch}.json"
        dense_ref = None if args.force else load_json_safe(dense_ref_path)
        if not dense_ref or dense_ref.get("dense_checkpoint_sha256") != dense_ckpt_sha:
            dense_acc = evaluate_top1_top5(teacher_model, test_loader, device, arch, batch_limit=eval_limit)
            dense_lat = measure_latency_ms(
                teacher_model,
                device,
                arch,
                batch_size=lat_batch,
                input_size=int(config["input_size"]),
                warmup=lat_warm,
                timed=lat_timed,
            )
            dense_ref = {
                "architecture": arch,
                "dense_checkpoint_sha256": dense_ckpt_sha,
                "dense_top1_pct": float(dense_acc["top1_pct"]),
                "dense_top5_pct": float(dense_acc["top5_pct"]),
                "dense_latency_ms": float(dense_lat["median_ms"]),
                "base_flops": int(dense_metrics_s0["base_flops"]),
                "base_gflops": float(dense_metrics_s0["base_gflops"]),
                "base_parameters": int(dense_metrics_s0["base_parameters"]),
                "base_parameters_m": float(dense_metrics_s0["base_parameters_m"]),
                "environment": collect_environment_info(device),
            }
            atomic_write_json(dense_ref_path, dense_ref, indent=2)

        cal_batches = make_proxy_batches(
            train_eval,
            splits["calibration_indices"],
            int(config["batch_size"]),
            arch,
            device,
        )

        for target in targets:
            cell = cell_name(arch, target)
            active_methods = filter_active_methods(
                methods, target, args.target, ablation_target, hybrid_target
            )
            if not active_methods:
                continue

            problem = StructuralPruningProblem(
                arch,
                target,
                calibration_batches=cal_batches,
                validation_batches=(),
                model=teacher_model,
                device=device,
                input_size=int(config["input_size"]),
            )

            for method in active_methods:
                for seed in seeds:
                    key = (cell, method, seed)
                    if key not in stage1_index:
                        continue
                    if deadline is not None and time.monotonic() >= deadline:
                        stopped_early = True
                        break

                    s1_path, s1_rec = stage1_index[key]
                    if s1_rec.get("stage0_splits_sha256") != stage0_splits_sha:
                        raise RuntimeError(f"Stage 1 splits hash mismatch for {s1_path}")
                    if s1_rec.get("dense_checkpoint_sha256") != dense_ckpt_sha:
                        raise RuntimeError(f"Stage 1 dense ckpt hash mismatch for {s1_path}")

                    out_path = output_dir / "results" / cell / method / f"seed_{seed:02d}.json"
                    if not args.force and _valid_stage2_record(
                        out_path,
                        output_dir,
                        existing_manifest,
                        cell=cell,
                        method=method,
                        seed=seed,
                        stage1_mask_sha=str(s1_rec["final_mask_sha256"]),
                    ):
                        continue

                    mask = np.asarray(s1_rec["final_mask"], dtype=np.int32)
                    mask_sha = sha256_bytes(mask.astype(np.uint8).tobytes())
                    if mask_sha != s1_rec["final_mask_sha256"]:
                        raise RuntimeError(f"Corrupted mask in {s1_path}")

                    flops = int(problem.flops(mask))
                    if flops > problem.flops_cap or np.any(problem.layout.counts(mask) == 0):
                        raise RuntimeError(f"Mask exceeds FLOPs cap or has empty bank: {key}")

                    t_start = time.perf_counter()
                    pruned_model = problem.build_model(mask)
                    actual_params = sum(p.numel() for p in pruned_model.parameters())
                    expected_params = int(problem.parameter_count(mask))
                    if actual_params != expected_params:
                        raise RuntimeError(
                            f"Physical parameter mismatch for {key}: actual={actual_params}, expected={expected_params}"
                        )

                    ckpt_path = output_dir / "_ckpt" / cell / method / f"seed_{seed:02d}.pt"
                    rec_info = recover_pruned_cifar100(
                        problem,
                        pruned_model,
                        teacher_model,
                        train_aug,
                        splits["train_pool_indices"],
                        arch,
                        device,
                        config,
                        seed=seed,
                        resume_ckpt_path=ckpt_path,
                        smoke_test=args.smoke_test,
                        deadline=deadline,
                    )
                    if rec_info is None:
                        del pruned_model
                        stopped_early = True
                        break

                    if ckpt_path.is_file():
                        ckpt_path.unlink()

                    acc = evaluate_top1_top5(pruned_model, test_loader, device, arch, batch_limit=eval_limit)
                    lat = measure_latency_ms(
                        pruned_model,
                        device,
                        arch,
                        batch_size=lat_batch,
                        input_size=int(config["input_size"]),
                        warmup=lat_warm,
                        timed=lat_timed,
                    )
                    del pruned_model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    total_sec = time.perf_counter() - t_start
                    dense_top1 = float(dense_ref["dense_top1_pct"])
                    dense_top5 = float(dense_ref["dense_top5_pct"])
                    dense_lat_ms = float(dense_ref["dense_latency_ms"])
                    pruned_top1 = float(acc["top1_pct"])
                    pruned_top5 = float(acc["top5_pct"])
                    pruned_lat_ms = float(lat["median_ms"])

                    result = {
                        "schema_version": 1,
                        "stage": "stage2",
                        "dataset": "cifar100",
                        "architecture": arch,
                        "target_reduction": float(target),
                        "cell": cell,
                        "method": method,
                        "method_label": s1_rec["method_label"],
                        "seed": int(seed),
                        "smoke_test": bool(args.smoke_test),
                        "stage0_splits_sha256": stage0_splits_sha,
                        "dense_checkpoint_sha256": dense_ckpt_sha,
                        "final_mask_sha256": mask_sha,
                        "dense_top1_pct": dense_top1,
                        "dense_top5_pct": dense_top5,
                        "pruned_top1_pct": pruned_top1,
                        "pruned_top5_pct": pruned_top5,
                        "delta_top1_pp": pruned_top1 - dense_top1,
                        "delta_top5_pp": pruned_top5 - dense_top5,
                        "base_flops": int(problem.base_flops),
                        "base_gflops": problem.base_flops / 1e9,
                        "flops_cap": int(problem.flops_cap),
                        "flops": flops,
                        "gflops": flops / 1e9,
                        "flops_reduction_pct": 100.0 * (1.0 - flops / problem.base_flops),
                        "base_parameters": int(problem.base_parameters),
                        "base_parameters_m": problem.base_parameters / 1e6,
                        "parameters": actual_params,
                        "parameters_m": actual_params / 1e6,
                        "parameter_reduction_pct": 100.0 * (1.0 - actual_params / problem.base_parameters),
                        "dense_latency_ms": dense_lat_ms,
                        "pruned_latency_ms": pruned_lat_ms,
                        "speedup": dense_lat_ms / pruned_lat_ms,
                        "latency_stats": lat,
                        "best_fitness": float(s1_rec["best_fitness"]),
                        "evaluations_used": int(s1_rec["evaluations_used"]),
                        "budget_feasible_evaluations": int(s1_rec["budget_feasible_evaluations"]),
                        "structural_feasible_evaluations": int(s1_rec["structural_feasible_evaluations"]),
                        "budget_feasibility_rate_pct": float(s1_rec["budget_feasibility_rate_pct"]),
                        "structural_feasibility_rate_pct": float(s1_rec["structural_feasibility_rate_pct"]),
                        "unconstrained_flops": int(s1_rec["unconstrained_flops"]),
                        "unconstrained_violates_cap": bool(s1_rec["unconstrained_violates_cap"]),
                        "unconstrained_empty_banks": int(s1_rec["unconstrained_empty_banks"]),
                        "unconstrained_violation_ratio": float(s1_rec["unconstrained_violation_ratio"]),
                        "was_projected_at_end": bool(s1_rec["was_projected_at_end"]),
                        "search_seconds": float(s1_rec["search_seconds"]),
                        "recovery_seconds": float(rec_info["seconds"]),
                        "eval_seconds": float(acc["eval_seconds"]),
                        "total_stage2_seconds": float(total_sec),
                        "recovery": rec_info,
                        "environment": collect_environment_info(device),
                    }
                    atomic_write_json(out_path, result)
                    print(
                        f"[Stage 2] {cell} | {method} | seed={seed:02d} | "
                        f"Top1={pruned_top1:.2f}% (Δ{result['delta_top1_pp']:+.2f}pp) | "
                        f"Top5={pruned_top5:.2f}% | "
                        f"{result['gflops']:.3f}G ({result['flops_reduction_pct']:.1f}%↓) | "
                        f"{result['parameters_m']:.2f}M | {pruned_lat_ms:.2f}ms",
                        flush=True,
                    )
                if stopped_early:
                    break
            del problem
            if stopped_early:
                break
        del teacher_model, cal_batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if stopped_early:
            break

    meta = {
        "stage": "stage2_recover_and_eval",
        "dataset": "cifar100",
        "smoke_test": bool(args.smoke_test),
        "synthetic_data": bool(synthetic_data),
        "data_root": str(data_root),
        "stage0_splits_sha256": stage0_splits_sha,
        "stopped_early": bool(stopped_early),
        "implementation_sha256": revision_implementation_digest(),
        "environment": collect_environment_info(device),
    }
    manifest_path = write_stage_manifest(
        output_dir,
        "stage2_manifest.sha256",
        meta_name="stage2_meta.json",
        metadata=meta,
    )
    print(f"[Stage 2] Complete (stopped_early={stopped_early}). Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
