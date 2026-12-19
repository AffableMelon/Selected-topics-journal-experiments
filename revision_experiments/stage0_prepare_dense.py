"""Stage 0: Download CIFAR-100, create stratified splits, train/verify dense teachers, write manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from revision_experiments.cifar100_protocol import (
    NUM_CLASSES,
    build_cifar100_backbone,
    evaluate_top1_top5,
    load_cifar100_datasets,
    load_dense_cifar100_model,
    measure_latency_ms,
    save_dense_checkpoint,
    stratified_disjoint_splits,
    train_dense_cifar100,
)
from revision_experiments.manifest_utils import (
    atomic_write_json,
    collect_environment_info,
    load_config,
    load_json_safe,
    revision_implementation_digest,
    sha256_file,
    write_stage_manifest,
)
from src.problems.pruning import ARCHITECTURES, PruningLayout


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to benchmark JSON config.")
    parser.add_argument("--data-root", type=Path, default=Path("outputs/revision/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/revision/stage0"))
    parser.add_argument("--archs", nargs="+", default=list(ARCHITECTURES), choices=list(ARCHITECTURES))
    parser.add_argument("--resnet-checkpoint", type=Path, default=None)
    parser.add_argument("--deit-checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override dense fine-tuning epochs.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--synthetic-data", action="store_true", help="Use synthetic offline data for dry runs.")
    parser.add_argument("--force", action="store_true", help="Retrain even if valid Stage 0 outputs exist.")
    return parser.parse_args(argv)


def _valid_dense_outputs(output_dir: Path, arch: str, expected_splits_sha: str) -> dict | None:
    ckpt = output_dir / f"dense_{arch}.pt"
    metrics_path = output_dir / f"dense_{arch}_metrics.json"
    if not ckpt.is_file() or not metrics_path.is_file():
        return None
    metrics = load_json_safe(metrics_path)
    if not metrics:
        return None
    if metrics.get("architecture") != arch or metrics.get("splits_sha256") != expected_splits_sha:
        return None
    if metrics.get("checkpoint_sha256") != sha256_file(ckpt):
        return None
    return metrics


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.epochs is not None:
        config["dense_training"]["epochs"] = int(args.epochs)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    output_dir = args.output_dir.resolve()
    data_root = args.data_root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    smoke = config["smoke"]
    cal_count = int(smoke["calibration_images"]) if args.smoke_test else int(config["calibration_images"])
    search_count = int(smoke["search_images"]) if args.smoke_test else int(config["search_images"])

    ds = load_cifar100_datasets(
        data_root,
        input_size=int(config["input_size"]),
        crop_scale=tuple(config["dense_training"]["crop_scale"]),
        download=not args.synthetic_data,
        synthetic_data=args.synthetic_data,
    )
    train_eval = ds["train_eval"]
    train_aug = ds["train_aug"]
    test_ds = ds["test"]

    splits_path = output_dir / "splits.json"
    existing_splits = load_json_safe(splits_path) if not args.force else None
    if (
        existing_splits
        and existing_splits.get("split_seed") == int(config["split_seed"])
        and len(existing_splits.get("calibration_indices", [])) == cal_count
        and len(existing_splits.get("search_indices", [])) == search_count
        and existing_splits.get("num_train_total") == len(train_eval)
    ):
        splits = existing_splits
    else:
        splits = stratified_disjoint_splits(
            train_eval.targets,
            calibration_images=cal_count,
            search_images=search_count,
            split_seed=int(config["split_seed"]),
        )
        atomic_write_json(splits_path, splits, indent=2)
    splits_sha = sha256_file(splits_path)

    test_loader = DataLoader(
        test_ds,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=0 if args.smoke_test else int(config["dense_training"].get("num_workers", 2)),
        pin_memory=bool(device.type == "cuda"),
    )
    eval_limit = int(smoke["eval_batch_limit"]) if args.smoke_test else None
    lat_cfg = config["latency"]
    lat_batch = int(smoke["latency_batch_size"]) if args.smoke_test else int(lat_cfg["batch_size"])
    lat_warm = int(smoke["latency_warmup"]) if args.smoke_test else int(lat_cfg["warmup"])
    lat_timed = int(smoke["latency_timed"]) if args.smoke_test else int(lat_cfg["timed"])

    ckpt_overrides = {
        "resnet50": args.resnet_checkpoint,
        "deit_small": args.deit_checkpoint,
    }

    arch_summaries: dict[str, dict] = {}
    for arch in args.archs:
        existing_metrics = None if args.force else _valid_dense_outputs(output_dir, arch, splits_sha)
        if existing_metrics is not None:
            print(f"[Stage 0] Reusing verified dense {arch} checkpoint.", flush=True)
            arch_summaries[arch] = existing_metrics
            continue

        ckpt_path = output_dir / f"dense_{arch}.pt"
        resume_ckpt = output_dir / "_ckpt" / f"dense_{arch}_resume.pt"
        pretrained_backbone = not args.synthetic_data
        model = build_cifar100_backbone(
            arch,
            pretrained=pretrained_backbone,
            checkpoint=ckpt_overrides[arch],
            num_classes=NUM_CLASSES,
        )

        print(f"[Stage 0] Fine-tuning dense {arch} on CIFAR-100 ({len(splits['train_pool_indices'])} train images)...", flush=True)
        train_info = train_dense_cifar100(
            model,
            train_aug,
            splits["train_pool_indices"],
            arch,
            device,
            config,
            seed=int(config["split_seed"]),
            resume_ckpt_path=resume_ckpt,
            smoke_test=args.smoke_test,
        )

        save_dense_checkpoint(
            ckpt_path,
            model,
            arch,
            metadata={"splits_sha256": splits_sha, "training": train_info},
        )
        if resume_ckpt.is_file():
            resume_ckpt.unlink()

        # Reload cleanly to verify saved checkpoint and measure exact FLOPs/Params/Top-1/Top-5/Latency
        eval_model = load_dense_cifar100_model(ckpt_path, arch, device=device)
        if arch == "resnet50":
            eval_model.to(memory_format=torch.channels_last)
        eval_model.eval()

        layout = PruningLayout(eval_model, arch, int(config["input_size"]))
        base_flops = int(layout.cost(layout.widths))
        base_params = int(layout.parameters(layout.widths))
        actual_params = sum(p.numel() for p in eval_model.parameters())
        if actual_params != base_params:
            raise RuntimeError(f"Dense {arch} parameter mismatch: layout={base_params}, model={actual_params}")

        acc = evaluate_top1_top5(eval_model, test_loader, device, arch, batch_limit=eval_limit)
        lat = measure_latency_ms(
            eval_model,
            device,
            arch,
            batch_size=lat_batch,
            input_size=int(config["input_size"]),
            warmup=lat_warm,
            timed=lat_timed,
        )

        metrics = {
            "architecture": arch,
            "dataset": "cifar100",
            "num_classes": NUM_CLASSES,
            "input_size": int(config["input_size"]),
            "smoke_test": bool(args.smoke_test),
            "synthetic_data": bool(args.synthetic_data),
            "splits_sha256": splits_sha,
            "checkpoint_file": ckpt_path.name,
            "checkpoint_sha256": sha256_file(ckpt_path),
            "base_flops": base_flops,
            "base_gflops": base_flops / 1e9,
            "base_parameters": base_params,
            "base_parameters_m": base_params / 1e6,
            "layout_dim": int(layout.dim),
            "num_coupled_banks": int(len(layout.banks)),
            "dense_top1_pct": float(acc["top1_pct"]),
            "dense_top5_pct": float(acc["top5_pct"]),
            "dense_test_loss": float(acc["loss"]),
            "dense_eval_samples": int(acc["num_samples"]),
            "dense_latency_ms": float(lat["median_ms"]),
            "latency_stats": lat,
            "training": train_info,
            "environment": collect_environment_info(device),
        }
        atomic_write_json(output_dir / f"dense_{arch}_metrics.json", metrics, indent=2)
        arch_summaries[arch] = metrics
        print(
            f"[Stage 0] {arch}: Top-1={metrics['dense_top1_pct']:.2f}%, "
            f"Top-5={metrics['dense_top5_pct']:.2f}%, "
            f"GFLOPs={metrics['base_gflops']:.3f}, Params={metrics['base_parameters_m']:.2f}M, "
            f"Latency={metrics['dense_latency_ms']:.2f} ms",
            flush=True,
        )
        del eval_model, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    meta = {
        "stage": "stage0_prepare_dense",
        "dataset": "cifar100",
        "smoke_test": bool(args.smoke_test),
        "synthetic_data": bool(args.synthetic_data),
        "data_root": str(data_root),
        "config": config,
        "splits_sha256": splits_sha,
        "architectures": arch_summaries,
        "implementation_sha256": revision_implementation_digest(),
        "environment": collect_environment_info(device),
    }
    manifest_path = write_stage_manifest(
        output_dir,
        "stage0_manifest.sha256",
        meta_name="stage0_meta.json",
        metadata=meta,
    )
    print(f"[Stage 0] Complete. Manifest written to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
