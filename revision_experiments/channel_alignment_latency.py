"""Benchmark T4 inference latency before and after snapping ResNet-50 widths to multiples of 8.

Evaluates saved masks from Study 1 (ImageNet-1k 45% headline mask) and/or Study 2
(CIFAR-100 30%, 50%, 70% SG-PBIL-LS masks) without retraining, matching the exact
batch=64, FP16 channels-last synchronized timing protocol.
"""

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

from src.eda.binary_budget import min_bank_counts


def align_mask_to_multiple(
    mask: np.ndarray,
    layout,
    flops_cap: int,
    *,
    multiple: int = 8,
    min_bank_ratio: float = 0.05,
) -> np.ndarray:
    """Snap surviving unit counts per bank to multiples of `multiple` within `flops_cap`."""
    if multiple < 1:
        raise ValueError("multiple must be positive")
    raw = np.asarray(mask, dtype=np.int32)
    if raw.shape != (layout.dim,):
        raise ValueError(f"Expected mask of shape ({layout.dim},), got {raw.shape}")

    orig_counts = layout.counts(raw).astype(np.int64)
    widths = np.asarray(layout.widths, dtype=np.int64)
    n_banks = len(widths)
    barrier = min_bank_counts(layout, flops_cap, min_ratio=min_bank_ratio)

    min_aligned = np.empty(n_banks, dtype=np.int64)
    max_aligned = np.empty(n_banks, dtype=np.int64)
    target = np.empty(n_banks, dtype=np.int64)
    for g in range(n_banks):
        w = int(widths[g])
        if w < multiple:
            min_aligned[g] = max(1, int(barrier[g]))
            max_aligned[g] = w
            target[g] = max(min_aligned[g], int(orig_counts[g]))
        else:
            b_up = ((max(1, int(barrier[g])) + multiple - 1) // multiple) * multiple
            min_aligned[g] = min((w // multiple) * multiple, max(multiple, b_up))
            max_aligned[g] = (w // multiple) * multiple
            floored = (int(orig_counts[g]) // multiple) * multiple
            target[g] = int(np.clip(floored, min_aligned[g], max_aligned[g]))

    # 1. Trim blocks of `multiple` if rounded-up minimum barrier exceeds flops_cap.
    while int(layout.cost(target)) > int(flops_cap):
        cur_cost = int(layout.cost(target))
        best_g = -1
        best_key = None
        for g in range(n_banks):
            if widths[g] < multiple or target[g] - multiple < min_aligned[g]:
                continue
            cand = target.copy()
            cand[g] -= multiple
            saved = cur_cost - int(layout.cost(cand))
            rel_loss = (int(orig_counts[g]) - int(cand[g])) / max(1, int(orig_counts[g]))
            key = (rel_loss, -saved)
            if best_key is None or key < best_key:
                best_key = key
                best_g = g
        if best_g < 0:
            break
        target[best_g] -= multiple

    # 2. Pack affordable blocks of `multiple` back toward original counts / flops_cap.
    while True:
        best_g = -1
        best_key = None
        for g in range(n_banks):
            if widths[g] < multiple or target[g] + multiple > max_aligned[g]:
                continue
            cand = target.copy()
            cand[g] += multiple
            cand_cost = int(layout.cost(cand))
            if cand_cost > int(flops_cap):
                continue
            # First restore banks shrunk below their original unaligned width; then fill cap tightly.
            below_orig = 0 if int(target[g]) < int(orig_counts[g]) else 1
            deficit_ratio = (int(orig_counts[g]) - int(target[g])) / max(1, int(orig_counts[g]))
            key = (below_orig, -deficit_ratio, cand_cost)
            if best_key is None or key < best_key:
                best_key = key
                best_g = g
        if best_g < 0:
            break
        target[best_g] += multiple

    if int(layout.cost(target)) > int(flops_cap):
        raise RuntimeError(
            f"Unable to satisfy flops_cap={flops_cap} under multiple={multiple} alignment"
        )

    aligned = np.zeros(layout.dim, dtype=np.int32)
    for g, bank in enumerate(layout.banks):
        k = int(target[g])
        in_bank = np.asarray(bank, dtype=np.int64)
        active = in_bank[raw[in_bank] == 1]
        if len(active) >= k:
            aligned[active[:k]] = 1
        else:
            inactive = in_bank[raw[in_bank] == 0]
            chosen = np.concatenate((active, inactive[: k - len(active)]))
            aligned[chosen] = 1
    return aligned


def verify_resnet_conv_alignment(model, multiple: int = 8) -> dict[str, Any]:
    """Verify every internal ResNet-50 Conv2d in/out channel count is divisible by `multiple`."""
    from torch import nn

    unaligned: list[tuple[str, int, int]] = []
    conv_count = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Conv2d):
            continue
        conv_count += 1
        in_ok = name == "conv1" or (mod.in_channels % multiple == 0)
        out_ok = mod.out_channels % multiple == 0
        if not (in_ok and out_ok):
            unaligned.append((name, int(mod.in_channels), int(mod.out_channels)))
    if unaligned:
        raise RuntimeError(f"Found unaligned Conv2d layers after alignment: {unaligned[:5]}")
    return {"conv_layers_checked": conv_count, "multiple": int(multiple), "all_aligned": True}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage0-dir", type=Path, default=None, help="Verified Stage 0 dir for Study 2.")
    parser.add_argument(
        "--stage1-dir",
        type=Path,
        nargs="*",
        default=[],
        help="Verified Stage 1 directories containing Study 2 ResNet-50 masks.",
    )
    parser.add_argument(
        "--study1-mask",
        type=Path,
        default=ROOT / "results" / "final" / "resnet50_45" / "guided_pbil_ls.json",
        help="Optional Study 1 ImageNet ResNet-50 mask JSON.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/revision/channel_alignment"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--method", default="sg_pbil_ls")
    parser.add_argument("--targets", default="0.30,0.50,0.70")
    parser.add_argument("--seeds", default="1-15")
    parser.add_argument("--multiple", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args(argv)


def _index_study2_masks(stage1_dirs: list[Path], method: str) -> dict[tuple[str, int], dict[str, Any]]:
    from revision_experiments.manifest_utils import load_json_safe, verify_stage_manifest

    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    for s1_dir in stage1_dirs:
        s1_dir = Path(s1_dir).resolve()
        verify_stage_manifest(s1_dir, "stage1_manifest.sha256")
        masks_root = s1_dir / "masks"
        if not masks_root.is_dir():
            continue
        for json_path in sorted(masks_root.glob(f"resnet50_*/{method}/seed_*.json")):
            rec = load_json_safe(json_path)
            if not rec:
                continue
            indexed[(str(rec["cell"]), int(rec["seed"]))] = rec
    return indexed


def main(argv: list[str] | None = None) -> None:
    import torch
    from revision_experiments.cifar100_protocol import (
        load_dense_cifar100_model,
        measure_latency_ms,
    )
    from revision_experiments.manifest_utils import (
        atomic_write_json,
        collect_environment_info,
        load_config,
        load_json_safe,
        parse_seeds,
        verify_stage_manifest,
        write_stage_manifest,
    )
    from src.problems.pruning import StructuralPruningProblem, load_backbone
    from src.utils.stats import paired_wilcoxon

    args = parse_args(argv)
    config = load_config(args.config)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    smoke = config["smoke"]
    lat_cfg = config["latency"]
    lat_batch = int(smoke["latency_batch_size"]) if args.smoke_test else int(lat_cfg["batch_size"])
    lat_warm = int(smoke["latency_warmup"]) if args.smoke_test else int(lat_cfg["warmup"])
    lat_timed = int(smoke["latency_timed"]) if args.smoke_test else int(lat_cfg["timed"])
    min_ratio = float(config["search"].get("min_bank_ratio", 0.05))

    rows: list[dict[str, Any]] = []

    def _benchmark_one(
        *,
        study: str,
        cell: str,
        seed: int,
        method: str,
        problem: StructuralPruningProblem,
        dense_ms: float,
        orig_mask: np.ndarray,
    ) -> None:
        aligned_mask = align_mask_to_multiple(
            orig_mask,
            problem.layout,
            problem.flops_cap,
            multiple=args.multiple,
            min_bank_ratio=min_ratio,
        )

        orig_model = problem.build_model(orig_mask)
        orig_lat = measure_latency_ms(
            orig_model,
            device,
            "resnet50",
            batch_size=lat_batch,
            input_size=int(config["input_size"]),
            warmup=lat_warm,
            timed=lat_timed,
        )
        del orig_model

        aligned_model = problem.build_model(aligned_mask)
        conv_check = verify_resnet_conv_alignment(aligned_model, multiple=args.multiple)
        aligned_lat = measure_latency_ms(
            aligned_model,
            device,
            "resnet50",
            batch_size=lat_batch,
            input_size=int(config["input_size"]),
            warmup=lat_warm,
            timed=lat_timed,
        )
        del aligned_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        orig_flops = int(problem.flops(orig_mask))
        aligned_flops = int(problem.flops(aligned_mask))
        orig_params = int(problem.parameter_count(orig_mask))
        aligned_params = int(problem.parameter_count(aligned_mask))
        orig_ms = float(orig_lat["median_ms"])
        aligned_ms = float(aligned_lat["median_ms"])

        rec = {
            "study": study,
            "cell": cell,
            "method": method,
            "seed": int(seed),
            "multiple": int(args.multiple),
            "conv_check": conv_check,
            "base_gflops": float(problem.base_flops / 1e9),
            "flops_cap_gflops": float(problem.flops_cap / 1e9),
            "dense_latency_ms": float(dense_ms),
            "unaligned_gflops": float(orig_flops / 1e9),
            "unaligned_flops_reduction_pct": 100.0 * (1.0 - orig_flops / problem.base_flops),
            "unaligned_params_m": float(orig_params / 1e6),
            "unaligned_latency_ms": orig_ms,
            "unaligned_speedup_vs_dense": float(dense_ms / orig_ms),
            "aligned_gflops": float(aligned_flops / 1e9),
            "aligned_flops_reduction_pct": 100.0 * (1.0 - aligned_flops / problem.base_flops),
            "aligned_params_m": float(aligned_params / 1e6),
            "aligned_latency_ms": aligned_ms,
            "aligned_speedup_vs_dense": float(dense_ms / aligned_ms),
            "alignment_speedup_vs_unaligned": float(orig_ms / aligned_ms),
            "latency_saved_ms": float(orig_ms - aligned_ms),
        }
        rows.append(rec)
        print(
            f"[Align x{args.multiple}] {study} | {cell} | seed={seed:02d} | "
            f"unaligned={orig_ms:.2f}ms ({rec['unaligned_speedup_vs_dense']:.2f}x) -> "
            f"aligned={aligned_ms:.2f}ms ({rec['aligned_speedup_vs_dense']:.2f}x) | "
            f"FLOPs={rec['unaligned_gflops']:.3f}G->{rec['aligned_gflops']:.3f}G",
            flush=True,
        )

    # 1. Study 1 (ImageNet-1k ResNet-50 headline mask at 45%, 1000-class head)
    if args.study1_mask and args.study1_mask.is_file():
        s1_rec = load_json_safe(args.study1_mask)
        if s1_rec and s1_rec.get("final_mask"):
            dense_in = load_backbone("resnet50", pretrained=False).to(device).eval()
            dense_in.to(memory_format=torch.channels_last)
            dense_in_lat = measure_latency_ms(
                dense_in,
                device,
                "resnet50",
                batch_size=lat_batch,
                input_size=224,
                warmup=lat_warm,
                timed=lat_timed,
            )
            prob_in = StructuralPruningProblem(
                "resnet50",
                0.45,
                model=dense_in,
                device=device,
                input_size=224,
                pretrained=False,
            )
            _benchmark_one(
                study="study1_imagenet",
                cell="resnet50_45",
                seed=int(s1_rec.get("selected_seed", s1_rec.get("seed", 6))),
                method=str(s1_rec.get("algorithm", "guided_pbil_ls")),
                problem=prob_in,
                dense_ms=float(dense_in_lat["median_ms"]),
                orig_mask=np.asarray(s1_rec["final_mask"], dtype=np.int32),
            )
            del prob_in, dense_in
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # 2. Study 2 (CIFAR-100 ResNet-50 masks at 30%, 50%, 70%, 100-class head)
    if args.stage0_dir and args.stage1_dir:
        stage0_dir = args.stage0_dir.resolve()
        verify_stage_manifest(stage0_dir, "stage0_manifest.sha256")
        dense_c100 = load_dense_cifar100_model(stage0_dir / "dense_resnet50.pt", "resnet50", device=device)
        dense_c100.to(memory_format=torch.channels_last).eval()
        dense_c100_lat = measure_latency_ms(
            dense_c100,
            device,
            "resnet50",
            batch_size=lat_batch,
            input_size=int(config["input_size"]),
            warmup=lat_warm,
            timed=lat_timed,
        )
        dense_c100_ms = float(dense_c100_lat["median_ms"])
        mask_index = _index_study2_masks(list(args.stage1_dir), args.method)
        targets = [float(t.strip()) for t in args.targets.split(",") if t.strip()]
        seeds = parse_seeds(smoke["seeds"] if args.smoke_test else args.seeds)

        for target in targets:
            cell = f"resnet50_{round(100 * target)}"
            prob_c = StructuralPruningProblem(
                "resnet50",
                target,
                model=dense_c100,
                device=device,
                input_size=int(config["input_size"]),
                pretrained=False,
            )
            for seed in seeds:
                rec = mask_index.get((cell, seed))
                if not rec:
                    continue
                _benchmark_one(
                    study="study2_cifar100",
                    cell=cell,
                    seed=seed,
                    method=args.method,
                    problem=prob_c,
                    dense_ms=dense_c100_ms,
                    orig_mask=np.asarray(rec["final_mask"], dtype=np.int32),
                )
            del prob_c
        del dense_c100
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not rows:
        raise RuntimeError("No masks benchmarked; provide --study1-mask and/or --stage0-dir + --stage1-dir")

    # Summarize per (study, cell)
    summaries: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["study"], row["cell"]), []).append(row)
    for (study, cell), items in sorted(grouped.items()):
        diffs = np.asarray(
            [it["unaligned_latency_ms"] - it["aligned_latency_ms"] for it in items],
            dtype=float,
        )
        pval = float(paired_wilcoxon(np.round(diffs, 10))) if len(items) >= 2 else float("nan")
        summaries.append({
            "study": study,
            "cell": cell,
            "n_masks": len(items),
            "dense_latency_ms": float(items[0]["dense_latency_ms"]),
            "unaligned_gflops_mean": float(np.mean([it["unaligned_gflops"] for it in items])),
            "aligned_gflops_mean": float(np.mean([it["aligned_gflops"] for it in items])),
            "unaligned_ms_mean": float(np.mean([it["unaligned_latency_ms"] for it in items])),
            "unaligned_ms_sd": float(np.std([it["unaligned_latency_ms"] for it in items], ddof=1)) if len(items) > 1 else 0.0,
            "aligned_ms_mean": float(np.mean([it["aligned_latency_ms"] for it in items])),
            "aligned_ms_sd": float(np.std([it["aligned_latency_ms"] for it in items], ddof=1)) if len(items) > 1 else 0.0,
            "unaligned_speedup_mean": float(np.mean([it["unaligned_speedup_vs_dense"] for it in items])),
            "aligned_speedup_mean": float(np.mean([it["aligned_speedup_vs_dense"] for it in items])),
            "alignment_speedup_mean": float(np.mean([it["alignment_speedup_vs_unaligned"] for it in items])),
            "wilcoxon_p_aligned_vs_unaligned": None if not np.isfinite(pval) else pval,
        })

    csv_path = output_dir / "channel_alignment_per_seed.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in rows[0].keys()})

    atomic_write_json(
        output_dir / "channel_alignment_summary.json",
        {
            "multiple": int(args.multiple),
            "batch_size": int(lat_batch),
            "warmup": int(lat_warm),
            "timed": int(lat_timed),
            "summaries": summaries,
            "per_mask": rows,
            "environment": collect_environment_info(device),
        },
        indent=2,
    )
    manifest = write_stage_manifest(output_dir, "alignment_manifest.sha256")
    print(f"[Align x{args.multiple}] Complete ({len(rows)} masks). Manifest: {manifest}", flush=True)


if __name__ == "__main__":
    main()
