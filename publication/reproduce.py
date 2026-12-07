"""Run the paper's ImageNet experiments with the original search and recovery code."""

import argparse
import json
from pathlib import Path
from shutil import copy2
import subprocess
import sys
import time
from unittest.mock import patch

import torch

from experiments import run_colab_benchmark as runner
from experiments.recovery_plan import ARCHS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments" / "configs"
PAPER_SETTINGS = ROOT / "results/manifests/stage1.json"
MAIN = ("guided_pbil_ls", "guided_umda_ls")
CELLS = {"resnet50": "resnet50_45", "deit_small": "deit_small_45"}


def run_search(args, phase, deadline):
    settings = json.loads(PAPER_SETTINGS.read_text())
    config = settings["config"]
    config["final_recovery"] = json.loads((CONFIGS / "imagenet_benchmark.json").read_text())["final_recovery"]
    if phase == "l1":
        config["recovery_seeds"] = 30
    config_path = args.output / "config" / f"{phase}.json"
    runner.save(config_path, config)
    destination = args.output / ("l1" if phase == "l1" else "smoke" if phase == "smoke" else "stage1")
    methods, seeds = {
        "smoke": ([MAIN[0]], [1]),
        "main": (list(MAIN), list(range(1, 31))),
        "ablation": (config["ablations"], list(range(1, 11))),
        "l1": (["l1_pruner"], list(range(1, 31))),
        "headline": (list(MAIN), list(range(1, 11))),
    }[phase]
    run_cell = runner.run_cell
    prepare_manifest = runner.prepare_manifest

    def select_methods(bench, cell, _methods, selected_seeds, output, device, cutoff):
        return run_cell(bench, cell, methods, selected_seeds, output, device, min(cutoff, deadline))

    def check_protocol(config, protocol, checkpoints, output):
        signature, device = prepare_manifest(config, protocol, checkpoints, output)
        if phase != "smoke":
            current = json.loads((output / "settings.json").read_text())
            valid = (current["dataset"] == settings["dataset"]
                     and current["config"]["colab"]["proxy_batch_size"] == 128
                     and all(current["checkpoints"][model]["sha256"] == expected["sha256"]
                             for model, expected in settings["checkpoints"].items()))
            if not valid:
                raise ValueError("Dataset, split, checkpoint, or proxy batch differs from the paper protocol.")
        return signature, device

    remaining = (deadline - time.monotonic()) / 60
    if remaining <= 0:
        return
    argv = ["--config", str(config_path), "--output", str(destination), "--data-root", str(args.data_root),
            "--resnet-checkpoint", str(args.resnet_checkpoint), "--deit-checkpoint", str(args.deit_checkpoint),
            "--algorithms", *MAIN, "--max-minutes", str(remaining)]
    for arch in args.arch:
        argv += ["--cell", CELLS[arch]]
    if phase == "headline":
        argv.extend(("--suite", "final", "--final-algorithms", MAIN[0]))
    if phase == "smoke":
        argv.append("--smoke-test")
    print(f"Phase {phase}, seeds {seeds[0]}–{seeds[-1]}, models {', '.join(args.arch)}", flush=True)
    with patch.object(runner, "parse_seeds", return_value=seeds),             patch.object(runner, "run_cell", side_effect=select_methods),             patch.object(runner, "prepare_manifest", side_effect=check_protocol):
        runner.main(argv)


def run_extended(args, deadline):
    if torch.cuda.device_count() < 2:
        raise SystemExit("The published extended-recovery recipe uses two GPUs.")
    stage1 = args.output / "stage1"
    if args.archived_masks:
        stage1 = args.output / "archived_headline_input"
        stage1.mkdir(exist_ok=True)
        copy2(PAPER_SETTINGS, stage1 / "settings.json")
        for arch in args.arch:
            record = Path("final") / CELLS[arch] / "guided_pbil_ls.json"
            (stage1 / record).parent.mkdir(parents=True, exist_ok=True)
            copy2(ROOT / "results" / record, stage1 / record)
    output = args.output / "extended"
    for arch in args.arch:
        for phase in ("prepare", "train", "evaluate"):
            remaining = (deadline - time.monotonic()) / 60
            if remaining <= 0:
                return
            command = [sys.executable]
            if phase == "train":
                command += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
            command += ["experiments/run_recovery_v2.py", phase, "--arch", arch, "--stage1", str(stage1),
                        "--output", str(output), "--data-root", str(args.data_root),
                        "--resnet-checkpoint", str(args.resnet_checkpoint),
                        "--deit-checkpoint", str(args.deit_checkpoint), "--max-minutes", str(remaining)]
            subprocess.run(command, cwd=ROOT, check=True)
            if phase == "train" and not (output / arch / "round_01.pt").is_file():
                print(f"{arch}: round unfinished. Resume using the same output directory.", flush=True)
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "core", "main", "ablation", "l1", "headline", "extended"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--resnet-checkpoint", type=Path, required=True)
    parser.add_argument("--deit-checkpoint", type=Path, required=True)
    parser.add_argument("--arch", nargs="+", choices=ARCHS, default=list(ARCHS))
    parser.add_argument("--max-minutes", type=float, default=600)
    parser.add_argument("--archived-masks", action="store_true", help="Use the paper's saved headline masks in extended recovery")
    args = parser.parse_args()
    if args.max_minutes <= 0:
        parser.error("--max-minutes must be positive")
    for key in ("output", "data_root", "resnet_checkpoint", "deit_checkpoint"):
        setattr(args, key, getattr(args, key).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.max_minutes * 60
    if args.phase == "extended":
        run_extended(args, deadline)
        return
    phases = ("main", "ablation", "l1") if args.phase == "core" else (args.phase,)
    for phase in phases:
        run_search(args, phase, deadline)


if __name__ == "__main__":
    main()
