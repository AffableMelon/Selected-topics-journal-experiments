"""Run the final ImageNet-1k structural-pruning benchmark or component ablations."""

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from experiments.final_pruning_protocol import protocol_class
from experiments.benchmark_io import TRACE_COLUMNS, UNIT, _sha, _write, parse_seeds
from src.baselines.l1_pruner import L1Pruner
from src.eda.hybrids import PBIL_Swap, UMDA_Swap
from src.eda.pbil import PBIL
from src.eda.umda import UMDA
from src.problems.pruning import load_backbone
from src.problems.pruning_repair import PruningRepair
from src.problems.pruning_search import MaskedPruningProblem


IMAGENET_CONFIG = ROOT / "experiments/configs/imagenet_benchmark.json"
CONFIG = IMAGENET_CONFIG
OUTPUT = ROOT / "results/final_benchmark"
SMOKE_OUTPUT = ROOT / "results/final_benchmark_smoke"
PROPOSED = "guided_pbil_ls"
SCHEMA_VERSION = 1
# Settings that a full (non-smoke) run must use, per dataset.
REGISTERED = {
    "imagenet1k": {"seeds": list(range(1, 11)), "max_evals": 300, "pop_size": 20, "batch_size": 64,
                   "input_size": 224, "calibration_images": 256, "search_images": 1000,
                   "validation_images": 50000, "num_classes": 1000},
}
CHECKPOINTS = {
    "resnet50": ROOT / "checkpoints/resnet50-0676ba61.pth",
    "deit_small": ROOT / "checkpoints/deit_small.safetensors",
}


@dataclass(frozen=True)
class Variant:
    optimizer: type
    prior: bool = False
    guided_repair: bool = False
    swaps: int = 0


VARIANTS = {
    PROPOSED: Variant(PBIL_Swap, True, True, 1),
    "guided_umda_ls": Variant(UMDA_Swap, True, True, 1),
    "l1_pruner": Variant(L1Pruner),
    "V1_no_prior": Variant(PBIL_Swap, False, True, 1),
    "V2_no_guided_repair": Variant(PBIL_Swap, True, False, 1),
    "V3_no_local_search": Variant(PBIL, True, True, 0),
}


def make_algorithm(name, problem, repair, config, seed):
    variant = VARIANTS[name]
    cls = variant.optimizer
    if cls is L1Pruner:
        return cls(problem, seed)
    hook = repair.saliency_guided_repair if variant.guided_repair else repair.random_repair
    options = {"seed": seed, "repair_fn": hook}
    options.update(pop_size=config["pop_size"], selection_ratio=config["selection_ratio"],
                   init_probs=repair.init_probs if variant.prior else None)
    if variant.swaps:
        options.update(neighborhood_fn=repair.swap, ls_top_k=variant.swaps,
                       ls_max_scans_per_generation=variant.swaps)
    return cls(problem, **options)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--suite", choices=("main", "ablation"), default="main")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resnet-checkpoint", type=Path)
    parser.add_argument("--deit-checkpoint", type=Path)
    return parser.parse_args(argv)


def effective_config(config, args):
    config = {**config, "recovery": dict(config["recovery"]), "latency": dict(config["latency"])}
    if "final_recovery" in config:
        config["final_recovery"] = dict(config["final_recovery"])
    if config["workers"] != 1:
        raise ValueError("The final benchmark requires exactly one search/recovery process")
    config["device"] = args.device or config["device"]
    config["smoke_test"] = args.smoke_test
    if args.smoke_test:
        smoke = config["smoke"]
        config.update(seeds="1", max_evals=smoke["max_evals"], target_reductions=[0.45])
        config["recovery"]["batch_limit"] = smoke["recovery_batches"]
        config["latency"].update(warmup=smoke["warmup"], timed=smoke["timed"])
        if smoke.get("validation_sample_limit"):
            config["validation_sample_limit"] = smoke["validation_sample_limit"]
        if "final_recovery" in config:
            config["final_recovery"].update(epochs=1, batch_limit=smoke["recovery_batches"])
        if config["device"] == "cpu":
            config.update(max_evals=3, pop_size=2, calibration_images=4, search_images=8,
                          validation_sample_limit=100)
            config["recovery"]["batch_limit"] = 1
            config["latency"].update(warmup=1, timed=2)
    elif config["device"] != "cuda":
        raise ValueError("The full benchmark requires CUDA. --device cpu is available for smoke testing.")
    registered = REGISTERED[config["dataset"]]
    if not args.smoke_test and any(
        (parse_seeds(config[key]) if key == "seeds" else config.get(key)) != value
        for key, value in registered.items()
    ):
        seeds = len(registered["seeds"])
        raise ValueError(f"The final benchmark requires the registered {seeds}-seed, "
                         "300-evaluation protocol")
    if args.data_root is not None:
        config["dataset_root"] = str(args.data_root)
    return config


def checkpoint_paths(args, config):
    candidates = {"resnet50": args.resnet_checkpoint, "deit_small": args.deit_checkpoint}
    paths = {}
    for arch in config["architectures"]:
        candidate = candidates[arch] or CHECKPOINTS[arch]
        if not candidate.is_file():
            raise FileNotFoundError(f"{arch} checkpoint missing: {candidate}")
        paths[arch] = candidate.resolve()
    return paths


def _implementation_digest():
    paths = [Path(__file__), ROOT / "experiments/final_pruning_protocol.py",
             ROOT / "experiments/benchmark_io.py", ROOT / "experiments/imagenet_data.py",
             ROOT / "src/baselines/l1_pruner.py"]
    paths.extend(sorted((ROOT / "src/eda").glob("*.py")))
    paths.extend(sorted((ROOT / "src/problems").glob("pruning*.py")))
    return hashlib.sha256("".join(_sha(p) for p in paths).encode()).hexdigest()


def manifest_for(config, protocol, checkpoints):
    import timm
    import torchvision

    hardware = {"device": config["device"], "torch_cuda": torch.version.cuda}
    if protocol.cuda:
        props = torch.cuda.get_device_properties(protocol.device)
        hardware.update(gpu=props.name, gpu_total_mib=props.total_memory / 2**20)
    return {
        "schema_version": SCHEMA_VERSION, "config": config, "dataset": protocol.identity(),
        "checkpoints": {name: {"path": str(path), "sha256": _sha(path)}
                        for name, path in checkpoints.items()},
        "implementation_sha256": _implementation_digest(), "hardware": hardware,
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "timm": timm.__version__, "numpy": np.__version__},
    }


def run_identity(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def load_json(path):
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, Mapping) else None


def save_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def _finite_fields(record, fields):
    return all(isinstance(record.get(name), (int, float)) and math.isfinite(record[name])
               for name in fields)


def completed_record(record, signature, cell, algorithm, seed, config, problem=None):
    expected = 1 if algorithm == "l1_pruner" else config["max_evals"]
    if not record or any(record.get(name) != value for name, value in {
        "schema_version": SCHEMA_VERSION, "run_identity": signature, "cell": cell,
        "algorithm": algorithm, "seed": seed, "evaluations_used": expected,
        "feasible_evaluations": expected, "constraint_violations": 0, "shape_errors": 0,
        "evaluation_unit": UNIT,
    }.items()):
        return False
    fields = ("best_fitness", "dense_top1_pct", "pruned_top1_pct", "delta_top1_pp",
              "flops", "flops_cap", "base_flops", "parameters", "base_parameters",
              "flops_reduction_pct", "parameter_reduction_pct", "dense_latency_ms",
              "pruned_latency_ms", "speedup", "search_seconds", "recovery_seconds",
              "validation_seconds", "latency_seconds", "total_seconds")
    if (not _finite_fields(record, fields) or not 0 < record["flops"] <= record["flops_cap"]
            or not 0 < record["parameters"] <= record["base_parameters"]
            or not 0 <= record["dense_top1_pct"] <= 100 or not 0 <= record["pruned_top1_pct"] <= 100
            or not math.isclose(record["delta_top1_pp"],
                                record["pruned_top1_pct"] - record["dense_top1_pct"], abs_tol=1e-9)
            or record["pruned_latency_ms"] <= 0 or record["dense_latency_ms"] <= 0
            or not math.isclose(record["speedup"], record["dense_latency_ms"] / record["pruned_latency_ms"])):
        return False
    mask = record.get("final_mask")
    if not isinstance(mask, list) or not mask or any(type(bit) is not int or bit not in (0, 1) for bit in mask):
        return False
    history = record.get("trajectory")
    if not isinstance(history, list) or not history:
        return False
    if any(not isinstance(row, dict) or not _finite_fields(row, TRACE_COLUMNS) for row in history):
        return False
    used = [row["evaluations_used"] for row in history]
    fitness = [row["best_so_far_fitness"] for row in history]
    if (used[-1] != expected or fitness[-1] != record["best_fitness"]
            or any(b <= a for a, b in zip(used, used[1:]))
            or any(b < a for a, b in zip(fitness, fitness[1:]))):
        return False
    if algorithm != "l1_pruner":
        step = config["pop_size"]
        if used != [*range(step, expected, step), expected]:
            return False
    if problem is None:
        return True
    if len(mask) != problem.dim:
        return False
    counts = problem.layout.counts(np.asarray(mask))
    return (bool(np.all(counts > 0)) and problem.layout.cost(counts) == record["flops"]
            and problem.layout.parameters(counts) == record["parameters"]
            and problem.flops_cap == record["flops_cap"])


def sync_csv(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    desired = pd.DataFrame(record["trajectory"], columns=TRACE_COLUMNS).to_csv(index=False)
    if not path.is_file() or path.read_text() != desired:
        _write(path, desired)


def timed(callback, *args):
    start = time.perf_counter()
    value = callback(*args)
    return value, time.perf_counter() - start


class Benchmark:
    def __init__(self, config, protocol, checkpoints, output, signature):
        self.config = config
        self.protocol = protocol
        self.checkpoints = checkpoints
        self.output = output
        self.signature = signature
        self.dense = {}

    def dense_reference(self, problem, images, seed):
        protocol = self.protocol
        arch = problem.arch
        key = arch, seed
        if key in self.dense:
            return self.dense[key]
        directory = self.output / "dense" / arch
        path = directory / f"seed_{seed:02}.json"
        record = load_json(path)
        if (record and record.get("run_identity") == self.signature
                and record.get("seed") == seed and record.get("architecture") == arch
                and _finite_fields(record, ("top1_pct", "pretrained_top1_pct", "latency_ms",
                                            "recovery_seconds", "validation_seconds", "latency_seconds"))
                and record["latency_ms"] > 0):
            self.dense[key] = record
            return record
        pretrained_path = directory / "pretrained.json"
        pretrained = load_json(pretrained_path)
        if (not pretrained or pretrained.get("run_identity") != self.signature
                or not _finite_fields(pretrained, ("top1_pct",))):
            accuracy = protocol.accuracy(problem.model, arch)
            pretrained = {"run_identity": self.signature, "top1_pct": accuracy}
            save_json(pretrained_path, pretrained)
        protocol.clear_cache()
        protocol.reset_peak()
        dense = problem.build_model(problem.full_mask())
        if self.config.get("dense_recovery", True):
            recovery = protocol.fine_tune(dense, arch, seed)
            accuracy, validation_seconds = timed(protocol.accuracy, dense, arch)
        else:
            # ImageNet-1k: the reference is the unpruned pretrained checkpoint, as in the review.
            recovery = {"seconds": 0.0, "skipped": "unpruned pretrained checkpoint is the reference"}
            accuracy, validation_seconds = pretrained["top1_pct"], 0.0
        latency, latency_seconds = timed(protocol.latency, dense, images)
        record = {
            "run_identity": self.signature, "architecture": arch, "seed": seed,
            "pretrained_top1_pct": pretrained["top1_pct"], "top1_pct": accuracy,
            "latency_ms": latency, "recovery_seconds": recovery["seconds"],
            "validation_seconds": validation_seconds, "latency_seconds": latency_seconds,
            "training": recovery, "peak_gpu": protocol.peak(),
        }
        del dense
        protocol.clear_cache()
        save_json(path, record)
        self.dense[key] = record
        return record

    def evaluate_mask(self, problem, mask, arch, seed, images):
        protocol = self.protocol
        protocol.clear_cache()
        protocol.reset_peak()
        model, build_seconds = timed(problem.build_model, mask)
        parameters = sum(param.numel() for param in model.parameters())
        if parameters != problem.parameter_count(mask):
            raise RuntimeError("Physical pruning and structural parameter counts disagree")
        recovery = protocol.fine_tune(model, arch, seed, teacher=problem.model)
        accuracy, validation_seconds = timed(protocol.accuracy, model, arch)
        latency, latency_seconds = timed(protocol.latency, model, images)
        peak = protocol.peak()
        del model
        protocol.clear_cache()
        return (parameters, accuracy, latency, recovery, validation_seconds, latency_seconds,
                build_seconds, peak)

    def run_seed(self, problem, repair, algorithm, seed, images, reference, l1_cache):
        protocol = self.protocol
        started = time.perf_counter()
        protocol.reset_peak()
        reused_l1 = algorithm == "l1_pruner" and bool(l1_cache)
        if reused_l1:
            result = l1_cache
        else:
            with problem.masked_search():
                result = make_algorithm(algorithm, problem, repair, self.config, seed).run()
            if problem.infeasible_evals:
                raise RuntimeError(f"{algorithm} produced infeasible masks")
            if algorithm == "l1_pruner":
                l1_cache.update(result)
        search_peak = protocol.peak()
        mask = result["best_solution"]
        flops = problem.flops(mask)
        (parameters, top1, latency, recovery, validation_seconds, latency_seconds,
         build_seconds, peak) = self.evaluate_mask(problem, mask, problem.arch, seed, images)
        record = {
            "schema_version": SCHEMA_VERSION, "run_identity": self.signature,
            "architecture": problem.arch, "cell": problem.instance_name,
            "algorithm": algorithm, "seed": seed, "evaluation_unit": UNIT,
            "best_fitness": result["best_fitness"], "evaluations_used": result["evaluations_used"],
            "feasible_evaluations": result["evaluations_used"], "constraint_violations": 0,
            "shape_errors": 0, "final_mask": mask.tolist(),
            "trajectory": result["history"].to_dict("records"),
            "flops": flops, "flops_cap": problem.flops_cap, "base_flops": problem.base_flops,
            "parameters": parameters, "base_parameters": problem.base_parameters,
            "flops_reduction_pct": 100 * (1 - flops / problem.base_flops),
            "parameter_reduction_pct": 100 * (1 - parameters / problem.base_parameters),
            "dense_pretrained_top1_pct": reference["pretrained_top1_pct"],
            "dense_top1_pct": reference["top1_pct"], "pruned_top1_pct": top1,
            "delta_top1_pp": top1 - reference["top1_pct"],
            "dense_latency_ms": reference["latency_ms"], "pruned_latency_ms": latency,
            "speedup": reference["latency_ms"] / latency,
            "search_seconds": result["elapsed_time_sec"], "recovery_seconds": recovery["seconds"],
            "validation_seconds": validation_seconds, "latency_seconds": latency_seconds,
            "physical_build_seconds": build_seconds, "training": recovery,
            "total_seconds": time.perf_counter() - started, "l1_search_reused": reused_l1,
            "peak_gpu_search": search_peak, "peak_gpu_recovery_and_inference": peak,
            "local_search": result.get("local_search"),
        }
        if not completed_record(record, self.signature, problem.instance_name, algorithm,
                                seed, self.config, problem):
            raise RuntimeError(f"Invalid completed run for {algorithm} seed {seed}")
        return record

    def run_cell(self, arch, reduction, algorithms, seeds):
        protocol = self.protocol
        protocol.clear_cache()
        model = load_backbone(arch, checkpoint=self.checkpoints[arch])
        batches = protocol.proxy_batches(arch)
        problem = MaskedPruningProblem(
            arch, reduction, batches["calibration"], batches["search"], model=model,
            class_indices=protocol.classes, max_evals=self.config["max_evals"],
            device=protocol.device, input_size=self.config["input_size"],
        )
        repair = PruningRepair(problem)
        images = batches["search"][0][0]
        l1_cache = {}
        try:
            for seed in seeds:
                for algo in algorithms:
                    path = self.output / "logs" / problem.instance_name / algo / f"seed_{seed:02}.json"
                    record = load_json(path)
                    if completed_record(record, self.signature, problem.instance_name, algo,
                                        seed, self.config, problem):
                        sync_csv(path.with_suffix(".csv"), record)
                    else:
                        reference = self.dense_reference(problem, images, seed)
                        record = self.run_seed(problem, repair, algo, seed, images, reference, l1_cache)
                        save_json(path, record)
                        sync_csv(path.with_suffix(".csv"), record)
                        print(f"{problem.instance_name} {algo} seed {seed:02} "
                              f"fitness={record['best_fitness']:.3f} dense={reference['top1_pct']:.2f}% "
                              f"pruned={record['pruned_top1_pct']:.2f}% "
                              f"latency={record['pruned_latency_ms']:.2f} ms "
                              f"total={record['total_seconds']:.1f}s", flush=True)
                    if algo == "l1_pruner" and not l1_cache:
                        l1_cache.update(best_solution=np.asarray(record["final_mask"], dtype=np.int32),
                                        best_fitness=record["best_fitness"], evaluations_used=1,
                                        history=pd.DataFrame(record["trajectory"]),
                                        elapsed_time_sec=record["search_seconds"])
        finally:
            del problem, model, batches, repair, images
            protocol.clear_cache()


def main(argv=None):
    args = parse_args(argv)
    config = effective_config(json.loads(args.config.read_text()), args)
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use CUDA-enabled PyTorch with access to the NVIDIA device.")
    torch.set_num_threads(config["cpu_threads"])
    if config["device"] == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    output = (args.output or (SMOKE_OUTPUT if args.smoke_test else OUTPUT)).resolve()
    if args.smoke_test and output == OUTPUT.resolve():
        raise SystemExit("Use a separate output directory for smoke-test logs")
    root = (ROOT / config["dataset_root"]).resolve()
    checkpoints = checkpoint_paths(args, config)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"A benchmark process is already using {output}") from None
        protocol = protocol_class(config)(root, config)
        manifest = manifest_for(config, protocol, checkpoints)
        path = output / "settings.json"
        existing = load_json(path)
        if path.exists() and existing != manifest:
            raise SystemExit(f"Run settings differ from {path}. Choose a new output directory.")
        if not path.exists():
            save_json(path, manifest)
        signature = run_identity(manifest)
        algorithms = config["algorithms"] if args.suite == "main" else [PROPOSED, *config["ablations"]]
        if args.smoke_test:
            algorithms = config["smoke"]["algorithms"]
        seeds = parse_seeds(config["seeds"])
        run = Benchmark(config, protocol, checkpoints, output, signature)
        started = time.perf_counter()
        for arch in config["architectures"]:
            for reduction in config["target_reductions"]:
                run.run_cell(arch, reduction, algorithms, seeds)
        print(f"Finished {args.suite} in {time.perf_counter() - started:.1f}s at {output}", flush=True)


if __name__ == "__main__":
    main()
