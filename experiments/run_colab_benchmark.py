"""Run one resumable slice of the final benchmark on a single hosted GPU (Colab or Kaggle)."""

import argparse
from collections import defaultdict
from copy import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from experiments.final_pruning_protocol import protocol_class
from experiments.p_conditions import p4_target, select_headline_seed
from experiments.benchmark_io import parse_seeds
from experiments.run_final_benchmark import (
    CONFIG, PROPOSED, SCHEMA_VERSION, TRACE_COLUMNS, UNIT, VARIANTS, Benchmark,
    checkpoint_paths, completed_record, effective_config, load_json, make_algorithm,
    manifest_for, run_identity, timed,
)
from src.problems.pruning import load_backbone
from src.problems.pruning_repair import PruningRepair
from src.problems.pruning_search import MaskedPruningProblem


CELLS = {
    "resnet50_45": ("resnet50", 0.45),
    "resnet50_55": ("resnet50", 0.55),
    "deit_small_45": ("deit_small", 0.45),
    "deit_small_55": ("deit_small", 0.55),
}
DEFAULT_ALGOS = ("guided_pbil_ls", "guided_umda_ls")
RECOVERY_FIELDS = (
    "dense_pretrained_top1_pct", "dense_top1_pct", "pruned_top1_pct", "delta_top1_pp",
    "dense_latency_ms", "pruned_latency_ms", "speedup", "recovery_seconds",
    "validation_seconds", "latency_seconds", "physical_build_seconds", "training",
    "peak_gpu_recovery_and_inference",
)


FINAL_FIELDS = (
    "best_fitness", "flops", "flops_cap", "base_flops", "parameters", "base_parameters",
    "flops_reduction_pct", "parameter_reduction_pct", "dense_top1_pct", "pruned_top1_pct",
    "delta_top1_pp", "dense_latency_ms", "pruned_latency_ms", "speedup", "recovery_seconds",
    "validation_seconds", "latency_seconds",
)


def colab_protocol(config):
    base = protocol_class(config)

    class ColabProtocol(base):
        def proxy_batches(self, arch):
            proxy = copy(self)
            proxy.config = {**self.config, "batch_size": self.config["colab"]["proxy_batch_size"]}
            return base.proxy_batches(proxy, arch)

    return ColabProtocol


def cell_name(arch, reduction):
    return f"{arch}_{round(100 * reduction)}"


def cell_spec(cell):
    if cell in CELLS:
        return CELLS[cell]
    arch, percent = cell.rsplit("_", 1)
    return arch, int(percent) / 100


def experiment_cells(config):
    return [cell_name(arch, reduction) for arch in config["architectures"]
            for reduction in config["target_reductions"]]


def colab_plan(gpu_bytes, recovery_seeds=5):
    fast = gpu_bytes >= 14 * 2**30
    return {"proxy_batch_size": 128 if fast else 64, "cudnn_benchmark": fast,
            "recovery_seeds": recovery_seeds}


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def save(path, data):
    atomic_write(path, json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


def sync_trace(path, record):
    desired = pd.DataFrame(record["trajectory"], columns=TRACE_COLUMNS).to_csv(index=False)
    if not path.is_file() or path.read_text() != desired:
        atomic_write(path, desired)


def recovery_enabled(config, seed):
    return seed <= config["colab"]["recovery_seeds"]


def completed_colab_record(record, signature, cell, algo, seed, config, problem=None):
    recovery = recovery_enabled(config, seed)
    if (not record or record.get("post_recovery_measured") is not recovery
            or not isinstance(record.get("runtime"), dict) or not record["runtime"].get("gpu")):
        return False
    if recovery:
        return completed_record(record, signature, cell, algo, seed, config, problem)
    expected = 1 if algo == "l1_pruner" else config["max_evals"]
    if any(record.get(key) != value for key, value in {
        "schema_version": SCHEMA_VERSION, "run_identity": signature, "cell": cell,
        "architecture": cell_spec(cell)[0], "algorithm": algo, "seed": seed,
        "evaluation_unit": UNIT, "evaluations_used": expected, "feasible_evaluations": expected,
        "constraint_violations": 0, "shape_errors": 0,
    }.items()) or any(field not in record or record[field] is not None for field in RECOVERY_FIELDS):
        return False
    numeric = ("best_fitness", "flops", "flops_cap", "base_flops", "parameters",
               "base_parameters", "flops_reduction_pct", "parameter_reduction_pct",
               "search_seconds", "total_seconds")

    def finite(row, fields):
        return all(type(row.get(key)) in (int, float) and math.isfinite(row[key]) for key in fields)

    if not finite(record, numeric):
        return False
    if not (0 < record["flops"] <= record["flops_cap"] < record["base_flops"]
            and 0 < record["parameters"] <= record["base_parameters"]
            and 0 <= record["search_seconds"] and 0 <= record["total_seconds"]):
        return False
    mask, history = record.get("final_mask"), record.get("trajectory")
    if (not isinstance(mask, list) or not mask or any(type(v) is not int or v not in (0, 1) for v in mask)
            or not isinstance(history, list) or not history
            or any(not isinstance(row, dict) or not finite(row, TRACE_COLUMNS) for row in history)):
        return False
    used = [row["evaluations_used"] for row in history]
    fitness = [row["best_so_far_fitness"] for row in history]
    if (used[0] < 1 or used[-1] != expected or fitness[-1] != record["best_fitness"]
            or any(a >= b for a, b in zip(used, used[1:]))
            or any(a > b for a, b in zip(fitness, fitness[1:]))):
        return False
    if algo != "l1_pruner":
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


def configure(args, props):
    previous = load_json(args.output / "settings.json")
    config = effective_config(json.loads(args.config.read_text()), args)
    recovery_seeds = config.get("recovery_seeds", 5)
    proposed = colab_plan(props.total_memory, recovery_seeds)
    algorithms = getattr(args, "algorithms", None)
    if algorithms:
        config["algorithms"] = list(dict.fromkeys(algorithms))
    targets = getattr(args, "targets", None)
    if targets and not config["smoke_test"]:
        config["target_reductions"] = sorted(set(targets))
    if "p4_target" in config and config["p4_target"] not in config["target_reductions"]:
        raise ValueError(f"FLOPs targets must include the P4 target {config['p4_target']}")
    if previous:
        selected = previous.get("config", {}).get("colab")
        if selected not in (colab_plan(0, recovery_seeds), colab_plan(16 * 2**30, recovery_seeds)):
            raise ValueError("This output directory already contains a different experiment")
        if selected["proxy_batch_size"] > proposed["proxy_batch_size"]:
            raise ValueError("Resume this 128-image proxy with a GPU that has at least 14 GiB")
        proposed = selected
    config["colab"] = proposed
    return config


def prepare_manifest(config, protocol, weights, output):
    manifest = manifest_for(config, protocol, weights)
    # Headline recovery settings live in each headline record instead, so raising that budget
    # later repeats only the headline tier, not the search.
    manifest["config"] = {key: value for key, value in manifest["config"].items()
                          if key != "final_recovery"}
    device = manifest.pop("hardware")
    device.update(manifest.pop("versions"), cudnn=torch.backends.cudnn.version(),
                  compute_capability=list(torch.cuda.get_device_capability()))
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest["colab_implementation_sha256"] = digest
    manifest["hardware"] = {"device": "cuda", "runtime": "Google Colab",
                            "timing": "paired dense and pruned on the same GPU type and software build"}
    path = output / "settings.json"
    if path.exists():
        if load_json(path) != manifest:
            raise ValueError(f"Experiment settings or input files differ from {path}")
    else:
        save(path, manifest)
    return run_identity(manifest), device


def preload_dense(bench, config):
    protocol = bench.protocol
    for arch in config["architectures"]:
        path = bench.output / "dense" / arch / "pretrained.json"
        record = load_json(path)
        if (not record or record.get("run_identity") != bench.signature
                or type(record.get("top1_pct")) not in (int, float)
                or not math.isfinite(record["top1_pct"])):
            model = load_backbone(arch, checkpoint=bench.checkpoints[arch]).to(protocol.device).eval()
            if arch == "resnet50":
                model.to(memory_format=torch.channels_last)
            accuracy = protocol.accuracy(model, arch)
            record = {"run_identity": bench.signature, "top1_pct": accuracy}
            save(path, record)
            del model
            protocol.clear_cache()
        print(f"{arch} dense pretrained Top-1 = {record['top1_pct']:.2f}% on the full ImageNet-1k validation split", flush=True)
        if record["top1_pct"] < config["smoke"]["dense_top1_floor_pct"]:
            raise RuntimeError(f"Dense accuracy sanity check failed for {arch}")


def _cached_l1(record):
    return {"best_solution": np.asarray(record["final_mask"], dtype=np.int32),
            "best_fitness": record["best_fitness"], "evaluations_used": 1,
            "history": pd.DataFrame(record["trajectory"]), "elapsed_time_sec": record["search_seconds"]}


def search_only(bench, problem, repair, algo, seed, cache):
    started = time.perf_counter()
    bench.protocol.reset_peak()
    reused = algo == "l1_pruner" and bool(cache)
    if reused:
        result = cache
    else:
        with problem.masked_search():
            result = make_algorithm(algo, problem, repair, bench.config, seed).run()
        if problem.infeasible_evals:
            raise RuntimeError(f"{algo} produced infeasible masks")
        if algo == "l1_pruner":
            cache.update(result)
    mask = result["best_solution"]
    flops, parameters = problem.flops(mask), problem.parameter_count(mask)
    return {
        **dict.fromkeys(RECOVERY_FIELDS), "schema_version": SCHEMA_VERSION,
        "run_identity": bench.signature, "cell": problem.instance_name,
        "architecture": problem.arch, "algorithm": algo, "seed": seed,
        "evaluation_unit": UNIT, "best_fitness": float(result["best_fitness"]),
        "evaluations_used": result["evaluations_used"], "feasible_evaluations": result["evaluations_used"],
        "constraint_violations": 0, "shape_errors": 0, "final_mask": mask.tolist(),
        "trajectory": result["history"].to_dict("records"),
        "flops": flops, "flops_cap": problem.flops_cap, "base_flops": problem.base_flops,
        "parameters": parameters, "base_parameters": problem.base_parameters,
        "flops_reduction_pct": 100 * (1 - flops / problem.base_flops),
        "parameter_reduction_pct": 100 * (1 - parameters / problem.base_parameters),
        "search_seconds": result["elapsed_time_sec"], "total_seconds": time.perf_counter() - started,
        "l1_search_reused": reused, "peak_gpu_search": bench.protocol.peak(),
        "local_search": result.get("local_search"),
    }


def run_cell(bench, cell, algorithms, seeds, output, device, deadline):
    protocol, config = bench.protocol, bench.config
    arch, reduction = cell_spec(cell)
    pending, l1_cache = [], {}
    seconds = defaultdict(list)
    for seed in seeds:
        for algo in algorithms:
            path = output / "logs" / cell / algo / f"seed_{seed:02}.json"
            record = load_json(path)
            if completed_colab_record(record, bench.signature, cell, algo, seed, config):
                sync_trace(path.with_suffix(".csv"), record)
                if algo == "l1_pruner" and not l1_cache:
                    l1_cache.update(_cached_l1(record))
                if record["runtime"] == device:
                    seconds[recovery_enabled(config, seed)].append(record["total_seconds"])
            else:
                pending.append((seed, algo, path))
    print(f"{cell} / {len(pending)} pending, {len(seeds) * len(algorithms) - len(pending)} resumed",
          flush=True)
    if not pending or time.monotonic() >= deadline:
        return len(pending)

    protocol.clear_cache()
    model = load_backbone(arch, checkpoint=bench.checkpoints[arch])
    batches = protocol.proxy_batches(arch)
    problem = MaskedPruningProblem(
        arch, reduction, batches["calibration"], batches["search"], model=model,
        class_indices=protocol.classes, max_evals=config["max_evals"], device=protocol.device,
        input_size=config["input_size"],
    )
    repair = PruningRepair(problem)
    latency_images = batches["search"][0][0][:config["batch_size"]]
    try:
        for index, (seed, algo, path) in enumerate(pending):
            if time.monotonic() >= deadline:
                return len(pending) - index
            started = time.perf_counter()
            recover = recovery_enabled(config, seed)
            if recover:
                reference = bench.dense_reference(problem, latency_images, seed)
                record = bench.run_seed(problem, repair, algo, seed, latency_images, reference, l1_cache)
            else:
                record = search_only(bench, problem, repair, algo, seed, l1_cache)
            record.update(post_recovery_measured=recover, runtime=device)
            if not completed_colab_record(record, bench.signature, cell, algo, seed, config, problem):
                raise RuntimeError(f"Invalid completed seed for {cell} {algo} seed {seed:02}")
            save(path, record)
            sync_trace(path.with_suffix(".csv"), record)
            elapsed = time.perf_counter() - started
            seconds[recover].append(elapsed)
            eta = sum(mean(seconds[recovery_enabled(config, n)] or [elapsed])
                      for n, _, _ in pending[index + 1:]) / 60
            top1 = f"{record['pruned_top1_pct']:.2f}%" if recover else "—"
            print(f"[{cell} | {algo} | seed {seed:02}/{max(seeds)}] "
                  f"best_val={record['best_fitness']:.3f} recovered_top1={top1} "
                  f"elapsed={elapsed:.1f}s | ETA={eta:.1f}m", flush=True)
    finally:
        del model, batches, latency_images, problem, repair
        protocol.clear_cache()
    print(f"{cell} complete / 0 pending", flush=True)
    return 0


def completed_final_record(record, signature, cell, algo, seed=None, mask=None, settings=None):
    if not record or any(record.get(key) != value for key, value in {
        "schema_version": SCHEMA_VERSION, "tier": "headline", "run_identity": signature,
        "cell": cell, "algorithm": algo, "constraint_violations": 0,
    }.items()):
        return False
    if (seed is not None and record.get("selected_seed") != seed) or (
            mask is not None and record.get("final_mask") != list(mask)) or (
            settings is not None and record.get("settings") != settings):
        return False
    if not all(type(record.get(key)) in (int, float) and math.isfinite(record[key])
               for key in FINAL_FIELDS):
        return False
    return (0 < record["flops"] <= record["flops_cap"] < record["base_flops"]
            and 0 <= record["pruned_top1_pct"] <= 100 and record["pruned_latency_ms"] > 0
            and math.isclose(record["delta_top1_pp"],
                             record["pruned_top1_pct"] - record["dense_top1_pct"], abs_tol=1e-9))


def run_final(bench, cell, algorithms, seeds, output, device, deadline):
    """Recover the best-fitness mask of each algorithm with the longer headline schedule."""
    protocol, config = bench.protocol, bench.config
    if not hasattr(protocol, "fine_tune_resumable"):
        raise ValueError("The headline recovery tier needs the ImageNet-1k protocol")
    arch, reduction = cell_spec(cell)
    jobs, waiting = [], 0
    for algo in algorithms:
        found = {}
        for seed in seeds:
            record = load_json(output / "logs" / cell / algo / f"seed_{seed:02}.json")
            if completed_colab_record(record, bench.signature, cell, algo, seed, config):
                found[seed] = record
        if len(found) < len(seeds):
            print(f"{cell} / {algo}: {len(seeds) - len(found)} search seeds are still pending. "
                  "Finish the main suite first.", flush=True)
            waiting += 1
            continue
        seed = select_headline_seed({number: row["best_fitness"] for number, row in found.items()})
        done = load_json(output / "final" / cell / f"{algo}.json")
        if completed_final_record(done, bench.signature, cell, algo, seed, found[seed]["final_mask"],
                                  config["final_recovery"]):
            print(f"{cell} / {algo}: headline recovery complete "
                  f"(Top-1 {done['pruned_top1_pct']:.2f}%, Δ {done['delta_top1_pp']:+.2f} pp)", flush=True)
            continue
        jobs.append((algo, seed, found))
    if not jobs or time.monotonic() >= deadline:
        return len(jobs) + waiting

    protocol.clear_cache()
    model = load_backbone(arch, checkpoint=bench.checkpoints[arch])
    batches = protocol.proxy_batches(arch)
    problem = MaskedPruningProblem(
        arch, reduction, batches["calibration"], batches["search"], model=model,
        class_indices=protocol.classes, max_evals=config["max_evals"], device=protocol.device,
        input_size=config["input_size"],
    )
    latency_images = batches["search"][0][0][:config["batch_size"]]
    try:
        for index, (algo, seed, found) in enumerate(jobs):
            if time.monotonic() >= deadline:
                return len(jobs) - index + waiting
            source = found[seed]
            directory = output / "final" / cell
            directory.mkdir(parents=True, exist_ok=True)
            mask = np.asarray(source["final_mask"], dtype=np.int32)
            reference = bench.dense_reference(problem, latency_images, seed)
            started = time.perf_counter()
            protocol.clear_cache()
            protocol.reset_peak()
            student = problem.build_model(mask)
            parameters = sum(param.numel() for param in student.parameters())
            if parameters != problem.parameter_count(mask):
                raise RuntimeError("Physical pruning and structural parameter counts disagree")
            print(f"[{cell} | {algo} | headline] recovering the seed {seed:02} mask "
                  f"(best search fitness {source['best_fitness']:.3f} of {len(found)} seeds)", flush=True)
            training = protocol.fine_tune_resumable(student, arch, seed, problem.model,
                                                    directory / f"{algo}.state.pt", deadline)
            if training is None:
                print(f"Time slice ended during the {cell} headline recovery. "
                      "Rerun this section to resume from the last saved epoch.", flush=True)
                return len(jobs) - index + waiting
            top1, validation_seconds = timed(protocol.accuracy, student, arch)
            latency, latency_seconds = timed(protocol.latency, student, latency_images)
            flops = problem.flops(mask)
            weights = directory / f"{algo}_weights.pt"
            staged = weights.with_name(weights.name + ".tmp")
            torch.save({"architecture": arch, "mask": mask.tolist(),
                        "state_dict": student.state_dict()}, staged)
            os.replace(staged, weights)
            record = {
                "schema_version": SCHEMA_VERSION, "tier": "headline", "run_identity": bench.signature,
                "cell": cell, "architecture": arch, "algorithm": algo, "selected_seed": seed,
                "selection": "highest proxy search fitness over the completed seeds; validation unused",
                "seeds_considered": sorted(found), "best_fitness": float(source["best_fitness"]),
                "settings": config["final_recovery"],
                "final_mask": mask.tolist(), "evaluations_used": source["evaluations_used"],
                "feasible_evaluations": source["feasible_evaluations"], "constraint_violations": 0,
                "flops": flops, "flops_cap": problem.flops_cap, "base_flops": problem.base_flops,
                "flops_reduction_pct": 100 * (1 - flops / problem.base_flops),
                "parameters": parameters, "base_parameters": problem.base_parameters,
                "parameter_reduction_pct": 100 * (1 - parameters / problem.base_parameters),
                "dense_pretrained_top1_pct": reference["pretrained_top1_pct"],
                "dense_top1_pct": reference["top1_pct"], "pruned_top1_pct": top1,
                "delta_top1_pp": top1 - reference["top1_pct"],
                "dense_latency_ms": reference["latency_ms"], "pruned_latency_ms": latency,
                "speedup": reference["latency_ms"] / latency,
                "recovery_seconds": training["seconds"], "validation_seconds": validation_seconds,
                "latency_seconds": latency_seconds, "training": training,
                "total_seconds": time.perf_counter() - started, "weights_file": weights.name,
                "runtime": device, "peak_gpu": protocol.peak(),
            }
            if not completed_final_record(record, bench.signature, cell, algo, seed,
                                          record["final_mask"], config["final_recovery"]):
                raise RuntimeError(f"Invalid headline record for {cell} {algo}")
            save(directory / f"{algo}.json", record)
            (directory / f"{algo}.state.pt").unlink(missing_ok=True)
            del student
            protocol.clear_cache()
            print(f"[{cell} | {algo} | headline] Top-1 {top1:.2f}% vs dense {reference['top1_pct']:.2f}% "
                  f"(Δ {record['delta_top1_pp']:+.2f} pp) at {record['flops_reduction_pct']:.1f}% "
                  f"FLOPs ↓, speed-up {record['speedup']:.2f}×", flush=True)
    finally:
        del model, batches, latency_images, problem
        protocol.clear_cache()
    return waiting


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--resnet-checkpoint", type=Path, required=True)
    parser.add_argument("--deit-checkpoint", type=Path, required=True)
    parser.add_argument("--suite", choices=("main", "ablation", "final"), default="main")
    parser.add_argument("--cell", action="append")
    parser.add_argument("--algorithms", nargs="+", choices=sorted(VARIANTS), default=list(DEFAULT_ALGOS))
    parser.add_argument("--targets", nargs="+", type=float,
                        help="FLOPs reduction targets, fixed when the output folder is created")
    parser.add_argument("--final-algorithms", nargs="+", choices=sorted(VARIANTS), default=[PROPOSED])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--preload-dense", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=45)
    parser.set_defaults(device="cuda")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.error("Select a GPU runtime")
    if args.max_minutes <= 0 or not math.isfinite(args.max_minutes):
        parser.error("--max-minutes must be positive")
    props = torch.cuda.get_device_properties(0)
    args.output = args.output.resolve()
    config = configure(args, props)
    torch.set_num_threads(config["cpu_threads"])
    torch.backends.cudnn.benchmark = config["colab"]["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = not torch.backends.cudnn.benchmark
    if hasattr(torch.backends.cudnn, "benchmark_limit"):
        torch.backends.cudnn.benchmark_limit = 4
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.resnet_checkpoint.resolve().parent
    gpu_tag = os.environ.get("CUDA_VISIBLE_DEVICES", "0").replace(",", "_")
    with (cache / f".assignment2_cuda_{gpu_tag}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A benchmark process is already active on GPU {gpu_tag}")
        protocol = colab_protocol(config)(args.data_root.resolve(), config)
        weights = checkpoint_paths(args, config)
        signature, device = prepare_manifest(config, protocol, weights, args.output)
        hardware_id = hashlib.sha256(json.dumps(device, sort_keys=True).encode()).hexdigest()[:16]
        bench = Benchmark(config, protocol, weights, args.output / "devices" / hardware_id, signature)
        print(f"{props.name} / {props.total_memory / 2**30:.1f} GiB / "
              f"proxy batch {config['colab']['proxy_batch_size']} / algos={config['algorithms']}", flush=True)
        if args.preload_dense:
            preload_dense(bench, config)
            return
        seeds = parse_seeds(config["seeds"])
        cells = experiment_cells(config)
        unknown = sorted(set(args.cell or ()) - set(cells))
        if unknown:
            parser.error(f"{', '.join(unknown)} not in this experiment's cells: {', '.join(cells)}")
        selected = list(dict.fromkeys(args.cell or cells))
        deadline = time.monotonic() + args.max_minutes * 60
        if args.suite == "final":
            target = p4_target(config)
            for cell in [name for name in selected if cell_spec(name)[1] == target]:
                remaining = run_final(bench, cell, args.final_algorithms, seeds, args.output,
                                      device, deadline)
                if remaining:
                    print(f"{remaining} headline job(s) pending in {cell}.", flush=True)
                if time.monotonic() >= deadline:
                    print("Time slice ended. Rerun this section to resume.", flush=True)
                    break
            return
        algorithms = config["algorithms"] if args.suite == "main" else [PROPOSED, *config["ablations"]]
        for cell in selected:
            remaining = run_cell(bench, cell, algorithms, seeds, args.output, device, deadline)
            if remaining:
                print(f"Time slice ended with {remaining} pending in {cell}. Rerun this cell to resume.",
                      flush=True)
                break


if __name__ == "__main__":
    main()
