from argparse import Namespace
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("timm")

from experiments.analyze_final_benchmark import figures, read_results, report, tables
from experiments.run_colab_benchmark import (
    RECOVERY_FIELDS, atomic_write, colab_plan, completed_colab_record, configure, run_cell,
    run_identity, search_only, sync_trace,
)
from experiments.run_final_benchmark import CONFIG, PROPOSED, UNIT
from src.problems.pruning_repair import PruningRepair
from src.problems.pruning_search import MaskedPruningProblem


def test_colab_plan_survives_gpu_reassignment(tmp_path):
    args = Namespace(output=tmp_path, config=CONFIG, data_root=Path("/content/data"),
                     device="cuda", smoke_test=False)
    t4 = Namespace(total_memory=15 * 2**30)
    l4 = Namespace(total_memory=22 * 2**30)
    plan = configure(args, t4)
    assert plan["colab"] == {"proxy_batch_size": 128, "cudnn_benchmark": True, "recovery_seeds": 3}
    assert plan["batch_size"] == 64
    assert colab_plan(6 * 2**30)["proxy_batch_size"] == 64
    (tmp_path / "settings.json").write_text(json.dumps({"config": plan}))
    assert configure(args, l4) == plan
    with pytest.raises(ValueError, match="at least 14 GiB"):
        configure(args, Namespace(total_memory=6 * 2**30))


def test_single_seed_search_only_keeps_recovery_fields_missing():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        validation = [(torch.zeros(2, 3, 32, 32), torch.arange(2))]
        problem = MaskedPruningProblem("deit_small", .45, validation_batches=validation,
                                      max_evals=2, input_size=32, pretrained=False, device="cpu",
                                      class_indices=[0, 217])
        config = {"max_evals": 2, "pop_size": 2, "selection_ratio": .3,
                  "colab": {"recovery_seeds": 5}}
        protocol = Namespace(reset_peak=lambda: None, peak=dict)
        bench = Namespace(config=config, signature="dry-run", protocol=protocol)
        record = search_only(bench, problem, PruningRepair(problem), "V3_no_local_search", 6, {})
        record.update(post_recovery_measured=False, runtime={"gpu": "test"})
        assert completed_colab_record(record, bench.signature, problem.instance_name,
                                      "V3_no_local_search", 6, config, problem)
        assert all(record[field] is None for field in RECOVERY_FIELDS)
        json.dumps(record, allow_nan=False)
    finally:
        torch.set_num_threads(previous_threads)


def _record(signature, algo, seed):
    record = {
        **dict.fromkeys(RECOVERY_FIELDS), "schema_version": 1, "run_identity": signature,
        "cell": "resnet50_45", "architecture": "resnet50", "algorithm": algo,
        "seed": seed, "evaluation_unit": UNIT, "evaluations_used": 20,
        "feasible_evaluations": 20, "constraint_violations": 0, "shape_errors": 0,
        "final_mask": [0, 1, 1], "best_fitness": 70, "flops": 50, "flops_cap": 55,
        "base_flops": 100, "parameters": 20, "base_parameters": 50, "flops_reduction_pct": 50,
        "parameter_reduction_pct": 60, "search_seconds": 2, "total_seconds": 2,
        "trajectory": [{"iteration": 1, "evaluations_used": 20,
                        "best_so_far_fitness": 70, "elapsed_time_sec": 2}],
        "post_recovery_measured": seed <= 5, "runtime": {"gpu": "T4"}, "l1_search_reused": False,
        "peak_gpu_search": {"allocated_mib": 100, "reserved_mib": 150},
    }
    if seed <= 5:
        record.update(dense_top1_pct=99, pruned_top1_pct=80, delta_top1_pp=-19,
                      dense_latency_ms=4, pruned_latency_ms=2, speedup=2, recovery_seconds=3,
                      validation_seconds=2, latency_seconds=1)
    return record


def test_saved_records_resume_and_analysis_uses_measured_recovery(tmp_path):
    config = {
        "architectures": ["resnet50"], "target_reductions": [.45], "algorithms": [PROPOSED, "guided_umda_ls"],
        "ablations": ["V1_no_prior"], "seeds": "5-6", "max_evals": 20, "pop_size": 20,
        "device": "cuda", "smoke_test": False, "colab": {"recovery_seeds": 5},
    }
    manifest = {"config": config, "dataset": {"validation_images_scored": 3925}}
    signature = run_identity(manifest)
    algos = [*config["algorithms"], *config["ablations"]]
    for algo in algos:
        for seed in (5, 6):
            json_path = tmp_path / "logs/resnet50_45" / algo / f"seed_{seed:02}.json"
            record = _record(signature, algo, seed)
            assert completed_colab_record(record, signature, "resnet50_45", algo, seed, config)
            atomic_write(json_path, json.dumps(record))
            if seed == 5:
                sync_trace(json_path.with_suffix(".csv"), record)
    bench = Namespace(protocol=None, config=config, signature=signature)
    assert run_cell(bench, "resnet50_45", algos, [5, 6], tmp_path, {"gpu": "T4"},
                    float("inf")) == 0
    assert len(list(tmp_path.rglob("seed_*.csv"))) == 6
    assert not list(tmp_path.rglob("*.tmp"))
    cells, methods, logs = read_results(tmp_path, manifest)
    main, ablation = tables(cells, methods, logs, config)
    assert main["Recovered runs"].tolist() == [1, 1]
    assert main["Paired seeds"].tolist() == [0, 2]
    assert main["Top-1 paired seeds"].tolist() == [0, 1]
    assert main["Top-1 Wilcoxon p"].isna().all()
    assert main["Pruned Top-1 (%)"].tolist() == [80, 80]
    figures(cells, methods, logs, config, tmp_path / "plots", "30runs")
    assert len(list(tmp_path.rglob("*.svg"))) == 3
    report(tmp_path, manifest, cells, logs, main, ablation, "30runs")
    assert "Later seeds carry missing recovery values" in (tmp_path / "FINAL_EXPERIMENT_SUMMARY.md").read_text()
