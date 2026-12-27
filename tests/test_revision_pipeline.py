"""Tests for the isolated CIFAR-100 revision benchmark, ablations, manifests, and stats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")
pytest.importorskip("scipy")

from revision_experiments.ablation_variants import (
    EXP_A_METHODS,
    EXP_B_METHODS,
    EXP_C_METHODS,
    run_method_search,
)
from revision_experiments.analyze_results import analyze_all, holm_bonferroni, load_stage2_records
from revision_experiments.baselines import (
    FPGMPruner,
    LAMPPruner,
    RandomLayerPruner,
    TaylorDepGraphPruner,
)
from revision_experiments.cifar100_protocol import build_cifar100_backbone
from revision_experiments.manifest_utils import verify_stage_manifest, write_stage_manifest
from revision_experiments.second_order_saliency import compute_second_order_fisher_saliency
from revision_experiments.soft_penalty_problem import RevisionPruningProblem
from src.problems.pruning_repair import PruningRepair


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_manifest_roundtrip_and_tamper_detection(tmp_path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "sub" / "b.json").parent.mkdir(parents=True)
    (tmp_path / "sub" / "b.json").write_text('{"x":1}\n', encoding="utf-8")

    manifest = write_stage_manifest(tmp_path, "test_manifest.sha256", meta_name="meta.json", metadata={"ok": True})
    assert manifest.is_file()
    entries = verify_stage_manifest(tmp_path, "test_manifest.sha256")
    assert set(entries.keys()) == {"a.txt", "meta.json", "sub/b.json"}

    # Tampering must raise RuntimeError
    (tmp_path / "a.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_stage_manifest(tmp_path, "test_manifest.sha256")


def test_soft_penalty_formula_and_feasibility_tracking():
    torch.manual_seed(0)
    model = build_cifar100_backbone("resnet50", pretrained=False)
    batch = (torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3]))
    problem = RevisionPruningProblem(
        "resnet50",
        0.50,
        calibration_batches=[batch],
        validation_batches=[batch],
        model=model,
        class_indices=torch.arange(100),
        max_evals=4,
        device="cpu",
        input_size=64,
        enforce_hard_cap=False,
        soft_penalty_gamma=100.0,
    )
    repair = PruningRepair(problem)
    rng = np.random.default_rng(7)
    feasible_mask = repair.saliency_guided_repair(problem.full_mask(), rng)
    over_mask = problem.full_mask()  # 100% FLOPs -> ratio = 1 / 0.5 = 2.0 -> excess = 1.0
    zero_bank_mask = np.zeros(problem.dim, dtype=np.int32)

    with problem.masked_search():
        scores = problem.evaluate_batch(np.stack([feasible_mask, over_mask, zero_bank_mask]))

    assert problem.eval_count == 3
    assert problem.budget_feasible_evals == 2  # feasible_mask and zero_bank_mask
    assert problem.structural_feasible_evals == 1  # only feasible_mask has all banks > 0 and <= cap
    rec_over = problem.eval_records[1]
    assert not rec_over["budget_feasible"]
    expected_pen = rec_over["raw_fitness"] - 100.0 * (problem.base_flops / problem.flops_cap - 1.0)
    assert scores[1] == pytest.approx(expected_pen, rel=1e-6)
    summary = problem.feasibility_summary()
    assert summary["budget_feasibility_rate_pct"] == pytest.approx(200.0 / 3.0)


def test_all_baselines_and_ablation_variants_on_resnet50():
    torch.manual_seed(3)
    model = build_cifar100_backbone("resnet50", pretrained=False)
    batch = (torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3]))
    problem = RevisionPruningProblem(
        "resnet50",
        0.50,
        calibration_batches=[batch],
        validation_batches=[batch],
        model=model,
        class_indices=torch.arange(100),
        max_evals=40,
        device="cpu",
        input_size=64,
        soft_penalty_gamma=100.0,
    )
    fisher = compute_second_order_fisher_saliency(problem, max_batches=1)
    assert fisher.shape == (problem.dim,)
    assert np.all(np.isfinite(fisher)) and np.any(fisher > 0)
    repair = PruningRepair(problem, saliency=fisher, min_bank_ratio=0.05)
    search_cfg = {
        "max_evals": 40,
        "pop_size": 20,
        "selection_ratio": 0.3,
        "learning_rate": 0.15,
        "mutation_prob": 0.02,
        "mutation_shift": 0.05,
        "ls_top_k": 1,
        "ls_budget_fraction": 0.2,
        "ls_max_scans_per_generation": 1,
        "de_fraction": 0.4,
        "de_F": 0.5,
        "de_CR": 0.7,
        "sa_steps_per_generation": 4,
        "sa_t0": 1.0,
        "sa_cooling": 0.9,
        "sa_t_min": 1e-3,
    }

    for baseline_cls in (RandomLayerPruner, FPGMPruner, TaylorDepGraphPruner, LAMPPruner):
        problem.enforce_hard_cap = True
        with problem.masked_search():
            res = baseline_cls(problem, seed=1).run()
        mask = res["best_solution"]
        assert (problem.layout.counts(mask) > 0).all()
        assert problem.flops(mask) <= problem.flops_cap
        pruned = problem.build_model(mask)
        assert sum(p.numel() for p in pruned.parameters()) == problem.parameter_count(mask)

    for variant in EXP_B_METHODS + EXP_C_METHODS:
        with problem.masked_search():
            res = run_method_search(variant, problem, repair, search_cfg, seed=1)
        final_mask = res["final_mask"]
        assert (problem.layout.counts(final_mask) > 0).all()
        assert problem.flops(final_mask) <= problem.flops_cap
        assert res["evaluations_used"] == 40
        if variant in ("ablation_b_pbil_hard_repair", "ablation_d_full_sg_pbil_ls", *EXP_C_METHODS):
            assert (problem.layout.counts(final_mask) >= repair.barrier).all()
            assert res["feasibility"]["budget_feasibility_rate_pct"] == 100.0


def test_taylor_depgraph_and_fisher_on_deit_small():
    torch.manual_seed(4)
    deit = build_cifar100_backbone("deit_small", pretrained=False)
    batch = (torch.randn(2, 3, 224, 224), torch.tensor([0, 1]))
    problem = RevisionPruningProblem(
        "deit_small",
        0.50,
        calibration_batches=[batch],
        validation_batches=[batch],
        model=deit,
        class_indices=torch.arange(100),
        max_evals=4,
        device="cpu",
        input_size=224,
    )
    fisher = compute_second_order_fisher_saliency(problem, max_batches=1)
    assert fisher.shape == (problem.dim,)
    assert np.all(np.isfinite(fisher)) and np.any(fisher > 0)

    problem.enforce_hard_cap = True
    with problem.masked_search():
        res = TaylorDepGraphPruner(problem, seed=1).run()
    mask = res["best_solution"]
    assert (problem.layout.counts(mask) > 0).all()
    assert problem.flops(mask) <= problem.flops_cap


def test_holm_and_statistical_analysis_exports(tmp_path):
    adj = holm_bonferroni([0.01, 0.04, 0.03, np.nan])
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)
    assert np.isnan(adj[3])

    # Build synthetic 15-seed Stage 2 dataset covering Exp A & Exp B
    s2_dir = tmp_path / "stage2"
    rng = np.random.default_rng(99)
    for arch, base_gf, base_pm in (("resnet50", 4.1, 23.7), ("deit_small", 4.6, 21.7)):
        for target in (0.30, 0.50, 0.70):
            cell = f"{arch}_{round(100 * target)}"
            for method, offset in (
                ("sg_pbil_ls", 0.0),
                ("random_pruning", -3.0),
                ("fpgm", -1.5),
                ("taylor_depgraph", -1.0),
                ("lamp", -1.2),
            ):
                for seed in range(1, 16):
                    noise = float(rng.normal(0.0, 0.25))
                    top1 = 80.0 + offset + noise
                    dense_top1 = 82.0
                    rec = {
                        "dataset": "cifar100",
                        "architecture": arch,
                        "target_reduction": target,
                        "cell": cell,
                        "method": method,
                        "seed": seed,
                        "final_mask_sha256": f"sha_{cell}_{method}_{seed}",
                        "dense_top1_pct": dense_top1,
                        "dense_top5_pct": 96.0,
                        "pruned_top1_pct": top1,
                        "pruned_top5_pct": top1 + 14.0,
                        "delta_top1_pp": top1 - dense_top1,
                        "delta_top5_pp": (top1 + 14.0) - 96.0,
                        "base_gflops": base_gf,
                        "gflops": base_gf * (1.0 - target),
                        "flops_reduction_pct": 100.0 * target,
                        "base_parameters_m": base_pm,
                        "parameters_m": base_pm * (1.0 - target),
                        "parameter_reduction_pct": 100.0 * target,
                        "dense_latency_ms": 20.0,
                        "pruned_latency_ms": 12.0,
                        "speedup": 20.0 / 12.0,
                        "budget_feasibility_rate_pct": 100.0,
                        "structural_feasibility_rate_pct": 100.0,
                        "unconstrained_violates_cap": False,
                        "unconstrained_violation_ratio": 0.0,
                        "was_projected_at_end": False,
                        "best_fitness": top1,
                        "evaluations_used": 300 if method == "sg_pbil_ls" else 1,
                        "search_seconds": 10.0,
                        "recovery_seconds": 100.0,
                    }
                    p = s2_dir / "results" / cell / method / f"seed_{seed:02d}.json"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps(rec), encoding="utf-8")

        for method, feas, viol in (
            ("ablation_a_standard_pbil", 42.0, True),
            ("ablation_b_pbil_hard_repair", 100.0, False),
            ("ablation_c_saliency_pbil_soft", 55.0, True),
            ("ablation_d_full_sg_pbil_ls", 100.0, False),
        ):
            cell = f"{arch}_50"
            for seed in range(1, 16):
                top1 = 76.0 if "a_" in method else (78.0 if "b_" in method else (77.5 if "c_" in method else 80.0))
                top1 += float(rng.normal(0.0, 0.2))
                rec = {
                    "dataset": "cifar100",
                    "architecture": arch,
                    "target_reduction": 0.50,
                    "cell": cell,
                    "method": method,
                    "seed": seed,
                    "final_mask_sha256": f"sha_{cell}_{method}_{seed}",
                    "dense_top1_pct": 82.0,
                    "dense_top5_pct": 96.0,
                    "pruned_top1_pct": top1,
                    "pruned_top5_pct": top1 + 14.0,
                    "delta_top1_pp": top1 - 82.0,
                    "delta_top5_pp": (top1 + 14.0) - 96.0,
                    "base_gflops": base_gf,
                    "gflops": base_gf * 0.5,
                    "flops_reduction_pct": 50.0,
                    "base_parameters_m": base_pm,
                    "parameters_m": base_pm * 0.5,
                    "parameter_reduction_pct": 50.0,
                    "dense_latency_ms": 20.0,
                    "pruned_latency_ms": 12.0,
                    "speedup": 20.0 / 12.0,
                    "budget_feasibility_rate_pct": feas,
                    "structural_feasibility_rate_pct": feas,
                    "unconstrained_violates_cap": viol,
                    "unconstrained_violation_ratio": 0.15 if viol else 0.0,
                    "was_projected_at_end": viol,
                    "best_fitness": top1,
                    "evaluations_used": 300,
                    "search_seconds": 10.0,
                    "recovery_seconds": 100.0,
                }
                p = s2_dir / "results" / cell / method / f"seed_{seed:02d}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(rec), encoding="utf-8")

        for method in EXP_C_METHODS:
            cell = f"{arch}_70"
            for seed in range(1, 16):
                top1 = 79.0 + float(rng.normal(0.0, 0.2))
                rec = {
                    "dataset": "cifar100",
                    "architecture": arch,
                    "target_reduction": 0.70,
                    "cell": cell,
                    "method": method,
                    "seed": seed,
                    "final_mask_sha256": f"sha_{cell}_{method}_{seed}",
                    "dense_top1_pct": 82.0,
                    "dense_top5_pct": 96.0,
                    "pruned_top1_pct": top1,
                    "pruned_top5_pct": top1 + 14.0,
                    "delta_top1_pp": top1 - 82.0,
                    "delta_top5_pp": (top1 + 14.0) - 96.0,
                    "base_gflops": base_gf,
                    "gflops": base_gf * 0.3,
                    "flops_reduction_pct": 70.0,
                    "base_parameters_m": base_pm,
                    "parameters_m": base_pm * 0.3,
                    "parameter_reduction_pct": 70.0,
                    "dense_latency_ms": 20.0,
                    "pruned_latency_ms": 10.0,
                    "speedup": 2.0,
                    "budget_feasibility_rate_pct": 100.0,
                    "structural_feasibility_rate_pct": 100.0,
                    "unconstrained_violates_cap": False,
                    "unconstrained_violation_ratio": 0.0,
                    "was_projected_at_end": False,
                    "best_fitness": top1,
                    "evaluations_used": 300,
                    "search_seconds": 10.0,
                    "recovery_seconds": 100.0,
                }
                p = s2_dir / "results" / cell / method / f"seed_{seed:02d}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(rec), encoding="utf-8")

    write_stage_manifest(s2_dir, "stage2_manifest.sha256")
    records = load_stage2_records([s2_dir], verify_manifests=True)
    out_dir = tmp_path / "stage3"
    report = analyze_all(records, out_dir, expected_seeds=15)
    assert report["total_records"] == 630
    for wtl in report["win_tie_loss"]:
        assert wtl["wtl_raw"] == "6/0/0"
        assert wtl["wtl_holm"] == "6/0/0"
    for fname in (
        "per_seed_all.csv",
        "summary_exp_a.csv",
        "summary_exp_a.tex",
        "summary_exp_b.csv",
        "summary_exp_b.tex",
        "summary_exp_c_hybrid.csv",
        "summary_exp_c_hybrid.tex",
        "win_tie_loss.csv",
        "win_tie_loss.tex",
    ):
        assert (out_dir / fname).is_file()


def test_end_to_end_stage0_to_stage3_smoke_cli(tmp_path):
    """Run 1-seed, 2-generation (40-eval) dry run end-to-end through Stage 0 -> 1 -> 2 -> 3."""
    from revision_experiments import (
        stage0_prepare_dense,
        stage1_search_and_masks,
        stage2_recover_and_eval,
        stage3_aggregate_and_stats,
    )

    s0_dir = tmp_path / "stage0"
    s1_dir = tmp_path / "stage1"
    s2_dir = tmp_path / "stage2"
    s3_dir = tmp_path / "stage3"

    # Use tiny 32x32 config for fast CPU smoke execution
    cfg_path = tmp_path / "smoke_cfg.json"
    cfg = json.loads(
        (Path(__file__).resolve().parents[1] / "revision_experiments/configs/cifar100_benchmark.json").read_text()
    )
    cfg["input_size"] = 32
    cfg["batch_size"] = 8
    cfg["dense_training"]["batch_size"] = 8
    cfg["recovery"]["batch_size"] = 8
    cfg["smoke"]["calibration_images"] = 8
    cfg["smoke"]["search_images"] = 8
    cfg["smoke"]["max_evals"] = 40
    cfg["smoke"]["pop_size"] = 20
    cfg["smoke"]["dense_batch_limit"] = 1
    cfg["smoke"]["recovery_batch_limit"] = 1
    cfg["smoke"]["eval_batch_limit"] = 1
    cfg["smoke"]["latency_batch_size"] = 2
    cfg["smoke"]["latency_warmup"] = 1
    cfg["smoke"]["latency_timed"] = 2
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    stage0_prepare_dense.main([
        "--config", str(cfg_path),
        "--output-dir", str(s0_dir),
        "--archs", "resnet50",
        "--device", "cpu",
        "--smoke-test",
        "--synthetic-data",
    ])
    assert (s0_dir / "stage0_manifest.sha256").is_file()

    stage1_search_and_masks.main([
        "--config", str(cfg_path),
        "--input-dir", str(s0_dir),
        "--output-dir", str(s1_dir),
        "--arch", "resnet50",
        "--target", "0.50",
        "--method", "sg_pbil_ls,fpgm,ablation_a_standard_pbil",
        "--seeds", "1",
        "--device", "cpu",
        "--smoke-test",
        "--synthetic-data",
    ])
    assert (s1_dir / "stage1_manifest.sha256").is_file()

    # Re-run Stage 1 to verify resume/skip behavior
    stage1_search_and_masks.main([
        "--config", str(cfg_path),
        "--input-dir", str(s0_dir),
        "--output-dir", str(s1_dir),
        "--arch", "resnet50",
        "--target", "0.50",
        "--method", "sg_pbil_ls,fpgm,ablation_a_standard_pbil",
        "--seeds", "1",
        "--device", "cpu",
        "--smoke-test",
        "--synthetic-data",
    ])

    stage2_recover_and_eval.main([
        "--config", str(cfg_path),
        "--stage0-dir", str(s0_dir),
        "--stage1-dir", str(s1_dir),
        "--output-dir", str(s2_dir),
        "--arch", "resnet50",
        "--target", "0.50",
        "--method", "sg_pbil_ls,fpgm,ablation_a_standard_pbil",
        "--seeds", "1",
        "--device", "cpu",
        "--smoke-test",
        "--synthetic-data",
    ])
    assert (s2_dir / "stage2_manifest.sha256").is_file()

    stage3_aggregate_and_stats.main([
        "--stage0-dir", str(s0_dir),
        "--stage1-dirs", str(s1_dir),
        "--stage2-dirs", str(s2_dir),
        "--output-dir", str(s3_dir),
        "--expected-seeds", "1",
    ])
    assert (s3_dir / "stage3_manifest.sha256").is_file()
    assert (s3_dir / "summary_exp_a.tex").is_file()
    assert (s3_dir / "summary_exp_b.tex").is_file()
    assert (s3_dir / "win_tie_loss.tex").is_file()


def test_equal_budget_ablation_and_channel_alignment_resnet50():
    from revision_experiments.ablation_variants import METHOD_SPECS, budget_centered_probs
    from revision_experiments.channel_alignment_latency import (
        align_mask_to_multiple,
        verify_resnet_conv_alignment,
    )

    torch.manual_seed(0)
    model = build_cifar100_backbone("resnet50", pretrained=False)
    batch = (torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3]))
    problem = RevisionPruningProblem(
        "resnet50",
        0.50,
        calibration_batches=[batch],
        validation_batches=[batch],
        model=model,
        class_indices=torch.arange(100),
        max_evals=40,
        device="cpu",
        input_size=64,
        two_sided_penalty=True,
        soft_penalty_gamma=100.0,
    )
    repair = PruningRepair(problem, min_bank_ratio=0.05)

    p_centered = budget_centered_probs(problem.layout, problem.flops_cap, None)
    mean_counts = np.bincount(problem.layout.bank_ids, weights=p_centered, minlength=len(problem.layout.banks))
    expected_flops = problem.layout._lookup(mean_counts, problem.layout._flops)
    assert abs(expected_flops / problem.flops_cap - 1.0) < 0.01

    assert METHOD_SPECS["ablation_a_standard_pbil"].two_sided_penalty
    assert METHOD_SPECS["ablation_b_pbil_hard_repair"].hybrid == "swap"
    assert METHOD_SPECS["ablation_c_saliency_pbil_soft"].budget_centered_prior

    search_cfg = {
        "max_evals": 40,
        "pop_size": 20,
        "selection_ratio": 0.3,
        "learning_rate": 0.15,
        "mutation_prob": 0.02,
        "mutation_shift": 0.05,
        "ls_top_k": 1,
        "ls_budget_fraction": 0.2,
        "ls_max_scans_per_generation": 1,
    }
    res_a = run_method_search("ablation_a_standard_pbil", problem, repair, search_cfg, seed=1)
    assert problem.flops(res_a["final_mask"]) <= problem.flops_cap
    assert problem.flops(res_a["final_mask"]) >= 0.98 * problem.flops_cap

    aligned = align_mask_to_multiple(res_a["final_mask"], problem.layout, problem.flops_cap, multiple=8)
    assert problem.flops(aligned) <= problem.flops_cap
    aligned_model = problem.build_model(aligned)
    check = verify_resnet_conv_alignment(aligned_model, multiple=8)
    assert check["all_aligned"]

