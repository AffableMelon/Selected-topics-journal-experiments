import argparse
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("timm")

from experiments.analyze_final_benchmark import _pairwise, expect_runs
from experiments.final_pruning_protocol import stratified_slices
from experiments.run_final_benchmark import (
    CONFIG, PROPOSED, VARIANTS, completed_record, effective_config, make_algorithm,
    save_json, sync_csv,
)
from src.problems.pruning_repair import PruningRepair
from src.problems.pruning_search import MaskedPruningProblem, class_logits


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("arch", ["resnet50", "deit_small"])
def test_masked_logits_match_physical_pruning(arch):
    torch.manual_seed(9)
    images = torch.randn(8, 3, 64, 64)
    labels = torch.arange(8) % 2
    batch = (images, labels)
    problem = MaskedPruningProblem(
        arch, 0.45, [batch], [batch], input_size=64, device="cpu",
        pretrained=False, class_indices=[0, 217], max_evals=2,
    )
    repair = PruningRepair(problem)
    mask = repair.saliency_guided_repair(problem.full_mask(), np.random.default_rng(11))
    weights = [p.data_ptr() for p in problem.model.parameters()]
    norm_state = [b.clone() for b in problem.model.buffers()]
    narrow = problem.build_model(mask)
    problem.recalibrate_batchnorm(narrow, batches=1)
    images, _ = problem.validation_batches[0]
    with torch.no_grad():
        expected = class_logits(narrow(images), problem.class_indices)
        with problem.masked_search():
            problem.set_mask(mask)
            problem.recalibrate_batchnorm(problem.model, batches=1)
            actual = class_logits(problem.model(images), problem.class_indices)
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
            scores = problem.evaluate_batch(np.stack([mask] * 3))
    assert np.isfinite(scores[:2]).all() and np.isneginf(scores[2])
    ce = torch.nn.functional.cross_entropy(expected, labels).item()
    assert scores[0] == pytest.approx(
        100 * (expected.argmax(1) == labels).float().mean().item() - .01 * ce, abs=1e-5,
    )
    assert [p.data_ptr() for p in problem.model.parameters()] == weights
    for current, original in zip(problem.model.buffers(), norm_state):
        torch.testing.assert_close(current, original)
    assert all(not layer._forward_hooks and not layer._forward_pre_hooks
               for layer in problem.model.modules())


class ToyProblem:
    num_nodes = 5
    instance_name = "toy"
    max_evals = 300

    def reset_eval_count(self):
        self.eval_count = 0

    @property
    def remaining_evals(self):
        return self.max_evals - self.eval_count

    @property
    def budget_exhausted(self):
        return not self.remaining_evals

    def evaluate_batch(self, solutions):
        self.eval_count += len(solutions)
        assert self.eval_count <= self.max_evals
        return solutions @ np.arange(1, self.num_nodes + 1)

    def evaluate_single(self, mask):
        return self.evaluate_batch(np.array([mask]))[0]


class ToyRepair:
    init_probs = np.linspace(.2, .8, ToyProblem.num_nodes)

    def random_repair(self, mask, rng):
        return mask

    def saliency_guided_repair(self, mask, rng):
        return mask

    def swap(self, mask, rng):
        return np.roll(mask, 1)


@pytest.mark.parametrize("algo", [name for name in VARIANTS if name != "l1_pruner"])
def test_optimizer_hooks_and_strict_generation_budgets(algo):
    problem, repair = ToyProblem(), ToyRepair()
    optimizer = make_algorithm(algo, problem, repair, {"pop_size": 20, "selection_ratio": .3}, 1)
    rule = VARIANTS[algo]
    assert optimizer.repair_fn == (repair.saliency_guided_repair if rule.guided_repair else repair.random_repair)
    assert (optimizer.init_probs is not None) == rule.prior
    result = optimizer.run()
    assert result["evaluations_used"] == 300
    assert result["history"]["evaluations_used"].tolist() == list(range(20, 301, 20))
    if rule.swaps:
        assert result["local_search"]["evaluations_used"] == 15 * rule.swaps


def test_missing_swap_returns_charge_to_population():
    repair = ToyRepair()
    repair.swap = lambda mask, rng: None
    result = make_algorithm(PROPOSED, ToyProblem(), repair,
                            {"pop_size": 20, "selection_ratio": .3}, 3).run()
    assert result["local_search"]["evaluations_used"] == 0
    assert result["history"]["evaluations_used"].tolist() == list(range(20, 301, 20))


def test_full_plan_and_smoke_scope():
    raw = json.loads(CONFIG.read_text())
    args = argparse.Namespace(device=None, smoke_test=False, data_root=None)
    config = effective_config(raw, args)
    cells, algorithms, seeds = expect_runs(config)
    assert cells == ["resnet50_45", "deit_small_45"]
    assert len(algorithms) == len(set(algorithms)) == 6
    assert seeds == list(range(1, 11))
    args.smoke_test = True
    config = effective_config(raw, args)
    cells, _, seeds = expect_runs(config)
    assert cells == ["resnet50_45", "deit_small_45"] and seeds == [1]
    assert config["validation_images"] == 50000


def test_proxy_stratification_has_no_overlap():
    labels = np.repeat(np.arange(10), 80)
    calibration, search = stratified_slices(labels, (64, 128), np.random.default_rng(2))
    assert len(set(calibration) | set(search)) == 192
    assert set(np.bincount(labels[calibration])) == {6, 7}
    assert set(np.bincount(labels[search])) == {12, 13}


def test_resume_restores_trace_from_valid_json(tmp_path):
    record = {
        "schema_version": 1, "run_identity": "test", "cell": "toy", "architecture": "toy",
        "algorithm": "pbil", "seed": 1, "evaluations_used": 20, "feasible_evaluations": 20,
        "constraint_violations": 0, "shape_errors": 0,
        "evaluation_unit": "candidate_objective_evaluation", "best_fitness": 2.0,
        "dense_top1_pct": 80, "pruned_top1_pct": 75, "delta_top1_pp": -5,
        "flops": 10, "flops_cap": 12, "base_flops": 24, "parameters": 5, "base_parameters": 10,
        "flops_reduction_pct": 58.3, "parameter_reduction_pct": 50,
        "dense_latency_ms": 2.5, "pruned_latency_ms": 2, "speedup": 1.25,
        "search_seconds": 1.0, "recovery_seconds": 1.0, "validation_seconds": 1.0,
        "latency_seconds": 0.5, "total_seconds": 3.5, "final_mask": [1, 0, 1, 0],
        "trajectory": [{"iteration": 1, "evaluations_used": 20,
                        "best_so_far_fitness": 2.0, "elapsed_time_sec": 1.0}],
    }
    path = tmp_path / "seed_01.json"
    save_json(path, record)
    stored = json.loads(path.read_text())
    config = {"max_evals": 20, "pop_size": 20}
    assert completed_record(stored, "test", "toy", "pbil", 1, config)
    sync_csv(path.with_suffix(".csv"), stored)
    assert path.with_suffix(".csv").read_text().splitlines()[1] == "1,20,2.0,1.0"
    stored["trajectory"][0]["evaluations_used"] = 19
    assert not completed_record(stored, "test", "toy", "pbil", 1, config)


def test_signed_rank_uses_matched_seeds():
    candidate = {seed: {"score": seed + 1} for seed in range(1, 6)}
    reference = {seed: {"score": seed} for seed in range(1, 7)}
    assert _pairwise(candidate, reference, "score") == pytest.approx(.0625)
    assert np.isnan(_pairwise(candidate, {1: reference[1]}, "score"))
