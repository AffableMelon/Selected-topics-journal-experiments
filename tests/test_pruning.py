import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("timm")
from torch import nn

from src.baselines.l1_pruner import L1Pruner
from src.eda.hybrids import PBIL_Swap, UMDA_Swap
from src.problems.pruning import StructuralPruningProblem
from src.problems.pruning_repair import PruningRepair


@pytest.fixture(scope="module", autouse=True)
def one_torch_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module", params=["resnet50", "deit_small"])
def problem(request):
    torch.manual_seed(5)
    batch = torch.randn(2, 3, 32, 32), torch.tensor([0, 1])
    return StructuralPruningProblem(
        request.param, 0.55, [batch, batch], [batch], max_evals=7,
        device="cpu", input_size=32, pretrained=False,
    )


def measured_flops(model, images):
    handles, costs = [], []

    def conv(layer, _, output):
        costs.append(2 * layer.weight.numel() * output.shape[-2] * output.shape[-1])

    def linear(layer, _, output):
        positions = output.shape[1] if output.ndim == 3 else 1
        costs.append(2 * positions * layer.weight.numel())

    def attention(layer, args, _):
        tokens = args[0].shape[1]
        costs.append(4 * tokens**2 * layer.num_heads * layer.head_dim)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv))
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear))
        if hasattr(module, "head_dim") and hasattr(module, "qkv"):
            handles.append(module.register_forward_hook(attention))
    try:
        with torch.no_grad():
            output = model(images)
    finally:
        for handle in handles:
            handle.remove()
    assert output.shape == (2, 1000)
    assert torch.isfinite(output).all()
    return sum(costs)


def test_physically_pruned_forward_matches_lookup(problem):
    images, _ = problem.validation_batches[0]
    repair = PruningRepair(problem)
    rng = np.random.default_rng(1)
    pruned = repair.saliency_guided_repair(problem.full_mask(), rng)
    for mask in (problem.full_mask(), pruned):
        model = problem.build_model(mask)
        assert measured_flops(model, images) == problem.flops(mask)
        assert sum(p.numel() for p in model.parameters()) == problem.parameter_count(mask)
    if problem.arch == "deit_small":
        for path, bank in problem.layout.attention:
            attention = model.get_submodule(path)
            assert attention.num_heads == pruned[problem.layout.banks[bank]].sum()
            assert attention.head_dim == problem.model.get_submodule(path).head_dim
    else:
        original = problem.model.bn1.running_mean.clone()
        problem.recalibrate_batchnorm(model)
        assert model.bn1.num_batches_tracked.item() == 2
        torch.testing.assert_close(problem.model.bn1.running_mean, original)


@pytest.mark.parametrize("tau", [0.45, 0.55])
def test_repair_and_swap_have_no_budget_violations(problem, tau):
    proxy = StructuralPruningProblem(problem.arch, tau, model=problem.model,
                                     device="cpu", input_size=32)
    repair = PruningRepair(proxy)
    rng = np.random.default_rng(19)
    for mode in (repair.random_repair, repair.saliency_guided_repair):
        for density in (0, 0.08, 0.5, 0.95, 1):
            start = (rng.random(proxy.dim) < density).astype(np.int32)
            mask = mode(start, rng)
            counts = proxy.layout.counts(mask)
            other = repair.swap(mask, rng)
            assert (counts > 0).all()
            assert proxy.flops(mask) <= proxy.flops_cap
            assert other is not None and np.count_nonzero(mask != other) == 2
            assert proxy.flops(other) <= proxy.flops_cap
            assert (proxy.layout.counts(other) > 0).all()
            cheapest_addition = proxy.layout.addition_costs(counts)[counts < proxy.layout.widths].min()
            assert proxy.flops(mask) + cheapest_addition > proxy.flops_cap


def test_charged_local_search_and_strict_evaluator(problem):
    problem.max_evals = 7
    repair = PruningRepair(problem)
    rng = np.random.default_rng(2)
    mask = repair.random_repair(problem.full_mask(), rng)
    problem.reset_eval_count()
    scores = problem.evaluate_batch(np.stack([problem.full_mask(), *([mask] * 8)]))
    assert np.isneginf(scores[[0, 7, 8]]).all() and np.isfinite(scores[1:7]).all()
    assert problem.infeasible_evals == 1 and problem.budget_exhausted
    assert problem.evaluate_single(mask) == -np.inf

    algorithm = PBIL_Swap(problem, pop_size=4, selection_ratio=0.5, ls_top_k=2,
                        ls_budget_fraction=0.4, ls_max_scans_per_generation=2,
                        repair_fn=repair.random_repair, neighborhood_fn=repair.swap,
                        seed=3)
    result = algorithm.run()
    assert result["evaluations_used"] == problem.max_evals
    assert result["local_search"]["evaluations_used"] == 2
    assert result["local_search"]["population_evaluations"] == 5
    assert result["history"]["evaluations_used"].tolist() == [4, 7]
    assert problem.infeasible_evals == 0


def test_other_pruning_algorithms_spend_expected_budget(problem):
    problem.max_evals = 7
    repair = PruningRepair(problem)
    deterministic = L1Pruner(problem).run()
    repeat = L1Pruner(problem, seed=33).run()
    assert deterministic["evaluations_used"] == 1
    np.testing.assert_array_equal(deterministic["best_solution"], repeat["best_solution"])
    for method in (
        UMDA_Swap(problem, pop_size=4, repair_fn=repair.random_repair, neighborhood_fn=repair.swap),
    ):
        result = method.run()
        assert result["evaluations_used"] == problem.max_evals
        assert problem.infeasible_evals == 0
        assert problem.flops(result["best_solution"]) <= problem.flops_cap
