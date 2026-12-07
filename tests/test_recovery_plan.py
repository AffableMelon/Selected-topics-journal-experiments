"""Torch-free checks for the Stage 2 plan, bookkeeping and P4 table."""

import json

import pytest

from experiments.recovery_plan import (
    ARCHS, cumulative_epochs, identity, load_plan, markdown_table, overall_p4, p4_met,
    round_paths, scaled_lr, summary_rows,
)


PLAN = "experiments/configs/recovery_v2.json"


def test_plan_and_smoke_overrides(tmp_path):
    plan = load_plan(PLAN)
    smoke = load_plan(PLAN, smoke=True)
    assert plan["round_epochs"] == 10 and "steps_per_epoch" not in plan
    assert smoke["round_epochs"] == 2 and smoke["steps_per_epoch"] == 5
    assert smoke["validation_sample_limit"] == 1000
    assert "smoke" not in identity(plan) and identity(plan)["round_epochs"] == 10
    broken = json.loads(open(PLAN).read())
    broken["start_from"] = "scratch"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="start_from"):
        load_plan(path)


def test_learning_rate_and_paths():
    assert scaled_lr(0.02, 2, 64, 128) == pytest.approx(0.02)
    assert scaled_lr(0.02, 1, 64, 128) == pytest.approx(0.01)
    paths = round_paths("out", "resnet50", 3)
    assert paths["weights"].name == "round_03.pt" and paths["state"].name == "round_03.state.pt"
    assert cumulative_epochs(1.0, [10, 10]) == 21


def _result(arch, number, delta, reduction=45.0, epochs=10.0):
    dense = 75.86 if arch == "resnet50" else 79.83
    return {"architecture": arch, "round": number, "cumulative_epochs": epochs,
            "dense_top1_pct": dense, "pruned_top1_pct": dense + delta, "delta_top1_pp": delta,
            "flops_reduction_pct": reduction, "speedup": 1.1}


def test_latest_round_decides_p4():
    assert p4_met(-1.0, 40.0) and not p4_met(-1.01, 45.0) and not p4_met(-0.5, 39.9)
    rows = summary_rows([_result("resnet50", 1, -1.6), _result("resnet50", 2, -0.8, epochs=20),
                         _result("deit_small", 1, -0.9)])
    assert [row["Decides P4"] for row in rows] == [False, True, True]
    assert overall_p4(rows) == "Met"
    assert overall_p4(summary_rows([_result("resnet50", 1, -0.5)])) == "Pending"
    assert overall_p4(summary_rows([_result("resnet50", 1, -0.5),
                                    _result("deit_small", 1, -2.0)])) == "Not met"
    table = markdown_table(rows)
    assert table.count("\n") == 4 and "ResNet-50" in table and "DeiT-Small" in table
    assert ARCHS == ("resnet50", "deit_small")
