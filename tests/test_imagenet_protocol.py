"""Torch-free checks for the ImageNet-1k index, headline selection and the P1-P5 table."""

import csv

import numpy as np
import pytest

from experiments.imagenet_data import ImageNetIndex, per_class_subset
from experiments.p_conditions import (
    evaluate, p4_target, plot_p4_frontier, read_literature, select_headline_seed,
)


WNIDS = ["n01440764", "n01443537", "n01484850", "n01491361"]


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _train(base, per_class=5):
    for wnid in reversed(WNIDS):
        for index in range(per_class):
            _touch(base / "train" / wnid / f"{wnid}_{index}.JPEG")
    _touch(base / "train" / WNIDS[0] / "notes.txt")


def test_kaggle_layout_reads_flat_validation_labels(tmp_path):
    base = tmp_path / "ILSVRC" / "Data" / "CLS-LOC"
    _train(base)
    rows = []
    for index in range(8):
        stem = f"ILSVRC2012_val_{index + 1:08d}"
        _touch(base / "val" / f"{stem}.JPEG")
        wnid = WNIDS[index % 4]
        rows.append({"ImageId": stem, "PredictionString": f"{wnid} 1 2 30 40 {wnid} 5 6 7 8"})
    with (tmp_path / "LOC_val_solution.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["ImageId", "PredictionString"])
        writer.writeheader()
        writer.writerows(reversed(rows))
    index = ImageNetIndex(tmp_path, num_classes=4, validation_images=8)
    assert index.layout == "kaggle-loc" and index.base == base
    assert index.wnids == WNIDS
    assert len(index.train) == 20 and index.train[0] == (f"train/{WNIDS[0]}/{WNIDS[0]}_0.JPEG", 0)
    assert [label for _, label in index.validation] == [0, 1, 2, 3] * 2
    assert index.validation[0][0] == "val/ILSVRC2012_val_00000001.JPEG"
    assert index.digest(index.train) == ImageNetIndex(base, 4, 8).digest(index.train)
    with pytest.raises(ValueError, match="Expected 9"):
        ImageNetIndex(tmp_path, num_classes=4, validation_images=9)


def test_imagefolder_layout_and_class_checks(tmp_path):
    _train(tmp_path, per_class=3)
    for wnid in WNIDS:
        _touch(tmp_path / "val" / wnid / "a.JPEG")
    index = ImageNetIndex(tmp_path, num_classes=4, validation_images=4)
    assert index.layout == "imagefolder" and index.solution is None
    assert [label for _, label in index.validation] == [0, 1, 2, 3]
    assert index.train_targets.tolist() == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3
    with pytest.raises(ValueError, match="Expected 1000 class folders"):
        ImageNetIndex(tmp_path)


def test_cached_index_round_trip(tmp_path):
    root = tmp_path / "data"
    _train(root, per_class=2)
    for wnid in WNIDS:
        _touch(root / "val" / wnid / "a.JPEG")
    cache = tmp_path / "cache" / "index.json"
    first = ImageNetIndex.cached(root, 4, 4, cache)
    assert cache.is_file()
    _touch(root / "train" / WNIDS[0] / "late.JPEG")
    second = ImageNetIndex.cached(root, 4, 4, cache)
    assert second.train == first.train and second.validation == first.validation
    assert second.base == first.base and second.layout == "imagefolder"
    assert len(ImageNetIndex.cached(root, 4, 4, None).train) == 9


def test_recovery_subsets_are_stratified_and_skip_proxies():
    targets = np.repeat(np.arange(4), 10)
    exclude = [0, 1, 10, 25]
    chosen = per_class_subset(targets, 6, np.random.default_rng(3), exclude)
    assert np.bincount(targets[chosen]).tolist() == [6] * 4
    assert not set(chosen) & set(exclude) and len(set(chosen)) == 24
    again = per_class_subset(targets, 6, np.random.default_rng(3), exclude)
    np.testing.assert_array_equal(chosen, again)
    everything = per_class_subset(targets, None, np.random.default_rng(0), exclude)
    assert len(everything) == 36
    with pytest.raises(ValueError, match="free images"):
        per_class_subset(targets, 9, np.random.default_rng(0), exclude)


def test_headline_uses_search_fitness_only():
    assert select_headline_seed({1: 70.0, 2: 71.5, 3: 71.5}) == 2
    assert p4_target({"target_reductions": [0.35, 0.45, 0.55]}) == 0.45
    assert p4_target({"target_reductions": [0.45, 0.55], "p4_target": 0.55}) == 0.55
    with pytest.raises(ValueError):
        select_headline_seed({})


def _run(arch, seed, delta, reduction=45.5, recovered=True):
    row = {"final_mask": [1] * (12 if arch == "resnet50" else 9), "flops": 50, "flops_cap": 55,
           "constraint_violations": 0, "feasible_evaluations": 300, "evaluations_used": 300,
           "l1_search_reused": False, "flops_reduction_pct": reduction,
           "pruned_top1_pct": None, "delta_top1_pp": None, "dense_top1_pct": None}
    if recovered:
        row.update(pruned_top1_pct=76 + delta, delta_top1_pp=delta, dense_top1_pct=76.0)
    return row


def _logs(cnn_deltas, vit_deltas):
    return {
        ("resnet50_45", "guided_pbil_ls"): {s + 1: _run("resnet50", s + 1, d) for s, d in enumerate(cnn_deltas)},
        ("deit_small_45", "guided_pbil_ls"): {s + 1: _run("deit_small", s + 1, d) for s, d in enumerate(vit_deltas)},
    }


CONFIG = {"architectures": ["resnet50", "deit_small"], "target_reductions": [0.45], "p4_target": 0.45}
IMAGENET = {"name": "imagenet1k", "validation_images_scored": 50_000}


def test_conditions_follow_the_measurements():
    status = lambda rows: [row["Status"] for row in rows]
    rows, family = evaluate(CONFIG, IMAGENET, _logs([-0.4, -0.8], [-0.9, -0.7]),
                            "guided_pbil_ls", {}, True)
    assert status(rows) == ["Met"] * 5
    assert [row["P4"] for row in family] == ["Met", "Met"]
    assert family[0]["Source"] == "comparison recovery, mean of 2 seeds"

    headline = {"resnet50": {"delta_top1_pp": -0.6, "flops_reduction_pct": 45.2, "selected_seed": 4,
                             "pruned_top1_pct": 75.5, "dense_top1_pct": 76.1, "flops": 1, "flops_cap": 2}}
    rows, family = evaluate(CONFIG, IMAGENET, _logs([-2.0], [-1.4]), "guided_pbil_ls", headline, True)
    assert family[0]["P4"] == "Met" and family[0]["Source"].startswith("headline")
    assert family[1]["P4"] == "Not met" and status(rows)[3] == "Not met"

    rows, _ = evaluate(CONFIG, {"name": "imagenette", "validation_images_scored": 3925},
                       _logs([0.1], [0.1]), "guided_pbil_ls", {}, True)
    assert status(rows) == ["Met", "Not met", "Met", "Not met", "Met"]

    pending = _logs([-0.2], [])
    pending[("deit_small_45", "guided_pbil_ls")] = {6: _run("deit_small", 6, 0, recovered=False)}
    rows, _ = evaluate(CONFIG, IMAGENET, pending, "guided_pbil_ls", {}, True)
    assert status(rows)[3:] == ["Pending", "Pending"]

    broken = _logs([-0.2], [-0.2])
    broken[("resnet50_45", "guided_pbil_ls")][1]["flops"] = 60
    rows, _ = evaluate(CONFIG, IMAGENET, broken, "guided_pbil_ls", {}, False)
    assert status(rows)[:3] == ["Not met", "Met", "Not met"]


def test_literature_rows_and_frontier_plot(tmp_path):
    rows = read_literature()
    assert len(rows) == 22 and {row["family"] for row in rows} == {"CNN", "ViT"}
    fc_abc = [row for row in rows if row["method"] == "FC-ABC" and row["family"] == "ViT"][0]
    assert fc_abc["delta_pp"] == pytest.approx(fc_abc["pruned_top1"] - fc_abc["base_top1"])
    path = tmp_path / "p4_frontier.svg"
    plot_p4_frontier([{"family": "CNN", "label": "Ours", "delta": -0.5, "reduction": 45.3,
                       "kind": "headline"},
                      {"family": "ViT", "label": "Ours", "delta": -1.2, "reduction": 45.1,
                       "kind": "comparison"}], path)
    assert path.read_text().lstrip().startswith(("<?xml", "<svg"))
