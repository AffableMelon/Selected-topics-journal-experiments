"""Pure-NumPy verification of Equal-Budget Ablation B math and x8 ResNet-50 alignment on saved masks."""

from __future__ import annotations

import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eda.binary_budget import min_bank_counts


def _load_align_fn():
    spec = importlib.util.spec_from_file_location(
        "channel_alignment_latency",
        ROOT / "revision_experiments" / "channel_alignment_latency.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.align_mask_to_multiple


class ResNet50ExactLayout:
    """Exact ResNet-50 36-bank FLOPs/width polynomial matching src/problems/pruning.py."""

    def __init__(self, size: int = 224):
        self.banks = []
        self._terms = []
        self._dimension = 0
        self._resnet(size)
        self.bank_ids = np.repeat(np.arange(len(self.banks)), [len(b) for b in self.banks])
        self.widths = np.array([len(b) for b in self.banks], dtype=np.int64)
        terms = np.asarray(self._terms, dtype=np.int64)
        self.left, self.right, self._flops = terms.T

    @property
    def dim(self) -> int:
        return self._dimension

    def _bank(self, width: int) -> int:
        g = len(self.banks)
        self.banks.append(np.arange(self._dimension, self._dimension + width))
        self._dimension += width
        return g

    def _conv(self, k: int, in_w: int, out_w: int, inp: int | None, out: int | None, pos: int) -> None:
        w_in = in_w if inp is None else 1
        w_out = out_w if out is None else 1
        weights = k * k * w_in * w_out
        self._terms.append((-1 if inp is None else inp, -1 if out is None else out, 2 * pos * weights))

    def _resnet(self, size: int) -> None:
        stem = (size + 1) // 2
        self._conv(7, 3, 64, None, None, stem**2)
        size = (stem + 1) // 2
        stages = [
            (3, 64, 256, 1),
            (4, 128, 512, 2),
            (6, 256, 1024, 2),
            (3, 512, 2048, 2),
        ]
        prev = None
        in_c = 64
        for num_blocks, inner_c, out_c, s0 in stages:
            output = self._bank(out_c)
            for idx in range(num_blocks):
                first = self._bank(inner_c)
                second = self._bank(inner_c)
                stride = s0 if idx == 0 else 1
                next_size = (size + stride - 1) // stride
                self._conv(1, in_c, inner_c, prev, first, size**2)
                self._conv(3, inner_c, inner_c, first, second, next_size**2)
                self._conv(1, inner_c, out_c, second, output, next_size**2)
                if idx == 0:
                    self._conv(1, in_c, out_c, prev, output, next_size**2)
                prev, size, in_c = output, next_size, out_c
        self._conv(1, in_c, 100, prev, None, 1)

    def counts(self, mask: np.ndarray) -> np.ndarray:
        return np.bincount(self.bank_ids[np.asarray(mask) == 1], minlength=len(self.banks))

    def _lookup(self, counts: np.ndarray, coefficients: np.ndarray) -> int:
        widths = np.append(counts, 1)
        return int(coefficients @ (widths[self.left] * widths[self.right]))

    def cost(self, counts: np.ndarray) -> int:
        return self._lookup(counts, self._flops)


def _budget_centered_probs(layout, target_flops: int, base_probs=None, low=0.05, high=0.95):
    bank_ids = layout.bank_ids
    n_banks = len(layout.banks)

    def _expected_flops(probs):
        mean_counts = np.bincount(bank_ids, weights=probs, minlength=n_banks)
        return float(layout._lookup(mean_counts, layout._flops))

    if base_probs is None:
        lo, hi = float(low), float(high)
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if _expected_flops(np.full(layout.dim, mid, dtype=np.float64)) < target_flops:
                lo = mid
            else:
                hi = mid
        return np.full(layout.dim, 0.5 * (lo + hi), dtype=np.float64)
    base = np.asarray(base_probs, dtype=np.float64)
    lo, hi = -0.5, 0.5
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _expected_flops(np.clip(base + mid, low, high)) < target_flops:
            lo = mid
        else:
            hi = mid
    return np.clip(base + 0.5 * (lo + hi), low, high)


def test_budget_centered_probs_matches_resnet50_50pct_cap():
    layout = ResNet50ExactLayout(224)
    assert layout.dim == 11392
    assert len(layout.banks) == 36
    base_flops = layout.cost(layout.widths)
    cap = base_flops // 2

    # Uniform prior centered at 50% FLOPs
    p_unif = _budget_centered_probs(layout, cap, None)
    assert 0.68 < p_unif.mean() < 0.73
    rng = np.random.default_rng(42)
    sample_flops = [
        layout.cost(layout.counts((rng.random(layout.dim) < p_unif).astype(np.int32)))
        for _ in range(50)
    ]
    assert abs(np.mean(sample_flops) / cap - 1.0) < 0.02

    # Fisher-style [0.2, 0.8] per-bank percentile prior shifted to 50% FLOPs
    fisher_prior = np.empty(layout.dim, dtype=np.float64)
    for b in layout.banks:
        fisher_prior[b] = np.clip(np.linspace(0.0, 1.0, len(b)), 0.2, 0.8)
    p_fish = _budget_centered_probs(layout, cap, fisher_prior)
    assert 0.68 < p_fish.mean() < 0.73
    sample_flops_f = [
        layout.cost(layout.counts((rng.random(layout.dim) < p_fish).astype(np.int32)))
        for _ in range(50)
    ]
    assert abs(np.mean(sample_flops_f) / cap - 1.0) < 0.02


def test_align_mask_to_multiple_on_real_saved_masks():
    align_fn = _load_align_fn()
    layout = ResNet50ExactLayout(224)

    # Check Study 1 mask if present
    s1_path = ROOT / "results" / "final" / "resnet50_45" / "guided_pbil_ls.json"
    if s1_path.is_file():
        r = json.loads(s1_path.read_text())
        mask = np.asarray(r["final_mask"], dtype=np.int32)
        cap = int(layout.cost(layout.widths) * 55 // 100)
        aligned = align_fn(mask, layout, cap, multiple=8, min_bank_ratio=0.05)
        ac = layout.counts(aligned)
        assert np.all(ac % 8 == 0)
        assert np.all(ac >= 8)
        assert layout.cost(ac) <= cap
        # Tightly packed within 2% of cap
        assert layout.cost(ac) >= 0.98 * cap

    # Check Study 2 saved sg_pbil_ls masks across 30%, 50%, 70%
    for target_pct, ratio in ((30, 0.70), (50, 0.50), (70, 0.30)):
        files = sorted(
            glob.glob(
                str(ROOT / f"revision_experiments/revision_results/stage1/*/masks/resnet50_{target_pct}/sg_pbil_ls/*.json")
            )
        )
        if not files:
            continue
        for fp in files[:3]:
            r = json.loads(Path(fp).read_text())
            mask = np.asarray(r["final_mask"], dtype=np.int32)
            cap = int(r["flops_cap"])
            aligned = align_fn(mask, layout, cap, multiple=8, min_bank_ratio=0.05)
            ac = layout.counts(aligned)
            assert np.all(ac % 8 == 0), f"Unaligned bank in {fp}: {ac}"
            assert np.all(ac >= 8)
            # Note Study 2 FC has 100 classes vs 100 in layout, base_flops should match exact
            assert layout.cost(layout.widths) == int(r["base_flops"])
            assert layout.cost(ac) <= cap
            assert layout.cost(ac) >= 0.98 * cap
