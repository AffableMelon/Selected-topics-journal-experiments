"""Second-Order Taylor / Empirical Fisher saliency over coupled structural pruning banks."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.problems.pruning_search import class_logits


def compute_second_order_fisher_saliency(
    problem,
    *,
    max_batches: int | None = None,
) -> np.ndarray:
    """Compute per-unit |g_j| + 0.5 * E[g_j^2] Fisher/Taylor saliency via differentiable bank gates."""
    batches = problem.calibration_batches
    if max_batches is not None:
        batches = batches[: int(max_batches)]
    if not batches:
        return np.asarray(problem.layout.saliency, dtype=np.float64).copy()

    if getattr(problem, "_active", False):
        raise RuntimeError("Exit masked_search() before computing gate saliency")

    model = problem.model
    device = problem.device
    layout = problem.layout
    widths = layout.widths.tolist()

    gate_vec = torch.ones(problem.dim, device=device, dtype=torch.float32, requires_grad=True)
    gates = gate_vec.split(widths)

    def _bn_gate_hook(bank_idx: int):
        def hook(_module, _inputs, output):
            g = gates[bank_idx].to(dtype=output.dtype)
            return output * g[None, :, None, None]

        return hook

    def _feat_pre_hook(bank_idx: int, unit_width: int):
        def hook(_module, inputs):
            x = inputs[0]
            g = gates[bank_idx].to(dtype=x.dtype)
            if unit_width == 1:
                scaled = x * g
            else:
                scaled = (x.unflatten(-1, (-1, unit_width)) * g[:, None]).flatten(-2)
            if len(inputs) == 1:
                return (scaled,)
            return (scaled, *inputs[1:])

        return hook

    handles = []
    inplace_relus: list[tuple[nn.ReLU, bool]] = []
    for mod in model.modules():
        if isinstance(mod, nn.ReLU) and mod.inplace:
            inplace_relus.append((mod, True))
            mod.inplace = False

    for layer in layout.layers:
        module = model.get_submodule(layer.name)
        if isinstance(module, nn.BatchNorm2d) and layer.output_bank is not None:
            handles.append(module.register_forward_hook(_bn_gate_hook(layer.output_bank)))
        elif problem.arch == "deit_small" and layer.input_bank is not None:
            handles.append(
                module.register_forward_pre_hook(_feat_pre_hook(layer.input_bank, layer.unit_width))
            )

    grad_sum = np.zeros(problem.dim, dtype=np.float64)
    grad_sq_sum = np.zeros(problem.dim, dtype=np.float64)
    used_batches = 0

    try:
        with torch.enable_grad():
            for images, labels in batches:
                gate_vec.grad = None
                with problem._autocast():
                    logits = class_logits(model(images), problem.class_indices)
                    loss = F.cross_entropy(logits, labels)
                loss.backward()
                if gate_vec.grad is None:
                    continue
                g_np = gate_vec.grad.detach().float().cpu().numpy()
                grad_sum += g_np
                grad_sq_sum += g_np * g_np
                used_batches += 1
    finally:
        for handle in handles:
            handle.remove()
        for mod, prev in inplace_relus:
            mod.inplace = prev

    if used_batches == 0:
        return np.asarray(layout.saliency, dtype=np.float64).copy()

    mean_grad = grad_sum / used_batches
    fisher_diag = grad_sq_sum / used_batches
    # Second-order Taylor/Fisher sensitivity for turning off unit j (delta g_j = -1):
    # |E[dL/dg_j]| + 0.5 * E[(dL/dg_j)^2]
    saliency = np.abs(mean_grad) + 0.5 * fisher_diag
    if not np.all(np.isfinite(saliency)) or np.all(saliency <= 0):
        return np.asarray(layout.saliency, dtype=np.float64).copy()
    return saliency
