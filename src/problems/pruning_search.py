from contextlib import contextmanager

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.problems.pruning import StructuralPruningProblem


def class_logits(logits, indices):
    return logits.index_select(1, indices).float()


class MaskedPruningProblem(StructuralPruningProblem):
    """Score structural masks with in-place activation gates on one frozen model."""

    def __init__(self, *args, class_indices, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_indices = torch.as_tensor(class_indices, dtype=torch.long, device=self.device)
        self._active = False
        self._bypass_gates = False
        self._gates = ()
        self._norms = [module for module in self.model.modules() if isinstance(module, nn.BatchNorm2d)]

    def prepare_batches(self, batches):
        prepared = super().prepare_batches(batches)
        if self.device.type == "cuda":
            return tuple((images.to(dtype=torch.float16), labels) for images, labels in prepared)
        return prepared

    def _gate_channels(self, bank):
        def hook(_module, _inputs, output):
            if self._bypass_gates:
                return None
            gate = self._gates[bank][None, :, None, None].to(dtype=output.dtype)
            if torch.is_grad_enabled():
                return output * gate
            output.mul_(gate)

        return hook

    def _gate_features(self, bank, unit_width=1):
        def hook(_module, inputs):
            if self._bypass_gates:
                return None
            features = inputs[0]
            gate = self._gates[bank].to(dtype=features.dtype)
            if torch.is_grad_enabled():
                if unit_width == 1:
                    scaled = features * gate
                else:
                    scaled = (features.unflatten(-1, (-1, unit_width)) * gate[:, None]).flatten(-2)
                return (scaled,) if len(inputs) == 1 else (scaled, *inputs[1:])
            if unit_width == 1:
                features.mul_(gate)
            else:
                features.unflatten(-1, (-1, unit_width)).mul_(gate[:, None])

        return hook

    @contextmanager
    @torch.no_grad()
    def masked_search(self):
        if self._active:
            raise RuntimeError("A masked search is already active")
        buffers = [(buf, buf.clone()) for bn in self._norms for buf in bn.buffers()]
        handles = []
        self._active = True
        try:
            for layer in self.layout.layers:
                module = self.model.get_submodule(layer.name)
                if isinstance(module, nn.BatchNorm2d):
                    handles.append(module.register_forward_hook(self._gate_channels(layer.output_bank)))
                elif self.arch == "deit_small" and layer.input_bank is not None:
                    handles.append(module.register_forward_pre_hook(
                        self._gate_features(layer.input_bank, layer.unit_width)))
            yield
        finally:
            for handle in handles:
                handle.remove()
            with torch.no_grad():
                for destination, original in buffers:
                    destination.copy_(original)
            self._gates = ()
            self._active = False

    def set_mask(self, mask):
        if not self._active:
            raise RuntimeError("Activate masked search before setting a mask")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        bits = torch.as_tensor(mask, dtype=dtype, device=self.device)
        self._gates = bits.split(self.layout.widths.tolist())

    @torch.no_grad()
    def evaluate_batch(self, population):
        if not self._active:
            with self.masked_search():
                return self.evaluate_batch(population)
        scores = np.full(len(population), -np.inf)
        for index, mask in enumerate(population[:self.remaining_evals]):
            self.eval_count += 1
            counts = self.layout.counts(self.binary_mask(mask))
            if np.any(counts == 0) or self.layout.cost(counts) > self.flops_cap:
                self.infeasible_evals += 1
                raise ValueError("Search proposed an empty structural bank or exceeded the FLOPs cap")
            self.set_mask(mask)
            with self._autocast():
                self.recalibrate_batchnorm(self.model, batches=1)
                hits = torch.zeros((), dtype=torch.long, device=self.device)
                loss = torch.zeros((), device=self.device)
                size = 0
                for images, labels in self.validation_batches:
                    logits = class_logits(self.model(images), self.class_indices)
                    hits += (logits.argmax(1) == labels).sum()
                    loss += F.cross_entropy(logits, labels, reduction="sum")
                    size += labels.numel()
                if not size:
                    raise ValueError("Search requires validation images")
                scores[index] = (100 * hits - 0.01 * loss).div(size).item()
                if not np.isfinite(scores[index]):
                    raise FloatingPointError("The masked forward produced a nonfinite search score")
        return scores

    def build_model(self, *args, **kwargs):
        if self._active:
            raise RuntimeError("Exit masked search before building a physical model")
        return super().build_model(*args, **kwargs)
