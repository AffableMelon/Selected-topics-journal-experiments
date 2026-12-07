from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ARCHITECTURES = ("resnet50", "deit_small")


def load_backbone(arch, pretrained=True, checkpoint=None):
    if arch == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained and checkpoint is None else None
        model = resnet50(weights=weights)
        if checkpoint is not None:
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return model
    if arch == "deit_small":
        import timm

        return timm.create_model("deit_small_patch16_224.fb_in1k",
                                 pretrained=pretrained and checkpoint is None,
                                 checkpoint_path=str(checkpoint) if checkpoint else "",
                                 dynamic_img_size=True)
    raise ValueError(f"Unknown architecture {arch!r}")


@dataclass(frozen=True)
class LayerSlice:
    name: str
    input_bank: int | None
    output_bank: int | None
    unit_width: int
    repeats: int


class PruningLayout:
    """Width-product lookup for 2 FLOPs per convolution, linear or attention MAC."""

    def __init__(self, model, arch, input_size):
        self.banks = []
        self.layers = []
        self.attention = []
        self._terms = []
        self._dimension = 0
        self._model = model
        if arch == "resnet50":
            self._resnet(input_size)
        else:
            self._deit(input_size)
        self.bank_ids = np.repeat(np.arange(len(self.banks)), [len(bank) for bank in self.banks])
        self.widths = np.array([len(bank) for bank in self.banks], dtype=np.int64)
        terms = np.asarray(self._terms, dtype=np.int64)
        self.left, self.right, self._flops, self._params = terms.T
        total = sum(p.numel() for p in model.parameters())
        self._fixed_params = total - self._lookup(self.widths, self._params)
        self.fan_in = np.zeros((len(self.banks), len(self.banks)), dtype=np.int64)
        self.fixed_marginal = np.zeros(len(self.banks), dtype=np.int64)
        for left, right, coefficient in zip(self.left, self.right, self._flops):
            if left >= 0 and right >= 0:
                self.fan_in[left, right] += coefficient
                self.fan_in[right, left] += coefficient
            elif max(left, right) >= 0:
                self.fixed_marginal[max(left, right)] += coefficient
        self.fixed_marginal += self.fan_in.diagonal() // 2
        self.saliency = self._weight_saliency()
        del self._model

    @property
    def dim(self):
        return self._dimension

    def _bank(self, width):
        n = len(self.banks)
        self.banks.append(np.arange(self._dimension, self._dimension + width))
        self._dimension += width
        return n

    def _term(self, left, right, flops, parameters):
        self._terms.append((-1 if left is None else left, -1 if right is None else right,
                            flops, parameters))

    def _layer(self, name, inp=None, out=None, positions=1, unit=1, repeats=1):
        layer = self._model.get_submodule(name)
        self.layers.append(LayerSlice(name, inp, out, unit, repeats))
        if isinstance(layer, nn.BatchNorm2d):
            self._term(out, None, 0, 2 if layer.affine else 0)
            return
        if isinstance(layer, nn.Conv2d):
            kernel = int(np.prod(layer.kernel_size))
            source, target = layer.in_channels, layer.out_channels
        else:
            kernel = 1
            source, target = layer.in_features, layer.out_features
        width_in = source if inp is None else unit
        width_out = target if out is None else unit * repeats
        weights = kernel * width_in * width_out
        self._term(inp, out, 2 * positions * weights, weights)
        if layer.bias is not None:
            self._term(out, None, 0, width_out)

    def _resnet(self, size):
        stem = (size + 1) // 2
        self._layer("conv1", positions=stem**2)
        size = (stem + 1) // 2
        previous = None
        for stage in range(1, 5):
            prefix = f"layer{stage}"
            blocks = self._model.get_submodule(prefix)
            output = self._bank(blocks[0].conv3.out_channels)
            for index, block in enumerate(blocks):
                name = f"{prefix}.{index}"
                first = self._bank(block.conv1.out_channels)
                second = self._bank(block.conv2.out_channels)
                stride = block.conv2.stride[0]
                next_size = (size + stride - 1) // stride
                self._layer(f"{name}.conv1", previous, first, size**2)
                self._layer(f"{name}.conv2", first, second, next_size**2)
                self._layer(f"{name}.conv3", second, output, next_size**2)
                for bn, bank in ((1, first), (2, second), (3, output)):
                    self._layer(f"{name}.bn{bn}", out=bank)
                if block.downsample is not None:
                    self._layer(f"{name}.downsample.0", previous, output, next_size**2)
                    self._layer(f"{name}.downsample.1", out=output)
                previous, size = output, next_size
        self._layer("fc", previous)

    def _deit(self, size):
        patch = self._model.patch_embed.patch_size[0]
        if size % patch:
            raise ValueError("DeiT input size must be a multiple of the patch size")
        self._layer("patch_embed.proj", positions=(size // patch)**2)
        tokens = (size // patch)**2 + self._model.num_prefix_tokens
        for index, block in enumerate(self._model.blocks):
            name = f"blocks.{index}"
            heads = self._bank(block.attn.num_heads)
            neurons = self._bank(block.mlp.fc1.out_features)
            head_dim = block.attn.head_dim
            self.attention.append((f"{name}.attn", heads))
            self._layer(f"{name}.attn.qkv", out=heads, positions=tokens, unit=head_dim, repeats=3)
            self._layer(f"{name}.attn.proj", inp=heads, positions=tokens, unit=head_dim)
            self._term(heads, None, 4 * tokens**2 * head_dim, 0)
            self._layer(f"{name}.mlp.fc1", out=neurons, positions=tokens)
            self._layer(f"{name}.mlp.fc2", inp=neurons, positions=tokens)
        self._layer("head")

    def _weight_saliency(self):
        scores = np.zeros(self.dim)
        producers = np.zeros(len(self.banks))
        with torch.no_grad():
            for spec in self.layers:
                if spec.output_bank is None:
                    continue
                layer = self._model.get_submodule(spec.name)
                if isinstance(layer, nn.BatchNorm2d):
                    continue
                bank = self.banks[spec.output_bank]
                weights = layer.weight.detach().abs().reshape(spec.repeats, len(bank), -1)
                score = weights.mean(dim=(0, 2)).float().cpu().numpy()
                scores[bank] += score / max(float(score.mean()), 1e-12)
                producers[spec.output_bank] += 1
        return scores / producers[self.bank_ids]

    def counts(self, mask):
        return np.bincount(self.bank_ids[mask == 1], minlength=len(self.banks))

    def _lookup(self, counts, coefficients):
        widths = np.append(counts, 1)
        return int(coefficients @ (widths[self.left] * widths[self.right]))

    def cost(self, counts):
        return self._lookup(counts, self._flops)

    def parameters(self, counts):
        return self._fixed_params + self._lookup(counts, self._params)

    def addition_costs(self, counts):
        return self.fixed_marginal + self.fan_in @ counts


def _indices(units, unit_width, repeats, full_width):
    if unit_width == repeats == 1:
        return units
    offsets = torch.arange(unit_width, device=units.device)
    indices = (units[:, None] * unit_width + offsets).flatten()
    return torch.cat([indices + repeat * full_width * unit_width for repeat in range(repeats)])


def _slice_layer(layer, left, right):
    if isinstance(layer, nn.BatchNorm2d):
        if right is not None:
            for name in ("weight", "bias", "running_mean", "running_var"):
                tensor = getattr(layer, name)
                if tensor is not None:
                    sliced = tensor.index_select(0, right)
                    setattr(layer, name, nn.Parameter(sliced, requires_grad=False)
                            if isinstance(tensor, nn.Parameter) else sliced)
            layer.num_features = len(right)
        return

    weight, bias = layer.weight, layer.bias
    if right is not None:
        weight = weight.index_select(0, right)
        if bias is not None:
            layer.bias = nn.Parameter(bias.index_select(0, right), requires_grad=False)
    if left is not None:
        weight = weight.index_select(1, left)
    if isinstance(layer, nn.Conv2d):
        layer.out_channels, layer.in_channels = weight.shape[:2]
        if layer.weight.is_contiguous(memory_format=torch.channels_last):
            weight = weight.contiguous(memory_format=torch.channels_last)
    else:
        layer.out_features, layer.in_features = weight.shape[:2]
    layer.weight = nn.Parameter(weight, requires_grad=False)


class SlimAttention(nn.Module):
    def __init__(self, source, heads):
        super().__init__()
        self.num_heads = heads
        self.head_dim = source.head_dim
        self.scale = source.scale
        self.qkv, self.proj = source.qkv, source.proj
        self.q_norm, self.k_norm = source.q_norm, source.k_norm
        self.attn_drop, self.proj_drop = source.attn_drop, source.proj_drop
        self.fused_attn = source.fused_attn
        self.train(source.training)

    def forward(self, x, attn_mask=None, is_causal=False, **kwargs):
        batch, tokens, _ = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.fused_attn:
            dropout = self.attn_drop.p if self.training else 0.0
            values = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout, is_causal=is_causal
            )
        else:
            attention = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
            values = self.attn_drop(attention) @ v
        x = values.transpose(1, 2).reshape(batch, tokens, self.num_heads * self.head_dim)
        return self.proj_drop(self.proj(x))


class StructuralPruningProblem:
    """Maximize negative proxy cross-entropy with a strict candidate budget."""

    def __init__(self, arch, target_reduction, calibration_batches=(), validation_batches=(),
                 *, max_evals=600, device=None, input_size=224, pretrained=True, model=None):
        if arch not in ARCHITECTURES or not 0 < target_reduction < 1 or input_size < 32:
            raise ValueError("Expected a supported architecture, reduction in (0, 1) and input >= 32")
        self.arch = arch
        self.instance_name = f"{arch}_{int(round(100 * target_reduction))}"
        self.max_evals = int(max_evals)
        self.eval_count = 0
        self.infeasible_evals = 0
        self.input_size = input_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = (model if model is not None else load_backbone(arch, pretrained)).to(self.device)
        self.model.requires_grad_(False).eval()
        if arch == "resnet50":
            self.model.to(memory_format=torch.channels_last)
        self.layout = PruningLayout(self.model, arch, input_size)
        self._shared_parameters = {id(p): p for p in self.model.parameters()}
        self.saliency = self.layout.saliency
        self.base_flops = self.layout.cost(self.layout.widths)
        self.base_parameters = self.layout.parameters(self.layout.widths)
        ratio = 1 - Fraction(str(target_reduction))
        self.flops_cap = self.base_flops * ratio.numerator // ratio.denominator
        if self.layout.cost(np.ones_like(self.layout.widths)) > self.flops_cap:
            raise ValueError("FLOPs cap is below the minimum structurally valid model")
        self.calibration_batches = self.prepare_batches(calibration_batches)
        self.validation_batches = self.prepare_batches(validation_batches)

    @property
    def dim(self):
        return self.layout.dim

    @property
    def num_nodes(self):
        return self.dim

    @property
    def remaining_evals(self):
        return max(0, self.max_evals - self.eval_count)

    @property
    def budget_exhausted(self):
        return self.remaining_evals == 0

    def reset_eval_count(self):
        self.eval_count = 0
        self.infeasible_evals = 0

    def binary_mask(self, mask):
        mask = np.asarray(mask)
        if mask.shape != (self.dim,) or not np.all((mask == 0) | (mask == 1)):
            raise ValueError(f"Expected a binary mask of length {self.dim}")
        return mask.astype(np.int32, copy=False)

    def full_mask(self):
        return np.ones(self.dim, dtype=np.int32)

    def flops(self, mask):
        return self.layout.cost(self.layout.counts(self.binary_mask(mask)))

    def parameter_count(self, mask):
        return self.layout.parameters(self.layout.counts(self.binary_mask(mask)))

    def build_model(self, mask, *, share_parameters=False):
        mask = self.binary_mask(mask)
        if np.any(self.layout.counts(mask) == 0):
            raise ValueError("Masks must retain at least one unit per bank")
        memo = self._shared_parameters.copy() if share_parameters else {}
        model = deepcopy(self.model, memo)
        retained = [torch.as_tensor(np.flatnonzero(mask[bank]), device=self.device)
                    if not mask[bank].all() else None for bank in self.layout.banks]
        for spec in self.layout.layers:
            left = retained[spec.input_bank] if spec.input_bank is not None else None
            right = retained[spec.output_bank] if spec.output_bank is not None else None
            if left is not None:
                left = _indices(left, spec.unit_width, 1, self.layout.widths[spec.input_bank])
            if right is not None:
                right = _indices(right, spec.unit_width, spec.repeats,
                                 self.layout.widths[spec.output_bank])
            if left is not None or right is not None:
                _slice_layer(model.get_submodule(spec.name), left, right)
        for path, bank in self.layout.attention:
            if retained[bank] is not None:
                parent, name = path.rsplit(".", 1)
                attention = model.get_submodule(path)
                setattr(model.get_submodule(parent), name, SlimAttention(attention, len(retained[bank])))
        return model

    def prepare_batches(self, batches):
        memory_format = torch.channels_last if self.arch == "resnet50" else torch.contiguous_format
        prepared = []
        for images, targets in batches:
            if images.shape[-2:] != (self.input_size, self.input_size):
                raise ValueError("Batch resolution must match the FLOPs lookup resolution")
            prepared.append((images.to(self.device, memory_format=memory_format),
                             targets.to(self.device, dtype=torch.long)))
        return tuple(prepared)

    def _autocast(self):
        return torch.amp.autocast("cuda", enabled=self.device.type == "cuda")

    @torch.no_grad()
    def recalibrate_batchnorm(self, model, batches=2):
        if self.arch != "resnet50" or not batches:
            return
        norms = [p for p in model.modules() if isinstance(p, nn.BatchNorm2d)]
        momenta = [bn.momentum for bn in norms]
        for bn in norms:
            bn.reset_running_stats()
            bn.momentum = None
            bn.train()
        try:
            with self._autocast():
                for images, _ in self.calibration_batches[:batches]:
                    model(images)
        finally:
            for bn, momentum in zip(norms, momenta):
                bn.momentum = momentum
                bn.eval()

    @torch.no_grad()
    def score(self, model, batches):
        loss = hits = total = 0
        with self._autocast():
            for images, targets in batches:
                logits = model(images).float()
                loss += F.cross_entropy(logits, targets, reduction="sum")
                hits += (logits.argmax(dim=1) == targets).sum()
                total += targets.numel()
        if not total:
            raise ValueError("Scoring requires a nonempty validation set")
        return float(loss / total), 100.0 * float(hits) / total

    def recover(self, model, epochs=2):
        self.recalibrate_batchnorm(model, batches=4)
        classifier_name = "fc" if self.arch == "resnet50" else "head"
        original = model.get_submodule(classifier_name)
        features = []
        handle = original.register_forward_pre_hook(
            lambda _, args: features.append(args[0].detach().float())
        )
        try:
            with torch.no_grad(), self._autocast():
                for images, _ in self.calibration_batches:
                    model(images)
        finally:
            handle.remove()
        head = deepcopy(original).requires_grad_(True)
        optimizer = torch.optim.SGD(head.parameters(), lr=0.01)
        for _ in range(epochs):
            for vector, (_, targets) in zip(features, self.calibration_batches):
                optimizer.zero_grad()
                F.cross_entropy(head(vector), targets).backward()
                optimizer.step()
        setattr(model, classifier_name, head.requires_grad_(False))

    def evaluate_batch(self, population):
        scores = np.full(len(population), -np.inf)
        for index, mask in enumerate(population[:self.remaining_evals]):
            self.eval_count += 1
            counts = self.layout.counts(self.binary_mask(mask))
            if np.any(counts == 0) or self.layout.cost(counts) > self.flops_cap:
                self.infeasible_evals += 1
                continue
            model = self.build_model(mask, share_parameters=True)
            self.recalibrate_batchnorm(model)
            scores[index] = -self.score(model, self.validation_batches)[0]
        return scores

    def evaluate_single(self, x):
        return float(self.evaluate_batch(np.expand_dims(x, axis=0))[0])
