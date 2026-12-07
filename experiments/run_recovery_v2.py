"""Stage 2: longer, repaired recovery of the Stage 1 headline masks (the P4 evidence).

Commands
  prepare   One process. Rebuild the pruned model from the saved mask, recalibrate batch norm,
            optionally refit closing layers by least squares, and save the round-0 weights.
  train     One process per GPU (torchrun). Distil the unpruned teacher into the pruned student
            for one planned round, with a checkpoint after every epoch so a new session resumes.
  evaluate  One process. Score a finished round once on the 50,000 validation images.
  report    Write the P4 table for every evaluated round.

The search is not repeated. Validation images are never used to choose anything: progress is
watched on held-out training images, and each round is scored on validation exactly once.
"""

import argparse
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from torchvision.io import ImageReadMode, decode_jpeg
from torchvision.transforms import functional as TF

from experiments.final_pruning_protocol import (
    ImageList, ImageNetProtocol, evaluation_transform, stratified_slices, warmup_cosine,
)
from experiments.imagenet_data import ImageNetIndex
from experiments.p_conditions import ARCH_LABELS, FAMILIES, plot_p4_frontier
from experiments.recovery_plan import (
    ARCHS, cell, cumulative_epochs, identity, load_plan, markdown_table, overall_p4, p4_met,
    round_paths, scaled_lr, summary_rows,
)
from src.problems.pruning import StructuralPruningProblem, load_backbone


DEFAULT_PLAN = ROOT / "experiments/configs/recovery_v2.json"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
NO_DECAY = ("pos_embed", "cls_token", "dist_token")


def main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def log(message):
    if main_process():
        print(message, flush=True)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(staged, path)


def save_torch(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    torch.save(payload, staged)
    os.replace(staged, path)


def load_json(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


# ---------------------------------------------------------------- inputs from Stage 1

def stage1_inputs(args, plan):
    manifest = load_json(args.stage1 / "settings.json")
    if not manifest or manifest.get("dataset", {}).get("name") != "imagenet1k":
        raise SystemExit(f"{args.stage1} is not a Stage 1 ImageNet-1k results folder")
    path = args.stage1 / "final" / cell(args.arch, plan["target"]) / f"{plan['algorithm']}.json"
    record = load_json(path)
    if not record or record.get("tier") != "headline" or "final_mask" not in record:
        raise SystemExit(f"Missing Stage 1 headline record {path}")
    return manifest["config"], record


def check_identity(args, plan, record):
    """Refuse to mix recipes or masks inside one output folder."""
    mask = np.asarray(record["final_mask"], dtype=np.uint8)
    current = {
        "plan": identity(plan), "smoke": args.smoke,
        "stage1_run_identity": record["run_identity"], "selected_seed": record["selected_seed"],
        "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
    }
    path = args.output / args.arch / "settings.json"
    previous = load_json(path)
    if previous is not None and previous != current:
        raise SystemExit(f"{path} was written with other settings or another mask. "
                         "Use a new output folder for a different recipe.")
    if previous is None and main_process():
        save_json(path, current)


def load_index(args, config1):
    return ImageNetIndex.cached(args.data_root, config1["num_classes"], config1["validation_images"],
                                os.environ.get("IMAGENET_INDEX_CACHE"))


def splits(index, plan):
    """Held-out monitor images, calibration images, and the training pool without the monitor."""
    targets = index.train_targets
    rng = np.random.default_rng([plan["seed"], 7])
    monitor, calibration = stratified_slices(
        targets, (plan["monitor_images"], plan["calibration_images"]), rng,
    )
    pool = np.ones(len(targets), dtype=bool)
    pool[monitor] = False
    return monitor, calibration, np.flatnonzero(pool)


def checkpoints(args):
    return {"resnet50": args.resnet_checkpoint, "deit_small": args.deit_checkpoint}


def build(args, plan, record, device):
    teacher = load_backbone(args.arch, checkpoint=checkpoints(args)[args.arch])
    problem = StructuralPruningProblem(args.arch, plan["target"], device=device, input_size=224,
                                       model=teacher)
    mask = np.asarray(record["final_mask"], dtype=np.int32)
    if problem.flops(mask) != record["flops"]:
        raise SystemExit("The rebuilt mask does not match the Stage 1 FLOPs record")
    return problem, mask, problem.build_model(mask)


def kept(problem, mask):
    return [torch.as_tensor(np.flatnonzero(mask[bank]), device=problem.device)
            for bank in problem.layout.banks]


class Normalizer:
    def __init__(self, arch, device):
        self.device = device
        self.memory = torch.channels_last if arch == "resnet50" else torch.contiguous_format
        self.mean = torch.tensor(MEAN, device=device)[None, :, None, None]
        self.std = torch.tensor(STD, device=device)[None, :, None, None]

    def __call__(self, pixels):
        pixels = pixels.to(self.device, dtype=torch.float32, non_blocking=True,
                           memory_format=self.memory)
        return (pixels / 255.0 - self.mean) / self.std


def evaluation_loader(index, indices, batch_size, workers):
    dataset = ImageList(index.base, [index.train[i] for i in indices], evaluation_transform(224))
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=True)


@torch.no_grad()
def accuracy(model, loader, normalize):
    model.eval()
    hits = count = 0
    with torch.amp.autocast("cuda"):
        for pixels, labels in loader:
            predictions = model(normalize(pixels)).argmax(1).cpu()
            hits += int((predictions == labels).sum())
            count += len(labels)
    return 100.0 * hits / count


# ---------------------------------------------------------------- repair before training

@torch.no_grad()
def recalibrate(model, batches):
    """Recompute batch-norm statistics on the pruned network (no-op for DeiT)."""
    norms = [module for module in model.modules() if isinstance(module, nn.BatchNorm2d)]
    if not norms:
        return
    model.eval()
    momenta = [norm.momentum for norm in norms]
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None
        norm.train()
    try:
        with torch.amp.autocast("cuda"):
            for images in batches:
                model(images)
    finally:
        for norm, momentum in zip(norms, momenta):
            norm.momentum = momentum
            norm.eval()


class _Stop(Exception):
    pass


def _grab(model, name, images, output):
    """Run the model up to one layer and return that layer's input or output."""
    store = {}
    module = model.get_submodule(name)
    if output:
        def hook(_module, _inputs, value):
            store["value"] = value
            raise _Stop
        handle = module.register_forward_hook(hook)
    else:
        def hook(_module, inputs):
            store["value"] = inputs[0]
            raise _Stop
        handle = module.register_forward_pre_hook(hook)
    try:
        with torch.amp.autocast("cuda"):
            model(images)
    except _Stop:
        pass
    finally:
        handle.remove()
    return store["value"]


def _rows(tensor):
    if tensor.dim() == 4:
        return tensor.permute(0, 2, 3, 1).reshape(-1, tensor.shape[1])
    return tensor.reshape(-1, tensor.shape[-1])


def closing_layers(arch, problem):
    """Layers that read pruned features through 1x1 maps: ResNet conv1/conv3, DeiT proj/fc2.

    The ResNet classifier is left out: it sees one row per image, too few for a stable fit.
    """
    if arch == "resnet50":
        return [spec for spec in problem.layout.layers if spec.name.endswith((".conv1", ".conv3"))]
    return [spec for spec in problem.layout.layers
            if spec.name.endswith((".attn.proj", ".mlp.fc2"))]


@torch.no_grad()
def reconstruct(student, teacher, problem, mask, arch, batches, ridge):
    """Refit each closing layer, in forward order, to reproduce the dense layer's outputs.

    The inputs come from the pruned network as it stands, so later layers also absorb the
    error left by earlier ones. Ridge regularisation is relative to the mean input energy.
    """
    keep = kept(problem, mask)
    student.eval()
    teacher.eval()
    layers = 0
    for spec in closing_layers(arch, problem):
        layer = student.get_submodule(spec.name)
        rows_out = None
        if spec.output_bank is not None and len(keep[spec.output_bank]) < problem.layout.widths[spec.output_bank]:
            rows_out = keep[spec.output_bank]
        bias = getattr(layer, "bias", None) is not None
        gram = cross = None
        for images in batches:
            inputs = _rows(_grab(student, spec.name, images, output=False)).double()
            targets = _grab(teacher, spec.name, images, output=True)
            if rows_out is not None:
                targets = targets.index_select(1 if targets.dim() == 4 else -1, rows_out)
            targets = _rows(targets).double()
            if bias:
                inputs = torch.cat([inputs, inputs.new_ones(len(inputs), 1)], dim=1)
            gram = inputs.T @ inputs if gram is None else gram + inputs.T @ inputs
            cross = inputs.T @ targets if cross is None else cross + inputs.T @ targets
        penalty = torch.full((len(gram),), ridge * float(gram.diagonal().mean()),
                             dtype=gram.dtype, device=gram.device)
        if bias:
            penalty[-1] = 0.0
        solution = torch.linalg.solve(gram + torch.diag(penalty), cross)
        width = layer.weight.shape[1]
        layer.weight.copy_(solution[:width].T.reshape(layer.weight.shape).to(layer.weight.dtype))
        if bias:
            layer.bias.copy_(solution[width].to(layer.bias.dtype))
        layers += 1
    return layers


def command_prepare(args):
    plan = load_plan(args.config, args.smoke)
    config1, record = stage1_inputs(args, plan)
    paths = round_paths(args.output, args.arch, 0)
    if paths["weights"].is_file():
        log(f"{args.arch}: round 0 weights already prepared")
        return
    check_identity(args, plan, record)
    device = torch.device("cuda")
    torch.manual_seed(plan["seed"])
    started = time.perf_counter()
    index = load_index(args, config1)
    monitor, calibration, pool = splits(index, plan)
    normalize = Normalizer(args.arch, device)
    monitor_loader = evaluation_loader(index, monitor, 64, plan["num_workers"])
    batches = [normalize(pixels).half() for pixels, _ in
               evaluation_loader(index, calibration, plan["calibration_batch"], plan["num_workers"])]
    problem, mask, student = build(args, plan, record, device)
    teacher = problem.model
    info = {"architecture": args.arch, "start_from": plan["start_from"],
            "selected_seed": record["selected_seed"], "monitor_images": len(monitor),
            "calibration_images": len(calibration), "training_pool_images": int(len(pool))}
    if plan["start_from"] == "headline":
        stage1_weights = args.stage1 / "final" / cell(args.arch, plan["target"]) / f"{plan['algorithm']}_weights.pt"
        state = torch.load(stage1_weights, map_location=device, weights_only=True)
        if list(state["mask"]) != list(record["final_mask"]):
            raise SystemExit("The Stage 1 weights file belongs to another mask")
        student.load_state_dict(state["state_dict"])
        training = record["training"]
        info["prior_epochs"] = training["images_per_epoch"] * training["epochs"] / len(pool)
        info["repair"] = "none (continues the Stage 1 headline weights)"
        info["monitor_top1_pct"] = accuracy(student, monitor_loader, normalize)
    else:
        info["prior_epochs"] = 0.0
        info["monitor_unrepaired_pct"] = accuracy(student, monitor_loader, normalize)
        recalibrate(student, batches)
        info["monitor_bn_recalibrated_pct"] = accuracy(student, monitor_loader, normalize)
        info["repair"] = "batch-norm recalibration" if args.arch == "resnet50" else "none"
        best = info["monitor_bn_recalibrated_pct"]
        if plan["reconstruction"]["enabled"]:
            candidate = problem.build_model(mask)
            clock = time.perf_counter()
            info["reconstructed_layers"] = reconstruct(candidate, teacher, problem, mask, args.arch,
                                                       batches, plan["reconstruction"]["ridge"])
            recalibrate(candidate, batches)
            info["reconstruction_seconds"] = time.perf_counter() - clock
            info["monitor_reconstructed_pct"] = accuracy(candidate, monitor_loader, normalize)
            if info["monitor_reconstructed_pct"] > best:
                student, best = candidate, info["monitor_reconstructed_pct"]
                info["repair"] = "least-squares reconstruction" + (
                    " + batch-norm recalibration" if args.arch == "resnet50" else "")
        info["monitor_top1_pct"] = best
    info["seconds"] = time.perf_counter() - started
    save_torch(paths["weights"], {"architecture": args.arch, "round": 0,
                                  "mask": record["final_mask"], "state_dict": student.state_dict()})
    save_json(paths["directory"] / "prepare.json", info)
    log(f"{args.arch}: starting point ready ({info['repair']}), "
        f"held-out Top-1 {info['monitor_top1_pct']:.2f}%")


# ---------------------------------------------------------------- training data

class EncodedImages(Dataset):
    """Return raw JPEG bytes so decoding happens on the GPU.

    Plain bytes travel through the worker queue by pickling, which avoids one shared-memory
    file descriptor per image.
    """

    def __init__(self, base, samples):
        self.base = str(base)
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        relative, label = self.samples[index]
        with open(os.path.join(self.base, relative), "rb") as stream:
            return stream.read(), label


def collate_encoded(batch):
    return [item[0] for item in batch], torch.tensor([item[1] for item in batch])


def _cpu_decode(data):
    with Image.open(io.BytesIO(data)) as image:
        return TF.pil_to_tensor(image.convert("RGB"))


class GpuAugment:
    """GPU JPEG decoding with a CPU fallback for the few CMYK or PNG files, then crop and flip."""

    def __init__(self, size, scale, device):
        self.size, self.scale, self.device = size, tuple(scale), device
        self.ratio = (3 / 4, 4 / 3)

    def decode(self, encoded):
        tensors = [torch.frombuffer(bytearray(data), dtype=torch.uint8) for data in encoded]
        try:
            return decode_jpeg(tensors, mode=ImageReadMode.RGB, device=self.device)
        except Exception:  # older torchvision, or a CMYK/PNG file in the batch
            images = []
            for data, tensor in zip(encoded, tensors):
                try:
                    images.append(decode_jpeg(tensor, mode=ImageReadMode.RGB, device=self.device))
                except Exception:
                    images.append(_cpu_decode(data).to(self.device))
            return images

    def __call__(self, encoded):
        images = self.decode(encoded)
        batch = torch.empty(len(images), 3, self.size, self.size, dtype=torch.uint8, device=self.device)
        for position, image in enumerate(images):
            if image.shape[0] != 3:
                image = image[:1].expand(3, -1, -1)
            top, left, height, width = transforms.RandomResizedCrop.get_params(image, self.scale, self.ratio)
            crop = TF.resized_crop(image, top, left, height, width, [self.size, self.size],
                                   interpolation=transforms.InterpolationMode.BILINEAR, antialias=True)
            batch[position] = crop.flip(-1) if torch.rand(()) < 0.5 else crop
        return batch


def training_loader(index, pool, plan, world, rank, device):
    samples = [index.train[i] for i in pool]
    workers = max(1, plan["num_workers"] // world)
    if plan["gpu_decode"]:
        dataset = EncodedImages(index.base, samples)
        options = dict(collate_fn=collate_encoded, pin_memory=False)
        augment = GpuAugment(224, plan["crop_scale"], device)
    else:
        cpu = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=tuple(plan["crop_scale"]),
                                         interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(),
            transforms.PILToTensor(),
        ])
        dataset = ImageList(index.base, samples, cpu)
        options = dict(pin_memory=True)

        def augment(pixels):
            return pixels.to(device, non_blocking=True)
    sampler = (DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                  seed=plan["seed"], drop_last=True) if world > 1 else None)
    loader = DataLoader(dataset, batch_size=plan["batch_per_gpu"], sampler=sampler,
                        shuffle=sampler is None, drop_last=True, num_workers=workers,
                        persistent_workers=True, prefetch_factor=4, **options)
    return loader, sampler, augment


# ---------------------------------------------------------------- distillation

class Taps:
    """Keep the latest outputs of named modules."""

    def __init__(self, model, names):
        self.values = {}
        self.handles = [model.get_submodule(name).register_forward_hook(self._hook(name))
                        for name in names]

    def _hook(self, name):
        def hook(_module, _inputs, value):
            self.values[name] = value
        return hook

    def pop(self):
        values, self.values = self.values, {}
        return values


def feature_taps(arch, plan, problem, mask):
    """Student feature maps keep a subset of teacher channels, in the same order."""
    names = plan["architectures"][arch]["feature_layers"]
    if arch != "resnet50":
        return [(name, None) for name in names]
    keep = kept(problem, mask)
    banks = {spec.name: spec.output_bank for spec in problem.layout.layers}
    return [(name, keep[banks[f"{name}.0.conv3"]]) for name in names]


def distillation_loss(logits, soft, labels, student_features, teacher_features, taps, settings):
    logits, soft = logits.float(), soft.float()
    temperature = settings["temperature"]
    hard = F.cross_entropy(logits, labels, label_smoothing=settings["label_smoothing"])
    kd = F.kl_div(F.log_softmax(logits / temperature, dim=1),
                  F.log_softmax(soft / temperature, dim=1),
                  log_target=True, reduction="batchmean") * temperature**2
    loss = (1 - settings["alpha"]) * hard + settings["alpha"] * kd
    if settings["feature_weight"] and taps:
        feature = 0.0
        for name, channels in taps:
            student, teacher = student_features[name].float(), teacher_features[name].float()
            if channels is not None:
                teacher = teacher.index_select(1, channels)
            feature = feature + (student - teacher).pow(2).mean() / teacher.pow(2).mean().clamp_min(1e-6)
        loss = loss + settings["feature_weight"] * feature / len(taps)
    return loss


def optimizer_for(model, recipe, lr):
    decay, plain = [], []
    for name, parameter in model.named_parameters():
        (plain if parameter.ndim <= 1 or name.endswith(NO_DECAY) else decay).append(parameter)
    groups = [{"params": decay, "weight_decay": recipe["weight_decay"]},
              {"params": plain, "weight_decay": 0.0}]
    if recipe["optimizer"] == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=recipe["momentum"], nesterov=recipe["nesterov"])
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(recipe["betas"]))


def command_train(args):
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("nccl", timeout=timedelta(minutes=60))
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    try:
        _train(args, torch.device("cuda", torch.cuda.current_device()),
               dist.get_world_size() if distributed else 1,
               dist.get_rank() if distributed else 0)
    finally:
        if distributed:
            dist.destroy_process_group()


def _train(args, device, world, rank):
    plan = load_plan(args.config, args.smoke)
    config1, record = stage1_inputs(args, plan)
    number = args.round
    paths = round_paths(args.output, args.arch, number)
    if paths["weights"].is_file():
        log(f"{args.arch}: round {number} already trained")
        return
    start = round_paths(args.output, args.arch, number - 1)["weights"]
    if not start.is_file():
        raise SystemExit(f"{start.name} is missing. Run prepare (or the previous round) first.")
    check_identity(args, plan, record)
    torch.manual_seed(plan["seed"] + 1000 * number + rank)
    torch.backends.cudnn.benchmark = True
    deadline = time.monotonic() + args.max_minutes * 60
    index = load_index(args, config1)
    monitor, _, pool = splits(index, plan)
    problem, mask, student = build(args, plan, record, device)
    teacher = problem.model
    student.load_state_dict(torch.load(start, map_location=device, weights_only=True)["state_dict"])
    student.requires_grad_(True)
    recipe = plan["architectures"][args.arch]
    taps = feature_taps(args.arch, plan, problem, mask)
    names = [name for name, _ in taps] if plan["distillation"]["feature_weight"] else []
    student_taps, teacher_taps = Taps(student, names), Taps(teacher, names)
    model = DistributedDataParallel(student, device_ids=[device.index]) if world > 1 else student
    loader, sampler, augment = training_loader(index, pool, plan, world, rank, device)
    steps_per_epoch = min(len(loader), plan.get("steps_per_epoch") or len(loader))
    epochs = plan["round_epochs"]
    steps = epochs * steps_per_epoch
    lr = scaled_lr(recipe["lr"], world, plan["batch_per_gpu"], plan["reference_global_batch"])
    optimizer = optimizer_for(student, recipe, lr)
    scheduler = warmup_cosine(optimizer, steps, recipe["warmup_steps"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    normalize = Normalizer(args.arch, device)
    first_epoch, updates, seconds, history = 0, 0, 0.0, []
    if paths["state"].is_file():
        state = torch.load(paths["state"], map_location=device, weights_only=False)
        if (state["world_size"], state["steps"]) != (world, steps):
            raise SystemExit(f"{paths['state'].name} was saved with {state['world_size']} GPU(s) and "
                             f"{state['steps']} steps. Resume with the same GPU count.")
        student.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first_epoch, updates, seconds, history = (state["epoch"], state["updates"],
                                                  state["seconds"], state["history"])
        log(f"{args.arch}: resuming round {number} at epoch {first_epoch + 1}/{epochs}")
    monitor_loader = evaluation_loader(index, monitor, 64, plan["num_workers"]) if main_process() else None
    log(f"{args.arch}: round {number}, {epochs} epochs × {steps_per_epoch} steps, {world} GPU(s), "
        f"global batch {world * plan['batch_per_gpu']}, lr {lr:g}, "
        f"{'GPU' if plan['gpu_decode'] else 'CPU'} JPEG decoding")
    for epoch in range(first_epoch, epochs):
        typical = seconds / epoch if epoch else 0.0
        stop = torch.tensor([int(time.monotonic() + typical >= deadline)], device=device)
        if world > 1:
            dist.broadcast(stop, 0)
        if stop.item():
            log(f"{args.arch}: time slice ended before epoch {epoch + 1}. Rerun to resume.")
            return
        if sampler is not None:
            sampler.set_epoch(1000 * number + epoch)
        model.train()
        teacher.eval()
        running = torch.zeros((), device=device)
        seen = 0
        scale = scaler.get_scale()
        torch.cuda.synchronize()
        started = time.perf_counter()
        for step, (batch, labels) in enumerate(loader):
            if step >= steps_per_epoch:
                break
            inputs = normalize(augment(batch))
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                with torch.no_grad():
                    soft = teacher(inputs)
                teacher_features = teacher_taps.pop()
                logits = model(inputs)
                loss = distillation_loss(logits, soft, labels, student_taps.pop(), teacher_features,
                                         taps if names else [], plan["distillation"])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            next_scale = scaler.get_scale()
            if next_scale >= scale:
                scheduler.step()
                updates += 1
            scale = next_scale
            running += loss.detach()
            seen += len(labels)
            if step == 49 or (step + 1) % 1000 == 0:
                torch.cuda.synchronize()
                rate = seen * world / (time.perf_counter() - started)
                log(f"  epoch {epoch + 1} step {step + 1}/{steps_per_epoch}: "
                    f"loss {running.item() / (step + 1):.4f}, {rate:.0f} images/s")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        seconds += elapsed
        entry = {"epoch": epoch + 1, "loss": running.item() / max(1, min(steps_per_epoch, step + 1)),
                 "seconds": elapsed, "images_per_second": seen * world / elapsed,
                 "lr": optimizer.param_groups[0]["lr"]}
        if main_process():
            entry["monitor_top1_pct"] = accuracy(student, monitor_loader, normalize)
            history.append(entry)
            save_torch(paths["state"], {
                "world_size": world, "steps": steps, "epoch": epoch + 1, "updates": updates,
                "seconds": seconds, "history": history, "model": student.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
            })
            log(f"{args.arch}: epoch {epoch + 1}/{epochs} done in {elapsed / 60:.1f} min, "
                f"held-out Top-1 {entry['monitor_top1_pct']:.2f}%")
        if world > 1:
            dist.barrier()
    if not updates:
        raise FloatingPointError("Every optimizer update overflowed")
    if main_process():
        save_torch(paths["weights"], {"architecture": args.arch, "round": number,
                                      "mask": record["final_mask"], "state_dict": student.state_dict()})
        save_json(paths["train"], {
            "architecture": args.arch, "round": number, "epochs": epochs,
            "steps_per_epoch": steps_per_epoch, "world_size": world,
            "global_batch": world * plan["batch_per_gpu"], "learning_rate": lr,
            "optimizer_updates": updates, "seconds": seconds,
            "images_per_epoch": steps_per_epoch * world * plan["batch_per_gpu"],
            "training_pool_images": int(len(pool)), "history": history,
        })
        paths["state"].unlink(missing_ok=True)
        log(f"{args.arch}: round {number} finished")
    if world > 1:
        dist.barrier()


# ---------------------------------------------------------------- one-shot validation

def command_evaluate(args):
    plan = load_plan(args.config, args.smoke)
    config1, record = stage1_inputs(args, plan)
    paths = round_paths(args.output, args.arch, args.round)
    if paths["result"].is_file():
        result = load_json(paths["result"])
        log(f"{args.arch}: round {args.round} already scored: Top-1 {result['pruned_top1_pct']:.2f}% "
            f"(Δ {result['delta_top1_pp']:+.2f} pp)")
        return
    if not paths["weights"].is_file():
        log(f"{args.arch}: round {args.round} is not finished yet; scoring skipped")
        return
    device = torch.device("cuda")
    config = {**config1, "device": "cuda"}
    if plan.get("validation_sample_limit"):
        config["validation_sample_limit"] = plan["validation_sample_limit"]
    protocol = ImageNetProtocol(args.data_root, config)
    problem, mask, student = build(args, plan, record, device)
    state = torch.load(paths["weights"], map_location=device, weights_only=True)
    student.load_state_dict(state["state_dict"])
    top1 = protocol.accuracy(student, args.arch)
    pixels, _ = next(iter(protocol.validation_loader))
    images = protocol.normalize(pixels, args.arch, half=True)
    dense_latency = protocol.latency(problem.model, images)
    pruned_latency = protocol.latency(student, images)
    prepare = load_json(paths["directory"] / "prepare.json")
    rounds = [load_json(round_paths(args.output, args.arch, k)["train"]) for k in range(1, args.round + 1)]
    dense = record["dense_top1_pct"]
    result = {
        "architecture": args.arch, "family": FAMILIES[args.arch], "round": args.round,
        "smoke": args.smoke, "selected_seed": record["selected_seed"],
        "start_from": prepare["start_from"], "repair": prepare["repair"],
        "prior_epochs": prepare["prior_epochs"],
        "cumulative_epochs": cumulative_epochs(prepare["prior_epochs"], [row["epochs"] for row in rounds]),
        "dense_top1_pct": dense, "pruned_top1_pct": top1, "delta_top1_pp": top1 - dense,
        "flops_reduction_pct": record["flops_reduction_pct"],
        "parameter_reduction_pct": record["parameter_reduction_pct"],
        "dense_latency_ms": dense_latency, "pruned_latency_ms": pruned_latency,
        "speedup": dense_latency / pruned_latency,
        "validation_images": len(protocol.validation),
        "p4_met": p4_met(top1 - dense, record["flops_reduction_pct"]),
        "monitor_history": [entry for row in rounds for entry in row["history"]],
        "training_seconds": sum(row["seconds"] for row in rounds),
    }
    save_json(paths["result"], result)
    log(f"{args.arch}: round {args.round} Top-1 {top1:.2f}% vs dense {dense:.2f}% "
        f"(Δ {result['delta_top1_pp']:+.2f} pp) after {result['cumulative_epochs']:.1f} epochs, "
        f"speed-up {result['speedup']:.2f}× → P4 {'met' if result['p4_met'] else 'not met'}")


def command_report(args):
    results = [load_json(path) for arch in ARCHS
               for path in sorted((args.output / arch).glob("round_*_result.json"))]
    rows = summary_rows(results)
    status = overall_p4(rows)
    table = markdown_table(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    lines = ["# Stage 2 · Recovery of the Stage 1 headline masks", "",
             f"**P4 status: {status}.** The last evaluated round of each architecture decides it.", "",
             table, ""]
    for arch in ARCHS:
        prepare = load_json(args.output / arch / "prepare.json")
        if prepare:
            parts = [f"start {prepare['start_from']}", f"repair: {prepare['repair']}"]
            for key, label in (("monitor_unrepaired_pct", "no repair"),
                               ("monitor_bn_recalibrated_pct", "BN recalibrated"),
                               ("monitor_reconstructed_pct", "least squares")):
                if key in prepare:
                    parts.append(f"{label} {prepare[key]:.2f}%")
            lines.append(f"- **{ARCH_LABELS[arch]}** held-out Top-1 before training: " + ", ".join(parts))
    lines += ["", "Held-out Top-1 uses training images excluded from recovery. Validation is "
              "scored once per finished round and is never used to choose anything."]
    (args.output / "STAGE2_SUMMARY.md").write_text("\n".join(lines) + "\n")
    with (args.output / "p4_stage2.csv").open("w") as stream:
        if rows:
            stream.write(",".join(rows[0]) + "\n")
            for row in rows:
                stream.write(",".join(str(row[key]) for key in rows[0]) + "\n")
    deciding = [row for row in results if any(r["Decides P4"] and r["Round"] == row["round"]
                                              and r["Architecture"] == ARCH_LABELS[row["architecture"]]
                                              for r in rows)]
    plot_p4_frontier([{"family": FAMILIES[row["architecture"]], "kind": "headline",
                       "label": f"Ours ({ARCH_LABELS[row['architecture']]}, "
                                f"{row['cumulative_epochs']:.0f} ep)",
                       "delta": row["delta_top1_pp"], "reduction": row["flops_reduction_pct"]}
                      for row in deciding], args.output / "p4_frontier_stage2.svg")
    print(table)
    print(f"P4 status: {status}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("prepare", "train", "evaluate", "report"))
    parser.add_argument("--arch", choices=ARCHS)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--stage1", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--resnet-checkpoint", type=Path)
    parser.add_argument("--deit-checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=600)
    args = parser.parse_args(argv)
    if args.command != "report":
        missing = [flag for flag, value in (("--arch", args.arch), ("--stage1", args.stage1),
                                            ("--data-root", args.data_root),
                                            ("--resnet-checkpoint", args.resnet_checkpoint),
                                            ("--deit-checkpoint", args.deit_checkpoint)) if value is None]
        if missing:
            parser.error(f"{args.command} needs {', '.join(missing)}")
        if args.round < 1 and args.command != "prepare":
            parser.error("--round starts at 1")
    {"prepare": command_prepare, "train": command_train, "evaluate": command_evaluate,
     "report": command_report}[args.command](args)


if __name__ == "__main__":
    main()
