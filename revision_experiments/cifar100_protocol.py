"""CIFAR-100 dataset, stratified splits, 100-class backbones, recovery, and evaluation."""

from __future__ import annotations

import math
import time
from copy import deepcopy
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, Subset
from torchvision import datasets, transforms

from revision_experiments.manifest_utils import (
    atomic_save_torch,
    atomic_write_json,
    load_json_safe,
    pin_seeds,
    sha256_bytes,
)
from src.problems.pruning import ARCHITECTURES, load_backbone


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 100


class SyntheticCIFAR100(Dataset):
    """Deterministic synthetic RGB dataset for offline CPU/GPU smoke tests."""

    def __init__(self, size: int, num_classes: int = NUM_CLASSES, seed: int = 1202, transform=None):
        rng = np.random.default_rng(seed)
        self.data = rng.integers(0, 256, size=(size, 32, 32, 3), dtype=np.uint8)
        self.targets = [int(i % num_classes) for i in range(size)]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        from PIL import Image

        img = Image.fromarray(self.data[index])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[index]


def eval_transform(input_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(round(input_size / 0.875), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(input_size: int = 224, crop_scale: tuple[float, float] = (0.35, 1.0)) -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(
            input_size,
            scale=tuple(crop_scale),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def stratified_disjoint_splits(
    targets: list[int] | np.ndarray,
    calibration_images: int,
    search_images: int,
    split_seed: int,
) -> dict[str, Any]:
    """Create strictly disjoint stratified calibration, search, and train-pool indices."""
    targets_arr = np.asarray(targets, dtype=np.int64)
    classes = np.unique(targets_arr)
    rng = np.random.default_rng(split_seed)
    per_class = {
        int(c): rng.permutation(np.flatnonzero(targets_arr == c)).tolist()
        for c in classes
    }

    def _draw(count: int, name: str) -> list[int]:
        order = rng.permutation(classes)
        labels = np.resize(order, count)
        chosen: list[int] = []
        for label in labels:
            bucket = per_class[int(label)]
            if not bucket:
                raise ValueError(f"Insufficient images in class {label} for {name} split")
            chosen.append(int(bucket.pop()))
        return chosen

    calibration = _draw(calibration_images, "calibration")
    search = _draw(search_images, "search")
    excluded = set(calibration) | set(search)
    train_pool = [int(i) for i in range(len(targets_arr)) if i not in excluded]

    assert len(set(calibration) & set(search)) == 0
    assert len(excluded & set(train_pool)) == 0

    return {
        "split_seed": int(split_seed),
        "num_train_total": int(len(targets_arr)),
        "calibration_indices": calibration,
        "search_indices": search,
        "train_pool_indices": train_pool,
        "calibration_sha256": sha256_bytes(np.asarray(calibration, dtype=np.int64).tobytes()),
        "search_sha256": sha256_bytes(np.asarray(search, dtype=np.int64).tobytes()),
        "train_pool_sha256": sha256_bytes(np.asarray(train_pool, dtype=np.int64).tobytes()),
    }


def load_cifar100_datasets(
    data_root: Path,
    input_size: int = 224,
    crop_scale: tuple[float, float] = (0.35, 1.0),
    *,
    download: bool = True,
    synthetic_data: bool = False,
    synthetic_train_size: int = 400,
    synthetic_test_size: int = 100,
) -> dict[str, Dataset]:
    t_eval = eval_transform(input_size)
    t_train = train_transform(input_size, crop_scale)
    if synthetic_data:
        return {
            "train_eval": SyntheticCIFAR100(synthetic_train_size, NUM_CLASSES, seed=101, transform=t_eval),
            "train_aug": SyntheticCIFAR100(synthetic_train_size, NUM_CLASSES, seed=101, transform=t_train),
            "test": SyntheticCIFAR100(synthetic_test_size, NUM_CLASSES, seed=202, transform=t_eval),
            "synthetic": True,
        }
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    return {
        "train_eval": datasets.CIFAR100(root=str(data_root), train=True, download=download, transform=t_eval),
        "train_aug": datasets.CIFAR100(root=str(data_root), train=True, download=False, transform=t_train),
        "test": datasets.CIFAR100(root=str(data_root), train=False, download=download, transform=t_eval),
        "synthetic": False,
    }


def build_cifar100_backbone(
    arch: str,
    *,
    pretrained: bool = True,
    checkpoint: Path | None = None,
    num_classes: int = NUM_CLASSES,
) -> nn.Module:
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unsupported architecture {arch!r}; expected one of {ARCHITECTURES}")
    model = load_backbone(arch, pretrained=pretrained, checkpoint=checkpoint)
    if arch == "resnet50":
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif arch == "deit_small":
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
    return model


def save_dense_checkpoint(
    path: Path,
    model: nn.Module,
    arch: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    payload = {
        "arch": arch,
        "num_classes": NUM_CLASSES,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    atomic_save_torch(path, payload)


def load_dense_cifar100_model(
    checkpoint_path: Path,
    arch: str,
    device: torch.device | str = "cpu",
) -> nn.Module:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        if payload.get("arch") and payload["arch"] != arch:
            raise ValueError(f"Checkpoint arch mismatch: expected {arch}, got {payload['arch']}")
        state_dict = payload["state_dict"]
    else:
        state_dict = payload
    model = build_cifar100_backbone(arch, pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device)


def make_proxy_batches(
    dataset: Dataset,
    indices: list[int],
    batch_size: int,
    arch: str,
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    memory_format = torch.channels_last if arch == "resnet50" else torch.contiguous_format
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for images, labels in loader:
        images = images.to(device=device, dtype=torch.float32, memory_format=memory_format)
        if device.type == "cuda":
            images = images.half()
        batches.append((images, labels.to(device=device, dtype=torch.long)))
    return batches


def warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = min(int(warmup_steps), max(0, total_steps - 1))

    def _factor(step: int) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _factor)


@torch.no_grad()
def evaluate_top1_top5(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    arch: str,
    *,
    batch_limit: int | None = None,
) -> dict[str, float]:
    cuda = device.type == "cuda"
    memory_format = torch.channels_last if arch == "resnet50" else torch.contiguous_format
    was_training = model.training
    model.eval()
    top1_hits = 0
    top5_hits = 0
    total = 0
    loss_sum = 0.0
    started = time.perf_counter()
    with torch.amp.autocast("cuda", enabled=cuda, dtype=torch.float16):
        for batch_idx, (images, labels) in enumerate(loader):
            if batch_limit is not None and batch_idx >= batch_limit:
                break
            images = images.to(device, non_blocking=cuda, memory_format=memory_format)
            labels = labels.to(device, dtype=torch.long, non_blocking=cuda)
            logits = model(images).float()
            loss_sum += float(F.cross_entropy(logits, labels, reduction="sum").item())
            _, pred = logits.topk(5, dim=1, largest=True, sorted=True)
            correct = pred.eq(labels.view(-1, 1).expand_as(pred))
            top1_hits += int(correct[:, :1].sum().item())
            top5_hits += int(correct[:, :5].sum().item())
            total += int(labels.numel())
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if was_training:
        model.train()
    if total == 0:
        raise ValueError("Evaluation loader produced zero samples")
    return {
        "top1_pct": 100.0 * top1_hits / total,
        "top5_pct": 100.0 * top5_hits / total,
        "loss": loss_sum / total,
        "num_samples": total,
        "eval_seconds": elapsed,
    }


@torch.no_grad()
def measure_latency_ms(
    model: nn.Module,
    device: torch.device,
    arch: str,
    *,
    batch_size: int = 64,
    input_size: int = 224,
    warmup: int = 50,
    timed: int = 200,
) -> dict[str, Any]:
    """Measure synchronized forward pass median latency (ms) over `timed` runs."""
    cuda = device.type == "cuda"
    memory_format = torch.channels_last if arch == "resnet50" else torch.contiguous_format
    model.eval()
    inputs = torch.randn(batch_size, 3, input_size, input_size, device=device)
    if memory_format == torch.channels_last:
        inputs = inputs.to(memory_format=memory_format)
    if cuda:
        inputs = inputs.half()

    times_ms: list[float] = []
    started = time.perf_counter()
    with torch.amp.autocast("cuda", enabled=cuda, dtype=torch.float16):
        for _ in range(warmup):
            model(inputs)
        if cuda:
            torch.cuda.synchronize(device)
        for _ in range(timed):
            t0 = time.perf_counter()
            model(inputs)
            if cuda:
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    total_wall = time.perf_counter() - started
    return {
        "median_ms": float(median(times_ms)),
        "mean_ms": float(np.mean(times_ms)),
        "std_ms": float(np.std(times_ms, ddof=1)) if len(times_ms) > 1 else 0.0,
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "timed": int(timed),
        "latency_seconds": total_wall,
    }


def _train_loop(
    model: nn.Module,
    train_dataset: Dataset,
    train_indices: list[int],
    arch: str,
    device: torch.device,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    warmup_steps: int,
    label_smoothing: float = 0.0,
    num_workers: int = 2,
    pin_memory: bool = True,
    batch_limit: int | None = None,
    teacher: nn.Module | None = None,
    distillation: dict[str, float] | None = None,
    resume_ckpt_path: Path | None = None,
    deadline: float | None = None,
) -> dict[str, Any] | None:
    """Shared resumable mixed-precision training / KD recovery loop."""
    pin_seeds(seed)
    cuda = device.type == "cuda"
    memory_format = torch.channels_last if arch == "resnet50" else torch.contiguous_format

    subset = Subset(train_dataset, train_indices)
    num_samples = len(subset)
    if batch_limit is not None:
        num_samples = min(num_samples, int(batch_limit) * int(batch_size))
    generator = torch.Generator()
    sampler = RandomSampler(subset, num_samples=int(num_samples), generator=generator)
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "sampler": sampler,
        "num_workers": num_workers if not cuda else num_workers,
        "pin_memory": bool(pin_memory and cuda),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = False
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(subset, **loader_kwargs)

    total_steps = max(1, epochs * len(loader))
    model.to(device)
    if arch == "resnet50":
        model.to(memory_format=memory_format)
    model.requires_grad_(True).train()

    if teacher is not None:
        teacher.to(device)
        if arch == "resnet50":
            teacher.to(memory_format=memory_format)
        teacher.requires_grad_(False).eval()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        foreach=False,
    )
    scheduler = warmup_cosine_scheduler(optimizer, total_steps, warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=1024.0)

    first_epoch = 0
    updates = 0
    seconds = 0.0
    settings_sig = {
        "arch": arch,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_steps": warmup_steps,
        "label_smoothing": label_smoothing,
        "num_samples": num_samples,
        "distillation": distillation,
    }

    if resume_ckpt_path is not None and resume_ckpt_path.is_file():
        ckpt = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("settings") == settings_sig and ckpt.get("steps") == total_steps:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            scaler.load_state_dict(ckpt["scaler"])
            first_epoch = int(ckpt["epoch"])
            updates = int(ckpt["updates"])
            seconds = float(ckpt["seconds"])

    alpha = float(distillation["alpha"]) if distillation else 0.0
    temperature = float(distillation["temperature"]) if distillation else 1.0

    for epoch in range(first_epoch, epochs):
        typical_epoch = seconds / epoch if epoch > 0 else 0.0
        if deadline is not None and time.monotonic() + typical_epoch >= deadline:
            return None

        generator.manual_seed(seed * 1009 + epoch)
        if cuda:
            torch.cuda.synchronize(device)
        ep_start = time.perf_counter()

        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            images = images.to(device, non_blocking=cuda, memory_format=memory_format)
            labels = labels.to(device, dtype=torch.long, non_blocking=cuda)
            prev_scale = scaler.get_scale()

            with torch.amp.autocast("cuda", enabled=cuda, dtype=torch.float16):
                logits = model(images).float()
                ce_loss = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
                if distillation and teacher is not None:
                    with torch.no_grad():
                        teacher_logits = teacher(images).float()
                    kd_loss = F.kl_div(
                        F.log_softmax(logits / temperature, dim=1),
                        F.log_softmax(teacher_logits / temperature, dim=1),
                        log_target=True,
                        reduction="batchmean",
                    )
                    loss = (1.0 - alpha) * ce_loss + alpha * (temperature ** 2) * kd_loss
                else:
                    loss = ce_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            next_scale = scaler.get_scale()
            if next_scale >= prev_scale:
                scheduler.step()
                updates += 1

        if cuda:
            torch.cuda.synchronize(device)
        seconds += time.perf_counter() - ep_start

        if resume_ckpt_path is not None:
            atomic_save_torch(
                resume_ckpt_path,
                {
                    "settings": settings_sig,
                    "steps": total_steps,
                    "epoch": epoch + 1,
                    "updates": updates,
                    "seconds": seconds,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                },
            )

    optimizer.zero_grad(set_to_none=True)
    model.requires_grad_(False).eval()
    if updates == 0:
        raise FloatingPointError("All optimizer updates overflowed during training")
    return {
        "seconds": float(seconds),
        "epochs": int(epochs),
        "optimizer_steps": int(total_steps),
        "optimizer_updates": int(updates),
        "images_per_epoch": int(num_samples),
        "resumed_from_epoch": int(first_epoch),
    }


def train_dense_cifar100(
    model: nn.Module,
    train_dataset: Dataset,
    train_indices: list[int],
    arch: str,
    device: torch.device,
    config: dict[str, Any],
    *,
    seed: int = 1202,
    resume_ckpt_path: Path | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    dt = config["dense_training"]
    smoke = config["smoke"]
    epochs = int(smoke["dense_epochs"]) if smoke_test else int(dt["epochs"])
    batch_limit = int(smoke["dense_batch_limit"]) if smoke_test else None
    batch_size = int(dt["batch_size"])
    result = _train_loop(
        model,
        train_dataset,
        train_indices,
        arch,
        device,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=float(dt["learning_rate"]),
        weight_decay=float(dt["weight_decay"]),
        warmup_steps=int(dt["warmup_steps"]),
        label_smoothing=float(dt.get("label_smoothing", 0.1)),
        num_workers=0 if smoke_test else int(dt.get("num_workers", 2)),
        pin_memory=bool(dt.get("pin_memory", True)),
        batch_limit=batch_limit,
        resume_ckpt_path=resume_ckpt_path,
    )
    assert result is not None
    return result


def recover_pruned_cifar100(
    problem,
    pruned_model: nn.Module,
    teacher_model: nn.Module,
    train_dataset: Dataset,
    train_indices: list[int],
    arch: str,
    device: torch.device,
    config: dict[str, Any],
    *,
    seed: int,
    resume_ckpt_path: Path | None = None,
    smoke_test: bool = False,
    deadline: float | None = None,
) -> dict[str, Any] | None:
    """Recalibrate BN and run identical recovery + distillation schedule on pruned student."""
    rec = config["recovery"]
    smoke = config["smoke"]
    epochs = int(smoke["recovery_epochs"]) if smoke_test else int(rec["epochs"])
    batch_limit = int(smoke["recovery_batch_limit"]) if smoke_test else None
    batch_size = int(rec["batch_size"])

    problem.recalibrate_batchnorm(pruned_model, batches=min(4, len(problem.calibration_batches)))
    return _train_loop(
        pruned_model,
        train_dataset,
        train_indices,
        arch,
        device,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=float(rec["learning_rate"]),
        weight_decay=float(rec["weight_decay"]),
        warmup_steps=int(rec["warmup_steps"]),
        label_smoothing=float(rec.get("label_smoothing", 0.0)),
        num_workers=0 if smoke_test else int(rec.get("num_workers", 2)),
        pin_memory=bool(rec.get("pin_memory", True)),
        batch_limit=batch_limit,
        teacher=teacher_model,
        distillation=rec.get("distillation"),
        resume_ckpt_path=resume_ckpt_path,
        deadline=deadline,
    )
