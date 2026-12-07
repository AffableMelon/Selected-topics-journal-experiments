import hashlib
import math
import os
from pathlib import Path
import time
from statistics import median

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, Subset, default_collate
from torchvision import transforms

from experiments.imagenet_data import ImageNetIndex, per_class_subset
from src.problems.pruning_search import class_logits


class ImageClassificationProtocol:
    def normalize(self, pixels, arch, *, half=False):
        memory = torch.channels_last if arch == "resnet50" else torch.contiguous_format
        pixels = pixels.to(self.device, dtype=torch.float32, non_blocking=self.cuda,
                           memory_format=memory)
        images = ((pixels / 255.0) - self.mean) / self.std
        return images.half() if half and self.cuda else images

    def proxy_batches(self, arch):
        batches = {}
        size = self.config["batch_size"]
        for name, indices in self.proxy_indices.items():
            chunks = []
            for start in range(0, len(indices), size):
                pixels, labels = default_collate([self.train[i] for i in indices[start:start + size]])
                chunks.append((self.normalize(pixels, arch, half=True),
                               labels.to(self.device, non_blocking=self.cuda)))
            batches[name] = chunks
        return batches

    @torch.no_grad()
    def accuracy(self, model, arch):
        model.eval()
        hits = torch.zeros((), device=self.device, dtype=torch.long)
        count = 0
        with torch.amp.autocast("cuda", enabled=self.cuda):
            for pixels, labels in self.validation_loader:
                scores = class_logits(model(self.normalize(pixels, arch)), self.classes)
                hits += (scores.argmax(1) == labels.to(self.device, non_blocking=self.cuda)).sum()
                count += labels.numel()
        return 100.0 * hits.item() / count

    @torch.no_grad()
    def latency(self, model, images):
        model.eval()
        options = self.config["latency"]
        times = []
        with torch.amp.autocast("cuda", enabled=self.cuda, dtype=torch.float16):
            for _ in range(options["warmup"]):
                model(images)
            self.synchronize()
            for _ in range(options["timed"]):
                start = time.perf_counter()
                model(images)
                self.synchronize()
                times.append((time.perf_counter() - start) * 1000)
        return median(times)

    def synchronize(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def clear_cache(self):
        if self.cuda:
            torch.cuda.empty_cache()

    def reset_peak(self):
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak(self):
        if not self.cuda:
            return {"allocated_mib": None, "reserved_mib": None}
        return {
            "allocated_mib": torch.cuda.max_memory_allocated(self.device) / 2**20,
            "reserved_mib": torch.cuda.max_memory_reserved(self.device) / 2**20,
        }


def stratified_slices(targets, sizes, rng):
    targets = np.asarray(targets)
    classes = np.unique(targets)
    groups = {label: rng.permutation(np.flatnonzero(targets == label)).tolist() for label in classes}
    selections = []
    for size in sizes:
        order = rng.permutation(classes)
        labels = np.resize(order, size)
        selected = []
        for label in labels:
            if not groups[label]:
                raise ValueError("The dataset has too few images for the stratified proxy")
            selected.append(groups[label].pop())
        selections.append(selected)
    return selections


def evaluation_transform(size):
    return transforms.Compose([
        transforms.Resize(round(size / 0.875), transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.PILToTensor(),
    ])


class ImageList(Dataset):
    """Decode (relative path, label) pairs stored under one folder."""

    def __init__(self, base, samples, transform):
        self.base = str(base)
        self.samples = samples
        self.targets = [label for _, label in samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        relative, label = self.samples[index]
        with Image.open(os.path.join(self.base, relative)) as image:
            return self.transform(image.convert("RGB")), label


def warmup_cosine(optimizer, steps, warmup):
    warmup = min(int(warmup), max(0, steps - 1))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class ImageNetProtocol(ImageClassificationProtocol):
    """ILSVRC-2012 protocol with train-split proxies and the official 50,000-image validation split.

    Search scores masks on train images only. Recovery distils the unpruned checkpoint into the
    physically pruned student on a stratified train subset that excludes the proxy images.
    Top-1 is scored on the validation split with all 1,000 logits after recovery.
    """

    def __init__(self, root, config):
        size = config["input_size"]
        self.config = config
        self.root = Path(root)
        self.device = torch.device(config["device"])
        self.cuda = self.device.type == "cuda"
        self.index = ImageNetIndex.cached(root, config["num_classes"], config["validation_images"],
                                          os.environ.get("IMAGENET_INDEX_CACHE"))
        evaluation = evaluation_transform(size)
        self.train = ImageList(self.index.base, self.index.train, evaluation)
        validation = ImageList(self.index.base, self.index.validation, evaluation)
        self.train_size = len(self.train)
        self.full_validation_size = len(validation)
        self.classes = torch.arange(config["num_classes"], device=self.device)
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=self.device)[None, :, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225), device=self.device)[None, :, None, None]
        rng = np.random.default_rng(config["split_seed"])
        targets = np.asarray(self.train.targets)
        calibration, search = stratified_slices(
            targets, (config["calibration_images"], config["search_images"]), rng,
        )
        self.proxy_indices = {"calibration": calibration, "search": search}
        self.augment = transforms.Compose([
            transforms.RandomResizedCrop(size, scale=tuple(config["recovery"]["crop_scale"]),
                                         interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(),
            transforms.PILToTensor(),
        ])
        self.recovery_indices = {}
        for offset, tier in enumerate(("recovery", "final_recovery"), start=1):
            if tier in config:
                tier_rng = np.random.default_rng([config["split_seed"], offset])
                self.recovery_indices[tier] = per_class_subset(
                    targets, config[tier].get("images_per_class"), tier_rng, [*calibration, *search],
                )
        self.loaders = {}
        sample_limit = config.get("validation_sample_limit")
        if sample_limit:
            indices, = stratified_slices(validation.targets, (sample_limit,), rng)
            validation = Subset(validation, indices)
        self.validation = validation
        self.validation_loader = DataLoader(validation, **self._loader_options(persistent=True))

    def _loader_options(self, persistent):
        recovery = self.config["recovery"]
        options = dict(batch_size=self.config["batch_size"], num_workers=recovery["num_workers"],
                       pin_memory=recovery["pin_memory"] and self.cuda)
        if options["num_workers"]:
            options.update(persistent_workers=persistent, prefetch_factor=2)
        return options

    def recovery_loader(self, tier):
        if tier not in self.loaders:
            indices = self.recovery_indices[tier]
            dataset = ImageList(self.index.base, [self.index.train[i] for i in indices], self.augment)
            limit = self.config[tier].get("batch_limit")
            size = len(dataset) if not limit else min(limit * self.config["batch_size"], len(dataset))
            generator = torch.Generator()
            sampler = RandomSampler(dataset, num_samples=int(size), generator=generator)
            loader = DataLoader(dataset, sampler=sampler,
                                **self._loader_options(persistent=tier == "recovery"))
            self.loaders[tier] = loader, generator
        return self.loaders[tier]

    def identity(self):
        proxy = {name: [self.index.train[i][0] for i in indices]
                 for name, indices in self.proxy_indices.items()}
        solution = None
        if self.index.solution is not None:
            with open(self.index.solution, "rb") as stream:
                solution = hashlib.file_digest(stream, "sha256").hexdigest()
        return {
            "name": "imagenet1k", "layout": self.index.layout,
            "sha256": {
                "train_list": self.index.digest(self.index.train),
                "validation_list": self.index.digest(self.index.validation),
                "proxy_content": self.index.content_digest([*proxy["calibration"], *proxy["search"]]),
                "validation_solution": solution,
            },
            "train_images": self.train_size, "official_validation_images": self.full_validation_size,
            "validation_images_scored": len(self.validation),
            # The headline tier is left out so its budget can change without repeating the search.
            "recovery_images": {"recovery": len(self.recovery_indices["recovery"])},
            "proxy_paths": proxy,
        }

    def fine_tune(self, model, arch, seed, teacher=None):
        """Matched short recovery used to compare methods and ablations."""
        return self._train(model, arch, seed, "recovery", teacher)

    def fine_tune_resumable(self, model, arch, seed, teacher, state_path, deadline):
        """Longer headline recovery. Returns None when the time slice ends between epochs."""
        return self._train(model, arch, seed, "final_recovery", teacher, Path(state_path), deadline)

    def _train(self, model, arch, seed, tier, teacher, state_path=None, deadline=None):
        settings = self.config[tier]
        loader, generator = self.recovery_loader(tier)
        distill = settings.get("distillation")
        if distill and teacher is None:
            raise ValueError("Distillation requires the unpruned teacher")
        epochs = settings["epochs"]
        steps = epochs * len(loader)
        torch.manual_seed(seed)
        model.requires_grad_(True).train()
        if teacher is not None:
            teacher.eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                      weight_decay=settings["weight_decay"], foreach=False)
        scheduler = warmup_cosine(optimizer, steps, settings.get("warmup_steps", 0))
        scaler = torch.amp.GradScaler("cuda", enabled=self.cuda, init_scale=1024.0)
        first_epoch, updates, seconds = 0, 0, 0.0
        if state_path is not None and state_path.is_file():
            state = torch.load(state_path, map_location=self.device, weights_only=False)
            if (state["seed"], state["steps"], state.get("settings")) != (seed, steps, settings):
                print(f"Ignoring {state_path.name}: it was saved with other recovery settings", flush=True)
                state = None
        else:
            state = None
        if state is not None:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            first_epoch, updates, seconds = state["epoch"], state["updates"], state["seconds"]
            print(f"Resuming headline recovery at epoch {first_epoch + 1}/{epochs}", flush=True)
        microbatch = settings["microbatch_size"]
        for epoch in range(first_epoch, epochs):
            # Stop between epochs when the next one would not finish inside the time slice.
            typical = seconds / epoch if epoch else 0.0
            if deadline is not None and time.monotonic() + typical >= deadline:
                return None
            generator.manual_seed(seed * 1009 + epoch)
            self.synchronize()
            started = time.perf_counter()
            scale = scaler.get_scale()
            for pixels, labels in loader:
                optimizer.zero_grad(set_to_none=True)
                for images, targets in zip(pixels.split(microbatch), labels.split(microbatch)):
                    inputs = self.normalize(images, arch)
                    targets = targets.to(self.device, non_blocking=self.cuda)
                    with torch.amp.autocast("cuda", enabled=self.cuda, dtype=torch.float16):
                        logits = class_logits(model(inputs), self.classes)
                        loss = F.cross_entropy(logits, targets, reduction="sum")
                        if distill:
                            with torch.no_grad():
                                soft = class_logits(teacher(inputs), self.classes)
                            temperature = distill["temperature"]
                            kd = F.kl_div(F.log_softmax(logits / temperature, dim=1),
                                          F.log_softmax(soft / temperature, dim=1),
                                          log_target=True, reduction="sum")
                            loss = ((1 - distill["alpha"]) * loss
                                    + distill["alpha"] * temperature**2 * kd)
                        loss = loss / len(labels)
                    scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                next_scale = scaler.get_scale()
                if next_scale >= scale:
                    scheduler.step()
                    updates += 1
                scale = next_scale
            self.synchronize()
            seconds += time.perf_counter() - started
            if state_path is not None:
                temporary = state_path.with_name(state_path.name + ".tmp")
                torch.save({"seed": seed, "steps": steps, "settings": settings,
                            "epoch": epoch + 1, "updates": updates,
                            "seconds": seconds, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict()}, temporary)
                os.replace(temporary, state_path)
                print(f"Headline recovery epoch {epoch + 1}/{epochs} saved ({seconds / 60:.1f} min)",
                      flush=True)
        optimizer.zero_grad(set_to_none=True)
        if not updates:
            raise FloatingPointError("All recovery optimizer updates overflowed")
        return {
            "seconds": seconds, "optimizer_steps": steps, "optimizer_updates": updates,
            "images_per_epoch": len(loader.sampler), "epochs": epochs,
            "distillation": distill, "resumed_from_epoch": first_epoch,
        }


def protocol_class(config):
    if config.get("dataset") != "imagenet1k":
        raise ValueError("The paper protocol requires ImageNet-1k.")
    return ImageNetProtocol
