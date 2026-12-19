"""SHA-256 manifest generation, verification, atomic I/O, and environment provenance."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "cifar100_benchmark.json"


def load_config(path: Path | None = None) -> dict[str, Any]:
    target = path or DEFAULT_CONFIG_PATH
    return json.loads(Path(target).read_text())


def parse_seeds(text: str) -> list[int]:
    """Parse '1-15', '7', or '1,2,5-9' into a sorted list of unique seeds."""
    seeds: set[int] = set()
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        low, sep, high = part.partition("-")
        if sep:
            seeds.update(range(int(low), int(high) + 1))
        else:
            seeds.add(int(low))
    return sorted(seeds)


def atomic_write_text(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any, *, indent: int | None = None) -> None:
    text = json.dumps(payload, indent=indent, allow_nan=False, sort_keys=False) + "\n"
    atomic_write_text(path, text)


def atomic_save_torch(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_environment_info(device: torch.device | str | None = None) -> dict[str, Any]:
    import scipy
    import torchvision

    try:
        import timm

        timm_version = timm.__version__
    except ImportError:
        timm_version = None

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm_version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if device is not None:
        dev = torch.device(device)
        info["device"] = str(dev)
        if dev.type == "cuda" and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(dev)
            info["gpu_name"] = props.name
            info["gpu_total_mib"] = round(props.total_memory / (2**20), 2)
    return info


def revision_implementation_digest() -> str:
    pkg_dir = Path(__file__).resolve().parent
    root_dir = pkg_dir.parent
    paths = sorted(pkg_dir.glob("*.py"))
    paths.extend(sorted((root_dir / "src" / "eda").glob("*.py")))
    paths.extend(sorted((root_dir / "src" / "problems").glob("pruning*.py")))
    hasher = hashlib.sha256()
    for p in paths:
        if p.is_file():
            hasher.update(p.name.encode("utf-8"))
            hasher.update(sha256_file(p).encode("utf-8"))
    return hasher.hexdigest()


def write_stage_manifest(
    output_dir: Path,
    manifest_name: str,
    *,
    meta_name: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    exclude_names: Iterable[str] = (),
) -> Path:
    """Write stage metadata JSON (if provided) and SHA-256 manifest covering all output files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if meta_name and metadata is not None:
        atomic_write_json(output_dir / meta_name, dict(metadata), indent=2)

    excluded = {manifest_name, *exclude_names}
    lines: list[str] = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(output_dir).as_posix()
        if path.name in excluded or rel in excluded or path.name.endswith(".tmp") or path.name.startswith("."):
            continue
        if "_ckpt" in path.parts:
            continue
        lines.append(f"{sha256_file(path)}  {rel}")

    manifest_path = output_dir / manifest_name
    atomic_write_text(manifest_path, "\n".join(lines) + ("\n" if lines else ""))
    return manifest_path


def parse_manifest(manifest_path: Path) -> dict[str, str]:
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing required manifest: {manifest_path}")
    entries: dict[str, str] = {}
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed manifest line {line_no} in {manifest_path}: {raw!r}")
        digest, rel = parts
        entries[rel] = digest
    return entries


def verify_stage_manifest(directory: Path, manifest_name: str) -> dict[str, str]:
    """Verify every file listed in manifest_name inside directory matches its recorded SHA-256."""
    directory = Path(directory)
    manifest_path = directory / manifest_name
    entries = parse_manifest(manifest_path)
    if not entries:
        raise ValueError(f"Empty manifest: {manifest_path}")
    for rel, expected in entries.items():
        target = directory / rel
        if not target.is_file():
            raise FileNotFoundError(f"Manifest {manifest_path} references missing file: {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {target} (expected {expected}, got {actual})"
            )
    return entries


def cell_name(arch: str, target_reduction: float) -> str:
    return f"{arch}_{round(100 * target_reduction)}"


def pin_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
