"""Put newly reproduced cohorts in the same directory layout as the paper's archive."""

import argparse
from pathlib import Path
from shutil import copy2


def copy_tree(source, destination, suffixes):
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.suffix in suffixes:
            target = destination / path.relative_to(source)
            if target.exists() and target.read_bytes() != path.read_bytes():
                raise ValueError(f"Conflicting file: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, target)


def collect(source, destination):
    manifests = destination / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    for cohort in ("stage1", "l1"):
        folder = source / cohort
        if (folder / "settings.json").is_file():
            copy2(folder / "settings.json", manifests / f"{cohort}.json")
            copy_tree(folder / "logs", destination / "logs", {".json", ".csv"})
    copy_tree(source / "stage1" / "final", destination / "final", {".json"})
    copy_tree(source / "extended", destination / "extended", {".json"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.runs, args.output)
