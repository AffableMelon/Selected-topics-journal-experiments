"""Merge the original recorded runs into one portable, provenance-preserving directory."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def write_member(bundle, name, output, destination=None):
    path = output / (destination or name)
    data = bundle.read(name)
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Conflicting artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def merge(original, search, l1, extended, output):
    inputs = {"stage1": original, "main_search": search, "l1": l1, "extended": extended}
    for role, path in inputs.items():
        with ZipFile(path) as bundle:
            corrupt = bundle.testzip()
            if corrupt:
                raise ValueError(f"{path}: corrupt member {corrupt}")
            for name in bundle.namelist():
                parts = Path(name).parts
                if not parts or parts[0] == "/" or ".." in parts or name.endswith("/"):
                    continue
                if role == "stage1":
                    relative = parts[1:]
                    if name == "results/settings.json":
                        write_member(bundle, name, output, "manifests/stage1.json")
                    elif (len(relative) == 4 and relative[0] == "logs"
                          and relative[2].startswith("V") and Path(name).suffix in {".json", ".csv"}):
                        write_member(bundle, name, output, Path(*relative))
                    elif (len(relative) == 3 and relative[0] == "final"
                          and relative[2] == "guided_pbil_ls.json"):
                        write_member(bundle, name, output, Path(*relative))
                elif role in {"main_search", "l1"}:
                    if len(parts) == 1 and name.startswith("settings.") and name.endswith(".json"):
                        write_member(bundle, name, output, f"manifests/{role}.{name}")
                    elif len(parts) == 4 and parts[0] == "logs" and Path(name).suffix in {".json", ".csv"}:
                        write_member(bundle, name, output)
                elif len(parts) == 3 and parts[1] in {"resnet50", "deit_small"} and name.endswith(".json"):
                    write_member(bundle, name, output, Path("extended", *parts[1:]))
    provenance = {}
    for role, path in inputs.items():
        with path.open("rb") as stream:
            provenance[role] = {"archive": path.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    (output / "source_archives.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("original", "search", "l1", "extended", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    merge(**vars(parser.parse_args()))
