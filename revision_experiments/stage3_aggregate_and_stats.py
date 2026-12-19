"""Stage 3: Verify all Stage 0/1/2 SHA-256 manifests, aggregate 15-seed stats, and export tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revision_experiments.analyze_results import analyze_all, load_stage2_records
from revision_experiments.manifest_utils import (
    collect_environment_info,
    revision_implementation_digest,
    verify_stage_manifest,
    write_stage_manifest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage0-dir", type=Path, required=True, help="Verified Stage 0 directory.")
    parser.add_argument(
        "--stage1-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more verified Stage 1 directories.",
    )
    parser.add_argument(
        "--stage2-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more verified Stage 2 directories.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/revision/stage3"))
    parser.add_argument(
        "--expected-seeds",
        type=int,
        default=None,
        help="If set (e.g. 15), fail unless every present (cell, method) has this many seeds.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    stage0_dir = args.stage0_dir.resolve()
    verify_stage_manifest(stage0_dir, "stage0_manifest.sha256")
    for s1_dir in args.stage1_dirs:
        verify_stage_manifest(s1_dir.resolve(), "stage1_manifest.sha256")

    records = load_stage2_records(args.stage2_dirs, verify_manifests=True)
    if not records:
        raise RuntimeError("No verified Stage 2 records found")

    output_dir = args.output_dir.resolve()
    report = analyze_all(records, output_dir, expected_seeds=args.expected_seeds)

    meta = {
        "stage": "stage3_aggregate_and_stats",
        "total_records": report["total_records"],
        "exp_a_cells": report["exp_a_cells"],
        "exp_b_cells": report["exp_b_cells"],
        "stage0_dir": str(stage0_dir),
        "stage1_dirs": [str(p.resolve()) for p in args.stage1_dirs],
        "stage2_dirs": [str(p.resolve()) for p in args.stage2_dirs],
        "implementation_sha256": revision_implementation_digest(),
        "environment": collect_environment_info(),
    }
    manifest_path = write_stage_manifest(
        output_dir,
        "stage3_manifest.sha256",
        meta_name="stage3_meta.json",
        metadata=meta,
    )
    print(f"[Stage 3] Aggregated {report['total_records']} records. Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
