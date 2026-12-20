#!/usr/bin/env python3
"""One-command exporter for all five MeshLockKit Core ML model bundles.

Downloads Meta's stock DINOv2-Small Reg4 backbone (Apache-2.0) and NVIDIA's pinned
FoundationPose ONNX release (NOML, SHA-256 verified), converts both to Core ML
(iOS 17+ MLProgram, FP16), and writes the packages into ``--out-dir``:

  * DINOv2Small.mlpackage
  * FoundationPoseRefine.mlpackage
  * FoundationPoseRefine_B16.mlpackage
  * FoundationPoseScoreFeature.mlpackage
  * FoundationPoseScoreCross.mlpackage
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FOUNDATIONPOSE_SCRIPT = HERE / "export_foundationpose_onnx.py"
DINOV2_SCRIPT = HERE / "export_dinov2_coreml.py"

NOTICE = "Licensed by NVIDIA Corporation under the NVIDIA Open Model License"
NOML_URL = (
    "https://www.nvidia.com/en-us/agreements/enterprise-software/"
    "nvidia-open-model-license/"
)
FOUNDATIONPOSE_OUTPUTS = [
    "FoundationPoseRefine.mlpackage",
    "FoundationPoseRefine_B16.mlpackage",
    "FoundationPoseScoreFeature.mlpackage",
    "FoundationPoseScoreCross.mlpackage",
]
DINOV2_OUTPUT = "DINOv2Small.mlpackage"


def build_commands(args: argparse.Namespace) -> list[tuple[str, list[str], list[str]]]:
    """Return (label, command, expected output package names) tuples."""
    commands = []
    if not args.skip_foundationpose:
        cmd = [
            sys.executable,
            str(FOUNDATIONPOSE_SCRIPT),
            "--download",
            "--onnx-dir",
            str(args.onnx_dir),
            "--out-dir",
            str(args.out_dir),
            "--write-notice",
        ]
        if args.skip_b16:
            cmd.append("--skip-b16")
        outputs = [name for name in FOUNDATIONPOSE_OUTPUTS if not (args.skip_b16 and "_B16" in name)]
        commands.append(("FoundationPose", cmd, outputs))
    if not args.skip_dinov2:
        cmd = [
            sys.executable,
            str(DINOV2_SCRIPT),
            "--out-dir",
            str(args.out_dir),
            "--out-name",
            DINOV2_OUTPUT,
        ]
        commands.append(("DINOv2", cmd, [DINOV2_OUTPUT]))
    return commands


def print_summary(outputs: list[str], out_dir: Path, dry_run: bool) -> None:
    print()
    print("Expected Core ML bundles in", out_dir)
    for name in outputs:
        path = out_dir / name
        if dry_run:
            print(f"  - {name}")
        elif path.exists():
            print(f"  [ok] {name}")
        else:
            print(f"  [missing] {name}")
    print()
    if any(name.startswith("FoundationPose") for name in outputs):
        print(f"FoundationPose NOML section 3.1 notice: {NOTICE}")
        print(f"License: {NOML_URL}")
        print(
            "Redistributions must bundle a copy of the NVIDIA Open Model License and the "
            "generated NOTICE.txt alongside the FoundationPose packages."
        )
    if DINOV2_OUTPUT in outputs:
        print(
            "DINOv2Small.mlpackage is converted from Meta DINOv2-Small Reg4 "
            "(dinov2_vits14_reg, Apache-2.0)."
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("CoreML"),
        help="Destination directory for all .mlpackage bundles (default: ./CoreML)",
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=Path("onnx-cache"),
        help="Cache directory for pinned FoundationPose ONNX files (default: ./onnx-cache)",
    )
    parser.add_argument("--skip-dinov2", action="store_true", help="Skip DINOv2Small export")
    parser.add_argument(
        "--skip-foundationpose",
        action="store_true",
        help="Skip all FoundationPose exports",
    )
    parser.add_argument(
        "--skip-b16",
        action="store_true",
        help="Skip FoundationPoseRefine_B16.mlpackage",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands and expected bundles without downloading or exporting",
    )
    args = parser.parse_args(argv)

    commands = build_commands(args)
    if not commands:
        print("Nothing to export: both DINOv2 and FoundationPose were skipped.")
        return 0

    all_outputs = [name for _, _, outputs in commands for name in outputs]
    if args.dry_run:
        print("Dry run: no downloads or conversions will be performed.")
        for label, cmd, outputs in commands:
            print(f"\n[{label}] {shlex.join(cmd)}")
            for name in outputs:
                print(f"  -> {args.out_dir / name}")
        print_summary(all_outputs, args.out_dir, dry_run=True)
        return 0

    for label, cmd, _ in commands:
        print(f"\n=== {label} ===", flush=True)
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"{label} export failed with exit code {result.returncode}", file=sys.stderr)
            return result.returncode if result.returncode > 0 else 1

    print_summary(all_outputs, args.out_dir, dry_run=False)
    missing = [name for name in all_outputs if not (args.out_dir / name).exists()]
    if missing:
        print("Missing expected bundles: " + ", ".join(missing), file=sys.stderr)
        return 1
    print("\nAll requested Core ML bundles were created successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
