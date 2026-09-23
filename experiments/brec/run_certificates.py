"""Reproduce the exact BREC depth results and pair-354 certificates."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def commands(args):
    base = [sys.executable, "-m"]
    manifest = args.out / "brec_cfi_backbone_manifest.json"
    if args.stage in ("all", "lower"):
        yield [
            *base,
            "experiments.brec.run_exact",
            "--config",
            "configs/brec_exact.toml",
            "--brec-path",
            str(args.data),
            "--output-dir",
            str(args.out / "brec_exact"),
            "--no-fail-on-unresolved",
        ]
    if args.stage in ("all", "r3", "pair354"):
        yield [
            *base,
            "experiments.brec.audit_cfi_backbones",
            "--brec-path",
            str(args.data),
            "--output",
            str(manifest),
        ]
    if args.stage in ("all", "r3"):
        yield [
            *base,
            "experiments.brec.audit_streamed_orbital_depth",
            "--brec-path",
            str(args.data),
            "--indices",
            "320-359",
            "--depth",
            "2",
            "--mode",
            "exact",
            "--max-estimated-working-set-mb",
            str(args.memory_mb),
            "--output-dir",
            str(args.out / "brec_orbital_streamed"),
        ]
        yield [
            *base,
            "experiments.brec.audit_cfi_cycle_wht",
            "--brec-path",
            str(args.data),
            "--manifest",
            str(manifest),
            "--indices",
            "320-353,355-359",
            "--evaluate",
            "--fingerprint-key-mode",
            "compressed",
            "--execution-mode",
            "spawned-rebuild",
            "--max-working-set-mb",
            str(args.memory_mb),
            "--no-require-reference-parity",
            "--output-dir",
            str(args.out / "brec_cfi_cycle_wht"),
        ]
    if args.stage in ("all", "pair354"):
        r5, energy = args.out / "pair354_r5.json", args.out / "pair354_energy.json"
        yield [
            *base,
            "experiments.brec.audit_pair354_r5_cfi_game",
            "--backbone-manifest",
            str(manifest),
            "--output",
            str(r5),
        ]
        yield [*base, "experiments.brec.audit_pair354_r6_history_energy", "--output", str(energy)]
        yield [
            *base,
            "experiments.brec.audit_pair354_r6_macro_separator",
            "--r5-certificate",
            str(r5),
            "--energy-certificate",
            str(energy),
            "--output",
            str(args.out / "pair354_r6.json"),
        ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "lower", "r3", "pair354"), default="all")
    parser.add_argument("--data", type=Path, default=Path(".cache/brec/brec_nonGNN.npy"))
    parser.add_argument("--out", type=Path, default=Path("runs/certificates"))
    parser.add_argument("--memory-mb", type=int, default=4096)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    for command in commands(args):
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
