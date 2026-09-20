"""Run the paper's fixed BREC cohorts, with pair-level resume and sharding."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from experiments.neural.run_canonical_fourier import MODELS, R3_PAIRS
from experiments.neural.run_untrained_lower import allowed_pairs


def commands(args):
    seeds = args.seeds or (list(range(100, 1001, 100)) if args.stage == "lower" else [100])
    for model in args.models:
        depths = ((1, 2) if model == "jointilg3" else (0, 1, 2)) if args.stage == "lower" else (3,)
        for depth in depths:
            allowed = allowed_pairs(model, depth) if depth < 3 else R3_PAIRS
            pairs = list(allowed) if args.pairs is None else sorted(set(args.pairs) & set(allowed))
            if not pairs:
                continue
            for seed in seeds:
                output = args.out / model / f"r{depth}" / f"seed{seed}"
                common = [
                    "--model",
                    model,
                    "--seed",
                    str(seed),
                    "--data",
                    str(args.data),
                    "--out",
                    str(output),
                    "--device",
                    args.device,
                    "--hard-device-gb",
                    str(args.hard_device_gb or (30 if depth < 3 else 80)),
                    "--cpu-plan-gb",
                    str(args.cpu_plan_gb or (8 if depth < 3 else 64)),
                    "--pairs",
                    *map(str, pairs),
                ]
                if depth < 3:
                    yield [
                        sys.executable,
                        "-m",
                        "experiments.neural.run_untrained_lower",
                        "--depth",
                        str(depth),
                        *common,
                    ]
                else:
                    options = (
                        [
                            "--row-chunk-size",
                            "262144",
                            "--evaluation-row-chunk-size",
                            "262144",
                            "--evaluation-channel-chunk-size",
                            "1",
                            "--evaluation-atomic-first-layer",
                            "--evaluation-cache-joint-operands",
                        ]
                        if model == "jointilg3"
                        else [
                            "--row-chunk-size",
                            "524288",
                            "--evaluation-row-chunk-size",
                            "1048576",
                            "--evaluation-channel-chunk-size",
                            "4" if model == "ppgnpp" else "1",
                        ]
                    )
                    yield [
                        sys.executable,
                        "-m",
                        "experiments.neural.run_canonical_fourier",
                        "--untrained",
                        "--artifact",
                        str(args.artifact),
                        "--cache",
                        str(args.cache / model),
                        *(
                            ["--allow-estimate-over-budget"]
                            if args.device.split(":", 1)[0] == "cuda"
                            else []
                        ),
                        *options,
                        *common,
                    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("lower", "r3"), required=True)
    p.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--pairs", type=int, nargs="+")
    p.add_argument("--data", type=Path, default=Path(".cache/brec/brec_v3.npy"))
    p.add_argument("--artifact", type=Path, default=Path(".cache/brec/brec_nonGNN.npy"))
    p.add_argument("--out", type=Path, default=Path("runs/brec"))
    p.add_argument("--cache", type=Path, default=Path(".cache/brec-fourier"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--hard-device-gb", type=float)
    p.add_argument("--cpu-plan-gb", type=float)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.pairs and (
        len(set(args.pairs)) != len(args.pairs) or any(not 0 <= pair < 400 for pair in args.pairs)
    ):
        p.error("pairs must be unique indices in 0..399")
    for command in commands(args):
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
