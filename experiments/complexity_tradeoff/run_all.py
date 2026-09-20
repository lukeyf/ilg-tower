"""Run exact witnesses, structural resource counts and the local CPU cost study."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", required=True)
    p.add_argument("--ram-bytes", type=int, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/cost"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for module, filename in (
        ("run_feng22_witnesses", "witnesses.json"),
        ("run_census", "census.json"),
        ("benchmark_sts_cost", "sts_cost.json"),
        ("benchmark_adverse_cost", "adverse_cost.json"),
    ):
        command = [
            sys.executable,
            "-m",
            f"experiments.complexity_tradeoff.{module}",
            "--output",
            str(args.out / filename),
        ]
        if module.startswith("benchmark"):
            command += ["--cpu", args.cpu, "--ram-bytes", str(args.ram_bytes)]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
