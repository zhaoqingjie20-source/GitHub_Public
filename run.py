"""Reproduce area contrasts, statistical analyses and figures from this directory."""

import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def script(name, *args):
    print(f"Running {name}", flush=True)
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "code" / f"{name}.py"), *args],
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Refit both model classes on the supplied nested spatial folds.",
    )
    parser.add_argument(
        "--jobs", type=int, default=4, help="Worker processes used when refitting."
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Draw the available figures after the analysis.",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Draw the figures directly from source tables.",
    )
    args = parser.parse_args()
    if args.figures_only and args.refit:
        parser.error("Refitting requires the analysis step.")
    if args.jobs < 1:
        parser.error("At least one worker is needed.")
    os.environ["PYTHONUTF8"] = "1"
    aggregate_only = not (ROOT / "data/pairs.parquet").is_file()
    if aggregate_only and args.refit:
        parser.error("Refitting requires the analytical inputs listed in data/README.md.")
    if aggregate_only:
        print("Aggregate tables only. Figures 1 and 3 require additional inputs.", flush=True)
    if not args.figures_only:
        script("aggregate")
    if not args.figures_only and not aggregate_only:
        cohorts = ["carbon", "gpp", "gedi", "joint"]
        script("build")
        script("stats", *cohorts)
        script("extra")
        script("windows")
        if args.refit:
            script("predict", str(args.jobs), *cohorts)
        script("score", *(["--refit"] if args.refit else []), *cohorts)
        for name in [
            "split",
            "pa_balance",
            "pair_calibration",
            "sensitivity",
            "trajectories",
            "no_loss",
            "tables",
        ]:
            script(name)
    if args.figures or args.figures_only:
        for name in ["figure_1_to_2", "figure_3_to_5", "SFig1", "SFig2"]:
            script(name)
    print("Completed successfully.")


if __name__ == "__main__":
    main()
