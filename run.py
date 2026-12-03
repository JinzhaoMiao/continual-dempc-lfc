"""Run the paper experiments or a single five-area closed loop."""

import argparse
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from five_area_lfc.experiment import FULL_RUN_SECONDS, METHODS
from five_area_lfc.simulation import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--paper", action="store_true", help="Run the paper comparisons and save both tables and all five result figures")
    mode.add_argument("--case", choices=("A", "B"), help="Run one closed loop")
    parser.add_argument("--method", choices=METHODS, help="Single-case controller (default: proposed)")
    parser.add_argument(
        "--seconds",
        type=float,
        help="Duration in half-second increments (maximum 1200)",
    )
    parser.add_argument("--output", type=Path, required=True, help="A new directory for this run")
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists():
        parser.error("output already exists; choose a new directory")
    if args.paper:
        if args.method is not None or args.seconds is not None:
            parser.error("--method and --seconds apply only to a single --case")
        from five_area_lfc.paper_run import run_paper

        dest.mkdir(parents=True)
        run_paper(dest)
        return 0
    if args.seconds is None:
        args.seconds = FULL_RUN_SECONDS
    if (
        not math.isfinite(args.seconds)
        or not 0.5 <= args.seconds <= FULL_RUN_SECONDS
        or not (2 * args.seconds).is_integer()
    ):
        parser.error("--seconds must be a multiple of 0.5 between 0.5 and 1200")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "run"
        result = run(args.method or "proposed", args.case, args.seconds, stage)
        stage.rename(dest)
    metrics = result["metrics"]
    if not metrics["complete"]:
        print("Stopped:", metrics.get("first_wind_output_violation", metrics["failure"]))
        print("Diagnostics:", dest)
        return 1
    print(
        f"Completed {args.seconds:g} s. Network cost {metrics['evaluation_cost']:.6f}. Output: {dest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
