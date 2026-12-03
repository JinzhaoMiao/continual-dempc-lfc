"""Generate the common return-to-A state and local residual histories from time zero."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from .experiment import read
from .simulation import run


def generate(output):
    if output.suffix != ".npz" or output.exists():
        raise ValueError("Choose a new .npz file for the revisit prefix")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "run"
        branch = read("revisit_schedule.json")["branch_s"]
        result = run("proposed", "ABA-prefix", branch, folder)
        if not result["metrics"]["complete"]:
            raise RuntimeError(f"Prefix stopped before {branch} s: {result['metrics']['failure']}")
        with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
            state = trajectory["state"][-1]
        history = np.array([[obs["composite_residual"] for obs in step["observation"]]
                            for step in result["samples"]])
        staged = Path(temp) / "prefix.npz"
        np.savez_compressed(staged, initial_state=state, prefix=history)
        # Publish only the complete archive, without overwriting a concurrent run.
        if os.name == "nt":
            staged.rename(output)
        else:
            os.link(staged, output)
    print(f"Saved common state at {branch} s and {len(history)} residual samples: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    generate(parser.parse_args().output)
