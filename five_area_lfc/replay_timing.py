"""Measure complete five-area decisions on a controller's own archived trajectory."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from .experiment import BASELINES, FULL_RUN_SECONDS, SCENARIO_KEYS, make_controller, scenario
from .run_results import REPLAY_INPUT_ATOL_PU, check_timing_options, timing_conditions


def legacy_conditions(record, method):
    """Read the effective settings from the original research trajectory format."""
    model, cfg = record["model_setting"], record["configuration"]
    load, plant = model["load"], cfg["parameters"]
    options = {}
    if method == "proposed":
        load_scale = cfg["experiment"]["load_per_area"]
        frequency_scales = load_scale / (np.asarray(plant["damping"]) + 1 / np.asarray(plant["droop"]))
        options = {
            "prediction_steps": cfg["experiment"]["prediction_steps"],
            "innovation_memory": cfg["proposed"]["innovation_memory"],
            "ridge_lambda": cfg["proposed"]["ridge_lambda"],
            "residual_scales": [[f, load_scale, load_scale, load_scale] for f in frequency_scales],
        }
        original = cfg["proposed"]
        for key in ("economic_substeps", "local_first_only"):
            if key in original:
                options[key] = original[key]
        if "distributed_sweeps" in original and "distributed_maxiter" in original:
            options["solver_max_iter"] = original["distributed_sweeps"] * original["distributed_maxiter"]
    elif method in ("liu", "han"):
        horizon = record["offline_design"]["horizon"] if method == "liu" else record["options"]
        options = {key: horizon[key] for key in ("prediction_steps", "control_steps")}
    return {
        "load": {"common_power_base_mw": model["common_power_base_mw"],
                 "period_seconds": load["period_seconds"], "channels": load["channels"]},
        "economic_weights": cfg["economic_weights"],
        "wind_power_gains": plant["wind_power_gain"],
        "options": options,
    }


def check_recorded_conditions(record, method, expected):
    if "case" not in record:
        recorded = legacy_conditions(record, method)
    else:
        recorded = dict(record.get("comparison_conditions", {}))
        options = dict(record.get("options", {}))
        if "control_steps" not in options:
            if method == "liu":
                options["control_steps"] = record["offline_design"]["horizon"]["control_steps"]
            elif method == "han":
                # Earlier release runs used a fixed two-move plan buffer.
                options["control_steps"] = 2
        recorded["options"] = options
    for key in ("load", "economic_weights", "wind_power_gains"):
        if recorded.get(key) != expected[key]:
            raise ValueError(f"Trajectory {key} differs from the replay configuration")
    check_timing_options(recorded["options"], expected["options"], "Trajectory")


def replay(folder, regional=False):
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    method = record["method"]
    case = record.get("case")
    if case is None:
        scene = record["model_setting"]["load"]["scenario_id"]
        case = next((key for key, value in SCENARIO_KEYS.items() if value == scene), None)
    if case not in SCENARIO_KEYS:
        raise ValueError("Expected main scenario A or B")
    if method not in ("proposed", *BASELINES) or not record["metrics"]["complete"]:
        raise ValueError("Expected a complete main-comparison run")
    if regional and method != "proposed":
        raise ValueError("Regional timing requires the proposed controller")
    _, cfg, areas, ties, weights = scenario(case)
    expected = timing_conditions(case, method, cfg, areas)
    check_recorded_conditions(record, method, expected)
    if record["protocol"]["warmup_seconds"] != 0 or record["protocol"]["evaluation_seconds"] != FULL_RUN_SECONDS:
        raise ValueError("Expected a full main-comparison trajectory with zero warmup")
    h, dt = (record["protocol"][key] for key in ("sample_seconds", "integration_seconds"))
    if (h, dt) != (cfg["experiment"]["sample_seconds"], cfg["experiment"]["integration_seconds"]):
        raise ValueError("Archive has a different time grid")
    count = round(FULL_RUN_SECONDS / h)
    stride = round(h / dt)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as archive:
        np.testing.assert_allclose(archive["time"][::stride], np.arange(count + 1) * h, rtol=0, atol=1e-9)
        states = archive["state"][::stride].copy()
        reference = archive["sample_input"]
    if states.shape != (count + 1, 25) or reference.shape != (count, 10):
        raise ValueError("Expected ten archived sampled inputs for every five-area decision")
    if not np.isfinite(states).all() or not np.isfinite(reference).all() or np.any(states[0] != 0):
        raise ValueError("Invalid main-comparison trajectory")
    controller = make_controller(method, cfg, areas, ties, weights)
    elapsed = np.empty(count, dtype=np.int64)
    errors = np.empty(count)
    if regional:
        regional_ns = np.zeros((count, len(controller.nodes)), dtype=np.int64)

        def time_local(operation, area):
            def measured(*args):
                start = perf_counter_ns()
                try:
                    return operation(*args)
                finally:
                    regional_ns[k, area] += perf_counter_ns() - start
            return measured

        for area, node in enumerate(controller.nodes):
            node.observe = time_local(node.observe, area)
            node.solve = time_local(node.solve, area)
    for k, state in enumerate(states[:-1]):
        start = perf_counter_ns()
        if k:
            controller.observe(state)
        action, _ = controller.solve(state)
        elapsed[k] = perf_counter_ns() - start
        if action.shape != (10,) or not np.isfinite(action).all():
            raise ValueError(f"Invalid action at sample {k}")
        errors[k] = np.max(np.abs(action - reference[k]))
        if errors[k] > REPLAY_INPUT_ATOL_PU:
            raise ValueError(f"{case}/{method} sample {k}: input difference {errors[k]:.9g} p.u. "
                             f"exceeds {REPLAY_INPUT_ATOL_PU:g} p.u.")
        if (k + 1) % 600 == 0:
            print(f"{case} {method}: {k + 1}/{count}", flush=True)
    result = dict(case=case, method=method, cycle_ns=elapsed, max_abs_input_error_pu=errors,
                  timing_conditions=json.dumps(expected, allow_nan=False))
    if regional:
        result["regional_ns"] = regional_ns
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Folder with result.json and trajectory.npz")
    parser.add_argument("--output", required=True, type=Path, help="New per-sample .npz file")
    parser.add_argument("--regional", action="store_true", help="Time the local update and decision in each area for Fig. 7")
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("--output must be a new .npz file")
    result = replay(args.run, regional=args.regional)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez_compressed(out, **result)
    ns = result["cycle_ns"]
    print(f"Median {np.median(ns) / 1e6:.3f} ms; max input difference "
          f"{result['max_abs_input_error_pu'].max():.3g} p.u.", flush=True)


if __name__ == "__main__":
    main()
