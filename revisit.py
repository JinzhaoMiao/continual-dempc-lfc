"""Reoptimize a return to A from a common state and causal observation history."""

import argparse
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.linalg import block_diag, expm
from scipy.integrate import simpson
from five_area_lfc.experiment import read, scenario, RegionalController
from five_area_lfc.lfc_model import continuous_matrices
from five_area_lfc.plant_checks import physical_margins
from five_area_lfc.revisit_dynamics import Flow, PulseSchedule, PulsePlant, read_prefix, revisit_predictor_settings, seed_model
from five_area_lfc.simulation import rates

INPUT_CAP = np.tile([0.2, 0.25], 5)


def simulate_branch(rep, protocol, ctl, name, method, memory, dest, seconds, predictor_settings, initial_state):
    job = (name, method, memory)
    schedule = PulseSchedule(protocol, name)
    plant = PulsePlant(rep, schedule)
    x = initial_state.copy()
    states, forecasts, residuals, actions, costs = [x], [], [], [], []
    first_history = np.array([node.predictor.history for node in ctl.nodes])
    peak_x, peak_u = abs(x), np.zeros(10)
    max_gap, max_ratio = -np.inf, 0.0
    failure = None
    steps = round(seconds / rep.h)
    for k in range(steps):
        forecasts.append([node.predictor.forecast(ctl.n) for node in ctl.nodes])
        held, decision = ctl.solve(x)
        alpha = held - rep.k @ x
        dense = plant.interval(k, x, alpha)
        cost_rate = sum(rates(dense, rep.areas, rep.weights).values())
        costs.append(float(simpson(cost_rate, dx=rep.dt)))
        actions.append(alpha)
        x = dense[-1].copy()
        states.append(x)
        residuals.append([r["composite_residual"] for r in ctl.observe(x)])
        peak_x = np.maximum(peak_x, abs(dense).max(axis=0))
        peak_u = np.maximum(peak_u, abs(dense @ rep.k.T + alpha).max(axis=0))
        max_gap = max(max_gap, max(r["first_quadratic_gap"] for r in decision["regions"]))
        max_ratio = max(max_ratio, max(r["first_box_ratio"] for r in decision["regions"]))
        margins = physical_margins(peak_x[None], rep.spec, rep.areas)
        if (
            min(margins.values()) < -1e-6
            or max(peak_u - INPUT_CAP) > 1e-9
            or max_gap > 1e-7
            or max_ratio > 1 + 1e-9
        ):
            failure = dict(
                relative_interval_start_s=k * rep.h,
                checked_through_s=(k + 1) * rep.h,
                grid_margins=margins,
            )
            break
    drift = (
        abs(rep.ac) @ peak_x
        + abs(rep.b) @ np.max(np.abs(actions), axis=0)
        + abs(rep.f) @ np.full(5, 0.148)
    )
    variation = rep.dt * (expm(abs(rep.ac) * rep.dt) @ drift)
    margins = physical_margins((peak_x + variation)[None], rep.spec, rep.areas)
    input_margin = float(np.min(INPUT_CAP - peak_u - abs(rep.k) @ variation))
    eligible = failure is None and min(margins.values()) >= 0 and input_margin >= -1e-9
    early = round(protocol["early_window_s"] / rep.h)
    row = dict(
        job=list(job),
        protocol=protocol,
        economic_weights=asdict(rep.weights),
        predictor_settings=predictor_settings,
        steps=len(actions),
        eligible=bool(eligible),
        failure=failure,
        requested_duration_s=seconds,
        measured_cost=sum(costs) if eligible else None,
        revisit_cost=sum(costs) if eligible and seconds == protocol["duration_s"] else None,
        early_cost=sum(costs[:early]) if eligible and len(costs) >= early else None,
        input_margin=input_margin,
        intersample_margins=margins,
        max_true_gap=float(max_gap),
        max_box_ratio=float(max_ratio),
        initial_state=states[0].tolist(),
        initial_history=first_history.tolist(),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        np.savez_compressed(
            stage / "trace.npz",
            state=states,
            correction=actions,
            cost=costs,
            observed_residual=residuals,
            forecast=forecasts,
        )
        (stage / "result.json").write_text(
            json.dumps(row, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.rename(dest)
    print(name, method, memory, row["steps"], row["measured_cost"], flush=True)
    return 0 if eligible else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schedule", choices=("regular", "order_1", "order_2", "order_3"), required=True
    )
    parser.add_argument("--rule", choices=("correlation", "norm"), required=True)
    parser.add_argument("--memory", choices=("both", "only_B"), required=True)
    parser.add_argument("--seconds", type=float, default=420)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, help="Common state and history generated by five_area_lfc.revisit_prefix")
    args = parser.parse_args()
    if (
        not math.isfinite(args.seconds)
        or not 0.5 <= args.seconds <= 420
        or not (2 * args.seconds).is_integer()
    ):
        parser.error("--seconds must be a multiple of 0.5 between 0.5 and 420")
    if args.output.exists():
        parser.error("output already exists; choose a new directory")
    spec, cfg, areas, ties, weights = scenario("A")
    x0, prefix = read_prefix(args.prefix)
    method = "proposed" if args.rule == "correlation" else "norm"
    rule = "full" if method == "proposed" else "magnitude"
    ctl = RegionalController(method, cfg, areas, weights, x0)
    for i, node in enumerate(ctl.nodes):
        seed_model(node, prefix[:, i], 840, args.memory)
    a, b, f = continuous_matrices(areas, ties)
    k = block_diag(*(node.k for node in ctl.nodes))
    h, dt = cfg["experiment"]["sample_seconds"], cfg["experiment"]["integration_seconds"]
    rep = SimpleNamespace(
        h=h,
        dt=dt,
        stride=round(h / dt),
        k=k,
        ac=a + b @ k,
        b=b,
        f=f,
        areas=areas,
        weights=weights,
        spec=spec,
        flow=Flow(a + b @ k, b, h, dt),
    )
    return simulate_branch(
        rep,
        read("revisit_schedule.json"),
        ctl,
        args.schedule,
        rule,
        args.memory,
        args.output.resolve(),
        args.seconds,
        revisit_predictor_settings(cfg, [node.scale for node in ctl.nodes], prefix),
        x0,
    )


if __name__ == "__main__":
    raise SystemExit(main())
