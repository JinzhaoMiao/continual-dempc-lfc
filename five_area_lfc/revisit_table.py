"""Recompute Table II from the archive or a batch of completed revisits."""

import argparse
import csv
import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np

from .experiment import DATA, PAPER_PREDICTOR_CONFIG
from .routing_controls import make_routing_predictor
from .run_results import revisit_inputs


RULES = ("full", "magnitude")
MEMORIES = ("only_B", "both")
SCHEDULES = ("regular", "order_1", "order_2", "order_3")
COORDINATES = [0, 1, 2, 4]


def fit_prefix(observations, scales, rule, memory, config):
    models = [make_routing_predictor(rule, config, scale) for scale in scales]
    for step, regional_residuals in enumerate(observations):
        # Both variants keep the observed lags and allocation state. Only the
        # B-only fit omits regression updates during the first 420 seconds.
        learn = memory == "both" or step >= 840
        for model, residual in zip(models, regional_residuals):
            model.update(residual, learn=learn)
    return models


def score_revisit(prefix_models, observations, scales, horizon, activation_mass=None):
    models = deepcopy(prefix_models)
    if observations.shape != (840, 5, 5) or not 1 <= horizon <= len(observations):
        raise ValueError("Expected 840 five-area samples and a forecast horizon within the revisit.")
    origins = len(observations) - horizon + 1
    squared_error = 0.0
    for step, regional_residuals in enumerate(observations):
        for area, (model, residual) in enumerate(zip(models, regional_residuals)):
            if activation_mass is not None:
                activation_mass += model.activation()
            if step < origins:
                actual = observations[step : step + horizon, area, :]
                difference = (model.forecast(horizon) - actual)[:, COORDINATES]
                squared_error += np.sum((difference / scales[area, COORDINATES]) ** 2)
            model.update(residual)
    count = origins * 5 * horizon * len(COORDINATES)
    return np.sqrt(squared_error / count)


def check_table(runs=None, report_activation=False):
    if runs is None:
        config = PAPER_PREDICTOR_CONFIG
        design = json.loads((DATA / "design.json").read_text(encoding="utf-8"))
        scales = np.full((5, 5), design["load_scale_pu"])
        scales[:, 0] = design["frequency_scales_Hz"]
        with (DATA / "table_ii.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        expected = {(row["schedule"], row["memory"]): row for row in rows}
        if len(rows) != 8 or set(expected) != {(s, m) for s in SCHEDULES for m in MEMORIES}:
            raise ValueError("Expected one Table II reference row per schedule and memory.")
        source = np.load(DATA / "revisit_observations.npz", allow_pickle=False)
    else:
        batch = revisit_inputs(runs, SCHEDULES, predictions=True)
        config, scales = batch["predictor_config"], batch["scales"]
        source = nullcontext(batch)
    horizon = config["experiment"]["prediction_steps"]
    activation_shares = []
    calculated = []
    with source as data:
        prefix = data["prefix"]
        assert prefix.shape == (1560, 5, 5)
        models = {(r, m): fit_prefix(prefix, scales, r, m, config) for r in RULES for m in MEMORIES}
        for schedule in SCHEDULES:
            observations = data[schedule]
            for memory in MEMORIES:
                results = []
                record = {"schedule": schedule, "memory": memory}
                for rule in RULES:
                    mass = np.zeros(5) if report_activation else None
                    rmse = score_revisit(models[rule, memory], observations, scales, horizon, mass)
                    if mass is not None:
                        activation_shares.append((schedule, memory, rule, 100 * mass / mass.sum()))
                    costs = data[f"{schedule}_{rule}_{memory}_cost"]
                    assert costs.shape == (840,) and np.isfinite(costs).all()
                    cost = costs.sum()
                    record[rule + "_rmse"] = f"{rmse:.4f}"
                    record[rule + "_cost"] = f"{cost:.2f}"
                    if runs is None:
                        row = expected[schedule, memory]
                        if (f"{rmse:.4f}", f"{cost:.2f}") != (row[rule + "_rmse"], row[rule + "_cost"]):
                            raise ValueError(f"Table II mismatch: {schedule} {memory} {rule}: {rmse:.4f}, {cost:.2f}")
                    results.append(f"{rule}: RMSE {rmse:.4f}, cost {cost:.2f}")
                print(schedule, memory, " | ".join(results))
                calculated.append(record)
    if activation_shares:
        print("Supplementary activation shares by group (%)")
        for schedule, memory, rule, shares in activation_shares:
            print(schedule, memory, rule, *[f"{value:.4f}" for value in shares])
    return calculated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Tabulate a batch of new revisit runs")
    parser.add_argument("--activation", action="store_true", help="Also report group activation shares")
    args = parser.parse_args()
    check_table(args.runs, args.activation)
