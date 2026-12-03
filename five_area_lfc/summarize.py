"""Report Table I costs and common-trajectory forecast errors."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .experiment import DATA, PAPER_PREDICTOR_CONFIG, predictor, predictor_settings, read, regional_scales
from .run_results import ComparisonBatch, forecast_observations, table_i_values

METHOD_NAMES = {
    "proposed": "Proposed",
    "liu": "TB-DMPC",
    "wang": "DOB-RC",
    "han": "CL-MPC",
    "zero": "Zero forecast",
    "persistence": "Persistence",
    "single": "Single regression",
}


def run_table_i_rows(runs):
    batch = ComparisonBatch(runs)
    for case in ("A", "B"):
        for method, label in METHOD_NAMES.items():
            folder, result = batch.read_run(case, method)
            yield case, label, table_i_values(folder, result), result["metrics"]


def table_i(runs=None):
    heading = "total, frequency, tie-line, thermal, wind | cumulative deviations in the same order"
    if runs is not None:
        last_case = None
        for case, label, values, metrics in run_table_i_rows(runs):
            if case != last_case:
                print(f"Scenario {case} | {heading}")
                last_case = case
            if values is None:
                print(f"{label:20} stopped:", metrics.get("first_wind_output_violation", metrics["failure"]))
            else:
                print(f"{label:20}", " ".join(f"{value:.2f}" for value in values))
        return
    with np.load(DATA / "table_i_intervals.npz", allow_pickle=False) as archive:
        for case in ("A", "B"):
            print(f"Scenario {case} | {heading}")
            for method, label in METHOD_NAMES.items():
                key = f"{case}_{method}"
                if key + "_event" in archive:
                    time, area, power, input_violation = archive[key + "_event"]
                    assert key == "A_single" and input_violation == 0 and abs(power) > 50
                    print(f"{label:20} stopped at {time:.3f} s in area {area:.0f} ({power:.6f} MW)")
                    continue
                values = archive[key]
                assert values.shape == (2400, 8) and np.isfinite(values).all()
                sums = values.sum(axis=0)
                print(f"{label:20}", " ".join(f"{v:.2f}" for v in [sums[:4].sum(), *sums]))


def forecast_scores(runs=None):
    if runs is None:
        cfg = PAPER_PREDICTOR_CONFIG
        design = read("design.json")
        scales = np.full((5, 5), design["load_scale_pu"])
        scales[:, 0] = design["frequency_scales_Hz"]
        source = np.load(DATA / "forecast_observations.npz", allow_pickle=False)
    else:
        batch = ComparisonBatch(runs)
        cfg = batch.settings
        scales = regional_scales()
        expected_settings = predictor_settings(cfg, scales)
        source = nullcontext({case: forecast_observations(batch, case, expected_settings) for case in ("A", "B")})
    coords = [0, 1, 2, 4]
    horizon = cfg["experiment"]["prediction_steps"]
    scores = {}
    with source as trajectories:
        for case in ("A", "B"):
            observations = trajectories[case]
            origins = len(observations) - horizon + 1
            if observations.shape != (2400, 5, 5) or not np.isfinite(observations).all():
                raise ValueError(f"Scenario {case}: expected 2400 finite five-area residual observations for Fig. 6")
            scores[case] = {}
            for method in ("proposed", "norm", "single", "persistence"):
                models = [predictor(method, cfg, scale) for scale in scales]
                squared = np.zeros(horizon)
                for k in range(origins):
                    for area, model in enumerate(models):
                        target = observations[k : k + horizon, area]
                        difference = ((model.forecast(horizon) - target) / scales[area])[:, coords]
                        squared += (difference**2).sum(axis=1)
                        model.update(observations[k, area])
                scores[case][method] = np.sqrt(squared / (origins * 5 * len(coords)))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Read closed loops from this run directory")
    parser.add_argument("--table-i-only", action="store_true", help="Print only the two Table I scenario blocks")
    args = parser.parse_args()
    table_i(args.runs)
    if not args.table_i_only:
        for case, results in forecast_scores(args.runs).items():
            print("Per-lead RMSE on the common trajectory in", case)
            for name, values in results.items():
                print(name, " ".join(f"{value:.6f}" for value in values))
