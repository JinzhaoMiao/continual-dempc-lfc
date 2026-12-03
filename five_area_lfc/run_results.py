"""Read outputs written by run.py and revisit.py for the paper comparisons."""

import json

import numpy as np
from scipy.integrate import simpson

from .experiment import (
    FULL_RUN_SECONDS, INTEGRATION_SECONDS, PAPER_PREDICTOR_CONFIG, check_time_grid,
    comparison_conditions, proposed_controller_settings, read, read_settings, regional_scales,
)
from .reduced_local_prediction import ReducedCumulativePredictor
from .revisit_dynamics import read_prefix, revisit_predictor_settings


REPLAY_INPUT_ATOL_PU = 3e-7


def timing_conditions(case, method, cfg, areas):
    conditions = comparison_conditions(cfg, case, areas)
    options = {}
    if method == "proposed":
        options = proposed_controller_settings(cfg, regional_scales())
    elif method in ("liu", "han"):
        baseline = read("baselines.json")[method]
        options["prediction_steps"] = (baseline if method == "han" else cfg["experiment"])["prediction_steps"]
        options["control_steps"] = baseline["control_steps"]
    conditions["options"] = options
    return conditions


def check_timing_options(options, expected, source):
    for key, value in expected.items():
        if not isinstance(options, dict) or key not in options:
            raise ValueError(f"{source}: missing options.{key}; regenerate the record with the generating settings")
        if options[key] != value:
            raise ValueError(f"{source}: options.{key} differs from the timing configuration")


def read_regional_timing(path, case, expected):
    with np.load(path, allow_pickle=False) as run:
        fields = {"case", "method", "timing_conditions", "regional_ns", "cycle_ns", "max_abs_input_error_pu"}
        missing = sorted(fields.difference(run.files))
        if missing:
            raise ValueError(
                f"{path} is missing: {', '.join(missing)}. "
                "Rerun five_area_lfc.replay_timing with --regional."
            )
        if str(run["case"]) != case or str(run["method"]) != "proposed":
            raise ValueError(f"{path}: unexpected scenario or method")
        conditions = json.loads(str(run["timing_conditions"]))
        if isinstance(conditions, dict):
            check_timing_options(conditions.get("options"), expected["options"], path)
        if conditions != expected:
            raise ValueError(f"{path}: timing conditions differ from the figure settings")
        samples, cycles = run["regional_ns"], run["cycle_ns"]
        errors = run["max_abs_input_error_pu"]
    if (errors.shape != (2400,) or errors.dtype.kind not in "fiu" or not np.isfinite(errors).all()
            or np.any(errors < 0) or np.any(errors > REPLAY_INPUT_ATOL_PU)):
        raise ValueError(f"{path}: expected 2400 input differences in [0, {REPLAY_INPUT_ATOL_PU:g}] p.u.")
    if (samples.shape != (2400, 5) or samples.dtype.kind not in "iu" or np.any(samples <= 0)
            or cycles.shape != (2400,) or cycles.dtype.kind not in "iu" or np.any(cycles <= 0)
            or np.any(samples.sum(axis=1) > cycles)):
        raise ValueError(f"{path}: invalid five-area serial timing records")
    return samples


def read_run(root, case, method):
    folder = root / f"{case}-{method}"
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    if (result["case"], result["method"]) != (case, method):
        raise ValueError(f"{folder}: unexpected scenario or controller")
    check_time_grid(result["protocol"])
    return folder, result


class ComparisonBatch:
    """Check the generating conditions for closed-loop comparisons in A and B."""

    def __init__(self, root):
        self.root = root
        self.settings = read_settings()
        self.baselines = read("baselines.json")
        self.wind_power_gains = None

    def read_run(self, case, method):
        folder, result = read_run(self.root, case, method)
        recorded = result.get("comparison_conditions")
        if not isinstance(recorded, dict):
            raise ValueError(f"{folder}: missing comparison_conditions; regenerate this run")
        for key, expected in comparison_conditions(self.settings, case).items():
            if recorded.get(key) != expected:
                raise ValueError(f"{folder}: comparison_conditions.{key} differs from settings.json for {case}")
        gains = np.asarray(recorded.get("wind_power_gains"))
        if gains.shape != (5,) or gains.dtype.kind not in "fiu" or not np.isfinite(gains).all():
            raise ValueError(f"{folder}: expected five finite values in comparison_conditions.wind_power_gains")
        if method != "wang":
            if method == "han":
                expected_steps = self.baselines["han"]["prediction_steps"]
            else:
                expected_steps = PAPER_PREDICTOR_CONFIG["experiment"]["prediction_steps"]
                if self.settings["experiment"]["prediction_steps"] != expected_steps:
                    raise ValueError(f"{folder}: the paper comparison requires prediction_steps={expected_steps} in settings.json")
            options = result.get("options")
            if not isinstance(options, dict) or "prediction_steps" not in options:
                raise ValueError(f"{folder}: missing options.prediction_steps; regenerate this run")
            if options["prediction_steps"] != expected_steps:
                raise ValueError(f"{folder}: options.prediction_steps is {options['prediction_steps']}, expected {expected_steps}")
            if method in ("liu", "han"):
                moves = options.get("control_steps")
                if moves is None and method == "liu":
                    moves = result.get("offline_design", {}).get("horizon", {}).get("control_steps")
                if moves is None:
                    raise ValueError(f"{folder}: missing options.control_steps; regenerate this run")
                expected_moves = self.baselines[method]["control_steps"]
                if moves != expected_moves:
                    raise ValueError(f"{folder}: options.control_steps is {moves}, expected {expected_moves}")
        if self.wind_power_gains is None:
            self.wind_power_gains = gains
        elif not np.array_equal(self.wind_power_gains, gains):
            raise ValueError(f"{folder}: wind_power_gains differ from the other runs in the batch")
        return folder, result


def read_states(folder, duration):
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        time = trajectory["time"]
        states = trajectory["state"]
    expected = round(duration / INTEGRATION_SECONDS) + 1
    if (len(time) < expected or states.shape != (len(time), 25)
            or not np.allclose(time[:expected], np.arange(expected) * INTEGRATION_SECONDS,
                               atol=1e-10, rtol=0)):
        raise ValueError(f"{folder}: expected the recorded grid through {duration:g} s")
    return time[:expected], states[:expected]


def table_i_values(folder, result):
    metrics = result["metrics"]
    if result["protocol"]["evaluation_seconds"] != FULL_RUN_SECONDS:
        raise ValueError(f"{folder}: Table I requires a requested duration of {FULL_RUN_SECONDS} s")
    if not metrics["complete"]:
        return None
    time, state = read_states(folder, FULL_RUN_SECONDS)
    gains = result["comparison_conditions"]["wind_power_gains"]
    signals = (state[:, 0::5], state[:, 4::5], state[:, 1::5], state[:, 3::5] * gains)
    deviations = [simpson(np.linalg.norm(signal, axis=1), x=time) for signal in signals]
    costs = metrics["cost_components"]
    return [metrics["full_duration_cost"], costs["frequency"], costs["tie_line"],
            costs["thermal_quadratic"] + costs["thermal_absolute"], costs["wind_absolute"], *deviations]


def deviation_curves(batch, case, method):
    folder, result = batch.read_run(case, method)
    if not result["metrics"]["complete"]:
        raise ValueError(f"{folder}: the deviation comparison requires a completed run")
    time, state = read_states(folder, 60)
    curves = np.array([np.linalg.norm(state[:, offset::5], axis=1) for offset in (0, 4)])
    return time[::5], curves[:, ::5], curves.max(axis=1)


def forecast_observations(root, case, expected_settings):
    batch = root if isinstance(root, ComparisonBatch) else ComparisonBatch(root)
    folder, result = batch.read_run(case, "proposed")
    if (result["protocol"]["evaluation_seconds"] != FULL_RUN_SECONDS or not result["metrics"]["complete"]
            or result["metrics"]["full_duration_cost"] is None or len(result["samples"]) != 2400):
        raise ValueError(f"{folder}: the forecast comparison requires the complete proposed run")
    options = result["options"]
    for key, expected in expected_settings.items():
        if key not in options:
            raise ValueError(f"{folder}: missing options.{key}; regenerate the proposed run to verify its predictor")
        if options[key] != expected:
            raise ValueError(f"{folder}: options.{key} differs from the Fig. 6 scoring settings")
    return np.array([[area["composite_residual"] for area in step["observation"]]
                     for step in result["samples"]])


def check_revisit_protocol(folder, schedule, recorded, expected):
    if not isinstance(recorded, dict):
        raise ValueError(f"{folder}: missing revisit protocol")
    for key in ("branch_s", "duration_s", "region", "source_profile", "pulses", "tail_s"):
        if recorded.get(key) != expected[key]:
            raise ValueError(f"{folder}: protocol.{key} differs from revisit_schedule.json")
    if schedule == "regular":
        if recorded.get("regular_gap_s") != expected["regular_gap_s"]:
            raise ValueError(f"{folder}: protocol.regular_gap_s differs from revisit_schedule.json")
    else:
        intervals = recorded.get("onset_intervals_s")
        if not isinstance(intervals, dict) or intervals.get(schedule) != expected["onset_intervals_s"][schedule]:
            raise ValueError(f"{folder}: protocol.onset_intervals_s.{schedule} differs from revisit_schedule.json")


def revisit_inputs(root, schedules, *, predictions):
    data = {}
    cfg = read_settings()
    protocol = read("revisit_schedule.json")
    prefix_file = root / "revisit-prefix.npz"
    initial_state, prefix = read_prefix(prefix_file if prefix_file.exists() else None)
    scales = regional_scales()
    expected_settings = revisit_predictor_settings(cfg, scales, prefix)
    lags = expected_settings["innovation_memory"]
    coords = ReducedCumulativePredictor.coordinates
    recent = prefix[-lags:][::-1].transpose(1, 0, 2)[:, :, coords]
    initial_history = np.zeros((5, lags, len(coords)))
    initial_history[:, :recent.shape[1]] = recent / scales[:, None, coords]
    if predictions:
        data.update(prefix=prefix, predictor_config=cfg, scales=scales)
    for schedule in schedules:
        for name, rule in (("correlation", "full"), ("norm", "magnitude")):
            for memory in ("only_B", "both"):
                folder = root / f"{schedule}-{name}-{memory}"
                run = json.loads((folder / "result.json").read_text(encoding="utf-8"))
                check_revisit_protocol(folder, schedule, run.get("protocol"), protocol)
                weights = run.get("economic_weights")
                if not isinstance(weights, dict):
                    raise ValueError(f"{folder}: missing economic_weights; regenerate this revisit branch")
                if weights.keys() != cfg["economic_weights"].keys():
                    raise ValueError(f"{folder}: economic_weights fields differ from settings.json")
                for key, expected in cfg["economic_weights"].items():
                    if weights[key] != expected:
                        raise ValueError(f"{folder}: economic_weights.{key} differs from settings.json")
                if (run["job"] != [schedule, rule, memory] or not run["eligible"]
                        or run["requested_duration_s"] != 420 or run["steps"] != 840
                        or run["revisit_cost"] is None):
                    raise ValueError(f"{folder}: expected an eligible 420 s run for this branch")
                recorded = run.get("predictor_settings")
                if not isinstance(recorded, dict):
                    raise ValueError(f"{folder}: missing predictor_settings; the run configuration cannot be verified")
                for field, expected in expected_settings.items():
                    if recorded.get(field) != expected:
                        raise ValueError(f"{folder}: predictor_settings.{field} differs from the batch scoring inputs")
                if not np.array_equal(run.get("initial_state"), initial_state):
                    raise ValueError(f"{folder}: initial_state differs from the common revisit state")
                if not np.array_equal(run.get("initial_history"), initial_history):
                    raise ValueError(f"{folder}: initial_history differs from the normalized lags of the common prefix")
                with np.load(folder / "trace.npz", allow_pickle=False) as trace:
                    states = trace["state"]
                    if states.shape != (841, 25) or not np.array_equal(states[0], initial_state):
                        raise ValueError(f"{folder}: expected 841 states starting at the common network state")
                    costs = trace["cost"]
                    if costs.shape != (840,) or not np.isfinite(costs).all():
                        raise ValueError(f"{folder}: invalid interval costs")
                    np.testing.assert_allclose(costs.sum(), run["revisit_cost"], rtol=1e-12)
                    data[f"{schedule}_{rule}_{memory}_cost"] = costs
                    if predictions and rule == "full" and memory == "both":
                        observations = trace["observed_residual"]
                        if observations.shape != (840, 5, 5) or not np.isfinite(observations).all():
                            raise ValueError(f"{folder}: invalid common residual trajectory")
                        data[schedule] = observations
    return data
