"""Five-area plant, fixed design and published controller variants."""

import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

from .lfc_model import AreaParameters, EconomicWeights
from .regional_control import DirectionalRegion
from .predictors import Persistence, PooledPredictor
from .reduced_local_prediction import ReducedCumulativePredictor
from .routing_controls import make_routing_predictor

DATA = Path(__file__).resolve().parents[1] / "data"
FULL_RUN_SECONDS = 1200
SAMPLE_SECONDS = 0.5
INTEGRATION_SECONDS = 0.002
BASELINES = ("liu", "wang", "han")
METHODS = ("proposed", *BASELINES, "zero", "persistence", "single", "norm")
SCENARIO_KEYS = {"A": "s1_sps", "B": "s4_staggered"}
PAPER_PREDICTOR_CONFIG = {
    "proposed": {"innovation_memory": 2, "ridge_lambda": 0.1},
    "experiment": {"prediction_steps": 10},
}


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def check_power_base(value):
    if value != 1000:
        raise ValueError("The released five-area design requires a 1000 MW power base.")


def read_settings():
    cfg = read("settings.json")
    check_power_base(cfg.get("common_power_base_mw"))
    check_time_grid(cfg["experiment"])
    return cfg


def regional_scales():
    with np.load(DATA / "region_matrices.npz", allow_pickle=False) as matrices:
        return np.stack([matrices[f"area_{i}_scale"] for i in range(5)])


def predictor_settings(cfg, scales):
    return {
        "prediction_steps": cfg["experiment"]["prediction_steps"],
        "innovation_memory": cfg["proposed"]["innovation_memory"],
        "ridge_lambda": cfg["proposed"]["ridge_lambda"],
        "residual_scales": np.asarray(scales)[:, ReducedCumulativePredictor.coordinates].tolist(),
    }


def proposed_controller_settings(cfg, scales):
    controller = cfg["proposed"]
    return {
        **predictor_settings(cfg, scales),
        "economic_substeps": controller["economic_substeps"],
        "solver_max_iter": controller["solver_max_iter"],
        "local_first_only": bool(controller.get("local_first_only", False)),
    }


def comparison_conditions(cfg, case, areas=None):
    scene = cfg["scenarios"][SCENARIO_KEYS[case]]
    conditions = {
        "load": {
            "common_power_base_mw": cfg["common_power_base_mw"],
            "period_seconds": scene["period_seconds"],
            "channels": scene["channels"],
        },
        "economic_weights": cfg["economic_weights"],
    }
    if areas is not None:
        conditions["wind_power_gains"] = [area.wind_power_gain for area in areas]
    return conditions


def scenario(case):
    cfg = read_settings()
    design = read("design.json")
    areas = [AreaParameters(**params) for params in design["area_parameters"]]
    scene = cfg["scenarios"][SCENARIO_KEYS[case]].copy()
    period = scene["period_seconds"]
    knots = {0.0, period}
    for channel in scene["channels"]:
        repeat = channel["period_seconds"]
        for cycle in range(-1, math.ceil(period / repeat) + 1):
            for knot in channel["time_seconds"]:
                time = knot + channel["phase_seconds"] + cycle * repeat
                if 0 <= time <= period:
                    knots.add(round(time, 9))
    scene.update(time_seconds=sorted(knots), scenario_id=case)
    spec = {
        key: cfg[key]
        for key in ("unit_capacity_shares", "area_source_parameters", "common_power_base_mw")
    }
    spec["load"] = scene
    return (
        spec,
        cfg,
        areas,
        np.asarray(design["tie_coefficients"]),
        EconomicWeights(**cfg["economic_weights"]),
    )


def check_time_grid(settings):
    if (settings["sample_seconds"], settings["integration_seconds"]) != (
        SAMPLE_SECONDS, INTEGRATION_SECONDS
    ):
        raise ValueError("The released design uses a 0.5 s sample period and a 0.002 s integration grid.")


def load_at(t, spec):
    if "area_loads_pu" in spec["load"]:
        curve = spec["load"]
        return np.array([np.interp(t, curve["time_seconds"], col) for col in curve["area_loads_pu"].T])
    values = np.zeros(5)
    for channel in spec["load"]["channels"]:
        phase = (t - channel["phase_seconds"]) % channel["period_seconds"]
        values[channel["area"] - 1] += (
            np.interp(phase, channel["time_seconds"], channel["power_mw"])
            / spec["common_power_base_mw"]
        )
    return values


def revisit_prefix_load():
    profiles = read("load_profiles.json")
    branch = read("revisit_schedule.json")["branch_s"]
    stages = [s for s in profiles["scenarios"]["aba"]["stages"] if s["end_s"] <= branch]
    times, values = [], []
    end = 0
    for stage in stages:
        profile = profiles["profiles"][stage["profile"]]
        period = profile["period_s"]
        duration = stage["end_s"] - stage["begin_s"]
        if stage["begin_s"] != end or duration % period:
            raise ValueError("Prefix stages must be consecutive whole load periods")
        knots = np.asarray(profile["knot_times_s"])
        check_power_base(profile["power_base_MW"])
        load = np.asarray(profile["area_loads_MW"]) / profile["power_base_MW"]
        for cycle in range(int(duration / period)):
            start = 1 if times else 0
            times.append(stage["begin_s"] + cycle * period + knots[start:])
            values.append(load[start:])
        end = stage["end_s"]
    if end != branch:
        raise ValueError("Prefix stages must end at the revisit time")
    return {"scenario_id": "ABA-prefix", "time_seconds": np.concatenate(times),
            "area_loads_pu": np.vstack(values), "stages": stages}


def predictor(method, cfg, scale):
    options = cfg["proposed"]
    history = np.zeros((options["innovation_memory"], 5))
    ridge = options["ridge_lambda"]
    if method == "single":
        return PooledPredictor(history, scale, ridge)
    if method == "persistence":
        return Persistence(scale)
    rule = {"proposed": "full", "norm": "magnitude", "zero": "full"}[method]
    return make_routing_predictor(rule, cfg, scale)


class RegionalController:
    def __init__(self, method, cfg, areas, weights, initial_state=None):
        self.certificate = cfg["certificate"]
        self.n = cfg["experiment"]["prediction_steps"]
        self.h = cfg["experiment"]["sample_seconds"]
        mode = "frozen" if method == "zero" else "learned"
        self.nodes = []
        with np.load(DATA / "region_matrices.npz", allow_pickle=False) as matrices:
            for i, area in enumerate(areas):
                prefix = f"area_{i}_"
                spec = {
                    key[len(prefix) :]: matrices[key]
                    for key in matrices.files
                    if key.startswith(prefix)
                }
                node = DirectionalRegion(spec, area, weights, cfg, mode)
                node.predictor = predictor(method, cfg, node.scale)
                self.nodes.append(node)
        x = np.zeros(25) if initial_state is None else np.asarray(initial_state)
        if x.shape != (25,) or not np.all(np.isfinite(x)) or abs(x[4::5].sum()) > 1e-10:
            raise ValueError("Invalid initial network state")
        p = block_diag(*(node.p for node in self.nodes))
        if x @ p @ x > self.certificate["radius"] ** 2:
            raise ValueError("Initial state exceeds the certified radius")

    def solve(self, x):
        decisions = [node.solve(x[5 * i : 5 * i + 5].copy()) for i, node in enumerate(self.nodes)]
        return np.concatenate([u for u, _ in decisions]), {
            "regions": [info for _, info in decisions]
        }

    def observe(self, x):
        return [node.observe(x[5 * i : 5 * i + 5].copy()) for i, node in enumerate(self.nodes)]


def make_controller(method, cfg, areas, ties, weights):
    if method not in BASELINES:
        return RegionalController(method, cfg, areas, weights)
    from .baselines.tube import LiuTubeAdapted
    from .baselines.repetitive import WangWindController
    from .baselines.continuous_learning import HanController

    factories = {"liu": LiuTubeAdapted, "wang": WangWindController, "han": HanController}
    return factories[method](areas, ties, cfg, read("baselines.json")[method])
