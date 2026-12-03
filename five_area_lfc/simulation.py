"""Serial five-area closed loop with exact grid flow and independent ODE checks."""

import json
from collections import Counter

import numpy as np
from scipy.linalg import block_diag, expm
from scipy.integrate import cumulative_simpson, simpson

from .lfc_model import continuous_matrices, discretize_zoh
from .plant_checks import physical_margins, integrate_interval, integrate_continuous_interval
from .experiment import (
    BASELINES, FULL_RUN_SECONDS, comparison_conditions, load_at, make_controller,
    proposed_controller_settings, revisit_prefix_load, scenario,
)


def to_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def rates(x, areas, w):
    return dict(
        frequency=w.frequency * np.sum(x[:, 0::5] ** 2, axis=1),
        tie_line=w.tie_line * np.sum(x[:, 4::5] ** 2, axis=1),
        thermal_quadratic=w.thermal_quadratic * np.sum(x[:, 1::5] ** 2, axis=1),
        thermal_absolute=w.thermal_absolute * np.sum(abs(x[:, 1::5]), axis=1),
        wind_absolute=w.wind_absolute
        * np.sum(abs(x[:, 3::5] * np.array([a.wind_power_gain for a in areas])), axis=1),
        constant=np.full(len(x), len(areas) * w.constant),
    )


def run(method, case, seconds, folder):
    prefix_run = case == "ABA-prefix"
    spec, cfg, areas, ties, w = scenario("A" if prefix_run else case)
    if prefix_run:
        spec["load"] = revisit_prefix_load()
    ctl = make_controller(method, cfg, areas, ties, w)
    folder.mkdir()
    dest = folder / "result.json"
    setting = {
        "protocol": {
            "sample_seconds": cfg["experiment"]["sample_seconds"],
            "integration_seconds": cfg["experiment"]["integration_seconds"],
            "warmup_seconds": 0.0,
            "evaluation_seconds": seconds,
        }
    }
    payload = {"method": method, "case": case, "protocol": setting["protocol"]}
    if prefix_run:
        payload["prefix_stages"] = spec["load"]["stages"]
    else:
        payload["comparison_conditions"] = comparison_conditions(cfg, case, areas)
    if method == "proposed":
        options = proposed_controller_settings(cfg, [node.scale for node in ctl.nodes])
    elif method == "wang":
        options = {}
    else:
        options = {"prediction_steps": ctl.M if method == "liu" else ctl.n}
        if method in ("liu", "han"):
            options["control_steps"] = ctl.nc
    payload.update(options=options, offline_design=ctl.certificate)
    a, b, f = continuous_matrices(areas, ties)
    proposed = method not in BASELINES
    kmat = block_diag(*[n.k for n in ctl.nodes]) if proposed else np.zeros((10, 25))
    dynamics = a + b @ kmat
    h = setting["protocol"]["sample_seconds"]
    dt = setting["protocol"]["integration_seconds"]
    stride = round(h / dt)
    grid_offsets = np.arange(stride + 1) * dt
    warmup = setting["protocol"]["warmup_seconds"]
    duration = warmup + setting["protocol"]["evaluation_seconds"]
    steps = round(duration / h)
    aug = np.zeros((45, 45))
    aug[:25, :25] = dynamics
    aug[:25, 25:35] = b
    aug[:25, 35:40] = f
    aug[35:40, 40:] = np.eye(5)
    flow = expm(dt * aug)
    phi, bu, fd, fs = flow[:25, :25], flow[:25, 25:35], flow[:25, 35:40], flow[:25, 40:]
    assert (
        np.max(
            abs(
                np.asarray(spec["load"]["time_seconds"]) / dt
                - np.round(np.asarray(spec["load"]["time_seconds"]) / dt)
            )
        )
        < 1e-7
    )
    if proposed:
        p = block_diag(*[n.p for n in ctl.nodes])
        g, gamma, _ = discretize_zoh(dynamics, b, f, h)
        norm = lambda v: float(np.sqrt(max(0.0, v @ p @ v)))
    x = np.zeros(25)
    states = []
    inputs = []
    sample_inputs = []
    corrections = []
    logs = []
    checks = []
    failure = None
    margins = dict.fromkeys(physical_margins(x[None], spec, areas))
    maxinput = 0.0
    for k in range(steps):
        try:
            start = x.copy()
            held, log = ctl.solve(start.copy())
            alpha = held - kmat @ start
            if proposed:
                assert (
                    np.max(abs(alpha - np.concatenate([n.last_alpha for n in ctl.nodes]))) < 1e-12
                )
            ts = k * h + grid_offsets
            loads = np.asarray([load_at(t, spec) for t in ts])
            dense = [x.copy()]
            for j in range(stride):
                x = phi @ x + bu @ alpha + fd @ loads[j] + fs @ (loads[j + 1] - loads[j]) / dt
                dense.append(x.copy())
            xx = np.asarray(dense)
            uu = xx @ kmat.T + alpha
            if not np.isfinite(xx).all() or not np.isfinite(uu).all():
                raise ValueError("Nonfinite trajectory")
            if k in (0, 1, 19, 119, 120, steps - 1):
                load = lambda t: load_at(k * h + t, spec)
                if proposed:
                    yy, vv, cc, _, _ = integrate_continuous_interval(
                        a, b, f, areas, w, start, held, load, h, dt, ctl
                    )
                else:
                    yy, vv, cc, _, _ = integrate_interval(
                        a, b, f, areas, w, start, held, load, h, dt
                    )
                err = float(np.max(abs(yy - xx)))
                local_rate = sum(rates(xx, areas, w).values())
                checks.append(
                    dict(
                        sample=k,
                        max_state_difference=err,
                        max_input_difference=float(np.max(abs(vv - uu))),
                        cost_difference=abs(float(simpson(local_rate, dx=dt)) - float(cc[-1])),
                    )
                )
                if err > 1e-8:
                    raise ValueError("Independent ODE mismatch")
            log["observation"] = ctl.observe(x.copy())
            log["time"] = k * h
            if proposed:
                disturbance = x - g @ start - gamma @ alpha
                log["safety"] = dict(
                    state_bound_residual=norm(x)
                    - ctl.certificate["q"] * norm(start)
                    - norm(disturbance),
                    invariant_residual=norm(x) - ctl.certificate["radius"],
                    integrated_load_excess=norm(disturbance) - ctl.certificate["delta"],
                    local_quadratic_sum=sum(r["first_quadratic_gap"] for r in log["regions"]),
                )
            for key, value in physical_margins(xx, spec, areas).items():
                previous = margins[key]
                margins[key] = value if previous is None else min(previous, value)
            maxinput = max(maxinput, float(np.max(abs(uu) - np.tile([0.2, 0.25], 5))))
            skip = 0 if k == 0 else 1
            states.append(xx[skip:])
            inputs.append(uu[skip:])
            logs.append(log)
            sample_inputs.append(held)
            corrections.append(alpha)
            if maxinput > 1e-9 or min(margins.values()) < -1e-6:
                raise ValueError("Physical input/reserve/capacity constraint")
            if proposed and max(log["safety"].values()) > 1e-7:
                raise ValueError("Sampled-state safety inequality violated")
        except Exception as exc:
            failure = dict(
                sample=k, decision_time=k * h, reason=type(exc).__name__ + ": " + str(exc)
            )
            break
        if (k + 1) % 120 == 0:
            print(
                "PROGRESS",
                spec["load"].get("scenario_id", "sps"),
                method,
                (k + 1) * h,
                "/",
                duration,
                flush=True,
            )
    xx = np.vstack(states) if states else np.zeros((1, 25))
    uu = np.vstack(inputs) if inputs else np.zeros((1, 10))
    tt = np.arange(len(xx)) * dt
    components = rates(xx, areas, w)
    rate = sum(components.values())
    cc = cumulative_simpson(rate, x=tt, initial=0) if len(tt) > 1 else np.zeros(1)
    complete = failure is None and len(logs) == steps
    warm = float(np.interp(warmup, tt, cc))
    mask = tt >= warmup
    metrics = dict(
        complete=complete,
        failure=failure,
        steps=len(logs),
        expected_steps=steps,
        simulated_seconds=float(tt[-1]),
        warmup_cost=warm,
        evaluation_cost=float(cc[-1] - warm) if complete else None,
        full_duration_cost=float(cc[-1]) if complete and seconds == FULL_RUN_SECONDS else None,
        maximum_input_violation=maxinput if inputs else None,
        physical_margins=margins,
        independent_ode_checks=checks,
        maximum_tie_conservation_error=float(np.max(abs(xx[:, 4::5].sum(axis=1)))),
        solver_statuses=dict(
            Counter(
                str(status)
                for log in logs
                for r in log["regions"]
                for status in r.get("statuses", [r.get("status", "")])
            )
        ),
    )
    if complete:
        metrics["cost_components"] = {
            key: float(simpson(value[mask], x=tt[mask])) for key, value in components.items()
        }
        metrics["independent_cost_sum_difference"] = abs(
            sum(metrics["cost_components"].values()) - metrics["evaluation_cost"]
        )
    if failure is not None and failure["reason"].endswith(
        "Physical input/reserve/capacity constraint"
    ):
        wind_mw = xx[:, 3::5] * np.array([a.wind_power_gain for a in areas]) * 1000
        crossings = np.argwhere(abs(wind_mw) > 50 + 1e-6)
        if len(crossings):
            idx, area = crossings[0]
            metrics["first_wind_output_violation"] = {
                "time_s": float(tt[idx]),
                "area": int(area + 1),
                "deviation_MW": float(wind_mw[idx, area]),
            }
    if proposed and logs:
        metrics["maximum_safety_residuals"] = {
            key: max(log["safety"][key] for log in logs) for key in logs[0]["safety"]
        }
        metrics["regional_corrections_accepted"] = sum(
            r["accepted"] for log in logs for r in log["regions"]
        )
        metrics["maximum_first_box_ratio"] = max(
            r["first_box_ratio"] for log in logs for r in log["regions"]
        )
    np.savez_compressed(
        folder / "trajectory.npz",
        time=tt,
        state=xx,
        input=uu,
        cumulative_cost=cc,
        sample_input=np.asarray(sample_inputs),
        held_correction=np.asarray(corrections),
        load=np.asarray([load_at(t, spec) for t in tt]),
    )
    payload.update(metrics=metrics, samples=logs)
    dest.write_text(json.dumps(payload, default=to_json, allow_nan=False), encoding="utf-8")
    return payload
