"""Run the experiments for Tables I-II and Figs. 3-7."""

import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .revisit_table import MEMORIES, SCHEDULES, check_table
from .summarize import METHOD_NAMES, run_table_i_rows

ROOT = Path(__file__).resolve().parents[1]


def write_tables(runs, output):
    with (output / "table-i.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scenario", "method", "cost_total", "cost_frequency", "cost_tie_line",
                         "cost_thermal", "cost_wind", "deviation_frequency_Hz_s",
                         "deviation_tie_line_pu_s", "deviation_thermal_pu_s", "deviation_wind_pu_s",
                         "status", "wind_violation_time_s", "wind_violation_area", "wind_deviation_MW"))
        for case, method, values, metrics in run_table_i_rows(runs):
            if values is None:
                event = metrics["first_wind_output_violation"]
                writer.writerow([case, method, *([""] * 9), "wind output limit", event["time_s"],
                                 event["area"], event["deviation_MW"]])
            else:
                writer.writerow([case, method, *(f"{v:.2f}" for v in values), "complete", "", "", ""])
    rows = check_table(runs)
    with (output / "table-ii.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("schedule", "memory", "full_rmse", "magnitude_rmse",
                                                    "full_cost", "magnitude_cost"))
        writer.writeheader()
        writer.writerows(rows)


def run_paper(output):
    runs = output / "runs"
    timings = output / "timings"
    runs.mkdir(parents=True)
    python = [sys.executable, "-B"]
    for case in ("A", "B"):
        for method in METHOD_NAMES:
            folder = runs / f"{case}-{method}"
            command = [*python, "run.py", "--case", case, "--method", method, "--output", str(folder)]
            print(f"Running {case}: {METHOD_NAMES[method]}", flush=True)
            result = subprocess.run(command, cwd=ROOT)
            if (result.returncode == 1 and (case, method) == ("A", "single")
                    and (folder / "result.json").is_file()):
                metrics = json.loads((folder / "result.json").read_text(encoding="utf-8"))["metrics"]
                if not metrics["complete"] and metrics.get("first_wind_output_violation"):
                    continue
            result.check_returncode()

    prefix = runs / "revisit-prefix.npz"
    subprocess.run([*python, "-m", "five_area_lfc.revisit_prefix", "--output", str(prefix)],
                   cwd=ROOT, check=True)
    for schedule in SCHEDULES:
        for rule in ("correlation", "norm"):
            for memory in MEMORIES:
                folder = runs / f"{schedule}-{rule}-{memory}"
                subprocess.run([*python, "revisit.py", "--schedule", schedule, "--rule", rule,
                                "--memory", memory, "--prefix", str(prefix), "--output", str(folder)],
                               cwd=ROOT, check=True)

    for case, repeat in (("A", 1), ("B", 1), ("B", 2), ("A", 2)):
        print(f"Timing scenario {case}, repeat {repeat}", flush=True)
        subprocess.run([*python, "-m", "five_area_lfc.replay_timing", "--regional",
                        "--run", str(runs / f"{case}-proposed"),
                        "--output", str(timings / f"{case}_proposed_{repeat}.npz")],
                       cwd=ROOT, check=True)

    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        report = stage / "report"
        report.mkdir()
        write_tables(runs, report)
        subprocess.run([*python, "-m", "five_area_lfc.plots", "--runs", str(runs),
                        "--timings", str(timings), "--native", "--output", str(report / "figures")],
                       cwd=ROOT, check=True)
        report.rename(output / "results")
    print(f"Tables I-II and Figs. 3-7: {output / 'results'}")
