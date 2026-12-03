"""Draw numerical results from the supplied archive or a directory of new runs."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator, ScalarFormatter
from matplotlib.transforms import Bbox
import numpy as np
from five_area_lfc.experiment import DATA, read, read_settings, scenario
from .summarize import forecast_scores
from .revisit_table import SCHEDULES
from five_area_lfc.run_results import (
    ComparisonBatch, deviation_curves, read_regional_timing, revisit_inputs, timing_conditions,
)

METHODS = [("proposed", "Proposed"), ("liu", "TB-DMPC"), ("wang", "DOB-RC"), ("han", "CL-MPC")]
CASES = [("A", "Scenario A"), ("B", "Scenario B")]
VARIABLES = {
    "frequency": (0, r"$\|\Delta f\|_2$ (Hz)", -2),
    "tie": (4, r"$\|\Delta P_{\mathrm{tie}}\|_2$ (p.u.)", -2),
}
FIGURE_SIZE = (3.6, 2.45)
PALETTE = ("#4E74B4", "#E9A375", "#96D1E0", "#EB6E68")
LATEX_PREAMBLE = (
    r"\usepackage[T1]{fontenc}\usepackage{amsmath}\usepackage{newtxtext}\usepackage{newtxmath}"
)


def configure_style(engine):
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.figsize": FIGURE_SIZE,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8.0,
            "font.weight": "normal",
            "axes.labelsize": 8.0,
            "axes.labelweight": "normal",
            "axes.titlesize": 8.5,
            "axes.titleweight": "normal",
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "axes.axisbelow": True,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.width": 0.6,
            "ytick.minor.width": 0.6,
            "legend.fontsize": 7.0,
            "legend.frameon": True,
            "legend.fancybox": False,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#1A1A1A",
            "legend.handlelength": 2.0,
            "legend.handletextpad": 0.8,
            "legend.columnspacing": 2.0,
            "lines.linewidth": 1.5,
            "lines.markersize": 6.0,
            "patch.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "stix",
            "text.usetex": engine == "latex",
            "text.latex.preamble": LATEX_PREAMBLE if engine == "latex" else "",
        }
    )


def save_figure(figure, output_dir, stem, *, formats=("pdf",), overwrite=False):
    if tuple(formats) != ("pdf",):
        raise ValueError("Current result figures are exported as PDF only.")
    path = Path(output_dir) / (stem + ".pdf")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.canvas.draw()
    bounds = figure.get_tightbbox(figure.canvas.get_renderer())
    bounds = Bbox.from_extents(
        bounds.x0 - 0.30, bounds.y0 - 0.01, bounds.x1 + 0.30, bounds.y1 + 0.03
    )
    figure.savefig(path, format="pdf", bbox_inches=bounds, pad_inches=0, metadata={"Title": stem})
    return [path]


def draw_deviations(output, runs=None, figures=(3, 4)):
    start_time, end_time = 0.0, 60.0
    curves = {}
    peaks = {key: 0.0 for key in VARIABLES}
    batch = ComparisonBatch(runs) if runs is not None else None
    source = np.load(DATA / "figure_curves.npz", allow_pickle=False) if runs is None else nullcontext()
    with source as archive:
        for case, _ in CASES:
            curves[case] = {}
            for method, _ in METHODS:
                if batch is None:
                    key = f"{case}_{method}"
                    time, series, maxima = archive["time"], archive[key], archive[key + "_peaks"]
                else:
                    time, series, maxima = deviation_curves(batch, case, method)
                assert series.shape == (2, 6001) and time[-1] == 60
                values = {name: series[i] for i, name in enumerate(VARIABLES)}
                curves[case][method] = (time, values)
                for i, name in enumerate(VARIABLES):
                    peaks[name] = max(peaks[name], maxima[i])
    for figure_number, (key, (_, ylabel, exponent)) in enumerate(VARIABLES.items(), 3):
        if figure_number not in figures:
            continue
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(FIGURE_SIZE[0], 3.2))
        for (case, scenario), ax in zip(CASES, axes):
            for j, (method, label) in enumerate(METHODS):
                t, values = curves[case][method]
                ax.plot(
                    t,
                    values[key],
                    color=PALETTE[j],
                    linestyle=("-", "--", "-.", ":")[j],
                    linewidth=0.95,
                    label=label,
                    zorder=5 if j == 0 else 4,
                )
            ax.set_ylabel(ylabel + " in " + scenario, fontsize=8)
            ax.set_xlim(start_time, end_time)
            ax.set_xticks(np.arange(start_time, end_time + 1, 10))
            ax.xaxis.set_minor_locator(MultipleLocator(5))
            ticks = MaxNLocator(nbins=4).tick_values(0, peaks[key] * 1.08)
            ax.set_ylim(0, ticks[-1])
            ax.set_yticks(ticks)
            fmt = ScalarFormatter(useMathText=True, useOffset=False)
            fmt.set_scientific(True)
            fmt.set_powerlimits((exponent, exponent))
            ax.yaxis.set_major_formatter(fmt)
            ax.yaxis.get_offset_text().set_fontsize(7.5)
            ax.tick_params(axis="both", which="both", direction="in", labelsize=7.5)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
                spine.set_color("#1A1A1A")
                spine.set_zorder(10)
            ax.grid(False)
        axes[-1].set_xlabel(r"Time $t$ (s)", fontsize=8)
        handles, labels = axes[0].get_legend_handles_labels()
        legend = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.55, 1.0),
            ncol=4,
            fontsize=6.3,
            handlelength=2.0,
            handletextpad=0.45,
            columnspacing=1.05,
            frameon=True,
            fancybox=False,
            framealpha=1,
            edgecolor="#1A1A1A",
            borderpad=0.45,
        )
        legend.get_frame().set_linewidth(0.4)
        fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=0.8, pad=0.5)
        stem = {
            "frequency": "frequency-deviation",
            "tie": "tie-line-power-deviation",
        }[key]
        save_figure(fig, output, stem, formats=("pdf",), overwrite=True)
        plt.close(fig)
        print("SAVED", key, flush=True)


def draw_revisit_savings(output, runs=None):
    protocol = read("revisit_schedule.json")
    window_s = protocol["early_window_s"]
    window_count, remainder = divmod(protocol["duration_s"], window_s)
    sample_s = read_settings()["experiment"]["sample_seconds"]
    steps_per_window = round(window_s / sample_s)
    if remainder or steps_per_window * sample_s != window_s:
        raise ValueError("Revisit windows must contain whole sampling intervals and cover the run.")
    windows = np.arange(1, window_count + 1)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    source = (np.load(DATA / "revisit_observations.npz", allow_pickle=False) if runs is None
              else nullcontext(revisit_inputs(runs, SCHEDULES, predictions=False)))
    with source as archive:
        for rule, label, marker, color, offset in (
            ("full", "Correlation", "o", PALETTE[0], -0.13),
            ("magnitude", "Norm product", "s", PALETTE[1], 0.13),
        ):
            savings = {}
            for schedule in SCHEDULES:
                totals = {}
                for memory in ("only_B", "both"):
                    key = f"{schedule}_{rule}_{memory}_cost"
                    costs = archive[key]
                    if costs.shape != (window_count * steps_per_window,) or not np.isfinite(costs).all():
                        raise ValueError(f"Invalid interval costs for {key}")
                    totals[memory] = costs.reshape(window_count, steps_per_window).sum(axis=1)
                savings[schedule] = totals["only_B"] - totals["both"]
            periodic = savings["regular"]
            all_schedules = np.stack(list(savings.values()))
            extent = np.stack((periodic - all_schedules.min(axis=0), all_schedules.max(axis=0) - periodic))
            ax.errorbar(windows + offset, periodic, yerr=extent, fmt=marker,
                        markersize=3.8, color=color, elinewidth=1.0, capsize=2.5,
                        capthick=0.9, label=label)

    ax.set(xlabel=f"Revisit window ({window_s} s each)", ylabel="Network cost saving",
           xticks=windows, xlim=(0.5, window_count + 0.5))
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    ax.tick_params(direction="in", top=True, right=True)
    legend = ax.legend(loc="upper right", fontsize=6.3, frameon=True, fancybox=False,
                       framealpha=1, facecolor="white", edgecolor="#1A1A1A")
    legend.get_frame().set_linewidth(0.4)
    fig.tight_layout(pad=0.5)
    save_figure(fig, output, "revisit-window-savings")
    plt.close(fig)


def finish(figure, axes, stem, output):
    handles, labels = axes[0].get_legend_handles_labels()
    legend = figure.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.55, 1), ncol=len(labels)
    )
    legend.get_frame().set_linewidth(0.4)
    for axis in axes:
        axis.tick_params(direction="in", top=True, right=True)
    figure.tight_layout(rect=(0, 0, 1, 0.935), h_pad=0.8, pad=0.5)
    save_figure(figure, output, stem, overwrite=True)
    plt.close(figure)


def draw_forecasts(output, runs=None):
    scores = forecast_scores(runs)
    fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(FIGURE_SIZE[0], 3.2))
    percent = r"\%" if mpl.rcParams["text.usetex"] else "%"
    for axis, (case, scenario) in zip(axes, CASES):
        reference = scores[case]["proposed"]
        assert np.all(reference > 0)
        leads = np.arange(1, len(reference) + 1)
        axis.axhline(0, color="#525252", linewidth=0.6, zorder=0)
        for method, label, color, style, marker in (
            ("norm", "Norm product", PALETTE[1], "--", "s"),
            ("single", "Single regression", PALETTE[0], "-", "o"),
            ("persistence", "Persistence", PALETTE[3], "-.", "^"),
        ):
            errors = scores[case][method]
            assert errors.shape == reference.shape and np.all(np.isfinite(errors))
            axis.plot(
                leads,
                100 * (errors / reference - 1),
                color=color,
                linestyle=style,
                marker=marker,
                markersize=3,
                label=label,
            )
        axis.set_ylabel(f"RMSE change ({percent}) in {scenario[-1]}")
    axes[-1].set_xticks(leads)
    axes[-1].set_xlabel("Forecast lead (steps)")
    # Retain resolution around zero while including the larger persistence errors.
    axes[-1].set_yscale("symlog", linthresh=10)
    axes[-1].set_yticks([-10, 0, 10, 30, 100], labels=["-10", "0", "10", "30", "100"])
    axes[-1].margins(y=0.08)
    finish(fig, axes, "forecast-error-by-lead", output)


def draw_timing(output, timings):
    summaries = {}
    if timings is None:
        archive = np.load(DATA / "execution_records.npz", allow_pickle=False)
    else:
        archive = nullcontext()
    with archive as saved:
        for case, _ in CASES:
            repeats = []
            if saved is None:
                _, cfg, areas, _, _ = scenario(case)
                expected = timing_conditions(case, "proposed", cfg, areas)
            for repeat in (1, 2):
                if saved is None:
                    path = timings / f"{case}_proposed_{repeat}.npz"
                    samples = read_regional_timing(path, case, expected)
                else:
                    samples = saved[f"{case}{repeat}_regional"]
                    if samples.shape != (2400, 5) or samples.dtype.kind not in "iu" or np.any(samples <= 0):
                        raise ValueError(f"Expected 2400 positive times for five areas in {case}, replay {repeat}")
                repeats.append(samples)
            summaries[case] = np.concatenate(repeats).mean(axis=0) / 1e6

    figure, axis = plt.subplots(figsize=(3.6, 2.25))
    positions = np.arange(1, 6)
    minimum = min(values.min() for values in summaries.values())
    maximum = max(values.max() for values in summaries.values())
    lower = max(0.0, np.floor(minimum - 0.25 * max(maximum - minimum, 0.1)))
    for i, (case, label) in enumerate(CASES):
        bars = axis.bar(positions + (i - 0.5) * 0.44, summaries[case], width=0.38,
                        color=PALETTE[i], edgecolor="0.15", linewidth=0.6, label=label)
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=6.5)
    axis.set_ylim(lower, maximum + 0.32 * (maximum - lower))
    axis.set_xlim(0.5, 5.5)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
    axis.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    axis.set_ylabel("Mean computation time (ms)")
    axis.set_xticks(positions, [f"Area {area}" for area in positions])
    axis.tick_params(axis="x", length=0)
    axis.tick_params(axis="y", direction="in")
    legend = axis.legend(loc="upper center", ncol=2, frameon=True)
    legend.get_frame().set_linewidth(0.4)
    figure.subplots_adjust(left=0.16, right=0.98, bottom=0.14, top=0.96)
    save_figure(figure, output, "controller-decision-time", overwrite=True)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for the selected PDFs"
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Use Matplotlib fonts instead of the LaTeX typesetting",
    )
    parser.add_argument("--runs", type=Path, help="Read Figs. 3–6 from new closed loops and revisits")
    parser.add_argument("--figures", type=int, nargs="+", choices=range(3, 8), metavar="N",
                        help="Paper figures 3–7")
    parser.add_argument("--timings", type=Path, help="Folder with two regional timing replays per scenario (e.g. A_proposed_1.npz)")
    args = parser.parse_args()
    figures = set(args.figures or ())
    if not figures:
        if args.runs is not None or args.timings is None:
            figures.update(range(3, 7))
        if args.runs is None or args.timings is not None:
            figures.add(7)
    if 7 in figures and args.runs is not None and args.timings is None:
        parser.error("Supply --timings for Fig. 7 when using new runs")
    if args.timings is not None and 7 not in figures:
        parser.error("--timings applies to Fig. 7")
    if args.output.exists():
        parser.error("output directory already exists")
    from tempfile import TemporaryDirectory

    dest = args.output.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "figures"
        configure_style("native" if args.native else "latex")
        if figures.intersection((3, 4)):
            draw_deviations(stage, args.runs, figures)
        if 5 in figures:
            draw_revisit_savings(stage, args.runs)
        mpl.rcParams.update(
            {
                "lines.linewidth": 0.95,
                "legend.fontsize": 6.3,
                "legend.handletextpad": 0.45,
                "legend.columnspacing": 1.05,
                "legend.borderpad": 0.45,
                "legend.framealpha": 1,
            }
        )
        if 6 in figures:
            draw_forecasts(stage, args.runs)
        if 7 in figures:
            draw_timing(stage, args.timings)
        stage.rename(dest)
