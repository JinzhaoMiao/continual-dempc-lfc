# Five-area economic load frequency control

This repository reproduces the five-area closed-loop comparisons in Tables I–II and Figs. 3–7. It includes the regional controllers, load schedules and common initial history for the revisit experiments.

## Install

Use Python 3.12 to install the pinned dependencies. The reference environment used Python 3.12.9, NumPy, SciPy, CVXPY with CLARABEL, and Matplotlib. From the directory containing this README, run:

```console
python -m venv .venv
```

Activate the environment (`.\.venv\Scripts\Activate.ps1` in PowerShell or `. .venv/bin/activate` in a POSIX shell), then install the recorded package versions:

```console
python -m pip install -r requirements.txt
```

The five-area model uses a 1000 MW power base, a 0.5 s sampling period and a 2 ms integration grid. The simulations use double precision.

## Reproduce the experiments

From the repository root, choose a new output directory:

```console
python -B run.py --paper --output outputs/paper
```

The command runs seven controllers or predictor variants in scenarios A and B, then generates the shared revisit state and local histories from a zero-state A-to-B run and evaluates sixteen return branches. It then replays the proposed controller twice per scenario to measure computation time on your CPU. All runs execute sequentially. In scenario A, the single-regression run normally stops at the wind output limit. Its stop time appears in Table I.

When the batch finishes, open `outputs/paper/results/`. It contains `table-i.csv` (network costs and cumulative deviations), `table-ii.csv` (revisit costs and forecast errors), and `figures/` with the five PDFs. The figures use Matplotlib fonts. The underlying trajectories and timing records are saved in `runs/` and `timings/` beside `results/`.

## Try one controller

```console
python -B run.py --case A --method proposed --seconds 5 --output outputs/A-5s
```

This short run writes its own trajectory and cost. See the [experiment reference](five_area_lfc/README.md) for individual methods, revisit settings, output fields and archived results.

## License

This distribution uses the [MIT License](LICENSE). Python packages and TeX components are installed separately under their own licenses.
