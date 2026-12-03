# Five-area experiment reference

Run these optional commands from the repository root. The full experiment performs its own timing, tabulation and plotting.

## Run a closed loop

```console
python -B run.py --case A --method proposed --seconds 5 --output outputs/A-5s
python -B run.py --case B --method single --output outputs/B-single
```

Each run starts at zero state with empty online history. The default duration is 1200 s. The controller sees only load information available by the decision time. The complete experiment runs both scenarios and all Table I methods in sequence.

Each command requires a new output directory. In `result.json`, `metrics.evaluation_cost` is the cost over the requested duration when the run completes. Only a completed 1200 s run also populates `metrics.full_duration_cost`. A run that stops early leaves both fields null. If the first solve raises an exception, `metrics.failure` records the sample, decision time and cause. The three physical margins and maximum input violation are null because no interval was checked.

`trajectory.npz` stores the states, inputs, held corrections, load and cumulative cost. To check the input applied at sampling instant `k`, read `sample_input[k]`. The held correction for that interval is `held_correction[k]`. At a boundary shared by two intervals, the 2 ms `input` series retains the value from the end of the preceding interval.

If the first solve raises an exception and `metrics.steps` is zero, no control action was applied. In this case, skip the all-zero placeholder `input[0]` in `trajectory.npz` when computing input statistics.

| Method | Controller or change under test |
|---|---|
| `proposed` | Five cumulative local ridge models per area, weighted by residual correlation. |
| `single` | One cumulative ridge regression per area. |
| `norm` | Five models with the inner product replaced by the product of successive norms after the shared initial gate. |
| `zero`, `persistence` | Zero forecast or the last completed local residual, with the same optimizer and feedback. |
| `liu` | TB-DMPC with reachable-set bounds for the five-area plant, neighbor feedback and a load estimate from the preceding network transition. |
| `wang` | DOB-RC, using a local scalar output and a fixed thermal/wind share. |
| `han` | CL-MPC with a frozen encoder and predictor, empirical margins on predicted outputs and the original seeded optimization. The five trained models are supplied as NumPy arrays. |

The correlation and norm-product rules share a denominator regularizer of `1e-8`. The first move uses coordinates scaled by the sampled state's ellipsoid radius. When that radius is small relative to the residual forecast, the solver uses the forecast scale for the future moves, which have physical box constraints. At exactly zero local state the controller returns the zero plan. A candidate with optimal or optimal-inaccurate solver status is checked in physical coordinates after projection. It must satisfy the constraints and have predicted cost at most the zero-plan cost plus `1e-9 * max(1, abs(zero_plan_cost))`; otherwise the controller uses the zero plan.

In the five-area adaptation, `han` treats the two older measurements in each area's three-sample window as samples from the previous operating mode. After each action, the controller checks each state component for two consecutive signed forecast discrepancies above the largest absolute change between adjacent measurements in that window. At startup the window contains copies of the initial state, so its first threshold is zero. On a trigger, it adds the same mean absolute forecast difference to that component of both older measurements. The new measurement then enters the window and the oldest drops out, so the next prediction uses the more recent of the two corrected samples.

In `result.json`, fixed baseline properties are recorded once under `offline_design`. For `han`, `model_parameters_updated` records whether the network is updated online. For `liu`, `sample_local_error` is the zero vector that follows from resetting each nominal state to the sampled state. For `wang`, `observer_update` gives the update schedule. Each step still reports `frequency_identification_complete`.

`options.prediction_steps` records the horizon used by each predictive controller. In `baselines.json`, TB-DMPC uses one free control move and CL-MPC uses two. CL-MPC defaults to ten prediction steps and requires at least two for its three-sample history update. Its number of free moves can range from one to the prediction horizon. DOB-RC has no prediction horizon and omits these fields.

A applies a periodic load to one area. B staggers the loads across three areas. Both use the same economic weights and operating checks. For example, `--case A --method single --seconds 5` stops when the magnitude of the wind power deviation in Area 1 exceeds 50 MW. The first violating grid point is 4.392 s. The simulator records the attempted sampling interval through 4.5 s, returns status 1 and leaves the requested full-duration cost null. The two actuator commands remain within bounds on this run. A complete B single-regression run has reference cost 17361.60, versus 17388.08 with the proposed predictor.

## Run a revisit

To generate the shared prefix independently, run the following commands from the repository root:

```console
python -B -m five_area_lfc.revisit_prefix --output outputs/batch/revisit-prefix.npz
python -B revisit.py --schedule regular --rule norm --memory both --prefix outputs/batch/revisit-prefix.npz --output outputs/batch/regular-norm-both
```

The prefix contains the final 25-component state and the ordered 1560 five-area residual samples. For a batch of your own branches, keep the generated file at `<batch>/revisit-prefix.npz` and pass it to every branch. Table II and Fig. 5 then read the same file for scoring. To run a single branch from the archived prefix:

```console
python -B revisit.py --schedule regular --rule correlation --memory both --output outputs/periodic-both
python -B revisit.py --schedule order_1 --rule norm --memory only_B --seconds 1 --output outputs/irregular-prefix
```

All branches start from the same state at 780 s, after 420 s in A and 360 s in B. The full experiment generates this state and its history from zero once. A standalone revisit without `--prefix` uses the supplied reference prefix. The prefix supplies the observed residuals for causal initialization. Both memory options keep the same residual lags and gate history within each rule. `both` retains the regression statistics from A and B. `only_B` fits the B transitions. Each branch then applies its own corrections and all groups continue their usual update rule. Select `regular`, `order_1`, `order_2` or `order_3`, either `correlation` or `norm`, and either memory option.

In the revisit `result.json`, a branch that completes the requested duration and passes the grid and intersample constraint checks has `eligible` set to true and reports its cost in `measured_cost`. Only an eligible full 420 s branch also populates `revisit_cost`. An ineligible branch leaves both cost fields null.

Each schedule propagates the five-area plant under the branch controller and its prescribed load pulses. `trace.npz` contains the branch states, actions, observed residuals, forecasts and interval costs. Table II scores forecasts on a common trajectory and economic cost on each controller's own trajectory.

## Recalculate the reported results

These commands use the supplied archive. They do not launch a 1200 s simulation or train a model.

| Command | Result and numerical input |
|---|---|
| `python -B -m five_area_lfc.summarize` | Sums the 2400 interval integrals for each of the 13 completed runs in Table I. For the terminated single-regression run in A, it reads the `A_single_event` wind-limit record from the same archive, `data/table_i_intervals.npz`. Also replays the predictors on 2391 common prediction origins per area for the ten lead errors in Fig. 6. |
| `python -B -m five_area_lfc.verify` | Checks the design certificate, actuator margins and scenario B load profile. Recalculates all eight rows of Table II for the periodic and three irregular revisits, using shared residual trajectories for prediction errors and each controller's closed-loop interval costs for network costs. |

Costs in Table I sum frequency, tie-line, thermal and wind terms. Cumulative deviations integrate the five-area Euclidean norm in Hz·s or p.u.·s. Full-run metrics use completed 1200 s runs. From the periodic Table II branches, retaining the first visit reduces cost by 4.78% with correlation allocation and 4.44% with norm-product allocation. A controller's own prediction error and network cost need not have the same ordering.

The Table II check uses the printed precision of four decimal places for RMSE and two for cost. For a separate breakdown of activation by group, run `python -B -m five_area_lfc.revisit_table --activation`.

Use `python -B -m five_area_lfc.summarize --table-i-only` to print only the two Table I scenario blocks, with either the supplied archive or a new batch. The default archive summary also reports per-lead forecast errors.

## Use results from your own runs

Pass `--runs outputs/batch` to read a batch you generated. Give each closed-loop output the name `{case}-{method}` and each revisit output the name `{schedule}-{rule}-{memory}` under that directory. For example:

```console
python -B run.py --case A --method proposed --output outputs/batch/A-proposed
python -B revisit.py --schedule regular --rule norm --memory only_B --output outputs/batch/regular-norm-only_B
```

| Output | Inputs under the batch directory | Command |
|---|---|---|
| Table I | Request 1200 s in A and B for each of `proposed`, `liu`, `wang`, `han`, `zero`, `persistence` and `single`. Keep the stopped A single-regression run and its failure record. | `python -B -m five_area_lfc.summarize --runs outputs/batch --table-i-only` |
| Figs. 3–4 | Completed A and B runs covering at least 60 s for `proposed`, `liu`, `wang` and `han`. | `python -B -m five_area_lfc.plots --runs outputs/batch --figures 3 4 --native --output outputs/deviations` |
| Table II | All 16 eligible 420 s revisit branches: four schedules, both rules and both memories. For each schedule, all RMSEs use the new `correlation-both` residual trajectory and the same recorded initialization prefix used by `revisit.py`. Each cost uses the corresponding branch's interval costs. The command prints the new values. | `python -B -m five_area_lfc.revisit_table --runs outputs/batch` |
| Fig. 5 | The same 16 revisit branches as Table II. | `python -B -m five_area_lfc.plots --runs outputs/batch --figures 5 --native --output outputs/revisit-savings` |
| Fig. 6 | Both completed 1200 s `proposed` runs. For each scenario all four predictors use the local residuals recorded on that run. | `python -B -m five_area_lfc.plots --runs outputs/batch --figures 6 --native --output outputs/forecast-errors` |
| Fig. 7 | Two complete regional timing replays of the proposed controller per scenario. | `python -B -m five_area_lfc.plots --timings outputs/timing --figures 7 --native --output outputs/decision-times` |

To measure the times in Fig. 7 on your CPU, replay each completed Table I trajectory of the proposed controller twice. Run the commands sequentially in separate processes:

```console
python -B -m five_area_lfc.replay_timing --regional --run outputs/batch/A-proposed --output outputs/timing/A_proposed_1.npz
python -B -m five_area_lfc.replay_timing --regional --run outputs/batch/B-proposed --output outputs/timing/B_proposed_1.npz
python -B -m five_area_lfc.replay_timing --regional --run outputs/batch/B-proposed --output outputs/timing/B_proposed_2.npz
python -B -m five_area_lfc.replay_timing --regional --run outputs/batch/A-proposed --output outputs/timing/A_proposed_2.npz
```

The replay checks the generating load, power base, economic weights, wind gains and controller settings against the current configuration. For the proposed controller, the trajectory records the predictor settings, `economic_substeps`, `solver_max_iter` and `local_first_only` in `result.json` under `options`. The timing file carries these settings into Fig. 7. If the source trajectory lacks these solver settings, regenerate the closed loop before timing it. At each step the replay compares all ten returned input components against `sample_input`. A maximum absolute difference above `3e-7` p.u. stops the replay before it writes a timing file.

In each file, `regional_ns` has one row per sampling step and one column per area. Each entry sums the local observation update (from the second step onward) and the complete local control decision. The five areas run serially. The figure checks `timing_conditions`, the 2400 entries in `max_abs_input_error_pu` and the regional times against `cycle_ns` before averaging the 4800 observations per area and scenario. Repeat the timing replay for older timing files missing these fields. Omit `--timings` to plot the original measurements from `A1_regional`, `A2_regional`, `B1_regional` and `B2_regional` in `data/execution_records.npz`.

For Table I and Figs. 3, 4 and 6, keep the generating `data/settings.json`. The reader checks the recorded power base, load profile (including channel phases) and economic weights for each scenario. The five wind power gains must agree across the runs used by each command. Table I also uses the recorded gains to convert rotor current to wind output. For the proposed controller, its predictor ablations and TB-DMPC, the recorded prediction horizon and the common setting must both be ten steps. For Table I and Figs. 3 and 4, the reader checks the CL-MPC prediction horizon and both baseline control horizons against `data/baselines.json`. It reads the control horizon from `options.control_steps` or, for older TB-DMPC runs, from `offline_design.horizon.control_steps`. Regenerate a run that lacks the required settings.

Keep the generating `data/` inputs with each revisit batch. For Table II and Fig. 5, each branch records the six weights used to compute its costs in `result.json` under `economic_weights`. The reader checks all six against `settings.json`. It also checks the branch time, duration, pulse count, region, source profile, tail duration and pulse spacing against `revisit_schedule.json`. The periodic and irregular schedules use the same continuous-feedback integration routine. The reader checks the predictor lag count, ridge coefficient, forecast horizon, residual scales, ordered initialization observations (by checksum), initial state and normalized residual history. Table II uses the verified settings to score the forecasts. To use an older branch that lacks `economic_weights`, the protocol or `predictor_settings`, regenerate that branch. The supplied paper archive can be checked with `python -B -m five_area_lfc.verify`.

With a full batch, `python -B -m five_area_lfc.plots --runs outputs/batch --native --output outputs/batch-figures` draws Figs. 3–6 together. Fig. 6 and the per-lead report in `python -B -m five_area_lfc.summarize --runs` require ten forecast steps. Use the generating settings and region matrices. Both commands check the horizon, lag count, ridge coefficient and four residual scales for each area against `result.json` from both proposed runs. If an older run lacks these settings, regenerate that proposed run for the forecast comparison. The supplied archive can be scored directly without a new run.

## Redraw Figs. 3–7 from the supplied archive

```console
python -B -m five_area_lfc.plots --output outputs/figures
```

| Figure | Output PDF | Data and comparison |
|---|---|---|
| 3 | `frequency-deviation.pdf` | Five-area frequency deviation norm over the first 60 s in A and B. |
| 4 | `tie-line-power-deviation.pdf` | Five-area tie-line power deviation norm over the same 60 s. |
| 5 | `revisit-window-savings.pdf` | Seven consecutive 60 s windows from the common revisit state at 780 s. Within each rule, the saving is the window cost with B history alone minus the cost with A+B history. Points show the periodic return and bars span all four schedules. These are the branch-specific interval costs used in Table II. |
| 6 | `forecast-error-by-lead.pdf` | Percentage change in residual RMSE relative to the correlation predictor at each of ten leads on the common trajectory in each scenario. The scale is symmetric logarithmic beyond ±10%. |
| 7 | `controller-decision-time.pdf` | Mean computation time per sampling step for areas 1–5 of the proposed controller, grouped by scenario. The vertical scale starts at 17 ms for the archived measurements. Labels give the means in milliseconds to two decimal places. |

For the paper typography, install LaTeX with the amsmath and newtx packages and make the LaTeX and dvipng executables available on PATH. Pass `--native` to use Matplotlib fonts with the same plotted data. Use a fresh output directory for each invocation.

## Inputs and scope

- `data/settings.json`, `design.json` and `region_matrices.npz` contain the adopted model, two scenarios, economic weights, full-precision matrices and transformations used by the optimizer. The original precursor storage matrices and mixing coefficient for regenerating the offline design are outside this distribution. Run `python -B -m five_area_lfc.verify` to check these fixed matrices against the theorem and recover the input margins.
- `data/baselines.json` and `cl_mpc_weights.npz` supply the reference controllers' inference settings and trained arrays. CL-MPC checks the fixed `normalization_state` and `normalization_input` scales against those used to train the supplied weights. CL-MPC received three independent excitation histories before the evaluations. The released workflow starts from the adopted trained weights.
- The archived comparisons use the deterministic five-area scenarios from method development. The single-area load is a piecewise linear approximation based on Fig. 4 and the 400 GeV column in the [1979 load study](https://epaper.kek.jp/p79/PDF/PAC1979_5F4066.PDF). The staggered and irregular profiles were designed for the simulations.

The five-state plant follows [the economic LFC study](https://doi.org/10.1109/TII.2025.3594079). The three external controllers are five-area implementations adapted for this comparison. Their source studies describe [tube-based distributed MPC](https://doi.org/10.1109/TPWRS.2023.3277997), [disturbance-observer repetitive control](https://doi.org/10.1109/TCST.2022.3202299) and [continuous-learning MPC](https://doi.org/10.1109/TASE.2026.3652581).
