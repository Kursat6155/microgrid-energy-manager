# Microgrid Energy Manager: Rules, Optimisation and Reinforcement Learning Compared

One microgrid, one simulator, one cost function: compare rule-based control,
mathematical optimisation and reinforcement learning on the same unseen year.

[![CI](https://github.com/Kursat6155/microgrid-energy-manager/actions/workflows/ci.yml/badge.svg)](https://github.com/Kursat6155/microgrid-energy-manager/actions/workflows/ci.yml)
![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

**Question:** How close can simple rules, rolling optimisation and learned
control get to a rigorous lower bound on the same unseen year?

**Key result (2019 test year):** The LP lower bound is EUR 601.9k, while the
tuned three-parameter tariff rule costs EUR 616.3k (2.38 % above the bound) and
the best rolling MPC costs EUR 611.1k (1.52 % above the bound), so the tuned
rule comes within 0.9 % of the MPC. The five-seed Double DQN costs EUR 670.2k
(11.34 ± 1.38 % above the bound).

![Cost gap to the LP lower bound](docs/img/cost_gap_to_lower_bound.png)

*Cost gap to the 2019 LP lower bound by controller. Exact costs are in the
short table below; all metrics and the DQN-minus-MPC cost breakdown are in
[`docs/results.md`](docs/results.md).*

<!-- BENCHMARK_TABLE_START -->
| Controller | Total cost (EUR) | Gap to LB (%) |
|---|---:|---:|
| No-battery rule | 715584.65 | 18.88 |
| Self-consumption rule | 690564.05 | 14.72 |
| Tuned tariff rule | 616261.87 | 2.38 |
| MPC, simple forecast | 613611.80 | 1.94 |
| MPC, intraday PV forecast | 611066.18 | 1.52 |
| Oracle MPC | 603628.06 | 0.28 |
| Oracle daily DP | 605751.06 | 0.63 |
| Oracle 18-action DP | 604819.11 | 0.48 |
| Double DQN (5 seeds) | 670186.35 ± 8283.21 | 11.34 ± 1.38 |
| LP lower bound | 601939.50 | 0.00 |
<!-- BENCHMARK_TABLE_END -->

📄 **Project poster:** [PDF](docs/poster/poster.pdf) · [PNG](docs/poster/poster.png) — one-page summary of motivation, method, results and limitations.

## Why

Microgrid controllers are often compared under different physical assumptions,
prices and data years. This repository fixes one illustrative microgrid, one
hourly simulator and one cost function, then scores every controller through
exactly that simulator on the same 2019 test year. Training and tuning use
2017, validation uses 2018, and 2019 is never used for tuning. A full-year LP
relaxation gives a rigorous lower bound, so gaps are measured against a
mathematical reference rather than a hand-picked baseline.

## Reading path

The documentation starts from no prior knowledge and builds to advanced
material. Each section ends with three exercises and short answers; the
answers are checked by tests.

| Document | Level | Prerequisites |
|---|---|---|
| [`docs/00_basics.md`](docs/00_basics.md) | Beginner | None |
| [`docs/01_model.md`](docs/01_model.md) | Intermediate | `docs/00_basics.md` |
| [`docs/02_optimisation.md`](docs/02_optimisation.md) | Advanced | `docs/01_model.md`; basic LP/MILP |
| [`docs/03_reinforcement_learning.md`](docs/03_reinforcement_learning.md) | Advanced | `docs/01_model.md`, `docs/02_optimisation.md`; basic probability and neural networks |
| [`docs/results.md`](docs/results.md) | Reference | Any |

## Install

```bash
pip install git+https://github.com/Kursat6155/microgrid-energy-manager
```

For development (tests and linting):

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

The core package needs only NumPy, SciPy (>= 1.11) and Matplotlib, and imports
without PyTorch. RL training is the optional extra:

```bash
pip install -e ".[rl]"
```

On Windows the `tzdata` timezone database is installed automatically.

## Quickstart

This runs offline on a clearly **illustrative** synthetic week:

```python
from mgems.config import MicrogridConfig
from mgems.controllers import RuleSelfConsumption
from mgems.data import slice_data, synthetic_year
from mgems.runner import simulate

cfg = MicrogridConfig()
week = slice_data(synthetic_year(seed=0), 0, 168)
result = simulate(RuleSelfConsumption(), week, cfg)
metrics = result.metrics(cfg)
print(f"week cost: {result.total_cost:.2f} EUR")
print(f"unserved: {metrics['unserved_kwh']:.2f} kWh")
```

Running that snippet prints:

```text
week cost: 23503.68 EUR
unserved: 0.00 kWh
```

(Those numbers come from the illustrative synthetic generator and are not a
claim about any real microgrid.)

## Features

- **One simulator** (`mgems.sim`): a single `step(state, action)` projects any
  request onto battery power/SoC and generator limits, settles import/export,
  PV curtailment and unserved energy, and returns a full hourly cost breakdown.
- **Illustrative parameters** in one frozen dataclass
  (`mgems.config.MicrogridConfig`): PV, load shape, battery efficiency and wear,
  generator minimum load/start-up, time-of-use tariff and terminal settlement.
- **Data with package-data PV**: Open-Meteo / ERA5 hourly PV files under
  `data/pv/` (also shipped inside the wheel and loaded with
  `importlib.resources`), Italian load rebuilt by `tools/fetch_load.py` from
  OPSD or read from `MGEMS_LOAD_CSV`, and `synthetic_year(seed)` for offline
  tests/CI.
- **Single-source tuned parameters**: `results/tuned_parameters.json` is
  mirrored to package data; `rule_tou`, `mpc_milp`, `mpc_milp_intraday` and
  the RL observations load it, and a test asserts that the files and controller
  defaults agree.
- **Controllers** scored by the same simulator:
  `rule_no_battery`, `rule_self_consumption`, tariff-aware `rule_tou`,
  rolling 24 h `mpc_milp` with simple causal forecasts,
  `mpc_milp_intraday` with a causal intraday PV ratio, perfect-forecast
  `oracle_mpc`, a one-day dynamic-programming teaching controller
  `dp_oracle_day`, an 18-action perfect-information DP diagnostic
  `oracle_discrete`, a full-year LP relaxation `lower_bound_lp`, and the
  five-seed `dqn`.
- **Forecast and diagnostic tooling**: `examples/tune_intraday.py` tunes the
  intraday PV ratio on 2017/2018; `examples/forecast_analysis.py` reports MAE
  by lead time and the July 2019 generator-bias check;
  `examples/reference_2018.py` computes 2018 lower-bound and reference costs.
- **RL tooling**: vectorised NumPy environment matching `mgems.sim.step`,
  18-action discrete set, 81-feature causal observation builder (load and
  intraday PV forecasts), PyTorch CPU Double DQN with n-step returns, replay,
  learning-rate decay and EMA evaluation, pure-NumPy inference from < 1 MB
  `.npz` weights, and a tabular Q-learning toy example checked against DP.
- **Reproducible benchmark and figures**: `examples/benchmark.py --year 2019`
  writes `results/benchmark_2019.csv` and `.json`; `examples/make_figures.py`
  builds the gap chart, summer-week dispatch and DQN learning curves;
  `tools/check_readme.py` fails if the README short table or the
  `docs/results.md` tables drift from the results JSON.
- **Tests and docs**: hand-computed efficiency, clipping, tariff (including a
  DST day), limit, curtailment-order, 3-hour MILP, forecast-ratio, RL
  environment and doc-exercise tests, plus beginner-to-advanced notes in
  `docs/`.

## Results: 2019 test year

All numbers are copied from `results/benchmark_2019.json`, produced by
`examples/benchmark.py --year 2019` (parallel, four workers). The lower bound
is an LP relaxation with perfect information and the same cost terms,
including terminal settlement; it is **a lower bound, not an optimal
controller** and is not a feasible schedule. The DQN row is mean ± std over
five frozen seeds evaluated once on 2019; per-seed costs are in the JSON/CSV.
The full metric table is in [`docs/results.md`](docs/results.md).

![Dispatch of one illustrative summer week](docs/img/summer_week_dispatch.png)

*Illustrative 2019 summer week under the better rolling MPC
(`mpc_milp_intraday`, 15–21 July): stacked supply above zero (PV, battery
discharge, generator, grid import), load line, battery charging and grid
export below zero, battery SoC and local time-of-use tariff. PV data are
Open-Meteo / ERA5 reanalysis. Generated by `examples/make_figures.py`.*

The intraday PV ratio lowers short-lead PV MAE and cuts the simple MPC's 2019
cost from EUR 613.6k to EUR 611.1k, but the tuned three-parameter tariff rule
still comes close. `oracle_discrete`, which uses the same 18 actions as the
DQN with perfect information, has a 0.48 % gap to the lower bound (EUR 604.8k);
most of the DQN gap lies elsewhere.

## Reinforcement learning

**On the 2019 test year the DQN is clearly worse than `mpc_milp` and worse
than the simple three-parameter `rule_tou`.** Across five frozen seeds its
mean cost is EUR 670.2k ± 8.3k (sample std, ddof=1; min EUR 656.5k, max
EUR 677.8k; gap to the LP bound 11.34 ± 1.38 %), versus EUR 611.1k (gap
1.52 %) for `mpc_milp_intraday` and EUR 616.3k (gap 2.38 %) for `rule_tou`. It
beats `rule_self_consumption` (EUR 690.6k) and `rule_no_battery` (EUR 715.6k).
All five seeds are reported; none was dropped.

The measured cost breakdown against `mpc_milp_intraday` is in
`docs/results.md`: higher grid import (+EUR 71.8k) dominates, partly offset by
more export revenue (-EUR 9.4k), less battery wear (-EUR 4.8k) and less fuel
(-EUR 3.7k), with extra start-up (+EUR 2.7k), unserved energy (+EUR 1.3k) and
no-load (+EUR 1.3k). The 0.44 MWh/year unserved energy costs EUR 1,326, about
2 % of the total difference, so it is minor. `oracle_discrete` shows that the
coarse 18-action table itself accounts for at most a 0.48 % gap to the LP bound
(EUR 2.9k); the remaining EUR 65.4k between the DQN and `oracle_discrete` comes
from causal forecasting, function approximation and learning. Pure-NumPy DQN
inference takes 0.31 ms per decision versus 69.7 ms for `mpc_milp_intraday`:
the DQN is much faster to run but costs more to operate.

The improved training protocol uses the intraday forecast as input, batch 512,
a 150k replay buffer, n-step returns (`n = 3`), learning-rate decay, slower
target sync, a reward baseline and EMA weights. It is selected only by 2018
cost. A first DQN version had already been evaluated once on 2019 (mean
EUR 671.1k ± 6.5k, gap 11.49 ± 1.08 %) before this improved version, and 2019
was not used to choose the improvements. On 2018 the two versions are
equal in practice (EUR 707.0k each); the 2019 result above is from the improved
version.

In all five seeds the 2018 cost is lowest at 20,000 updates and then rises
as training on 2017 continues, which is consistent with overfitting to a single
training year. The MPC reaches a 1.52 % gap with the same forecasts, so forecast
quality alone does not explain the DQN result. Details, per-seed tables, learning curves, the toy tabular check and
the same-year 2018/2019 gap comparison are in
[`docs/03_reinforcement_learning.md`](docs/03_reinforcement_learning.md).

![Double DQN learning curves on 2018 validation cost](docs/img/dqn_learning_curves.png)

## Assumptions and limitations

- Every parameter in `MicrogridConfig` is **illustrative**, not a real site
  measurement or contract.
- One-node microgrid with no network constraints; hourly deterministic energy
  balance.
- Tariff bands are an illustrative Italian F1/F2/F3-like structure in local
  `Europe/Rome` time. **Public holidays are ignored** and treated like ordinary
  weekdays. DST is handled by the timezone database.
- PV curtailment is free; unserved energy costs 3 EUR/kWh; the terminal
  settlement is 0.15 EUR/kWh of SoC difference.
- Non-oracle controllers see only history, current state and the current hour's
  load/PV measurement (current-hour measurement is assumed available). Only
  controllers named `oracle_*` (and the oracle DP) see future load/PV.
- Load is scaled per calendar year so its annual maximum is 1000 kW: this is a
  unit/scaling choice using the same year's peak, not a forecast input. The
  national load shape is smoother than a real site's load, so forecasting here
  is easier than in practice.
- `rule_tou` thresholds, the MPC terminal value and the intraday PV ratio were
  tuned on 2017/2018 only; 2019 was never used for tuning. `lower_bound_lp` is
  an LP relaxation; its fractional generator hours and starts are not a
  schedule. `dp_oracle_day` discretises SoC on a grid, and `oracle_discrete`
  uses a 2.5 kWh SoC grid with the 18 DQN actions.
- The intraday PV correction was prompted by a July 2019 dispatch figure that
  showed the generator running during a PV surplus, and the tariff rule was
  redesigned after an early 2019 benchmark run. All their parameters were then
  chosen on 2017/2018, but 2019 is therefore not a fully blind test for these
  design choices.
- The selected intraday-correction parameters lie on the edge of the search
  grid, so a slightly better setting may exist outside it.
- PV data are Open-Meteo / ERA5 reanalysis converted and calibrated against
  PVGIS 2020 annual yield; they are not PVGIS output or a site measurement.
  Open-Meteo data are licensed CC BY 4.0. Contains modified Copernicus Climate
  Change Service information. Neither the European Commission nor ECMWF is
  responsible for any use of this information.
- RL training uses 168 h random 2017 windows with random initial SoC, reward
  `-(hourly_cost - 70 EUR) / 100`, and bootstraps time-limit truncation;
  terminal settlement enters only in full-year evaluation. The improved
  training protocol barely changes 2018 validation cost relative to the first
  DQN version, and the DQN remains well behind the MPC and the tuned rule.

## Project structure

```text
src/mgems/
  config.py        frozen illustrative MicrogridConfig
  sim.py           single-hour simulator and cost breakdown
  tariff.py        Europe/Rome F1/F2/F3 bands and prices
  data.py          load loader, package-data PV loader, synthetic_year
  forecast.py      causal simple and intraday PV forecasts shared by MPC and RL
  runner.py        rolling simulation loop, Observation and cost components
  controllers.py   rule controllers, mpc_milp, mpc_milp_intraday, oracle_mpc
  milp.py          HiGHS MILP formulation
  lp.py            full-period LP relaxation lower bound
  dp.py            one-day SoC-grid DP teaching module
  discrete.py      18-action perfect-information DP diagnostic
  report.py        README/results table formatters and display names
  tuned.py         shared tuned-parameter loader
  rl/
    env.py         vectorised NumPy environment matching sim.step
    actions.py     18 discrete actions incl. follow-net-load
    observations.py 81-feature causal observation builder
    dqn.py         Double DQN training (PyTorch CPU, optional import)
    numpy_policy.py pure-NumPy inference and DQNController
    tabular.py     tabular Q-learning toy example
    weights/       five small committed dqn_seed*.npz files
  data/pv/         package-data copy of committed PV CSVs
data/pv/           committed Open-Meteo/ERA5 PV CSVs and SOURCES.md
tools/
  fetch_load.py    rebuilds git-ignored OPSD load CSV
  fetch_openmeteo.py  builds committed Open-Meteo/ERA5 PV series
  validate_pv_2020.py 2020 PV time-alignment/calibration validation
  fetch_pvgis.py   optional alternative PVGIS fetcher (different filenames)
  train_rl.py      2018-selected RL training/validation protocol
  check_readme.py  README and docs/results.md consistency check
examples/
  benchmark.py     parallel year benchmark (incl. five-seed DQN)
  make_figures.py  gap chart, dispatch and DQN learning curves
  quickstart.py    offline quickstart
  tune_tou.py      rule_tou 2017 tuning + 2018 confirmation
  tune_mpc.py      MPC terminal value 2017/2018 tuning
  tune_intraday.py intraday PV ratio 2017/2018 tuning
  forecast_analysis.py forecast MAE by lead and July 2019 check
  reference_2018.py 2018 lower-bound and reference costs
tests/             pytest suite with hand-computed and RL tests
docs/              basics, model, optimisation, RL notes, results and figures
results/           benchmark, tuned parameters, PV validation, RL logs, 2018 refs
```

## Related projects

- [grid-operator-sim](https://github.com/Kursat6155/grid-operator-sim): frequency, cascades and a year of grid operation, with a [browser game](https://kursat6155.github.io/grid-operator-sim/).
- [italy-load-forecasting](https://github.com/Kursat6155/italy-load-forecasting): day-ahead forecasting of Italian electricity demand.
- [robust-energy-design](https://github.com/Kursat6155/robust-energy-design): sizing a green hydrogen plant when costs and weather are uncertain.
- [outguess-the-machine](https://github.com/Kursat6155/outguess-the-machine): guard three gates against an attacker that learns your habits

All projects by topic: [topic explorer](https://kursat6155.github.io/strategos-portfolio/).

## Related simulations

- [Reinforcement Learning](https://eigenarium.com/en/sim/reinforcement-learning/): Q-learning and value iteration on a grid you can repaint.
- [Neural Network](https://eigenarium.com/en/sim/neural-network/): how the network inside a deep Q-learning agent is trained.

[Eigenarium](https://eigenarium.com/en/) is my free, open collection of interactive science simulations.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). In short: keep the simulator as the
single scoring authority, add tests with hand-computed or textbook references,
never invent benchmark numbers, label illustrative data, and run
`ruff check .`, `pytest -q`, every script in `examples/`, and
`python tools/check_readme.py` before proposing a change.

## Citation

If you use this software, please cite it with the metadata in `CITATION.cff`:

```bibtex
@software{deniz_mgems_2026,
  author = {Deniz, K{\"u}r{\c{s}}at},
  title = {microgrid-energy-manager (mgems)},
  version = {0.1.0},
  date = {2026-12-23},
  url = {https://github.com/Kursat6155/microgrid-energy-manager}
}
```

## Author

**Kürşat Deniz** — [GitHub](https://github.com/Kursat6155) ·
[website](https://kursatdeniz.me)

Released under the MIT License.
