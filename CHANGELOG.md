# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog, and the project uses semantic versioning.

## [0.1.0] - 2026-12-23

### Added

- Single-hour microgrid simulator with battery efficiency, SoC and power
  limits, generator minimum load and start-up costs, tariffs, export and
  unserved-energy accounting.
- Illustrative microgrid configuration in one frozen dataclass.
- Real hourly Italian load loader (OPSD shape scaled to the configured peak)
  and committed Open-Meteo / ERA5 PV series shipped as package data, plus a
  clearly labelled synthetic year generator and data provenance/validation
  tooling.
- Rule-based controllers (`rule_no_battery`, `rule_self_consumption`,
  `rule_tou`), rolling-horizon MILP controllers (`mpc_milp`,
  `mpc_milp_intraday`, `oracle_mpc`), a full-year LP relaxation lower bound,
  a teaching DP for one day, and an 18-action perfect-information DP
  diagnostic (`oracle_discrete`).
- Causal intraday PV forecast ratio tuned on 2017/2018, forecast-error
  analysis by lead time, and a documented check of the July 2019 generator
  bias.
- Tuned parameters stored in one shared JSON file and loaded by controllers.
- Vectorised NumPy RL environment, 18-action discrete controller set, Double
  DQN training with PyTorch CPU (n-step returns, EMA evaluation, replay
  buffer, reward baseline), pure-NumPy policy inference from small `.npz`
  weights, and a tabular Q-learning teaching example.
- Year benchmark (including five-seed DQN mean/std and cost-component
  breakdown), figures including DQN learning curves, documentation and tests.
- Cost-component accounting and 2018 validation reference numbers for
  same-year gap comparisons.

### Fixed

- PV Open-Meteo radiation labels are shifted to the documented preceding-hour
  convention and validated against PVGIS 2020 data.
- Non-editable installs load PV package data through `importlib.resources`.
