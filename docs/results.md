# Results

All numbers in the benchmark tables are copied from `results/benchmark_2019.json`,
produced by `examples/benchmark.py --year 2019`. The lower bound is an LP
relaxation with perfect information and the same cost terms, including
terminal settlement; it is **a lower bound, not an optimal controller** and is
not a feasible schedule. `dqn` is the mean and sample standard deviation over
five frozen seeds evaluated once on 2019; all seeds are stored in the JSON/CSV.

## Full 2019 benchmark

<!-- RESULTS_TABLE_START -->
| Controller code | Total cost (EUR) | Gap to LB (%) | Import (MWh) | Export (MWh) | Curtailed (MWh) | Unserved (MWh) | Gen hours | Gen starts | Battery EFC | Solve time (s) | Per decision (ms) | Max residual (kW) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rule_no_battery | 715584.65 | 18.88 | 3625.18 | 320.02 | 0.02 | 0.00 | 273.0 | 108.0 | 0.0 | 0.3 | 0.035 | 1.14e-13 |
| rule_self_consumption | 690564.05 | 14.72 | 3387.96 | 55.39 | 0.00 | 0.00 | 258.0 | 103.0 | 126.1 | 0.3 | 0.032 | 2.27e-13 |
| rule_tou | 616261.87 | 2.38 | 2252.21 | 167.78 | 0.02 | 0.00 | 3519.0 | 576.0 | 207.1 | 0.3 | 0.038 | 2.27e-13 |
| mpc_milp | 613611.80 | 1.94 | 2260.99 | 153.00 | 0.00 | 0.00 | 3632.0 | 464.0 | 261.1 | 610.7 | 69.719 | 4.77e-12 |
| mpc_milp_intraday | 611066.18 | 1.52 | 2259.30 | 112.63 | 0.00 | 0.00 | 3477.0 | 453.0 | 271.3 | 610.5 | 69.687 | 2.29e-11 |
| oracle_mpc | 603628.06 | 0.28 | 2187.45 | 55.42 | 0.00 | 0.00 | 3495.0 | 456.0 | 286.0 | 579.4 | 66.143 | 4.55e-11 |
| dp_oracle_day | 605751.06 | 0.63 | 2181.51 | 63.45 | 0.00 | 0.00 | 3578.0 | 445.0 | 279.7 | 11.4 | 1.304 | 2.27e-13 |
| oracle_discrete | 604819.11 | 0.48 | 2168.11 | 56.51 | 0.00 | 0.00 | 3441.0 | 455.0 | 280.0 | 51.7 | 5.906 | 2.27e-13 |
| dqn | 670186.35 ± 8283.21 | 11.34 ± 1.38 | 2386.56 | 229.89 | 0.26 | 0.44 | 3798.8 | 588.4 | 211.2 | 2.7 | 0.313 | 2.27e-13 |
| lower_bound_lp | 601939.50 | 0.00 | 2156.94 | 55.39 | 0.00 | 0.00 | 3322.1 | 486.3 | 267.7 | 1.5 | n/a | n/a |
<!-- RESULTS_TABLE_END -->

`gap_to_lb_pct = 100 × (total_cost − lower_bound) / |lower_bound|`.
Battery equivalent full cycles are `(AC charge + AC discharge) / (2 × 2000 kWh)`.
Solve time is wall-clock time for the full year in the benchmark; per-decision
time (DQN and MPC) is in the JSON/CSV.

## Cost breakdown: Double DQN minus the best MPC

<!-- BREAKDOWN_TABLE_START -->
| Cost component (EUR) | Double DQN | MPC, intraday PV forecast | Difference |
|---|---:|---:|---:|
| Import | 433403.97 | 361598.94 | +71805.03 |
| Export revenue | -18391.06 | -9010.11 | -9380.94 |
| Fuel | 209970.40 | 213713.87 | -3743.47 |
| No-load | 15195.20 | 13908.00 | +1287.20 |
| Start-up | 11768.00 | 9060.00 | +2708.00 |
| Battery wear | 16894.15 | 21702.98 | -4808.83 |
| Unserved energy | 1326.37 | 0.00 | +1326.37 |
| Terminal settlement | 19.32 | 92.50 | -73.18 |
| **Total** | **670186.35** | **611066.18** | **+59120.17** |
<!-- BREAKDOWN_TABLE_END -->

The difference is split into import, export revenue (shown as a negative
contribution), fuel, no-load, start-up, battery wear, unserved energy and
terminal settlement. The component differences add to the total difference;
the exact check is also enforced by `examples/benchmark.py`.

## Forecast errors by lead time (2019)

Computed by `examples/forecast_analysis.py` and saved in
`results/forecast_analysis_2019.json` (`n_windows = 8737`).
Lead `j` is the forecast made at the start of an hour for hour `t + j`.

| Lead (h) | Load MAE (kW) | PV MAE, simple (kW) | PV MAE, intraday (kW) |
|---:|---:|---:|---:|
| 1 | 19.6 | 69.8 | 36.6 |
| 2 | 20.4 | 70.0 | 44.1 |
| 3 | 21.2 | 70.2 | 51.3 |
| 4 | 21.9 | 70.4 | 57.3 |
| 5 | 22.6 | 70.5 | 62.1 |
| 6 | 23.2 | 70.7 | 65.9 |
| 7 | 23.8 | 70.8 | 68.6 |
| 8 | 24.4 | 70.8 | 70.1 |
| 9 | 25.0 | 70.7 | 70.8 |
| 10 | 25.5 | 70.6 | 70.7 |
| 11 | 26.0 | 70.5 | 70.7 |
| 12 | 26.5 | 70.3 | 70.3 |
| 13 | 27.0 | 70.1 | 70.1 |
| 14 | 27.5 | 69.9 | 69.9 |
| 15 | 28.0 | 69.8 | 70.0 |
| 16 | 28.4 | 69.7 | 70.0 |
| 17 | 28.9 | 69.7 | 70.1 |
| 18 | 29.3 | 69.7 | 70.2 |
| 19 | 29.7 | 69.7 | 70.3 |
| 20 | 30.1 | 69.7 | 70.4 |
| 21 | 30.6 | 69.7 | 70.4 |
| 22 | 31.0 | 69.7 | 70.5 |
| 23 | 31.5 | 69.7 | 70.6 |

The intraday ratio improves short leads and decays back to the simple forecast
at larger leads.

## 2018 validation references

Computed by `examples/reference_2018.py` and saved in
`results/reference_2018.json`; no 2019 data are read by that script.

| Controller | 2018 cost (EUR) | Gap to 2018 LP bound (%) | Solve time (s) |
|---|---:|---:|---:|
| `lower_bound_lp` | 659413.79 | 0.00 | 1.1 |
| `rule_tou` | 674212.61 | 2.24 | 0.1 |
| `mpc_milp` | 669275.47 | 1.50 | 642.6 |
| `mpc_milp_intraday` | 667046.49 | 1.16 | 644.0 |

## Data note

The committed PV series are **Open-Meteo / ERA5 reanalysis** hourly
`global_tilted_irradiance` and `temperature_2m` at Genova (44.41, 8.93), fixed
tilt 35° south, converted with a NOCT cell-temperature model, 14 % system loss
and calibration factor 1.051015. Open-Meteo data are licensed CC BY 4.0.
Contains modified Copernicus Climate Change Service information. Neither the
European Commission nor ECMWF is responsible for any use of this information.
Open-Meteo radiation is the mean of the preceding hour; labels are shifted so
each row is the mean over `[t, t+1)`. Validation against PVGIS 2020 gives lag 0
as the best lag (correlation 0.990233, RMSE 32.27 W/kWp; calibrated 2020 yield
1389.16 kWh/kWp vs 1321.73 uncalibrated); see `results/pv_validation_2020.json`.
See `data/pv/SOURCES.md` for request URLs and provenance. The load file is not
committed; the loader reads `MGEMS_LOAD_CSV` or
`./data/load/italy_load_hourly.csv`, rebuilt by `tools/fetch_load.py`.
