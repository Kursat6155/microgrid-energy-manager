# 01 — The microgrid model

**Level:** Intermediate. Prerequisite: [`docs/00_basics.md`](00_basics.md).

This document explains the physical and economic model used by every
controller, and the data that drive it. If you are new to microgrid
scheduling, read the intuition first; the equations follow. All parameter
values are **ILLUSTRATIVE teaching values**, not measurements from a real
installation.

## 1. The one-hour picture

The microgrid has four resources:

1. a PV plant,
2. a battery,
3. a gas generator, and
4. a grid connection.

At each hour the controller chooses two numbers:

* battery AC power `b` in kW, positive for **discharge** and negative for
  **charge**;
* generator setpoint `g` in kW, with `g = 0` meaning off.

The simulator then projects the request onto the feasible set and balances
supply and demand. Every controller in the package is scored by this same
simulator, so differences in results come from control decisions, not from
different accounting.

### 1.1 Configuration (ILLUSTRATIVE)

The frozen dataclass `mgems.config.MicrogridConfig` contains all parameters:

| Parameter | Value | Unit | Note |
|---|---:|---|---|
| time step | 1 | h | hourly model |
| PV peak | 1500 | kWp | PV power is per-kWp output times 1500 |
| load annual peak | 1000 | kW | national shape scaled so calendar-year max = 1000 kW |
| battery capacity | 2000 | kWh | rated energy |
| battery AC power | 500 | kW | charge or discharge limit |
| one-way efficiency | 0.95 | – | both charging and discharging |
| SoC limits | 10–90 | % | 200–1800 kWh |
| initial SoC | 50 | % | 1000 kWh |
| battery wear | 0.02 | EUR/kWh | per kWh of AC throughput (charge + discharge) |
| generator range | 160–400 | kW | off, or on within these limits |
| fuel | 0.17 | EUR/kWh | per kWh generated while on |
| no-load cost | 4 | EUR/h | while on |
| start-up cost | 20 | EUR | when transitioning off → on |
| initial generator state | off | – | |
| grid import / export limits | 800 / 800 | kW | |
| import tariff | 0.28 / 0.22 / 0.15 | EUR/kWh | F1 / F2 / F3, local Europe/Rome time |
| export price | 0.08 | EUR/kWh | all hours |
| unserved energy penalty | 3 | EUR/kWh | for demand not served |
| PV curtailment | free | – | allowed |
| terminal settlement | 0.15 | EUR/kWh | `(SoC_start − SoC_end) × 0.15` added to cost |

### 1.2 Hourly energy balance

Let `L` be load, `P_av` available PV, `P_use` used PV, `P_curt` curtailed PV,
`b_dis` discharge, `b_ch` charge, `g` generator output, `I` grid import,
`E` grid export and `U` unserved energy (all in kW for a 1 h step). The balance
is

```
P_use + g + b_dis + I + U = L + b_ch + E .
```

`U` is the part of demand that could not be met; it acts like a very
expensive slack supply and incurs 3 EUR/kWh. The simulator checks the residual

```
residual = (P_use + g + b_dis + I) − ((L − U) + b_ch + E)
```

and tests require `|residual| < 1e-6 kW` every hour.

### 1.3 Battery projection and efficiency

Efficiency is applied on the AC side in the natural direction:

* **charging** at AC power `c ≥ 0`: internal energy rises by `η_ch · c · Δt`;
* **discharging** at AC power `d ≥ 0`: internal energy falls by `d · Δt / η_dis`.

With `η_ch = η_dis = 0.95`, 100 kWh of AC charging stores 95 kWh, and
discharging those 95 kWh returns `0.95 × 95 = 90.25 kWh` AC. This is the
round-trip efficiency `0.95² = 0.9025` tested in the test suite.

The simulator clips any request to the power limit and to the remaining SoC
headroom:

```
0 ≤ d ≤ min(500, (SoC − SoC_min) · η_dis / Δt)
0 ≤ c ≤ min(500, (SoC_max − SoC) / (η_ch · Δt))
```

One hour uses at most one direction in the rule-based controllers; an action
is a single signed scalar. The MILP adds a binary direction variable to
prevent simultaneous charge and discharge.

### 1.4 Generator projection

A request `g ≤ 0` means off. A positive request is clipped into
`[160, 400]` kW, so a request of 50 kW actually runs the machine at 160 kW.
While on, the hourly generator cost is

```
C_gen = 0.17 · g · Δt + 4 · Δt + 20 · 1[start-up at this hour].
```

The start-up term is billed once when the previous state was off and the
current request is on. Turning the generator off costs nothing extra.

### 1.5 Grid, curtailment and settlement order

The grid has separate 800 kW import and export limits. If the projected
balance has a deficit, the simulator imports up to 800 kW and records the rest
as unserved energy.

If there is a surplus, the settlement order is fixed and matters for the cost
breakdown:

1. export up to 800 kW (earning 0.08 EUR/kWh);
2. curtail PV for free;
3. reduce the generator towards its minimum 160 kW (while it stays on);
4. reduce battery discharge.

This order is implemented directly in `mgems.sim.step` and verified by tests.

### 1.6 Tariffs and local time

Tariffs are defined by the **local clock hour at the start of the hour** in
the `Europe/Rome` timezone:

* **F1**: Monday–Friday, 08:00–19:00 (hours 8..18), 0.28 EUR/kWh;
* **F2**: Monday–Friday 07:00–08:00 and 19:00–23:00, Saturday 07:00–23:00,
  0.22 EUR/kWh;
* **F3**: all other hours, including all of Sunday, 0.15 EUR/kWh.

Public holidays are **ignored**: they are treated like ordinary weekdays.
Daylight-saving transitions are honoured through the timezone database
(`zoneinfo`), so the UTC hour that maps to 08:00 local changes between CET and
CEST. All data indices are UTC hour starts with exactly 8760 hours per
calendar year (2017–2019 are non-leap years).

### 1.7 Terminal settlement

The simulator adds

```
C_terminal = 0.15 · (SoC_start − SoC_end)
```

once at the end of the simulated period (for the benchmark, the whole year).
If the battery finishes below its starting energy, the term is a positive cost;
if it finishes higher, it is a credit. This prevents a controller from treating
the battery as a free mine of energy.

## 2. Data

### 2.1 Load

The load shape is the Italian national load from the OPSD time-series package
(2020-10-06 release, column `IT_load_actual_entsoe_transparency`, UTC hour
starts). The original file is not committed. `tools/fetch_load.py` rebuilds
the git-ignored `data/load/italy_load_hourly.csv`, and the loader also accepts
the environment variable `MGEMS_LOAD_CSV` pointing to an equivalent file with
columns `utc_timestamp,load_mw`. If the variable is unset, the loader reads
`./data/load/italy_load_hourly.csv` relative to the current working directory.

For each calendar year the series is scaled by **its own annual maximum** so
that the maximum equals 1000 kW. This is a unit/scaling choice (an arbitrary
capacity reference), not a forecast input; it uses the same calendar year's
peak only to fix the scale of the illustrative microgrid. Missing hours are
reported on stderr; only consecutive gaps of at most 3 h are linearly
interpolated (and the count is printed). Edge gaps or longer gaps raise an
error rather than being filled silently. The 2017–2019 years used here had 0
missing hours.

**Modelling note:** national aggregated load is much smoother and more
predictable (daily/weekly/seasonal patterns) than the load of a single site.
Forecasting is therefore easier on this shape than it would be in practice for
a real microgrid.

### 2.2 PV (Open-Meteo / ERA5 reanalysis)

The committed hourly PV series in `data/pv/genova_<year>.csv` (mirrored as
package data in `src/mgems/data/pv/`) come from the **Open-Meteo historical
weather archive API** using the **ERA5** reanalysis model: hourly
`global_tilted_irradiance` at fixed tilt 35°, azimuth 0° (south), and
`temperature_2m`, at latitude 44.41, longitude 8.93 for 2017, 2018 and 2019.
They are not PVGIS output.

Attribution and licence: Open-Meteo historical weather API data are licensed
under CC BY 4.0. Contains modified Copernicus Climate Change Service
information. Neither the European Commission nor ECMWF is responsible for any
use of this information. Full request URLs and provenance are in
`data/pv/SOURCES.md`.

**Time-label handling.** The Open-Meteo documentation states that
`global_tilted_irradiance` is the **mean of the preceding hour**. Open-Meteo
labels that mean with the end of the interval. `tools/fetch_openmeteo.py`
therefore requests one extra day and shifts the series by one label so that
row timestamp `t` is the mean over `[t, t+1)`. Temperature is paired at the
same end-of-interval label. `tools/validate_pv_2020.py` verifies this against
the real PVGIS v5.3 Genova 2020 series (labels at `hh:30`, mapped to the UTC
hour start) and saves `results/pv_validation_2020.json`:

| Lag (h) | Correlation | Calibrated RMSE (W/kWp) |
|---:|---:|---:|
| −2 | 0.793066 | 147.12 |
| −1 | 0.936403 | 81.64 |
| **0** | **0.990233** | **32.27** |
| +1 | 0.923956 | 89.25 |
| +2 | 0.772610 | 154.21 |

Lag 0 is the best, confirming the alignment. The uncalibrated model yields
about 1322 kWh/kWp in 2020 versus about 1389 kWh/kWp for PVGIS; the
calibration factor recomputed as their ratio is 1.0510 (also matching the
annual yield after calibration). The conversion is a NOCT cell-temperature
model with
14 % system loss:

```
T_cell = T_air + (GTI / 800) · 25
P_W = max(0, GTI / 1000 · (1 − 0.14) · (1 − 0.004 · (T_cell − 25))) · 1000
      · calibration_factor
```

`P_W` is AC output in W for 1 kWp; the configured 1500 kWp plant multiplies it
by 1500 / 1000. `tools/fetch_pvgis.py` remains an optional alternative
fetcher that writes PVGIS output to different filenames
(`data/pv/pvgis_genova_<year>.csv`) without overwriting the committed
Open-Meteo files.

### 2.3 Synthetic year

`mgems.data.synthetic_year(seed)` builds a deterministic **illustrative**
load/PV year without network access, used by tests, CI and the quickstart. Its
daily, weekly and seasonal patterns are simple teaching shapes, not data.

## 3. Information available to controllers

A non-oracle controller receives only:

* calendar information (timestamps and the deterministic tariff schedule),
* current battery SoC and generator state,
* load and PV history for hours `< t`,
* the current hour's load and PV measurement (assumed available at the start
  of hour `t`).

Only controllers whose class is explicitly named `oracle_*` (or the oracle DP
controller) see future load and PV. A test changes all load/PV after an
arbitrary hour and verifies that no non-oracle controller changes any earlier
action.

## 4. Assumptions and limitations

* One-node microgrid, no network constraints or losses besides battery
  efficiency.
* Deterministic, known prices; no demand charges, taxes or inflation.
* Public holidays are ignored; the tariff is only an illustrative F1/F2/F3
  structure.
* Battery wear is a linear function of AC throughput; no depth-of-discharge or
  cycling non-linearity is modelled.
* The generator is a simple on/off unit with constant minimum load, constant
  fuel rate and constant start-up cost.
* The current-hour load and PV measurement assumption is optimistic compared
  with a setting where only forecasts are available at the start of the hour.
* Load scaling uses the same calendar year's annual maximum; national load is
  smoother than a real site's, so forecasting is easier here than in practice.
* The PV series is ERA5 reanalysis converted to AC output and calibrated once
  against PVGIS 2020 annual yield; it is not a site measurement or PVGIS data.
* The `load_year` interpolation rule only fills gaps of at most 3 h and
  refuses larger gaps.

## 5. Exercises

1. A battery charges 200 kWh AC at a one-way efficiency of 0.95 and later
   discharges all the stored energy around the cycle at the same one-way
   efficiency. How much AC energy comes out and what is the wear cost at
   0.02 EUR/kWh of AC throughput?
2. A Monday hour starts at 06:30 UTC on 7 January 2019. What tariff band and
   import price apply in local `Europe/Rome` time?
3. The generator is off. At F1 price 0.28 EUR/kWh a controller requests 50 kW
   from the generator with load 300 kW and zero PV. What output, grid import
   and hourly cost result?

### Short answers

1. Stored energy `0.95 × 200 = 190 kWh`; AC output `0.95 × 190 = 180.5 kWh`.
   Throughput `200 + 180.5 = 380.5 kWh`; wear `0.02 × 380.5 = 7.61 EUR`.
2. 06:30 UTC is 07:30 CET (winter), so the local hour starting at 07:00 is
   **F2** at 0.22 EUR/kWh.
3. The 50 kW request is projected to the 160 kW minimum. Grid import is
   `300 − 160 = 140 kW`. Cost is
   `140 × 0.28 + 160 × 0.17 + 4 + 20 = 39.2 + 27.2 + 24 = 90.40 EUR`.
