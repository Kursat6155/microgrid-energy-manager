# 02 — Rules, forecasts, optimisation and bounds

**Level:** Advanced. Prerequisite: [`docs/01_model.md`](01_model.md) and comfort
with linear programming and mixed-integer programming basics.

This document moves from simple rules to mathematical optimisation. All
controllers are evaluated on the same simulator and cost function described in
`docs/01_model.md`.

Notation: `t` indexes hours, `H` is the horizon, `Δt = 1 h`, `p_t` is the
import price, `e_t` is stored energy at the end of hour `t`, and the battery
wear cost is `0.02 EUR/kWh` of AC charge plus discharge energy.

## 1. Rule-based controllers

### 1.1 `rule_no_battery`

The battery is idle. With net load `N = L − P`, the generator is requested only
when `N` exceeds the 800 kW import limit:

```
g = clip(N − 800, 160, 400)   if N > 800, else 0.
```

PV surplus is exported up to 800 kW and the rest is curtailed for free.

### 1.2 `rule_self_consumption`

The battery absorbs PV surplus and discharges to cover a deficit:

```
b = max(−500, N)   if N < 0   (charge)
b = min( 500, N)   if N ≥ 0   (discharge)
```

After estimating the feasible battery response to the SoC limits, the rule
again starts the generator only if the remaining deficit exceeds the import
limit. It has no tariff awareness.

### 1.3 `rule_tou`

This rule adds time-of-use awareness and makes the generator decision from
**net load before the battery**, so the battery is never drained first before
the generator is considered:

* in **F3** it absorbs PV surplus and night-charges from the grid towards a
  target SoC fraction `s_target` of rated capacity, capped so that charging
  does not push the residual beyond the import limit;
* in **F1** and **F2** separately, let `N = L − P` be net load before the
  battery and `θ_band` the band's threshold. If `N ≥ θ_band`, the generator is
  requested at `g = min(400, max(160, N))` and the battery covers the
  remaining deficit `max(0, N − g)` (still subject to its power/SoC limits).
  If `N < θ_band`, the rule behaves like self-consumption: the battery covers
  a deficit or absorbs a surplus;
* outside the threshold branch the generator still runs if needed to respect
  the 800 kW import limit.

The three parameters are tuned by grid search on **2017 only**, then confirmed
on **2018** and never tuned on 2019. The search evaluates 2,312 combinations
over `s_target`, F1 threshold and F2 threshold, widening the grid when the best
value sits on an edge. Selected values (`results/tuned_parameters.json`,
loaded by the controller): `f3_target_soc = 0.60`,
`f1_gen_threshold_kw = 120 kW`, `f2_gen_threshold_kw = 200 kW`. The 2017
training cost is about EUR 668.7k and the 2018 confirmation cost about
EUR 674.2k. `examples/tune_tou.py` reproduces the search and never reads 2019.

The single source of defaults is `src/mgems/tuned_parameters.json`, mirrored
from `results/tuned_parameters.json` by the tuning scripts; a test asserts that
the files and controller defaults agree.

## 2. Rolling-horizon MILPs

At every hour the controllers solve a 24 h mixed-integer linear programme with
HiGHS via `scipy.optimize.milp` and apply only the first-hour action.

### 2.1 Decision variables and binaries

For each hour `k = 0, …, H−1`:

* continuous: grid import `I_k ≥ 0`, export `E_k ≥ 0`, used PV `PV_k ≥ 0`,
  charge `C_k ≥ 0`, discharge `D_k ≥ 0`, generator output `G_k ≥ 0`,
  unserved `U_k ≥ 0`, stored energy `e_k`;
* binary: generator on `u_k ∈ {0,1}`, start-up `s_k ∈ {0,1}`, and battery
  direction `z_k ∈ {0,1}` (`z_k = 1` allows discharge).

### 2.2 Constraints

Energy balance, with forecast load `L̂_k` and forecast PV `P̂_k`:

```
PV_k + G_k + D_k + I_k + U_k = L̂_k + C_k + E_k
```

Battery dynamics:

```
e_k = e_{k−1} + η_ch C_k Δt − D_k Δt / η_dis
SoC_min ≤ e_k ≤ SoC_max,   e_{-1} = SoC_current
```

Battery direction (prevents simultaneous charge and discharge):

```
D_k ≤ 500 z_k,     C_k ≤ 500 (1 − z_k)
```

Generator limits and start-up:

```
160 u_k ≤ G_k ≤ 400 u_k
s_k ≥ u_k − u_{k−1},   u_{-1} = generator_on_current,   s_k ∈ {0,1}
```

Bounds: `I_k ≤ 800`, `E_k ≤ 800`, `PV_k ≤ P̂_k`, `C_k, D_k ≤ 500`.

### 2.3 Objective

```
min  Σ_k [ p̂_k Δt I_k − 0.08 Δt E_k + 0.02 Δt (C_k + D_k)
           + 0.17 Δt G_k + 4 Δt u_k + 20 s_k + 3 Δt U_k ]
     − v_terminal · e_{H−1}
```

The last term is a credit `v_terminal` per kWh left in the battery at the end
of the 24 h horizon. Tuning on four sample weeks from **2017/2018 only** (never
2019) selected `v_terminal = 0.15 EUR/kWh`; the tuned value is stored in
`results/tuned_parameters.json` and loaded by the controllers. See
`examples/tune_mpc.py`.

### 2.4 Forecasts

Only information available at the start of hour `t` is used (implemented in
`mgems.forecast`, shared with the RL observation builder).

**Load** (`forecast_load_pv`): same hour one week earlier, multiplied by a
level factor `mean(actual last 24 h) / mean(same 24 h one week earlier)` once
192 h of history exist. Early-year substitutes use the same hour one day
earlier, then the current-hour load; lead 0 uses the current measurement.

**Simple PV forecast** (`mpc_milp`): let `S_t(j)` be the average of the same
hour over the previous three available days,

```
PV̂_t(j) = mean( PV_{t+j−24}, PV_{t+j−48}, PV_{t+j−72} ),   j = 1, …, 23
PV̂_t(0) = measured PV_t.
```

**Intraday-corrected PV forecast** (`mpc_milp_intraday`): keep the same load
forecast and the same base PV forecast, then multiply future PV by a causal
ratio of recent observed to base-forecast PV energy. For the last `W` hours
ending at `t`, over hours where the base forecast is positive,

```
r_t = clip( Σ_s PV_s / Σ_s ( (PV_{s−24} + PV_{s−48} + PV_{s−72}) / 3 ),
            r_min, r_max )
PV̂^intra_t(j) = PV̂_t(j) · [1 + (r_t − 1) · decay^{j−1}],   j = 1, …, 23
```

and lead 0 remains the current PV measurement. If no forecast energy is
available in the window, `r_t = 1`. The window, clipping bounds and decay are
tuned on six 2017/2018 sample weeks (three per year, each with a 192 h causal
warm-up) over 27 combinations; 2019 is never read. The selected parameters are
`W = 8 h`, `r_min = 0.3`, `r_max = 1.7`, `decay = 0.95`
(`results/tuned_parameters.json`, written by `examples/tune_intraday.py`). The
simple
forecast controller remains in the benchmark as the baseline.

**How a small forecast bias becomes a real cost.** On 16–17 July 2019 the
simple-forecast MPC kept the generator on at its 160 kW minimum while actual PV
exceeded load and the site exported (7 hours in
`results/forecast_analysis_2019.json`). PV output on 14–15 July was only 4.3
and 1.6 MWh against 9.2 and 8.9 MWh on 16–17 July, so the trailing three-day
mean stayed far below the sunny days. The controller therefore expected a
deficit in the next hour. Running the generator for one surplus hour costs
fuel and no-load `0.17 × 160 + 4 = 31.2 EUR` and earns export revenue
`0.08 × 160 = 12.8 EUR`, a net marginal cost of **18.4 EUR**; switching off and
restarting later costs the **20 EUR** start-up. Keeping the unit on is locally
cheaper for the controller (18.4 < 20), but it is a real cost caused by the
forecast bias. The intraday ratio reduces short-lead PV error without changing
the optimiser.

Forecast errors over the 2019 test year (mean absolute error, computed by
`examples/forecast_analysis.py`, saved in `results/forecast_analysis_2019.json`):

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

The intraday correction lowers PV MAE most at short leads (for example from
69.8 to 36.6 kW at lead 1 h) and decays back to the simple forecast by about
half a day.

### 2.5 `oracle_mpc`

This is exactly the same MILP and terminal value, but the load and PV arrays
over the 24 h horizon are the true future values. It shows the value of
perfect short-term forecasts; it is still rolling, so it does not see beyond
the 24 h horizon except through the terminal value.

## 3. Full-year LP lower bound (`lower_bound_lp`)

`lower_bound_lp` solves one linear programme for the whole period with
perfect information and the same hourly cost terms, including the same
terminal settlement `0.15 (SoC_start − SoC_end)`.

It is the **LP relaxation** of the MILP formulation: generator on/off,
start-up and battery direction variables are relaxed from `{0,1}` to `[0,1]`.
The feasible set is therefore a superset of every implementable schedule, and
minimising over it can only give a value below or equal to any controller's
cost. This is why it is a rigorous lower bound — not an optimal controller and
not an implementable schedule (its generator hours and starts can be
fractional).

## 4. Dynamic programmes

### 4.1 One-day teaching DP (`dp_oracle_day`)

For a single day the DP uses states `(SoC grid index i, generator on/off)` with
`S` evenly spaced SoC values between 200 and 1800 kWh (default `S = 41`,
step 40 kWh). At each hour it evaluates every feasible transition `i → j`: the
battery AC power is implied by `(e_j − e_i)`, with efficiency and power
feasibility checked. For each transition the generator is either off or on
with its output chosen over the piecewise-linear breakpoints of the hourly
cost function. Backward induction uses an end-of-horizon credit `v · e_H`
(the same `v = 0.15 EUR/kWh` as the terminal settlement) and returns the
optimal policy and actions.

On the documented test day with `S = 41` the gap to the continuous MILP is
below 1.5 % of the MILP objective (stated in the test); a finer SoC grid
reduces it. The full-year `dp_oracle_day` controller re-solves the daily DP at
each midnight with the current state and applies that day's actions.

### 4.2 Diagnostic: 18-action perfect-information DP (`oracle_discrete`)

To measure how much the DQN's discrete action table costs, `oracle_discrete`
solves a full-period backward DP with perfect information, the same terminal
settlement, a 2.5 kWh SoC grid (641 points) and exactly the same 18 actions as
the DQN (5 battery levels or follow-net-load × 3 generator levels). Its gap to
the continuous LP bound combines the discrete action set, the SoC grid and the
integrality of generator decisions, so it is an upper estimate of what the
action table alone costs. Its 2019 cost and gap are in
`docs/results.md`.

## 5. Limitations

* `rule_tou` thresholds, the MPC terminal value and the intraday-correction
  parameters were tuned on 2017/2018 only.
* The intraday PV correction was prompted by a July 2019 dispatch figure that
  showed the generator running during a PV surplus, and the tariff rule was
  redesigned after an early 2019 benchmark run. All their parameters were then
  chosen on 2017/2018, but 2019 is therefore not a fully blind test for these
  design choices.
* The selected intraday parameters (`W`, clipping bounds and decay) lie on the
  edge of the search grid, so a slightly better setting may exist outside it.
* Load and PV forecasts are simple causal baselines, not trained forecasters.
  The national load shape is smoother than a real site's, which makes
  forecasting easier here than in practice.
* The LP lower bound relaxes integrality and is not a controller; its
  fractional generator starts and hours are not a schedule.
* The DP teaching module discretises SoC (and uses a breakpoint search for
  generator output), so it is an approximation of the continuous MILP.
* PV data are Open-Meteo / ERA5 reanalysis converted to AC output and
  calibrated against PVGIS 2020 annual yield; they are not PVGIS data or a site
  measurement. Contains modified Copernicus Climate Change Service information;
  neither the European Commission nor ECMWF is responsible for any use of this
  information. See `docs/01_model.md` and `results/pv_validation_2020.json`.

## 6. Exercises

1. Three identical hours have load 300 kW, no PV, F1 price 0.28 EUR/kWh, an
   empty battery (SoC at its minimum), generator initially off and zero
   terminal value. What is the optimal MILP cost and generator schedule?
2. If the LP lower bound is EUR 601,939.50 and a controller costs
   EUR 613,611.80, what is its gap to the bound in percent?
3. A base PV forecast is 100 kW at leads 1 and 2 h. The causal intraday ratio
   is 1.2 and the decay is 0.5 per hour. What adjusted PV values result?

### Short answers

1. Generator on at 300 kW in all three hours:
   `3 × (0.17 × 300 + 4) + 20 = 185 EUR`; battery idle, one start-up. Running
   it for two hours costs `2 × 55 + 20 + 84 = 214 EUR`, and one hour costs
   `55 + 20 + 2 × 84 = 243 EUR`.
2. `100 × (613,611.80 − 601,939.50) / 601,939.50 = 1.9391 %`, about 1.94 %.
3. Lead 1: `100 × (1 + 0.2 × 1) = 120 kW`; lead 2:
   `100 × (1 + 0.2 × 0.5) = 110 kW`.
