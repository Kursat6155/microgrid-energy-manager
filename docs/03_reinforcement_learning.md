# 03 — Reinforcement learning

**Level:** Advanced. Prerequisites: [`docs/00_basics.md`](00_basics.md),
[`docs/01_model.md`](01_model.md), [`docs/02_optimisation.md`](02_optimisation.md),
and basic probability and neural-network training.

This document introduces the RL part from the Bellman equation to the Double
DQN evaluated in the benchmark, and reports what happened on the 2019 test
year. The simulator is always `mgems.sim`; the RL environment is a vectorised
NumPy re-implementation verified against it to 1e-6.

## 1. The control problem as an MDP

At the start of hour `t` the controller observes state `s_t` and chooses one of
18 discrete actions `a_t`. The simulator produces the next state and hourly
cost `c_t`:

```
s_t      = (SoC, generator on/off, current load/PV/price, calendar,
            known 24 h tariff, causal 24 h load and intraday PV forecasts)
a_t      = one of 18 battery/generator requests
s_{t+1}  = simulator transition (projection + settlement)
r_t      = −(c_t − 70 EUR) / 100 EUR    (training reward, baseline subtracted)
```

The optimal action-value function satisfies

```
Q*(s, a) = E[ r(s, a) + γ max_a' Q*(s', a') | s, a ].
```

Training never adds the year-end terminal settlement. Only full-year
evaluation through `mgems.runner.simulate` adds
`0.15 × (SoC_start − SoC_end)`, as for every other controller. Training
episodes are 168 h random windows from 2017 with a random initial SoC; the
window end is a time-limit truncation and is bootstrapped, not treated as
terminal. The reward baseline 70 EUR/h is state-independent: it shifts every
reward by a constant and leaves the greedy policy unchanged while centring the
network targets closer to zero.

## 2. Tabular Q-learning teaching example

`mgems.rl.tabular.ToyMDP` builds a tiny deterministic day on a 5-level SoC
grid (`200, 600, 1000, 1400, 1800` kWh), two generator states and six actions
(battery `-250/0/+250` kW × generator `0/200` kW). Every transition calls the
real `mgems.sim.step` and snaps the resulting SoC to the nearest grid level, so
the dynamic programme and Q-learning see the same finite MDP.

The DP solves the 6-hour finite-horizon problem by backward induction; its
optimal cost is **408.5 EUR**. Tabular Q-learning uses

```
Q(s, a) ← Q(s, a) + α [ r + γ max_a' Q(s', a') − Q(s, a) ]
```

with deterministic transitions, `α = 0.2`, `γ = 1.0`, and exploration decaying
from 1.0 to 0.05 over 15,000 episodes. The test checks that the greedy policy
from the learned table reproduces the DP cost within `1e-6` and that the
learned table is close to the DP Q-values. This is a teaching check, not a
claim about the full-year benchmark.

## 3. Double DQN and the improved training round

### 3.1 Actions (18)

For each generator level `g ∈ {0, 200, 400}` kW there are five fixed battery
requests `b ∈ {-500, -250, 0, +250, +500}` kW, plus one "follow net load"
action where the battery request is `load − PV − projected(g)`. Requests are
passed to the simulator unchanged; the simulator performs all feasibility
projection (power limits, SoC limits, generator minimum/maximum).

### 3.2 Observation (81 features)

In this order:

1. SoC fraction of rated capacity;
2. generator on/off;
3. current load, current PV, current import price;
4. `sin/cos` of local hour-of-day and weekday;
5. next-24 h causal load forecast (same function as `mpc_milp`);
6. next-24 h **intraday-corrected PV forecast** (same information as
   `mpc_milp_intraday`);
7. next-24 h known calendar tariff.

Load, PV and price values are standardised with the mean and standard
deviation of the **2017 training year only**; those statistics are stored in
each weights file. A legacy `base` forecast mode remains in the observation
code only to evaluate the first-version weights.

### 3.3 Environment and the improved protocol

`mgems.rl.env.batch_step` is a vectorised NumPy transition that reproduces
`mgems.sim.step` for a batch of independent states; a test checks 2,000 random
transitions against `step` to `< 1e-6` on every field and cost. A test also
checks that the RL package imports without PyTorch.

The first DQN version used 168 h windows, batch 64, a 100k replay, one-step
returns, no EMA and up to 40k gradient updates. The improved version selected
by the 2018 search (`v2b`) uses:

* batch 512, replay 150k, 80,000 planned gradient updates;
* n-step returns with `n = 3` and discount `γ = 0.99`, with bootstrapping at
  truncation;
* a slower hard target sync every 2,000 updates;
* linear learning-rate decay from `1e-4` to `1e-5`;
* exponential moving average weights (decay 0.995) for checkpoint evaluation;
* epsilon decay over 8,000 updates;
* reward baseline 70 EUR/h as described above.

The double-DQN target is

```
y = r_n-step + γ^n Q_target(s_{t+n}, argmax_a' Q_online(s_{t+n}, a')).
```

PyTorch runs on CPU with `torch.set_num_threads(1)` in each training process.
Every training run was capped at 660 s and all runs finished their 80,000
updates in 114–580 s. Final weights are saved as five `.npz` files of about
112 KB each; inference is pure NumPy (`mgems.rl.numpy_policy`) and never
imports PyTorch.

### 3.4 Selection protocol and the first-version disclosure

A first DQN version (`v1`) was evaluated once on 2019 **before** the improved
training round, and 2019 was not used to choose any of the improvements above.
Its 2019 result and the new version's 2018/2019 evaluations are:

| Version | 2018 validation mean (EUR) | 2019 mean ± std (EUR) | 2019 gap ± std (%) |
|---|---:|---:|---:|
| First version (`v1`, base forecast) | 707,029.41 | 671,098.06 ± 6,513.08 | 11.49 ± 1.08 |
| Improved (`v2b`) | 706,964.92 | 670,186.35 ± 8,283.21 | 11.34 ± 1.38 |

On 2018 validation the improved version is only EUR 64 better than the
first version (0.01 %), effectively the same. Because it is not worse on the
validation year, the improved weights are the ones frozen for the 2019 test
evaluation. Both versions are reported here; no seed was dropped.

All 8 search configurations (one seed, seed 99) and every checkpoint evaluated
are logged in `results/rl_validation_2018.csv` (64 v2 search rows plus the
earlier v1 rows with corrected `env_steps`). Search scored full-year 2018 cost
and selected `v2b`, whose best search checkpoint was 20,000 updates at
about EUR 703.9k. Five final seeds were then trained with that frozen
configuration; per-seed checkpoints were selected only by 2018 cost:

| Seed | Selected updates | Env steps | 2018 cost (EUR) |
|---:|---:|---:|---:|
| 0 | 20,000 | 168,032 | 708,680.92 |
| 1 | 20,000 | 168,032 | 716,306.19 |
| 2 | 20,000 | 168,032 | 700,925.44 |
| 3 | 20,000 | 168,032 | 696,207.01 |
| 4 | 20,000 | 168,032 | 712,705.05 |
| **Mean** | | | **706,964.92** |

`env_steps` counts environment transitions including warm-up; the first
version's logged `env_steps` had used `updates × updates_per_vec_step × n_envs`.
That metadata is corrected in the CSV, in saved weights and in the logging
code.

## 4. What happened on the 2019 test year

Each seed was evaluated once on 2019 with its 2018-selected checkpoint. The
five-seed mean cost is EUR 670.2k ± 8.3k (sample std, ddof=1; min EUR 656.5k,
max EUR 677.8k), a gap to the LP lower bound of 11.34 ± 1.38 %. The same-year
references on 2019 are: LP bound EUR 601.9k, tuned tariff rule EUR 616.3k
(gap 2.38 %), `mpc_milp` EUR 613.6k and `mpc_milp_intraday` EUR 611.1k
(gap 1.52 %).

| Seed | 2019 cost (EUR) | Gap to LB (%) |
|---:|---:|---:|
| 0 | 675455.38 | 12.21 |
| 1 | 677783.68 | 12.60 |
| 2 | 669964.51 | 11.30 |
| 3 | 656482.59 | 9.06 |
| 4 | 671245.58 | 11.51 |

The DQN still finishes well above the tuned rule and the rolling MPC. Its
discrete-action cost and its forecasting/learning cost can be separated with
the new `oracle_discrete` diagnostic: a perfect-information full-year DP with
the same 18 actions costs EUR 604.8k (gap 0.48 %). The gap of `oracle_discrete`
to the continuous LP bound measures the action-table and SoC-grid restriction;
the remaining EUR 65.4k between the DQN and `oracle_discrete` comes from causal
forecasting, function approximation and training on 2017 rather than on the
2019 year.

### 4.1 Cost decomposition of DQN minus the best MPC

The total cost difference to `mpc_milp_intraday` breaks into measured components
that add up exactly:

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

The difference is dominated by higher grid import (+EUR 71.8k), partly offset
by more export revenue (-EUR 9.4k), less battery wear (-EUR 4.8k) and less fuel
(-EUR 3.7k); extra start-up (+EUR 2.7k), unserved energy (+EUR 1.3k) and
no-load (+EUR 1.3k) are smaller. Unserved energy is minor: the DQN leaves
0.44 MWh unserved per year on average, costing EUR 1,326 (about 2 % of the
total gap). Per-decision pure-NumPy inference takes 0.31 ms for the DQN versus
69.7 ms for the rolling MPC, so the DQN is much faster to run but costs more to operate.

### 4.2 Same-year gaps, 2018 vs 2019

Comparing raw costs across different years would be misleading because the
2018 and 2019 load/PV years differ. Using the same-year references computed
above:

* 2018: LP bound EUR 659.4k, tuned rule EUR 674.2k, DQN mean EUR 707.0k ->
  DQN gap to bound **7.21 %**, EUR 32.8k (4.86 %) above the tuned rule.
* 2019: LP bound EUR 601.9k, tuned rule EUR 616.3k, DQN mean EUR 670.2k ->
  DQN gap to bound **11.34 %**, EUR 53.9k (8.75 %) above the tuned rule.

The gap to the same-year tuned rule widens from 4.86 % in
2018 to 8.75 % in 2019, and the gap to the same-year
bound widens from 7.21 % to 11.34 %. That is the correct same-year
comparison; raw 2018 and 2019 costs are not comparable.

### 4.3 Learning curves

![Double DQN learning curves](img/dqn_learning_curves.png)

In all five seeds the 2018 validation cost is lowest at 20,000 updates and then
rises while training on 2017 continues. This is consistent with overfitting to a
single training year. The MPC uses the same forecasts and reaches a 1.52 % gap,
and the 18-action table costs at most 0.48 %, so most of the DQN gap comes from
learning rather than from forecasts or the action set. Training on more years
is the obvious next experiment; it has not been done here.

## 5. Limitations

* DQN acts through an 18-action discrete set; it cannot finely modulate
  battery power or generator output like the continuous MILP. The
  `oracle_discrete` gap quantifies part of this restriction, not the whole
  performance gap.
* Training windows are 168 h and rewards exclude terminal settlement; only
  evaluation adds the settlement. Truncation is bootstrapped, but a finite
  training window still biases behaviour near window boundaries.
* Hyperparameters were picked with one seed on 2018; the five final seeds show
  cost spread, and all five are kept.
* The improved v2 protocol barely changes 2018 validation cost relative to v1
  (EUR 64, 0.01 %); the extra machinery did not produce a large gain on this
  benchmark.
* The 2019 test year is used once for frozen weights; validation selection is
  based on 2018 only.
* Forecasting on the smooth national load shape is easier than in a real
  microgrid; see `docs/01_model.md`.

## 6. Exercises

1. Double DQN has reward `r = -1`, `γ = 0.9`, online next-state values
   `[2, 5, 3]` and the same target next-state values. What is the target `y`?
2. A 3-step return uses rewards `-1, -2, -3`, discount `γ = 0.9` and a
   bootstrapped value of 10 at the end. What is the return?
3. In the toy tabular MDP, what is the DP optimal cost and what is the shape of
   the Q table (hours × SoC levels × generator states × actions)?

### Short answers

1. The online network picks action 1 (value 5); `y = -1 + 0.9 × 5 = 3.5`.
2. `-1 + 0.9 × (-2) + 0.81 × (-3) + 0.729 × 10 = 2.06`.
3. The DP optimal cost is **408.5 EUR** and the Q table has shape
   `(6, 5, 2, 6)`.
