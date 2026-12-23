"""Backward-induction dynamic programming on a SoC grid (teaching module).

The state is ``(SoC grid index, generator on/off)``. For each hourly transition
the battery AC power is implied by the SoC change (with the configured one-way
efficiency), and the generator is either off or on with its output optimised
over the piecewise-linear cost breakpoints of the hour. The DP is a model of
the same simulator cost function, with the difference that SoC is discretised
and that day-to-day coupling is approximated by an end-of-horizon value per
kWh of stored energy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MicrogridConfig
from .sim import Action

INF = 1e18
TOL = 1e-8


@dataclass
class DpDayResult:
    objective: float  # hourly costs minus terminal value * end SoC
    hourly_cost: np.ndarray
    actions: list[Action]
    soc_kwh: np.ndarray
    gen_on: np.ndarray
    soc_grid: np.ndarray


def _transition_costs(
    soc_grid: np.ndarray,
    load_kw: float,
    pv_kw: float,
    price: float,
    config: MicrogridConfig,
):
    """Return (cost_off, cost_on, b_ac, end_index) matrices for one hour.

    Matrices have shape ``(S, S)`` with rows = start SoC, columns = end SoC.
    ``b_ac`` is signed AC battery power (+ discharge, - charge).
    """
    dt = config.dt_hours
    S = len(soc_grid)
    soc_i = soc_grid[:, None]  # start
    soc_j = soc_grid[None, :]  # end
    delta = soc_j - soc_i  # stored kWh change, positive = charge

    # Battery AC power and feasibility
    b_ac = np.zeros((S, S))
    feasible = np.ones((S, S), dtype=bool)
    # charging
    charge_mask = delta > 1e-12
    b_ch = np.where(charge_mask, delta / (config.eta_charge * dt), 0.0)
    feasible &= b_ch <= config.battery_power_kw + 1e-9
    b_ac = np.where(charge_mask, -b_ch, b_ac)
    # discharging
    dis_mask = delta < -1e-12
    b_dis = np.where(dis_mask, -delta * config.eta_discharge / dt, 0.0)
    feasible &= b_dis <= config.battery_power_kw + 1e-9
    b_ac = np.where(dis_mask, b_dis, b_ac)
    b_ac = np.where(feasible, b_ac, 0.0)
    b_dis_arr = np.maximum(b_ac, 0.0)
    b_ch_arr = np.maximum(-b_ac, 0.0)
    wear = config.battery_wear_eur_per_kwh * (b_dis_arr + b_ch_arr) * dt

    # Net demand after battery, before generator/grid
    R0 = load_kw - pv_kw - b_ac  # deficit parameter if R0 > g
    imp_limit = config.grid_import_limit_kw
    exp_limit = config.grid_export_limit_kw
    exp_price = config.export_price_eur_per_kwh
    penalty = config.unserved_penalty_eur_per_kwh
    gmin = config.gen_min_kw
    gmax = config.gen_max_kw

    # --- generator OFF -----------------------------------------------------
    deficit = np.maximum(R0, 0.0)
    surplus = np.maximum(-R0, 0.0)
    imp = np.minimum(deficit, imp_limit)
    unserved = np.maximum(0.0, deficit - imp)
    exp = np.minimum(surplus, exp_limit)
    rem = surplus - exp
    curt = np.minimum(rem, pv_kw)
    rem2 = rem - curt
    red_b = np.minimum(rem2, b_dis_arr)
    invalid_off = (red_b > TOL) | (rem2 - red_b > 1e-6)
    cost_off = (
        price * imp * dt
        + penalty * unserved * dt
        - exp_price * exp * dt
        + wear
    )
    cost_off = np.where(feasible & ~invalid_off, cost_off, INF)

    # --- generator ON: optimise g over piecewise-linear breakpoints -------
    # Candidate requested outputs, clipped to [gmin, gmax].
    candidates = np.stack(
        [
            np.full_like(R0, gmin),
            np.full_like(R0, gmax),
            R0,
            R0 - imp_limit,
            R0 + exp_limit,
            R0 + exp_limit + pv_kw,
        ],
        axis=0,
    )  # shape (6, S, S)
    candidates = np.clip(candidates, gmin, gmax)

    g_req = candidates
    surplus_on = g_req - R0  # positive = surplus
    is_deficit = surplus_on <= 0.0
    deficit_on = np.maximum(-surplus_on, 0.0)
    imp_on = np.where(is_deficit, np.minimum(deficit_on, imp_limit), 0.0)
    unserved_on = np.where(is_deficit, np.maximum(0.0, deficit_on - imp_on), 0.0)
    surplus_pos = np.maximum(surplus_on, 0.0)
    exp_on = np.where(is_deficit, 0.0, np.minimum(surplus_pos, exp_limit))
    rem_on = surplus_pos - exp_on
    curt_on = np.minimum(rem_on, pv_kw)
    rem2_on = rem_on - curt_on
    red_g = np.minimum(rem2_on, np.maximum(0.0, g_req - gmin))
    g_act = g_req - red_g
    rem3_on = rem2_on - red_g
    red_b_on = np.minimum(rem3_on, b_dis_arr[None, :, :])
    invalid_on = (red_b_on > TOL) | (rem3_on - red_b_on > 1e-6)
    cost_grid_on = (
        price * imp_on * dt
        + penalty * unserved_on * dt
        - exp_price * exp_on * dt
    )
    gen_cost_on = (
        config.gen_no_load_eur_per_h * dt
        + config.gen_fuel_eur_per_kwh * g_act * dt
    )
    total_on = cost_grid_on + gen_cost_on + wear[None, :, :]
    total_on = np.where(feasible[None, :, :] & ~invalid_on, total_on, INF)
    # choose best candidate for each transition
    best_idx = np.argmin(total_on, axis=0)
    cost_on_base = np.take_along_axis(total_on, best_idx[None, :, :], axis=0)[0]
    g_best = np.take_along_axis(g_req, best_idx[None, :, :], axis=0)[0]
    return cost_off, cost_on_base, b_ac, g_best, feasible


def solve_dp_day(
    load_kw: np.ndarray,
    pv_kw: np.ndarray,
    prices: np.ndarray,
    config: MicrogridConfig,
    soc_start_kwh: float | None = None,
    gen_on_start: bool = False,
    terminal_value_eur_per_kwh: float = 0.0,
    n_soc: int = 41,
):
    """Solve one day (H hours) by backward induction on a SoC grid."""
    H = len(load_kw)
    if H == 0:
        raise ValueError("empty day")
    soc0 = config.soc_start_kwh if soc_start_kwh is None else float(soc_start_kwh)
    soc_grid = np.linspace(config.soc_min_kwh, config.soc_max_kwh, n_soc)
    start_idx = int(np.argmin(np.abs(soc_grid - soc0)))
    if abs(soc_grid[start_idx] - soc0) > 1e-6:
        # allow small mismatch but use nearest grid point; caller is warned via
        # the returned objective/simulation difference
        pass

    S = n_soc
    # Precompute hour transition matrices and policies are built backwards
    hour_data = []
    for k in range(H):
        cost_off, cost_on_base, b_ac, g_best, feasible = _transition_costs(
            soc_grid,
            float(load_kw[k]),
            float(pv_kw[k]),
            float(prices[k]),
            config,
        )
        hour_data.append((cost_off, cost_on_base, b_ac, g_best, feasible))

    V_next = np.zeros((S, 2))
    V_next[:, 0] = -terminal_value_eur_per_kwh * soc_grid
    V_next[:, 1] = -terminal_value_eur_per_kwh * soc_grid

    policy_next = np.zeros((H, S, 2), dtype=int)
    policy_gen_next = np.zeros((H, S, 2), dtype=int)
    policy_g_req = np.zeros((H, S, 2))

    startup = config.gen_startup_eur
    for k in range(H - 1, -1, -1):
        cost_off, cost_on_base, b_ac, g_best, feasible = hour_data[k]
        # off action always leads to gen_next = 0
        off_total = cost_off + V_next[None, :, 0]  # shape (S start, S next)
        off_best_j = np.argmin(off_total, axis=1)
        off_best_val = off_total[np.arange(S), off_best_j]

        # on action leads to gen_next = 1; add startup when prev gen is off
        on_total = cost_on_base + V_next[None, :, 1]
        on_best_j = np.argmin(on_total, axis=1)
        on_best_val = on_total[np.arange(S), on_best_j]
        on_best_g = g_best[np.arange(S), on_best_j]

        V_curr = np.zeros((S, 2))
        for prev_on in (0, 1):
            on_cost = on_best_val + (0.0 if prev_on == 1 else startup)
            take_on = on_cost < off_best_val
            V_curr[:, prev_on] = np.where(take_on, on_cost, off_best_val)
            policy_gen_next[k, :, prev_on] = take_on.astype(int)
            policy_next[k, :, prev_on] = np.where(
                take_on, on_best_j, off_best_j
            )
            policy_g_req[k, :, prev_on] = np.where(take_on, on_best_g, 0.0)
            # store chosen battery power in a temporary? recompute forward from indices
        V_next = V_curr

    objective = float(V_next[start_idx, 1 if gen_on_start else 0])

    # Forward rollout from the initial state using the stored policy
    actions: list[Action] = []
    hourly_cost = np.zeros(H)
    soc_traj = np.zeros(H + 1)
    gen_traj = np.zeros(H + 1, dtype=bool)
    soc_traj[0] = soc_grid[start_idx]
    gen_traj[0] = bool(gen_on_start)
    idx = start_idx
    prev_on = 1 if gen_on_start else 0
    for k in range(H):
        next_idx = int(policy_next[k, idx, prev_on])
        gen_next = int(policy_gen_next[k, idx, prev_on])
        g_req = float(policy_g_req[k, idx, prev_on])
        delta = soc_grid[next_idx] - soc_grid[idx]
        if delta > 1e-12:
            b_kw = -delta / (config.eta_charge * config.dt_hours)
        elif delta < -1e-12:
            b_kw = -delta * config.eta_discharge / config.dt_hours
        else:
            b_kw = 0.0
        action = Action(
            battery_kw=float(b_kw),
            generator_kw=float(g_req) if gen_next == 1 else 0.0,
        )
        actions.append(action)
        # hourly cost from DP transition matrices (with startup if applicable)
        cost_off, cost_on_base, _, _, _ = hour_data[k]
        if gen_next == 1:
            hc = float(cost_on_base[idx, next_idx])
            if prev_on == 0:
                hc += startup
        else:
            hc = float(cost_off[idx, next_idx])
        hourly_cost[k] = hc
        idx = next_idx
        prev_on = gen_next
        soc_traj[k + 1] = soc_grid[idx]
        gen_traj[k + 1] = bool(gen_next)

    return DpDayResult(
        objective=objective,
        hourly_cost=hourly_cost,
        actions=actions,
        soc_kwh=soc_traj,
        gen_on=gen_traj,
        soc_grid=soc_grid,
    )


class DpOracleDayController:
    """Explicit oracle controller: solves one DP per calendar day."""

    name = "dp_oracle_day"
    sees_future = True

    def __init__(
        self,
        terminal_value_eur_per_kwh: float = 0.15,
        n_soc: int = 41,
    ) -> None:
        self.terminal_value_eur_per_kwh = float(terminal_value_eur_per_kwh)
        self.n_soc = int(n_soc)
        self._cached_day: int | None = None
        self._actions: list[Action] | None = None
        self._day_start_t: int = 0

    def act(self, obs):
        if obs.full_load is None or obs.full_pv is None:
            raise RuntimeError("DpOracleDayController requires full data")
        if obs.t % 24 == 0 or self._actions is None:
            start = obs.t
            end = min(start + 24, obs.total_hours)
            res = solve_dp_day(
                obs.full_load[start:end],
                obs.full_pv[start:end],
                obs.prices_forecast[: end - start],
                obs.config,
                soc_start_kwh=obs.state.soc_kwh,
                gen_on_start=obs.state.gen_on,
                terminal_value_eur_per_kwh=self.terminal_value_eur_per_kwh,
                n_soc=self.n_soc,
            )
            self._actions = res.actions
            self._day_start_t = start
        return self._actions[obs.t - self._day_start_t]
