"""Vectorised NumPy microgrid environment.

``batch_step`` applies exactly the physics and cost accounting of
:func:`mgems.sim.step` to many independent one-hour transitions at once.
``VectorMicrogridEnv`` drives many parallel episodes over a load/PV/price
time series using that batch transition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import MicrogridConfig
from ..sim import State, step

TOL = 1e-9


@dataclass
class BatchStepResult:
    """Arrays of one-hour outcomes (one entry per parallel environment)."""

    state_soc_kwh: np.ndarray
    state_gen_on: np.ndarray
    battery_charge_kw: np.ndarray
    battery_discharge_kw: np.ndarray
    generator_kw: np.ndarray
    generator_on: np.ndarray
    generator_started: np.ndarray
    grid_import_kw: np.ndarray
    grid_export_kw: np.ndarray
    pv_used_kw: np.ndarray
    pv_curtailed_kw: np.ndarray
    unserved_kw: np.ndarray
    cost_import: np.ndarray
    cost_export_revenue: np.ndarray
    cost_fuel: np.ndarray
    cost_no_load: np.ndarray
    cost_startup: np.ndarray
    cost_battery_wear: np.ndarray
    cost_unserved: np.ndarray
    cost_total: np.ndarray
    energy_balance_residual_kw: np.ndarray


def _as_batch(*arrays):
    arrs = [np.asarray(a) for a in arrays]
    shape = np.broadcast_shapes(*(a.shape for a in arrs))
    return [np.broadcast_to(a, shape).astype(float, copy=False) for a in arrs], shape


def batch_step(
    soc_kwh,
    gen_on,
    action_battery_kw,
    action_generator_kw,
    load_kw,
    pv_available_kw,
    price_eur_per_kwh,
    config: MicrogridConfig | None = None,
) -> BatchStepResult:
    """Vectorised equivalent of :func:`mgems.sim.step` for a batch of sizes."""
    cfg = config or MicrogridConfig()
    (soc_start, b_req, g_req, load, pv, price), shape = _as_batch(
        soc_kwh, action_battery_kw, action_generator_kw, load_kw, pv_available_kw,
        price_eur_per_kwh,
    )
    gen_on_arr = np.broadcast_to(np.asarray(gen_on, dtype=bool), shape)
    dt = cfg.dt_hours
    soc_min = cfg.soc_min_kwh
    soc_max = cfg.soc_max_kwh
    eta_ch = cfg.eta_charge
    eta_dis = cfg.eta_discharge
    power = cfg.battery_power_kw
    load = np.maximum(0.0, load)
    pv = np.maximum(0.0, pv)

    # --- project battery request -----------------------------------------
    max_dis = np.maximum(0.0, (soc_start - soc_min) * eta_dis / dt)
    max_ch = np.maximum(0.0, (soc_max - soc_start) / (eta_ch * dt))
    b_proj = np.where(
        b_req > 0.0,
        np.minimum(np.minimum(b_req, power), max_dis),
        np.where(
            b_req < 0.0,
            -np.minimum(np.minimum(-b_req, power), max_ch),
            0.0,
        ),
    )
    b_dis = np.maximum(0.0, b_proj)
    b_ch = np.maximum(0.0, -b_proj)

    # --- project generator request ---------------------------------------
    gen_cmd_on = g_req > 0.0
    g_sched = np.where(
        gen_cmd_on,
        np.minimum(np.maximum(g_req, cfg.gen_min_kw), cfg.gen_max_kw),
        0.0,
    )
    gen_started_pre = gen_cmd_on & ~gen_on_arr

    # --- settle the balance -----------------------------------------------
    pv_used = pv.copy()
    pv_curtailed = np.zeros(shape)
    imp = np.zeros(shape)
    exp = np.zeros(shape)
    unserved = np.zeros(shape)
    g_act = g_sched.copy()
    b_dis_act = b_dis.copy()
    b_ch_act = b_ch.copy()

    net = pv + g_sched + b_dis - b_ch - load
    deficit_mask = net < -TOL
    if np.any(deficit_mask):
        deficit = -net
        imp = np.where(deficit_mask, np.minimum(deficit, cfg.grid_import_limit_kw), 0.0)
        unserved = np.where(
            deficit_mask, np.maximum(0.0, deficit - imp), 0.0
        )
    surplus_mask = net > TOL
    if np.any(surplus_mask):
        surplus = np.where(surplus_mask, net, 0.0)
        exp = np.where(surplus_mask, np.minimum(surplus, cfg.grid_export_limit_kw), 0.0)
        rem = surplus - exp
        curt = np.where(surplus_mask, np.minimum(rem, pv_used), 0.0)
        pv_curtailed = curt
        pv_used = pv_used - curt
        rem = rem - curt
        # reduce generator towards minimum while it remains on
        reduce_gen_mask = (rem > TOL) & (g_act > 0.0)
        if np.any(reduce_gen_mask):
            reducible = np.maximum(0.0, g_act - cfg.gen_min_kw)
            reduction = np.where(reduce_gen_mask, np.minimum(rem, reducible), 0.0)
            g_act = g_act - reduction
            rem = rem - reduction
        # reduce battery discharge
        reduce_batt_mask = (rem > TOL) & (b_dis_act > 0.0)
        if np.any(reduce_batt_mask):
            reduction = np.where(reduce_batt_mask, np.minimum(rem, b_dis_act), 0.0)
            b_dis_act = b_dis_act - reduction
            rem = rem - reduction
        if np.any(surplus_mask & (rem > 1e-6)):
            raise RuntimeError("unresolvable surplus in batch_step")
    # Remove tiny floating point noise so balanced hours are exact
    zero_net = np.abs(net) <= TOL
    imp = np.where(zero_net, 0.0, imp)
    exp = np.where(zero_net, 0.0, exp)
    unserved = np.where(zero_net, 0.0, unserved)

    # --- update state ------------------------------------------------------
    soc_end = np.where(
        b_dis_act > 0.0,
        soc_start - b_dis_act * dt / eta_dis,
        np.where(b_ch_act > 0.0, soc_start + eta_ch * b_ch_act * dt, soc_start),
    )
    if np.any(soc_end < soc_min - 1e-7) or np.any(soc_end > soc_max + 1e-7):
        raise RuntimeError("SoC bounds violated in batch_step")
    soc_end = np.clip(soc_end, soc_min, soc_max)
    gen_on = gen_cmd_on & (g_act > 0.0)
    gen_started = gen_started_pre & gen_on

    # --- costs -------------------------------------------------------------
    cost_import = imp * dt * price
    cost_export_revenue = exp * dt * cfg.export_price_eur_per_kwh
    cost_fuel = np.where(gen_on, cfg.gen_fuel_eur_per_kwh * g_act * dt, 0.0)
    cost_no_load = np.where(gen_on, cfg.gen_no_load_eur_per_h * dt, 0.0)
    cost_startup = np.where(gen_started, cfg.gen_startup_eur, 0.0)
    cost_wear = cfg.battery_wear_eur_per_kwh * (b_dis_act + b_ch_act) * dt
    cost_unserved = cfg.unserved_penalty_eur_per_kwh * unserved * dt
    cost_total = (
        cost_import
        - cost_export_revenue
        + cost_fuel
        + cost_no_load
        + cost_startup
        + cost_wear
        + cost_unserved
    )
    residual = pv_used + g_act + b_dis_act + imp - (
        load - unserved + b_ch_act + exp
    )
    return BatchStepResult(
        state_soc_kwh=soc_end,
        state_gen_on=gen_on,
        battery_charge_kw=b_ch_act,
        battery_discharge_kw=b_dis_act,
        generator_kw=g_act,
        generator_on=gen_on,
        generator_started=gen_started,
        grid_import_kw=imp,
        grid_export_kw=exp,
        pv_used_kw=pv_used,
        pv_curtailed_kw=pv_curtailed,
        unserved_kw=unserved,
        cost_import=cost_import,
        cost_export_revenue=cost_export_revenue,
        cost_fuel=cost_fuel,
        cost_no_load=cost_no_load,
        cost_startup=cost_startup,
        cost_battery_wear=cost_wear,
        cost_unserved=cost_unserved,
        cost_total=cost_total,
        energy_balance_residual_kw=residual,
    )


class VectorMicrogridEnv:
    """Many parallel episodes on one hourly load/PV/price series.

    Each episode is a random contiguous window of ``horizon`` hours (at least
    168 h) from the supplied training series, with a random initial SoC and
    generator initially off. The reward is ``-cost_total / reward_scale``
    using the same hourly cost as :func:`mgems.sim.step`; no terminal
    settlement is included in training rewards.
    """

    def __init__(
        self,
        load_kw: np.ndarray,
        pv_kw: np.ndarray,
        prices: np.ndarray,
        config: MicrogridConfig | None = None,
        batch_size: int = 16,
        horizon: int = 168,
        reward_scale: float = 100.0,
        reward_baseline_eur_per_hour: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.config = config or MicrogridConfig()
        self.load = np.asarray(load_kw, dtype=float)
        self.pv = np.asarray(pv_kw, dtype=float)
        self.prices = np.asarray(prices, dtype=float)
        if not (len(self.load) == len(self.pv) == len(self.prices)):
            raise ValueError("load, pv and prices must have the same length")
        if horizon < 168:
            raise ValueError("training windows must be at least 168 h")
        if len(self.load) < horizon + 1:
            raise ValueError("series shorter than horizon + 1")
        self.batch_size = int(batch_size)
        self.horizon = int(horizon)
        self.reward_scale = float(reward_scale)
        self.reward_baseline_eur_per_hour = float(reward_baseline_eur_per_hour)
        self.rng = np.random.default_rng(seed)
        self._max_start = len(self.load) - self.horizon - 1
        self.t: np.ndarray = np.zeros(self.batch_size, dtype=int)
        self.step_count = 0
        self.soc_kwh = np.zeros(self.batch_size)
        self.gen_on = np.zeros(self.batch_size, dtype=bool)
        self.reset()

    def reset(self):
        cfg = self.config
        self.t = self.rng.integers(0, self._max_start + 1, size=self.batch_size)
        # random initial SoC uniformly inside the allowed range
        self.soc_kwh = self.rng.uniform(
            cfg.soc_min_kwh, cfg.soc_max_kwh, size=self.batch_size
        )
        self.gen_on = np.zeros(self.batch_size, dtype=bool)
        self.step_count = 0
        return self.state

    @property
    def state(self) -> State | list[State]:
        if self.batch_size == 1:
            return State(float(self.soc_kwh[0]), bool(self.gen_on[0]))
        return [
            State(float(s), bool(g)) for s, g in zip(self.soc_kwh, self.gen_on)
        ]

    def step(self, battery_kw, generator_kw):
        """Advance all episodes by one hour; returns dict with reward/truncated."""
        idx = self.t
        res = batch_step(
            self.soc_kwh,
            self.gen_on,
            battery_kw,
            generator_kw,
            self.load[idx],
            self.pv[idx],
            self.prices[idx],
            self.config,
        )
        reward = -(
            res.cost_total - self.reward_baseline_eur_per_hour
        ) / self.reward_scale
        self.soc_kwh = res.state_soc_kwh
        self.gen_on = res.state_gen_on
        self.t = idx + 1
        self.step_count += 1
        truncated = np.full(self.batch_size, self.step_count >= self.horizon)
        return {
            "result": res,
            "reward": reward,
            "next_t": self.t,
            "truncated": truncated,
            "state": self.state,
        }


def batch_step_matches_scalar(
    soc_kwh: float,
    gen_on: bool,
    battery_kw: float,
    generator_kw: float,
    load_kw: float,
    pv_kw: float,
    price: float,
    config: MicrogridConfig | None = None,
) -> float:
    """Convenience helper returning the max absolute difference vs ``step``."""
    cfg = config or MicrogridConfig()
    ref = step(
        State(soc_kwh, gen_on),
        (battery_kw, generator_kw),
        load_kw=load_kw,
        pv_available_kw=pv_kw,
        price_eur_per_kwh=price,
        config=cfg,
    )
    got = batch_step(
        [soc_kwh], [gen_on], [battery_kw], [generator_kw], [load_kw], [pv_kw], [price], cfg
    )
    diffs = [
        abs(float(got.state_soc_kwh[0]) - ref.state.soc_kwh),
        abs(float(got.state_gen_on[0]) - ref.state.gen_on),
        abs(float(got.battery_charge_kw[0]) - ref.battery_charge_kw),
        abs(float(got.battery_discharge_kw[0]) - ref.battery_discharge_kw),
        abs(float(got.generator_kw[0]) - ref.generator_kw),
        abs(float(got.grid_import_kw[0]) - ref.grid_import_kw),
        abs(float(got.grid_export_kw[0]) - ref.grid_export_kw),
        abs(float(got.pv_used_kw[0]) - ref.pv_used_kw),
        abs(float(got.pv_curtailed_kw[0]) - ref.pv_curtailed_kw),
        abs(float(got.unserved_kw[0]) - ref.unserved_kw),
        abs(float(got.cost_total[0]) - ref.cost_total),
        abs(float(got.energy_balance_residual_kw[0]) - ref.energy_balance_residual_kw),
    ]
    return max(diffs)
