"""Controllers scored by the simulator.

Rule-based controllers use only current measurements and state. The rolling
MILP controller ``mpc_milp`` uses past/current data to build a 24 h forecast;
``oracle_mpc`` is the only rolling controller allowed to see future load/PV.
"""

from __future__ import annotations

import numpy as np

from .forecast import (
    IntradayForecastParams,
    causal_forecasts,
    causal_forecasts_intraday,
    get_intraday_params,
)
from .milp import solve_milp
from .runner import Controller, Observation
from .sim import Action, project_battery_power
from .tuned import TUNED_PARAMETERS

# Tuned on 2017 and confirmed on 2018 (never on 2019); see examples/tune_tou.py
TOU_F3_TARGET_SOC = float(TUNED_PARAMETERS["rule_tou"]["f3_target_soc"])
TOU_F1_GEN_THRESHOLD_KW = float(TUNED_PARAMETERS["rule_tou"]["f1_gen_threshold_kw"])
TOU_F2_GEN_THRESHOLD_KW = float(TUNED_PARAMETERS["rule_tou"]["f2_gen_threshold_kw"])

# Tuned on 2017/2018 only; see examples/tune_mpc.py
DEFAULT_MPC_TERMINAL_VALUE = float(TUNED_PARAMETERS["mpc"]["terminal_value_eur_per_kwh"])


def _limit_generator_request(
    residual_deficit_kw: float, config, required_kw: float = 0.0
) -> float:
    """Helper returning a generator request to respect the import limit."""
    if residual_deficit_kw > config.grid_import_limit_kw:
        need = residual_deficit_kw - config.grid_import_limit_kw
        request = min(config.gen_max_kw, max(config.gen_min_kw, need))
        return max(required_kw, request)
    return required_kw


class RuleNoBattery(Controller):
    """Grid + PV only; generator starts only when the import limit is exceeded."""

    name = "rule_no_battery"
    sees_future = False

    def act(self, obs: Observation) -> Action:
        cfg = obs.config
        net = obs.load_now - obs.pv_now
        gen_req = _limit_generator_request(net, cfg)
        return Action(battery_kw=0.0, generator_kw=gen_req)


class RuleSelfConsumption(Controller):
    """Battery absorbs PV surplus and covers deficit; generator only for limits."""

    name = "rule_self_consumption"
    sees_future = False

    def act(self, obs: Observation) -> Action:
        cfg = obs.config
        net = obs.load_now - obs.pv_now
        if net < 0.0:
            b_req = max(-cfg.battery_power_kw, net)
        else:
            b_req = min(cfg.battery_power_kw, net)
        b_eff = project_battery_power(obs.state.soc_kwh, b_req, cfg)
        residual = net - b_eff
        gen_req = _limit_generator_request(residual, cfg)
        return Action(battery_kw=b_req, generator_kw=gen_req)


class RuleTOU(Controller):
    """Self-consumption with tariff-aware charging, discharging and generation.

    Parameters:
      * ``f3_target_soc``: fraction of rated capacity to charge to during F3
        hours (night charging).
      * ``f1_gen_threshold_kw`` / ``f2_gen_threshold_kw``: net load (kW)
        before the battery above/equal to which the generator runs in F1 / F2.
        When triggered, the generator is requested at
        ``min(400, max(160, net_load))`` and the battery covers the remaining
        deficit. A very large threshold effectively disables threshold-based
        generation in that band.
    """

    name = "rule_tou"
    sees_future = False

    def __init__(
        self,
        f3_target_soc: float = TOU_F3_TARGET_SOC,
        f1_gen_threshold_kw: float = TOU_F1_GEN_THRESHOLD_KW,
        f2_gen_threshold_kw: float = TOU_F2_GEN_THRESHOLD_KW,
    ) -> None:
        self.f3_target_soc = float(f3_target_soc)
        self.f1_gen_threshold_kw = float(f1_gen_threshold_kw)
        self.f2_gen_threshold_kw = float(f2_gen_threshold_kw)

    def act(self, obs: Observation) -> Action:
        cfg = obs.config
        net = obs.load_now - obs.pv_now  # net load BEFORE the battery
        b_req = 0.0

        if obs.band == "F3":
            # Absorb PV surplus when available
            surplus_charge = min(cfg.battery_power_kw, max(0.0, -net))
            # Night-charge towards the target SoC from the grid if needed
            target_kwh = self.f3_target_soc * cfg.battery_capacity_kwh
            target_kwh = min(max(target_kwh, cfg.soc_min_kwh), cfg.soc_max_kwh)
            target_charge = 0.0
            if obs.state.soc_kwh < target_kwh:
                need_ac = (target_kwh - obs.state.soc_kwh) / (
                    cfg.eta_charge * cfg.dt_hours
                )
                target_charge = min(cfg.battery_power_kw, need_ac)
            # Do not charge beyond the import-limit headroom; this keeps
            # the rule from creating artificial unserved energy.
            headroom = max(0.0, cfg.grid_import_limit_kw - net)
            charge = min(
                cfg.battery_power_kw,
                max(surplus_charge, target_charge),
                headroom,
            )
            b_req = -charge if charge > 0.0 else 0.0
            b_eff = project_battery_power(obs.state.soc_kwh, b_req, cfg)
            residual = net - b_eff
            gen_req = _limit_generator_request(residual, cfg)
            return Action(battery_kw=b_req, generator_kw=gen_req)

        # F1 / F2: decide the generator from net load BEFORE the battery.
        threshold = (
            self.f1_gen_threshold_kw if obs.band == "F1" else self.f2_gen_threshold_kw
        )
        gen_req = 0.0
        if net >= threshold:
            gen_req = min(cfg.gen_max_kw, max(cfg.gen_min_kw, net))
            rest = net - gen_req
            b_req = min(cfg.battery_power_kw, rest) if rest > 0.0 else 0.0
        else:
            # Self-consumption: discharge to cover a deficit, absorb surplus.
            if net > 0.0:
                b_req = min(cfg.battery_power_kw, net)
            elif net < 0.0:
                b_req = max(-cfg.battery_power_kw, net)

        b_eff = project_battery_power(obs.state.soc_kwh, b_req, cfg)
        residual = net - b_eff - gen_req  # positive = remaining deficit
        # Outside the threshold branch the generator still runs if needed to
        # respect the import limit.
        gen_req = _limit_generator_request(residual, cfg, required_kw=gen_req)
        return Action(battery_kw=b_req, generator_kw=gen_req)


def forecast_load_pv(
    obs: Observation,
) -> tuple[np.ndarray, np.ndarray]:
    """Build simple deterministic causal forecasts for the 24 h horizon.

    Thin wrapper around :func:`mgems.forecast.causal_forecasts` so that the
    simple MILP controller and the RL observation builder share one forecast.
    """
    return causal_forecasts(obs.load_history, obs.pv_history, obs.t, obs.horizon)


def forecast_load_pv_intraday(
    obs: Observation,
    params: IntradayForecastParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal forecasts with the decaying intraday PV ratio applied."""
    return causal_forecasts_intraday(
        obs.load_history, obs.pv_history, obs.t, obs.horizon, params=params
    )


class MpcMilp(Controller):
    """Rolling 24 h MILP using the simple causal forecast."""

    name = "mpc_milp"
    sees_future = False

    def __init__(
        self,
        terminal_value_eur_per_kwh: float = DEFAULT_MPC_TERMINAL_VALUE,
        mip_rel_gap: float = 1e-4,
    ) -> None:
        self.terminal_value_eur_per_kwh = float(terminal_value_eur_per_kwh)
        self.mip_rel_gap = float(mip_rel_gap)

    def _horizon_arrays(self, obs: Observation) -> tuple[np.ndarray, np.ndarray]:
        return forecast_load_pv(obs)

    def act(self, obs: Observation) -> Action:
        load_fc, pv_fc = self._horizon_arrays(obs)
        result = solve_milp(
            load_fc,
            pv_fc,
            obs.prices_forecast,
            obs.config,
            soc0_kwh=obs.state.soc_kwh,
            gen_on0=obs.state.gen_on,
            terminal_value_eur_per_kwh=self.terminal_value_eur_per_kwh,
            mip_rel_gap=self.mip_rel_gap,
        )
        return result.action


class MpcMilpIntraday(MpcMilp):
    """Rolling 24 h MILP with a causal intraday PV-ratio correction."""

    name = "mpc_milp_intraday"
    sees_future = False

    def __init__(
        self,
        terminal_value_eur_per_kwh: float = DEFAULT_MPC_TERMINAL_VALUE,
        mip_rel_gap: float = 1e-4,
        intraday_params: IntradayForecastParams | None = None,
    ) -> None:
        super().__init__(
            terminal_value_eur_per_kwh=terminal_value_eur_per_kwh,
            mip_rel_gap=mip_rel_gap,
        )
        self.intraday_params = intraday_params or get_intraday_params()

    def _horizon_arrays(self, obs: Observation) -> tuple[np.ndarray, np.ndarray]:
        return forecast_load_pv_intraday(obs, self.intraday_params)


class OracleMpc(MpcMilp):
    """Same rolling MILP but with true future load/PV over the 24 h horizon."""

    name = "oracle_mpc"
    sees_future = True

    def _horizon_arrays(self, obs: Observation) -> tuple[np.ndarray, np.ndarray]:
        if obs.full_load is None or obs.full_pv is None:
            raise RuntimeError("OracleMpc requires full_load and full_pv")
        t = obs.t
        H = obs.horizon
        return (
            obs.full_load[t : t + H].astype(float),
            obs.full_pv[t : t + H].astype(float),
        )
