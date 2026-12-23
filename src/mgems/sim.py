"""Single-hour microgrid simulator.

Sign convention: a positive battery action means AC discharge to the microgrid
(the battery loses ``P / eta_discharge`` kWh internally); a negative action
means AC charging from the microgrid (the battery gains ``eta_charge * |P|``
kWh internally). The generator action is either 0 (off) or a requested setpoint
that is projected onto ``[gen_min_kw, gen_max_kw]``.

Settlement order for a surplus after grid export and PV curtailment:
1. export up to the grid limit,
2. curtail PV (free),
3. reduce the generator towards its minimum output,
4. reduce battery discharge.

Any deficit is first covered by grid import up to the limit; the rest is
unserved energy and pays the unserved penalty.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import MicrogridConfig

DEFAULT_CONFIG = MicrogridConfig()

TOL = 1e-9


@dataclass(frozen=True)
class State:
    """State at the start of an hour."""

    soc_kwh: float
    gen_on: bool = False


@dataclass(frozen=True)
class Action:
    """Controller request for one hour (projected by the simulator)."""

    battery_kw: float = 0.0  # + discharge to AC, - charge from AC
    generator_kw: float = 0.0  # 0 = off, otherwise requested setpoint


@dataclass(frozen=True)
class StepResult:
    """Outcome and cost breakdown for one simulated hour."""

    state: State  # state at the END of the hour
    action: Action  # action actually applied after projection/settlement
    load_kw: float
    pv_available_kw: float
    pv_used_kw: float
    pv_curtailed_kw: float
    battery_charge_kw: float
    battery_discharge_kw: float
    soc_start_kwh: float
    soc_end_kwh: float
    generator_kw: float
    generator_on: bool
    generator_started: bool
    grid_import_kw: float
    grid_export_kw: float
    unserved_kw: float
    price_eur_per_kwh: float
    cost_import: float
    cost_export_revenue: float  # positive revenue; subtracted in cost_total
    cost_fuel: float
    cost_no_load: float
    cost_startup: float
    cost_battery_wear: float
    cost_unserved: float
    cost_total: float
    energy_balance_residual_kw: float


def project_battery_power(
    soc_kwh: float, request_kw: float, config: MicrogridConfig = DEFAULT_CONFIG
) -> float:
    """Project a requested AC battery power onto power and SoC limits.

    Returns signed AC power: positive discharge, negative charge.
    """
    request_kw = float(request_kw)
    if request_kw > 0.0:
        max_discharge = max(
            0.0,
            (soc_kwh - config.soc_min_kwh) * config.eta_discharge / config.dt_hours,
        )
        return min(request_kw, config.battery_power_kw, max_discharge)
    if request_kw < 0.0:
        max_charge = max(
            0.0,
            (config.soc_max_kwh - soc_kwh) / config.eta_charge / config.dt_hours,
        )
        return -min(-request_kw, config.battery_power_kw, max_charge)
    return 0.0


def project_generator_power(
    request_kw: float, config: MicrogridConfig = DEFAULT_CONFIG
) -> tuple[float, bool]:
    """Return ``(projected_kw, on)`` for a generator request."""
    request_kw = float(request_kw)
    if request_kw <= 0.0:
        return 0.0, False
    return min(max(request_kw, config.gen_min_kw), config.gen_max_kw), True


def _as_action(action) -> Action:
    if isinstance(action, Action):
        return action
    if isinstance(action, (tuple, list)) and len(action) == 2:
        return Action(float(action[0]), float(action[1]))
    raise TypeError("action must be Action or a (battery_kw, generator_kw) pair")


def step(
    state: State,
    action: Action | tuple[float, float],
    *,
    load_kw: float,
    pv_available_kw: float,
    price_eur_per_kwh: float,
    config: MicrogridConfig = DEFAULT_CONFIG,
) -> StepResult:
    """Simulate one hour, project the action, settle the balance and cost it."""
    action = _as_action(action)
    dt = config.dt_hours
    load_kw = max(0.0, float(load_kw))
    pv_available_kw = max(0.0, float(pv_available_kw))
    price = float(price_eur_per_kwh)

    soc_start = float(state.soc_kwh)
    prev_gen_on = bool(state.gen_on)

    # --- project requests onto the feasible set ---------------------------
    b_proj = project_battery_power(soc_start, action.battery_kw, config)
    b_dis = max(0.0, b_proj)
    b_ch = max(0.0, -b_proj)
    g_sched, gen_cmd_on = project_generator_power(action.generator_kw, config)
    gen_started = gen_cmd_on and not prev_gen_on

    # --- settle the hourly energy balance ---------------------------------
    pv_used = pv_available_kw
    pv_curtailed = 0.0
    imp = 0.0
    exp = 0.0
    unserved = 0.0
    g_act = g_sched
    b_dis_act = b_dis
    b_ch_act = b_ch

    net = pv_available_kw + g_act + b_dis_act - b_ch_act - load_kw
    if net < -TOL:
        deficit = -net
        imp = min(deficit, config.grid_import_limit_kw)
        unserved = max(0.0, deficit - imp)
    elif net > TOL:
        surplus = net
        exp = min(surplus, config.grid_export_limit_kw)
        rem = surplus - exp
        if rem > TOL:
            pv_curtailed = min(rem, pv_used)
            pv_used -= pv_curtailed
            rem -= pv_curtailed
        if rem > TOL and g_act > 0.0:
            reducible = max(0.0, g_act - config.gen_min_kw)
            reduction = min(rem, reducible)
            g_act -= reduction
            rem -= reduction
        if rem > TOL and b_dis_act > 0.0:
            reduction = min(rem, b_dis_act)
            b_dis_act -= reduction
            rem -= reduction
        if rem > 1e-6:
            raise RuntimeError(
                "unresolvable surplus after export limit, PV curtailment, generator "
                f"minimum and battery discharge reduction: {rem:.6f} kW"
            )
        unserved = 0.0
    # Remove tiny floating point noise so that balanced hours are exact
    if abs(net) <= TOL:
        imp = exp = unserved = 0.0

    # --- update state ------------------------------------------------------
    if b_dis_act > 0.0:
        soc_end = soc_start - b_dis_act * dt / config.eta_discharge
    elif b_ch_act > 0.0:
        soc_end = soc_start + config.eta_charge * b_ch_act * dt
    else:
        soc_end = soc_start
    # Only guard against sub-1e-9 rounding drift outside the feasible bounds.
    if soc_end < config.soc_min_kwh - 1e-7 or soc_end > config.soc_max_kwh + 1e-7:
        raise RuntimeError(f"SoC bounds violated: {soc_end}")
    soc_end = min(max(soc_end, config.soc_min_kwh), config.soc_max_kwh)
    gen_on = bool(gen_cmd_on and g_act > 0.0)

    # --- costs (EUR) -------------------------------------------------------
    cost_import = imp * dt * price
    cost_export_revenue = exp * dt * config.export_price_eur_per_kwh
    cost_fuel = config.gen_fuel_eur_per_kwh * g_act * dt if gen_on else 0.0
    cost_no_load = config.gen_no_load_eur_per_h * dt if gen_on else 0.0
    cost_startup = config.gen_startup_eur if gen_started else 0.0
    cost_wear = config.battery_wear_eur_per_kwh * (b_dis_act + b_ch_act) * dt
    cost_unserved = config.unserved_penalty_eur_per_kwh * unserved * dt
    cost_total = (
        cost_import
        - cost_export_revenue
        + cost_fuel
        + cost_no_load
        + cost_startup
        + cost_wear
        + cost_unserved
    )

    balance_residual = (
        pv_used + g_act + b_dis_act + imp - (load_kw - unserved + b_ch_act + exp)
    )

    return StepResult(
        state=State(soc_kwh=float(soc_end), gen_on=gen_on),
        action=Action(battery_kw=b_dis_act - b_ch_act, generator_kw=g_act),
        load_kw=load_kw,
        pv_available_kw=pv_available_kw,
        pv_used_kw=pv_used,
        pv_curtailed_kw=pv_curtailed,
        battery_charge_kw=b_ch_act,
        battery_discharge_kw=b_dis_act,
        soc_start_kwh=soc_start,
        soc_end_kwh=soc_end,
        generator_kw=g_act,
        generator_on=gen_on,
        generator_started=bool(gen_started and gen_on),
        grid_import_kw=imp,
        grid_export_kw=exp,
        unserved_kw=unserved,
        price_eur_per_kwh=price,
        cost_import=cost_import,
        cost_export_revenue=cost_export_revenue,
        cost_fuel=cost_fuel,
        cost_no_load=cost_no_load,
        cost_startup=cost_startup,
        cost_battery_wear=cost_wear,
        cost_unserved=cost_unserved,
        cost_total=cost_total,
        energy_balance_residual_kw=balance_residual,
    )
