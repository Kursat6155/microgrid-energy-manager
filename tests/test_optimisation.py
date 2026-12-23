from __future__ import annotations

import numpy as np
import pytest

from mgems.config import MicrogridConfig
from mgems.controllers import (
    MpcMilp,
    MpcMilpIntraday,
    OracleMpc,
    RuleNoBattery,
    RuleSelfConsumption,
    RuleTOU,
)
from mgems.data import slice_data, synthetic_year
from mgems.discrete import OracleDiscrete
from mgems.dp import DpOracleDayController, solve_dp_day
from mgems.lp import lower_bound_lp
from mgems.milp import solve_milp
from mgems.runner import simulate
from mgems.tariff import tariff_price

CFG = MicrogridConfig()


def test_three_hour_milp_solved_by_hand() -> None:
    # Three identical hours: load 300 kW, no PV, F1 price 0.28 EUR/kWh.
    # Battery starts empty (soc_min) so it cannot help; terminal value 0.
    # Generator off: 3 * 300 * 0.28 = 252 EUR.
    # Generator on at 300 kW every hour (must pay one start-up 20 EUR):
    #   3 * (0.17 * 300 + 4) + 20 = 3 * 55 + 20 = 185 EUR.
    # Running it for only 2 hours would cost 2*55+20 + 1*84 = 214 EUR;
    # 1 hour would cost 55+20+2*84 = 243 EUR. So the hand optimum is 185 EUR
    # with generator 300 kW in every hour and no battery action.
    load = np.array([300.0, 300.0, 300.0])
    pv = np.array([0.0, 0.0, 0.0])
    prices = np.array([0.28, 0.28, 0.28])
    result = solve_milp(
        load,
        pv,
        prices,
        CFG,
        soc0_kwh=CFG.soc_min_kwh,
        gen_on0=False,
        terminal_value_eur_per_kwh=0.0,
    )
    assert result.success
    assert result.objective == pytest.approx(185.0, abs=1e-6)
    assert result.action.generator_kw == pytest.approx(300.0)
    assert result.action.battery_kw == pytest.approx(0.0)
    assert np.allclose(result.generator_kw, 300.0, atol=1e-6)
    assert np.allclose(result.battery_kw, 0.0, atol=1e-6)


def test_dp_oracle_day_matches_milp_within_discretisation_tolerance() -> None:
    data = synthetic_year(seed=1)
    start = 170 * 24
    sl = slice(start, start + 24)
    load = data.load_kw[sl]
    pv = data.pv_kw[sl]
    prices = np.array([tariff_price(ts, CFG) for ts in data.timestamps[sl]])
    terminal_value = 0.15

    milp_res = solve_milp(
        load,
        pv,
        prices,
        CFG,
        soc0_kwh=CFG.soc_start_kwh,
        gen_on0=False,
        terminal_value_eur_per_kwh=terminal_value,
    )
    dp_res = solve_dp_day(
        load,
        pv,
        prices,
        CFG,
        soc_start_kwh=CFG.soc_start_kwh,
        gen_on_start=False,
        terminal_value_eur_per_kwh=terminal_value,
        n_soc=41,
    )
    # Both objectives include -terminal_value * end_soc; the DP uses a 40 kWh
    # SoC grid, so it can only be equal or more expensive than the MILP.
    assert dp_res.objective >= milp_res.objective - 1e-6
    tolerance = 0.015 * abs(milp_res.objective)  # stated ~1.5% discretisation tolerance
    assert dp_res.objective - milp_res.objective <= tolerance
    assert len(dp_res.actions) == 24


def test_lp_bound_orders_controllers_on_synthetic_week() -> None:
    week = slice_data(synthetic_year(seed=5), 180 * 24, 187 * 24)
    lb = lower_bound_lp(week, CFG)
    assert lb.success

    oracle = simulate(OracleMpc(), week, CFG)
    mpc = simulate(MpcMilp(), week, CFG)
    mpc_intra = simulate(MpcMilpIntraday(), week, CFG)
    controllers = [
        oracle,
        mpc,
        mpc_intra,
        simulate(RuleNoBattery(), week, CFG),
        simulate(RuleSelfConsumption(), week, CFG),
        simulate(RuleTOU(), week, CFG),
        simulate(DpOracleDayController(), week, CFG),
        simulate(OracleDiscrete(n_soc=321), week, CFG),
    ]
    for res in controllers:
        assert res.max_abs_balance_residual_kw < 1e-6
        assert res.total_cost >= lb.total_cost - 1e-6
    assert oracle.total_cost <= mpc.total_cost + 1e-6
    assert oracle.total_cost <= mpc_intra.total_cost + 1e-6
    for res in controllers[3:]:
        if res.name == "oracle_discrete":
            continue
        assert oracle.total_cost <= res.total_cost + 1e-6


@pytest.mark.parametrize(
    "controller",
    [
        RuleNoBattery(),
        RuleSelfConsumption(),
        RuleTOU(),
        MpcMilp(),
        MpcMilpIntraday(),
    ],
)
def test_no_lookahead_for_non_oracle_controllers(controller) -> None:
    base = synthetic_year(seed=11, hours=48)
    cut = 30
    modified = slice_data(base, 0, 48)
    modified.load_kw[cut:] = modified.load_kw[cut:] * 5.0
    modified.pv_kw[cut:] = 0.0

    res_base = simulate(controller, base, CFG)
    # fresh controller instance to avoid any stateful cache between runs
    controller2 = type(controller)(
        **(
            {
                "f3_target_soc": controller.f3_target_soc,
                "f1_gen_threshold_kw": controller.f1_gen_threshold_kw,
                "f2_gen_threshold_kw": controller.f2_gen_threshold_kw,
            }
            if isinstance(controller, RuleTOU)
            else (
                {"terminal_value_eur_per_kwh": controller.terminal_value_eur_per_kwh}
                if isinstance(controller, MpcMilp)
                else {}
            )
        )
    )
    res_mod = simulate(controller2, modified, CFG)

    h = cut
    assert np.allclose(
        res_base.battery_discharge_kw[:h] - res_base.battery_charge_kw[:h],
        res_mod.battery_discharge_kw[:h] - res_mod.battery_charge_kw[:h],
        atol=1e-9,
    )
    assert np.allclose(res_base.generator_kw[:h], res_mod.generator_kw[:h], atol=1e-9)
    assert np.allclose(
        res_base.grid_import_kw[:h], res_mod.grid_import_kw[:h], atol=1e-9
    )


def test_cost_breakdown_components_add_up_to_total() -> None:
    week = slice_data(synthetic_year(seed=6), 100 * 24, 103 * 24)
    res = simulate(RuleTOU(), week, CFG)
    m = res.metrics(CFG)
    additive = (
        m["cost_import_eur"]
        - m["export_revenue_eur"]
        + m["cost_fuel_eur"]
        + m["cost_no_load_eur"]
        + m["cost_startup_eur"]
        + m["cost_battery_wear_eur"]
        + m["cost_unserved_eur"]
        + m["terminal_cost_eur"]
    )
    assert additive == pytest.approx(m["total_cost_eur"], abs=1e-6)
