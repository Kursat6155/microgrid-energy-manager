"""Hand-computed answers to the exercises at the end of each doc."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from mgems.config import MicrogridConfig
from mgems.forecast import (
    IntradayForecastParams,
    causal_forecasts_intraday,
)
from mgems.milp import solve_milp
from mgems.rl.tabular import ToyMDP
from mgems.sim import Action, State, step
from mgems.tariff import tariff_band, tariff_price

CFG = MicrogridConfig()


def test_doc_00_exercise_1_energy_from_power_and_time() -> None:
    # 100 kW for 3 h = 300 kWh imported.
    state = State(1000.0, False)
    total_import = 0.0
    for _ in range(3):
        res = step(
            state,
            Action(0.0, 0.0),
            load_kw=100.0,
            pv_available_kw=0.0,
            price_eur_per_kwh=0.15,
            config=CFG,
        )
        total_import += res.grid_import_kw
        state = res.state
    assert total_import == pytest.approx(300.0)


def test_doc_00_exercise_2_pv_export_revenue() -> None:
    # 400 kW PV, 250 kW load: 150 kWh exported at 0.08 EUR/kWh = 12 EUR.
    res = step(
        State(1000.0, False),
        Action(0.0, 0.0),
        load_kw=250.0,
        pv_available_kw=400.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert res.grid_export_kw == pytest.approx(150.0)
    assert res.cost_export_revenue == pytest.approx(12.0)
    assert res.cost_total == pytest.approx(-12.0)


def test_doc_00_exercise_3_charge_and_discharge_soc_wear() -> None:
    # Charge 500 kW AC for 1 h: SoC 1000 + 0.95*500 = 1475 kWh.
    charge = step(
        State(1000.0, False),
        Action(-500.0, 0.0),
        load_kw=0.0,
        pv_available_kw=500.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert charge.state.soc_kwh == pytest.approx(1475.0)
    # Discharge 475 kW AC for 1 h: SoC 1475 - 475/0.95 = 975 kWh.
    discharge = step(
        charge.state,
        Action(475.0, 0.0),
        load_kw=475.0,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert discharge.state.soc_kwh == pytest.approx(975.0)
    # Wear = 0.02 * (500 + 475) = 19.50 EUR.
    assert charge.cost_battery_wear + discharge.cost_battery_wear == pytest.approx(19.50)


def test_doc_01_exercise_1_round_trip_and_wear() -> None:
    # 200 kWh AC in -> 190 kWh stored -> 180.5 kWh AC out; wear 0.02*(380.5)=7.61.
    charge = step(
        State(1000.0, False),
        Action(-200.0, 0.0),
        load_kw=0.0,
        pv_available_kw=200.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert charge.state.soc_kwh == pytest.approx(1190.0)
    discharge = step(
        charge.state,
        Action(180.5, 0.0),
        load_kw=180.5,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert discharge.state.soc_kwh == pytest.approx(1000.0)
    assert charge.cost_battery_wear + discharge.cost_battery_wear == pytest.approx(7.61)


def test_doc_01_exercise_2_tariff_band_and_dst_free_winter_hour() -> None:
    # Monday 2019-01-07 06:30 UTC is 07:30 local CET -> F2 0.22 EUR/kWh.
    ts = datetime(2019, 1, 7, 6, 30, tzinfo=timezone.utc)
    assert tariff_band(ts) == "F2"
    assert tariff_price(ts, CFG) == pytest.approx(0.22)


def test_doc_01_exercise_3_generator_projection_and_cost() -> None:
    # Request 50 kW -> projected 160 kW; load 300 -> import 140 at F1 price.
    res = step(
        State(1000.0, False),
        Action(0.0, 50.0),
        load_kw=300.0,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.28,
        config=CFG,
    )
    assert res.generator_kw == pytest.approx(160.0)
    assert res.grid_import_kw == pytest.approx(140.0)
    expected = 140.0 * 0.28 + 160.0 * 0.17 + 4.0 + 20.0
    assert res.cost_total == pytest.approx(expected)
    assert res.cost_total == pytest.approx(90.4)


def test_doc_02_exercise_1_three_hour_milp_cost() -> None:
    load = np.array([300.0, 300.0, 300.0])
    pv = np.zeros(3)
    prices = np.full(3, 0.28)
    res = solve_milp(
        load,
        pv,
        prices,
        CFG,
        soc0_kwh=CFG.soc_min_kwh,
        gen_on0=False,
        terminal_value_eur_per_kwh=0.0,
    )
    assert res.objective == pytest.approx(185.0, abs=1e-6)
    assert np.allclose(res.generator_kw, 300.0, atol=1e-6)


def test_doc_02_exercise_2_gap_percentage() -> None:
    lb = 601939.50
    cost = 613611.80
    gap_pct = 100.0 * (cost - lb) / abs(lb)
    assert gap_pct == pytest.approx(1.9391, abs=1e-4)


def test_doc_02_exercise_3_intraday_pv_ratio_leads() -> None:
    # Base forecast 100 kW, recent observed/base ratio 1.2, decay 0.5.
    pv = np.full(80, 100.0)
    pv[74:80] = 120.0
    params = IntradayForecastParams(
        window_hours=6, ratio_min=0.5, ratio_max=1.5, decay=0.5
    )
    load = np.full(80, 400.0)
    _, pv_fc = causal_forecasts_intraday(load, pv, 79, horizon=3, params=params)
    assert pv_fc[1] == pytest.approx(120.0)
    assert pv_fc[2] == pytest.approx(110.0)


def test_doc_03_exercise_1_double_dqn_target() -> None:
    # y = r + gamma * Q_target(s', argmax_a' Q_online(s', a')).
    r, gamma = -1.0, 0.9
    q_online_next = np.array([2.0, 5.0, 3.0])
    q_target_next = np.array([2.0, 5.0, 3.0])
    next_a = int(np.argmax(q_online_next))
    y = r + gamma * float(q_target_next[next_a])
    assert y == pytest.approx(3.5)


def test_doc_03_exercise_2_three_step_return() -> None:
    rewards = np.array([-1.0, -2.0, -3.0])
    gamma = 0.9
    next_q = 10.0
    ret = sum((gamma**j) * rewards[j] for j in range(3)) + (gamma**3) * next_q
    assert ret == pytest.approx(2.06)


def test_doc_03_exercise_3_toy_mdp_dp_cost() -> None:
    mdp = ToyMDP(CFG)
    dp_cost, q_star = mdp.dp_optimal()
    assert dp_cost == pytest.approx(408.5)
    assert q_star.shape == (6, 5, 2, 6)
