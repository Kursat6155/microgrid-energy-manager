from __future__ import annotations

from dataclasses import replace

import pytest

from mgems.config import MicrogridConfig
from mgems.sim import Action, State, step

CFG = MicrogridConfig()


def test_battery_round_trip_efficiency() -> None:
    # 100 kWh AC in -> 95 kWh stored -> 90.25 kWh AC out
    state = State(CFG.soc_start_kwh, False)
    charge = step(
        state,
        Action(battery_kw=-100.0, generator_kw=0.0),
        load_kw=0.0,
        pv_available_kw=100.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert charge.battery_charge_kw == pytest.approx(100.0)
    assert charge.state.soc_kwh == pytest.approx(1000.0 + 95.0)
    assert charge.grid_import_kw == pytest.approx(0.0)
    assert charge.grid_export_kw == pytest.approx(0.0)
    assert charge.cost_battery_wear == pytest.approx(0.02 * 100.0)

    discharge = step(
        charge.state,
        Action(battery_kw=90.25, generator_kw=0.0),
        load_kw=90.25,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert discharge.battery_discharge_kw == pytest.approx(90.25)
    assert discharge.state.soc_kwh == pytest.approx(1000.0)
    assert discharge.grid_import_kw == pytest.approx(0.0)
    assert discharge.grid_export_kw == pytest.approx(0.0)
    assert abs(discharge.energy_balance_residual_kw) < 1e-9


def test_power_and_soc_clipping() -> None:
    # Charge request above power limit is clipped to 500 kW
    res = step(
        State(1000.0, False),
        Action(-1000.0, 0.0),
        load_kw=500.0,
        pv_available_kw=500.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert res.battery_charge_kw == pytest.approx(500.0)
    assert res.state.soc_kwh == pytest.approx(1475.0)

    # Charge near upper SoC limit is clipped by remaining storage capacity
    res2 = step(
        State(1475.0, False),
        Action(-1000.0, 0.0),
        load_kw=0.0,
        pv_available_kw=500.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    expected_charge = (1800.0 - 1475.0) / 0.95
    assert res2.battery_charge_kw == pytest.approx(expected_charge)
    assert res2.state.soc_kwh == pytest.approx(1800.0)

    # Discharge request above power limit is clipped to 500 kW
    res3 = step(
        State(1000.0, False),
        Action(1000.0, 0.0),
        load_kw=0.0,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert res3.battery_discharge_kw == pytest.approx(500.0)
    assert res3.state.soc_kwh == pytest.approx(1000.0 - 500.0 / 0.95)

    # Discharge near lower SoC limit is clipped by remaining stored energy
    res4 = step(
        State(220.0, False),
        Action(500.0, 0.0),
        load_kw=0.0,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert res4.battery_discharge_kw == pytest.approx((220.0 - 200.0) * 0.95)
    assert res4.state.soc_kwh == pytest.approx(200.0)


def test_generator_min_load_and_startup_billing() -> None:
    state = State(1000.0, False)
    first = step(
        state,
        Action(0.0, 50.0),  # below minimum -> projected to 160 kW
        load_kw=500.0,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.28,
        config=CFG,
    )
    assert first.generator_kw == pytest.approx(160.0)
    assert first.generator_on is True
    assert first.generator_started is True
    assert first.grid_import_kw == pytest.approx(340.0)
    assert first.cost_fuel == pytest.approx(0.17 * 160.0)
    assert first.cost_no_load == pytest.approx(4.0)
    assert first.cost_startup == pytest.approx(20.0)
    expected = 0.28 * 340.0 + 0.17 * 160.0 + 4.0 + 20.0
    assert first.cost_total == pytest.approx(expected)

    second = step(
        first.state,
        Action(0.0, 200.0),
        load_kw=500.0,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.28,
        config=CFG,
    )
    assert second.generator_kw == pytest.approx(200.0)
    assert second.generator_started is False
    assert second.cost_startup == pytest.approx(0.0)
    assert second.cost_no_load == pytest.approx(4.0)
    assert second.cost_fuel == pytest.approx(0.17 * 200.0)

    off = step(
        second.state,
        Action(0.0, 0.0),
        load_kw=100.0,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert off.generator_on is False
    assert off.grid_import_kw == pytest.approx(100.0)
    assert off.cost_no_load == pytest.approx(0.0)

    again = step(
        off.state,
        Action(0.0, 1000.0),  # above maximum -> projected to 400 kW
        load_kw=500.0,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.28,
        config=CFG,
    )
    assert again.generator_kw == pytest.approx(400.0)
    assert again.generator_started is True
    assert again.cost_startup == pytest.approx(20.0)


def test_import_limit_and_unserved_energy() -> None:
    res = step(
        State(1000.0, False),
        Action(0.0, 0.0),
        load_kw=2000.0,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    assert res.grid_import_kw == pytest.approx(800.0)
    assert res.unserved_kw == pytest.approx(1200.0)
    assert res.cost_unserved == pytest.approx(3.0 * 1200.0)
    assert res.cost_import == pytest.approx(0.15 * 800.0)
    assert res.cost_total == pytest.approx(0.15 * 800.0 + 3.0 * 1200.0)
    assert abs(res.energy_balance_residual_kw) < 1e-9


def test_curtailment_order() -> None:
    # PV is curtailed before the generator is reduced
    res = step(
        State(1000.0, True),
        Action(0.0, 400.0),
        load_kw=100.0,
        pv_available_kw=1000.0,
        price_eur_per_kwh=0.15,
        config=CFG,
    )
    # net before settlement = 1000 + 400 - 100 = 1300; export 800; curtail 500
    assert res.grid_export_kw == pytest.approx(800.0)
    assert res.pv_curtailed_kw == pytest.approx(500.0)
    assert res.pv_used_kw == pytest.approx(500.0)
    assert res.generator_kw == pytest.approx(400.0)
    assert abs(res.energy_balance_residual_kw) < 1e-9

    # With a tighter export limit: PV is already zero, generator goes to min,
    # then battery discharge is reduced to clear the remaining surplus.
    tight = replace(CFG, grid_export_limit_kw=500.0)
    res2 = step(
        State(1000.0, True),
        Action(500.0, 400.0),
        load_kw=0.0,
        pv_available_kw=0.0,
        price_eur_per_kwh=0.15,
        config=tight,
    )
    # net = 0 + 400 + 500 = 900; export 500 leaves 400; generator min 160
    # absorbs 240; remaining 160 is removed from battery discharge.
    assert res2.grid_export_kw == pytest.approx(500.0)
    assert res2.pv_curtailed_kw == pytest.approx(0.0)
    assert res2.generator_kw == pytest.approx(160.0)
    assert res2.battery_discharge_kw == pytest.approx(340.0)
    assert res2.soc_end_kwh == pytest.approx(1000.0 - 340.0 / 0.95)
    assert abs(res2.energy_balance_residual_kw) < 1e-9
