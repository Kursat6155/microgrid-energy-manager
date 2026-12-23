from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from mgems.config import MicrogridConfig
from mgems.controllers import forecast_load_pv, forecast_load_pv_intraday
from mgems.data import synthetic_year
from mgems.rl.actions import ACTION_TABLE, N_ACTIONS, action_requests
from mgems.rl.env import VectorMicrogridEnv, batch_step
from mgems.rl.observations import (
    OBS_DIM,
    build_observation,
    build_observation_table,
    compute_norm_stats,
)
from mgems.runner import Observation
from mgems.sim import State, step

CFG = MicrogridConfig()


def test_batch_step_matches_scalar_step_for_2000_random_transitions() -> None:
    rng = np.random.default_rng(12345)
    n = 2000
    soc = rng.uniform(CFG.soc_min_kwh, CFG.soc_max_kwh, n)
    gen_on = rng.integers(0, 2, n).astype(bool)
    b_req = rng.uniform(-800.0, 800.0, n)
    g_req = rng.uniform(-100.0, 600.0, n)
    load = rng.uniform(0.0, 2000.0, n)
    pv = rng.uniform(0.0, 2000.0, n)
    price = rng.choice(np.array([0.15, 0.22, 0.28]), n)
    got = batch_step(soc, gen_on, b_req, g_req, load, pv, price, CFG)
    max_diff = 0.0
    for i in range(n):
        ref = step(
            State(float(soc[i]), bool(gen_on[i])),
            (float(b_req[i]), float(g_req[i])),
            load_kw=float(load[i]),
            pv_available_kw=float(pv[i]),
            price_eur_per_kwh=float(price[i]),
            config=CFG,
        )
        vals = [
            got.state_soc_kwh[i] - ref.state.soc_kwh,
            float(got.state_gen_on[i]) - float(ref.state.gen_on),
            got.battery_charge_kw[i] - ref.battery_charge_kw,
            got.battery_discharge_kw[i] - ref.battery_discharge_kw,
            got.generator_kw[i] - ref.generator_kw,
            got.grid_import_kw[i] - ref.grid_import_kw,
            got.grid_export_kw[i] - ref.grid_export_kw,
            got.pv_used_kw[i] - ref.pv_used_kw,
            got.pv_curtailed_kw[i] - ref.pv_curtailed_kw,
            got.unserved_kw[i] - ref.unserved_kw,
            got.cost_total[i] - ref.cost_total,
            got.energy_balance_residual_kw[i] - ref.energy_balance_residual_kw,
        ]
        max_diff = max(max_diff, max(abs(v) for v in vals))
        assert abs(ref.energy_balance_residual_kw) < 1e-6
    assert max_diff < 1e-6
    assert np.all(np.abs(got.energy_balance_residual_kw) < 1e-6)


def test_action_set_has_18_actions_and_follow_net_load() -> None:
    assert N_ACTIONS == 18
    assert len(ACTION_TABLE) == 18
    assert sum(spec.is_follow for spec in ACTION_TABLE) == 3
    # follow with generator 0: request = load - pv
    b, g = action_requests(15, 700.0, 200.0, CFG)
    assert g == pytest.approx(0.0)
    assert b == pytest.approx(500.0)
    # follow with generator 200: request = load - pv - 200
    b, g = action_requests(16, 700.0, 200.0, CFG)
    assert g == pytest.approx(200.0)
    assert b == pytest.approx(300.0)
    # fixed battery/generator level
    b, g = action_requests(10, 700.0, 200.0, CFG)
    assert b == pytest.approx(-500.0)
    assert g == pytest.approx(400.0)


def test_vector_env_uses_at_least_168h_windows_and_hourly_rewards() -> None:
    data = synthetic_year(seed=3, hours=400)
    prices = np.full(len(data), 0.2)
    with pytest.raises(ValueError):
        VectorMicrogridEnv(
            data.load_kw, data.pv_kw, prices, CFG, batch_size=2, horizon=100
        )
    env = VectorMicrogridEnv(
        data.load_kw, data.pv_kw, prices, CFG, batch_size=3, horizon=168, seed=0
    )
    # All episodes start with generator off and random SoC inside limits.
    assert np.all(~env.gen_on)
    assert np.all(env.soc_kwh >= CFG.soc_min_kwh)
    assert np.all(env.soc_kwh <= CFG.soc_max_kwh)
    out = env.step([-250.0, 0.0, 250.0], [0.0, 200.0, 400.0])
    res = out["result"]
    assert np.allclose(out["reward"], -res.cost_total / env.reward_scale)
    assert out["truncated"].shape == (3,)


def test_observation_matches_mpc_forecast_and_uses_2017_stats(tmp_path) -> None:
    data = synthetic_year(seed=4, year=2017, hours=400)
    norm = compute_norm_stats(data, CFG)
    table = build_observation_table(data, CFG, norm)
    assert table.shape == (400, OBS_DIM)
    t = 190
    obs = Observation(
        t=t,
        timestamp=data.timestamps[t],
        state=State(1000.0, False),
        config=CFG,
        total_hours=len(data),
        year=2017,
        band="F3",
        price_now=0.15,
        load_history=data.load_kw[: t + 1],
        pv_history=data.pv_kw[: t + 1],
        load_now=float(data.load_kw[t]),
        pv_now=float(data.pv_kw[t]),
        prices_forecast=np.full(24, 0.15),
    )
    vec = build_observation(obs, norm, CFG)
    # Columns 2 onward (time/forecast features) must match the table row.
    assert np.allclose(vec[2:], table[t, 2:], atol=1e-5)
    assert vec[0] == pytest.approx(1000.0 / CFG.battery_capacity_kwh)
    fc_load, fc_pv = forecast_load_pv_intraday(obs)
    from mgems.rl.observations import HORIZON

    assert np.allclose(
        vec[9 : 9 + HORIZON],
        (fc_load - norm.load_mean) / norm.load_std,
        atol=1e-5,
    )
    assert np.allclose(
        vec[9 + HORIZON : 9 + 2 * HORIZON],
        (fc_pv - norm.pv_mean) / norm.pv_std,
        atol=1e-5,
    )
    # Legacy base forecast mode still matches the simple MPC forecast.
    vec_base = build_observation(obs, norm, CFG, forecast_mode="base")
    fc_load_base, fc_pv_base = forecast_load_pv(obs)
    assert np.allclose(
        vec_base[9 + HORIZON : 9 + 2 * HORIZON],
        (fc_pv_base - norm.pv_mean) / norm.pv_std,
        atol=1e-5,
    )
    assert np.allclose(
        vec_base[9 : 9 + HORIZON],
        (fc_load_base - norm.load_mean) / norm.load_std,
        atol=1e-5,
    )


def test_core_and_rl_inference_import_without_torch() -> None:
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import mgems, mgems.rl, mgems.rl.numpy_policy, mgems.rl.tabular; "
        "print('ok')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout


def test_reward_baseline_is_state_independent_shift() -> None:
    data = synthetic_year(seed=3, hours=400)
    prices = np.full(len(data), 0.2)
    env = VectorMicrogridEnv(
        data.load_kw,
        data.pv_kw,
        prices,
        CFG,
        batch_size=2,
        horizon=168,
        reward_scale=100.0,
        reward_baseline_eur_per_hour=70.0,
        seed=0,
    )
    out = env.step([0.0, 0.0], [0.0, 0.0])
    res = out["result"]
    assert np.allclose(out["reward"], -(res.cost_total - 70.0) / 100.0)
