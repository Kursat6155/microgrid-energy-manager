from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mgems.config import MicrogridConfig
from mgems.controllers import (
    DEFAULT_MPC_TERMINAL_VALUE,
    TOU_F1_GEN_THRESHOLD_KW,
    TOU_F2_GEN_THRESHOLD_KW,
    TOU_F3_TARGET_SOC,
    MpcMilp,
    MpcMilpIntraday,
    OracleMpc,
    RuleTOU,
)
from mgems.sim import State

ROOT = Path(__file__).resolve().parents[1]
CFG = MicrogridConfig()


def test_tuning_files_and_controller_defaults_agree() -> None:
    results_path = ROOT / "results" / "tuned_parameters.json"
    package_path = ROOT / "src" / "mgems" / "tuned_parameters.json"
    if not results_path.is_file() or not package_path.is_file():
        pytest.skip(
            "source tree results/ or src/ is absent (installed-package test run); "
            "installed package defaults are still exercised by controller tests"
        )
    results_payload = json.loads(results_path.read_text(encoding="utf-8"))
    package_payload = json.loads(package_path.read_text(encoding="utf-8"))
    assert results_payload == package_payload
    tou = results_payload["rule_tou"]
    assert RuleTOU().f3_target_soc == pytest.approx(tou["f3_target_soc"])
    assert RuleTOU().f1_gen_threshold_kw == pytest.approx(tou["f1_gen_threshold_kw"])
    assert RuleTOU().f2_gen_threshold_kw == pytest.approx(tou["f2_gen_threshold_kw"])
    assert TOU_F3_TARGET_SOC == pytest.approx(tou["f3_target_soc"])
    assert TOU_F1_GEN_THRESHOLD_KW == pytest.approx(tou["f1_gen_threshold_kw"])
    assert TOU_F2_GEN_THRESHOLD_KW == pytest.approx(tou["f2_gen_threshold_kw"])
    mpc_value = results_payload["mpc"]["terminal_value_eur_per_kwh"]
    assert MpcMilp().terminal_value_eur_per_kwh == pytest.approx(mpc_value)
    assert OracleMpc().terminal_value_eur_per_kwh == pytest.approx(mpc_value)
    assert DEFAULT_MPC_TERMINAL_VALUE == pytest.approx(mpc_value)
    intraday = results_payload["mpc_intraday"]
    params = MpcMilpIntraday().intraday_params
    assert params.window_hours == int(intraday["window_hours"])
    assert params.ratio_min == pytest.approx(intraday["ratio_min"])
    assert params.ratio_max == pytest.approx(intraday["ratio_max"])
    assert params.decay == pytest.approx(intraday["decay"])


def _fake_obs(band: str, load_now: float, pv_now: float, soc_kwh: float = 1000.0):
    return SimpleNamespace(
        config=CFG,
        band=band,
        load_now=load_now,
        pv_now=pv_now,
        state=State(soc_kwh, False),
    )


def test_rule_tou_runs_generator_before_battery_by_net_load_threshold() -> None:
    rule = RuleTOU(
        f3_target_soc=0.6, f1_gen_threshold_kw=300.0, f2_gen_threshold_kw=400.0
    )
    # F1: net load 500 >= 300 -> generator min(400, 500) = 400, battery covers 100.
    a1 = rule.act(_fake_obs("F1", load_now=600.0, pv_now=100.0))
    assert a1.generator_kw == pytest.approx(400.0)
    assert a1.battery_kw == pytest.approx(100.0)

    # Same net load 350 is below the F2 threshold -> no generator, battery 350.
    a2 = rule.act(_fake_obs("F2", load_now=450.0, pv_now=100.0))
    assert a2.generator_kw == pytest.approx(0.0)
    assert a2.battery_kw == pytest.approx(350.0)

    # F1: net load 320 between 300 and 400 -> generator at 320, battery idle.
    a3 = rule.act(_fake_obs("F1", load_now=420.0, pv_now=100.0))
    assert a3.generator_kw == pytest.approx(320.0)
    assert a3.battery_kw == pytest.approx(0.0)

    # Below threshold self-consumption discharge applies.
    a4 = rule.act(_fake_obs("F1", load_now=300.0, pv_now=100.0))
    assert a4.generator_kw == pytest.approx(0.0)
    assert a4.battery_kw == pytest.approx(200.0)
