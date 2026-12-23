from __future__ import annotations

import numpy as np
import pytest

from mgems.forecast import (
    IntradayForecastParams,
    causal_forecasts,
    causal_forecasts_intraday,
    intraday_pv_ratio,
)

PARAMS = IntradayForecastParams(
    window_hours=6, ratio_min=0.5, ratio_max=1.5, decay=0.5
)


def test_intraday_ratio_hand_computed_and_clipped() -> None:
    # Constant base PV of 100 kW; the last 6 observed hours are 150 kW.
    pv = np.full(80, 100.0)
    pv[74:80] = 150.0
    ratio = intraday_pv_ratio(pv, 79, PARAMS)
    assert ratio == pytest.approx(450.0 / 600.0 * 2.0)  # 900/600 = 1.5
    assert ratio == pytest.approx(1.5)

    # Raw ratio 2.0 is clipped to 1.5; lead-1 multiplier is 1.5, lead-2 = 1.25.
    pv2 = np.full(80, 100.0)
    pv2[74:80] = 200.0
    assert intraday_pv_ratio(pv2, 79, PARAMS) == pytest.approx(1.5)
    load = np.full(80, 500.0)
    load_fc, pv_fc = causal_forecasts(load, pv2, 79, horizon=4)
    load_fc_intra, pv_intra = causal_forecasts_intraday(
        load, pv2, 79, horizon=4, params=PARAMS
    )
    assert np.allclose(load_fc_intra, load_fc)
    assert pv_fc[1] == pytest.approx(100.0)
    assert pv_intra[0] == pytest.approx(200.0)  # current measurement kept
    assert pv_intra[1] == pytest.approx(150.0)  # 100 * 1.5
    assert pv_intra[2] == pytest.approx(125.0)  # 100 * 1.25
    assert pv_intra[3] == pytest.approx(112.5)  # 100 * 1.125

    # Observed zero clips at 0.5: lead 1 = 50 kW, lead 2 = 75 kW.
    pv3 = np.full(80, 100.0)
    pv3[74:80] = 0.0
    assert intraday_pv_ratio(pv3, 79, PARAMS) == pytest.approx(0.5)
    _, pv_low = causal_forecasts_intraday(load, pv3, 79, horizon=3, params=PARAMS)
    assert pv_low[1] == pytest.approx(50.0)
    assert pv_low[2] == pytest.approx(75.0)


def test_intraday_ratio_is_one_without_forecast_energy() -> None:
    # Before 72 h of history the ratio cannot be estimated.
    pv = np.zeros(30)
    assert intraday_pv_ratio(pv, 29, PARAMS) == 1.0
    # Night: all base forecasts are zero, so the ratio stays neutral.
    pv_night = np.zeros(96)
    assert intraday_pv_ratio(pv_night, 95, PARAMS) == 1.0
    _, pv_fc = causal_forecasts_intraday(
        np.zeros(96), pv_night, 95, horizon=4, params=PARAMS
    )
    assert np.allclose(pv_fc, 0.0)
