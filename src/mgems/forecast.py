"""Causal load and PV forecasts used by the rolling MILP and the RL agent.

Two variants are provided:

``causal_forecasts``
    The simple forecast: load is the same hour one week earlier with a 24 h
    level correction, PV is the mean of the same hour over the previous three
    days.

``causal_forecasts_intraday``
    The same load forecast and the same base PV forecast, multiplied by a
    causal intraday PV ratio. The ratio compares observed PV energy with the
    base PV forecast energy over the last few daylight hours, is clipped, and
    decays toward 1 with the forecast lead time. It corrects a persistent
    forecast bias during the day without using any future information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IntradayForecastParams:
    """Parameters of the causal intraday PV ratio (tuned on 2017/2018)."""

    window_hours: int = 6
    ratio_min: float = 0.5
    ratio_max: float = 1.5
    decay: float = 0.85


def get_intraday_params() -> IntradayForecastParams:
    """Load the tuned intraday forecast parameters from package data."""
    from .tuned import TUNED_PARAMETERS

    section = TUNED_PARAMETERS["mpc_intraday"]
    return IntradayForecastParams(
        window_hours=int(section["window_hours"]),
        ratio_min=float(section["ratio_min"]),
        ratio_max=float(section["ratio_max"]),
        decay=float(section["decay"]),
    )


def causal_forecasts(
    load_history: np.ndarray,
    pv_history: np.ndarray,
    t: int,
    horizon: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic causal load and PV forecasts for ``t .. t+H-1``.

    ``load_history`` and ``pv_history`` are arrays available up to and
    including index ``t`` (any length >= ``t + 1`` works; entries after ``t``
    are never read).

    Load: same hour one week earlier, multiplied by a level factor
    ``mean(last 24 h) / mean(same 24 h one week earlier)`` when 192 h of
    history exist. Early-year substitutes: same hour one day earlier, else the
    current-hour measurement. For the first horizon hour the current
    measurement is used directly.

    PV: mean of the same hour over the previous three days (available days
    only). For the first horizon hour the current measurement is used; if no
    previous day exists, the current-hour PV measurement is persisted.
    """
    H = int(horizon)
    load_hist = np.asarray(load_history, dtype=float)
    pv_hist = np.asarray(pv_history, dtype=float)
    if H <= 0:
        return np.zeros(0), np.zeros(0)
    load_now = float(load_hist[t])
    pv_now = float(pv_hist[t])

    load_fc = np.zeros(H)
    pv_fc = np.zeros(H)
    load_fc[0] = load_now
    pv_fc[0] = pv_now

    level_factor = 1.0
    if t >= 191:
        recent = float(np.mean(load_hist[t - 23 : t + 1]))
        week_ago = float(np.mean(load_hist[t - 191 : t - 167]))
        if week_ago > 1e-9:
            level_factor = recent / week_ago

    for j in range(1, H):
        s = t + j
        if s >= 168:
            base = float(load_hist[s - 168])
        elif s >= 24:
            base = float(load_hist[s - 24])
        else:
            base = load_now
        load_fc[j] = max(0.0, base * level_factor)

        previous_days = []
        for lag in (24, 48, 72):
            idx = s - lag
            if 0 <= idx <= t:
                previous_days.append(float(pv_hist[idx]))
        if previous_days:
            pv_fc[j] = max(0.0, float(np.mean(previous_days)))
        else:
            pv_fc[j] = max(0.0, pv_now)

    return load_fc, pv_fc


def intraday_pv_ratio(
    pv_history: np.ndarray,
    t: int,
    params: IntradayForecastParams | None = None,
) -> float:
    """Causal ratio of recent observed PV energy to base-forecast PV energy.

    The window covers the last ``window_hours`` hours ending at ``t``. For each
    hour ``s`` in the window the base forecast is the mean of the same hour
    over the preceding three days, ``mean(pv[s-24], pv[s-48], pv[s-72])``.
    Hours before 72 h of history exist are skipped. The ratio is clipped to
    ``[ratio_min, ratio_max]`` and returns 1.0 when no forecast energy is
    available in the window.
    """
    params = params or get_intraday_params()
    pv = np.asarray(pv_history, dtype=float)
    W = max(1, int(params.window_hours))
    start = max(72, int(t) - W + 1)
    end = int(t)
    if end < start:
        return 1.0
    observed_sum = 0.0
    forecast_sum = 0.0
    for s in range(start, end + 1):
        base = (
            float(pv[s - 24]) + float(pv[s - 48]) + float(pv[s - 72])
        ) / 3.0
        if base <= 1e-9:
            continue
        forecast_sum += base
        observed_sum += max(0.0, float(pv[s]))
    if forecast_sum <= 1e-9:
        return 1.0
    ratio = observed_sum / forecast_sum
    return float(np.clip(ratio, params.ratio_min, params.ratio_max))


def causal_forecasts_intraday(
    load_history: np.ndarray,
    pv_history: np.ndarray,
    t: int,
    horizon: int = 24,
    params: IntradayForecastParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal forecasts with the decaying intraday PV ratio applied.

    Lead 0 keeps the current PV measurement. For lead ``j >= 1`` the base PV
    forecast is multiplied by ``1 + (ratio - 1) * decay ** (j - 1)``. The load
    forecast is identical to :func:`causal_forecasts`.
    """
    params = params or get_intraday_params()
    load_fc, pv_fc = causal_forecasts(load_history, pv_history, t, horizon)
    if len(pv_fc) == 0:
        return load_fc, pv_fc
    ratio = intraday_pv_ratio(pv_history, t, params)
    adjusted = pv_fc.copy()
    for j in range(1, len(adjusted)):
        weight = params.decay ** (j - 1)
        adjusted[j] = max(0.0, pv_fc[j] * (1.0 + (ratio - 1.0) * weight))
    return load_fc, adjusted
