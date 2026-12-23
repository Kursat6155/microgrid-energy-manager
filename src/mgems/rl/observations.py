"""Observation builder shared by DQN training and pure-NumPy inference.

The observation for hour ``t`` contains only information available at the
start of hour ``t``: current SoC, generator state, current measured load/PV
and price, local hour/weekday encodings, the next 24 h known calendar tariff,
and the same causal 24 h load/PV forecasts used by ``mpc_milp``. Scaling
statistics (load, PV, price mean/std) are computed from the 2017 training year
only and stored alongside the saved weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from ..config import MicrogridConfig
from ..data import YearData
from ..forecast import causal_forecasts, causal_forecasts_intraday
from ..tariff import tariff_price, tariff_series, to_local

HORIZON = 24
# soc, gen_on, load_now, pv_now, price_now, hour_sin, hour_cos,
# weekday_sin, weekday_cos, then 24 x (load_fc, pv_fc, price_fc)
OBS_DIM = 9 + 3 * HORIZON


@dataclass(frozen=True)
class NormStats:
    load_mean: float
    load_std: float
    pv_mean: float
    pv_std: float
    price_mean: float
    price_std: float

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                self.load_mean,
                self.load_std,
                self.pv_mean,
                self.pv_std,
                self.price_mean,
                self.price_std,
            ],
            dtype=np.float32,
        )

    @classmethod
    def from_array(cls, arr) -> "NormStats":
        vals = [float(x) for x in np.asarray(arr).reshape(-1)[:6]]
        return cls(*vals)

    @classmethod
    def from_dict(cls, data: dict) -> "NormStats":
        return cls(
            float(data["load_mean"]),
            float(data["load_std"]),
            float(data["pv_mean"]),
            float(data["pv_std"]),
            float(data["price_mean"]),
            float(data["price_std"]),
        )


def compute_norm_stats(data: YearData, config: MicrogridConfig | None = None) -> NormStats:
    """Compute normalisation statistics from the 2017 training year only."""
    cfg = config or MicrogridConfig()
    load = np.asarray(data.load_kw, dtype=float)
    pv = np.asarray(data.pv_kw, dtype=float)
    _, prices = tariff_series(data.timestamps, cfg)
    price = np.asarray(prices, dtype=float)
    eps = 1e-9
    return NormStats(
        load_mean=float(np.mean(load)),
        load_std=float(max(np.std(load), eps)),
        pv_mean=float(np.mean(pv)),
        pv_std=float(max(np.std(pv), eps)),
        price_mean=float(np.mean(price)),
        price_std=float(max(np.std(price), eps)),
    )


def _fill_observation(
    out: np.ndarray,
    timestamp,
    soc_kwh: float,
    gen_on: bool,
    load_now: float,
    pv_now: float,
    price_now: float,
    load_fc: np.ndarray,
    pv_fc: np.ndarray,
    price_fc: np.ndarray,
    config: MicrogridConfig,
    norm: NormStats,
) -> None:
    local = to_local(timestamp)
    out[0] = soc_kwh / config.battery_capacity_kwh
    out[1] = 1.0 if gen_on else 0.0
    out[2] = (load_now - norm.load_mean) / norm.load_std
    out[3] = (pv_now - norm.pv_mean) / norm.pv_std
    out[4] = (price_now - norm.price_mean) / norm.price_std
    hour_angle = 2.0 * np.pi * local.hour / 24.0
    wd_angle = 2.0 * np.pi * local.weekday() / 7.0
    out[5] = np.sin(hour_angle)
    out[6] = np.cos(hour_angle)
    out[7] = np.sin(wd_angle)
    out[8] = np.cos(wd_angle)
    out[9 : 9 + HORIZON] = (load_fc - norm.load_mean) / norm.load_std
    out[9 + HORIZON : 9 + 2 * HORIZON] = (pv_fc - norm.pv_mean) / norm.pv_std
    out[9 + 2 * HORIZON : 9 + 3 * HORIZON] = (price_fc - norm.price_mean) / norm.price_std


def calendar_prices(timestamp, config: MicrogridConfig | None = None) -> np.ndarray:
    """Deterministic known import price for the 24 h starting at ``timestamp``."""
    cfg = config or MicrogridConfig()
    return np.array(
        [tariff_price(timestamp + timedelta(hours=j), cfg) for j in range(HORIZON)],
        dtype=float,
    )


FORECAST_MODES = ("base", "intraday")


def _forecasts(load_history, pv_history, t: int, forecast_mode: str):
    if forecast_mode == "base":
        return causal_forecasts(load_history, pv_history, t, HORIZON)
    if forecast_mode == "intraday":
        return causal_forecasts_intraday(load_history, pv_history, t, HORIZON)
    raise ValueError(f"unknown forecast mode: {forecast_mode}")


def build_observation_table(
    data: YearData,
    config: MicrogridConfig | None = None,
    norm: NormStats | None = None,
    horizon: int = HORIZON,
    forecast_mode: str = "intraday",
) -> np.ndarray:
    """Precompute the time/forecast part of observations for every hour.

    Columns 0 (SoC) and 1 (generator state) are left zero; the caller fills
    them from the current physical state. This uses only data up to hour t.
    """
    if horizon != HORIZON:
        raise ValueError(f"observation horizon is fixed at {HORIZON}")
    cfg = config or MicrogridConfig()
    norm = norm or compute_norm_stats(data, cfg)
    _, prices = tariff_series(data.timestamps, cfg)
    prices = np.asarray(prices, dtype=float)
    n = len(data)
    table = np.zeros((n, OBS_DIM), dtype=np.float32)
    for t in range(n):
        load_fc, pv_fc = _forecasts(data.load_kw, data.pv_kw, t, forecast_mode)
        price_fc = calendar_prices(data.timestamps[t], cfg)
        _fill_observation(
            table[t],
            data.timestamps[t],
            0.0,
            False,
            float(data.load_kw[t]),
            float(data.pv_kw[t]),
            float(prices[t]),
            load_fc,
            pv_fc,
            price_fc,
            cfg,
            norm,
        )
    return table


def build_observation(
    obs,
    norm: NormStats,
    config: MicrogridConfig | None = None,
    forecast_mode: str = "intraday",
) -> np.ndarray:
    """Build one normalised observation vector from a runner Observation."""
    cfg = config or obs.config
    load_fc, pv_fc = _forecasts(
        obs.load_history, obs.pv_history, obs.t, forecast_mode
    )
    price_fc = calendar_prices(obs.timestamp, cfg)
    out = np.zeros(OBS_DIM, dtype=np.float32)
    _fill_observation(
        out,
        obs.timestamp,
        float(obs.state.soc_kwh),
        bool(obs.state.gen_on),
        float(obs.load_now),
        float(obs.pv_now),
        float(obs.price_now),
        load_fc,
        pv_fc,
        price_fc,
        cfg,
        norm,
    )
    return out
