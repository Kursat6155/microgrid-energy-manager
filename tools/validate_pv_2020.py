#!/usr/bin/env python3
"""Validate the Open-Meteo / ERA5 PV pipeline against real PVGIS 2020 data.

Fetches Open-Meteo ERA5 hourly irradiance and temperature for 2020 (with one
extra day for the preceding-hour shift), builds the same PV model as
``tools/fetch_openmeteo.py``, and compares it hour by hour with the real PVGIS
v5.3 Genova 2020 series (timestamps at hh:30, mapped to the UTC hour start).
The PVGIS file is read from ``MGEMS_PVGIS_2020_CSV`` if set, otherwise from
the public repository URL below.

Writes ``results/pv_validation_2020.json``. The script requires lag 0 to have
the highest correlation among lags -2..+2.
"""

from __future__ import annotations

import csv
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "pv_validation_2020.json"
API_URL = "https://archive-api.open-meteo.com/v1/archive"
PVGIS_PUBLIC_URL = (
    "https://raw.githubusercontent.com/Kursat6155/hydrogen-power-model/main/"
    "data/pvgis/genova_it_2020.csv"
)
LAT, LON = 44.41, 8.93
TILT = 35.0
CALIBRATION_FACTOR = 1.0510149379783398


def fetch_openmeteo(year: int = 2020):
    params = {
        "latitude": f"{LAT}",
        "longitude": f"{LON}",
        "start_date": f"{year}-01-01",
        "end_date": f"{year + 1}-01-01",
        "hourly": "global_tilted_irradiance,temperature_2m",
        "tilt": f"{TILT}",
        "azimuth": "0",
        "models": "era5",
        "timezone": "UTC",
    }
    # Reuse the fetcher's exact URL builder shape.
    import urllib.parse

    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "mgems/0.1.0 PV validation (educational)"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read().decode("utf-8"))
    hourly = payload["hourly"]
    times = hourly["time"]
    gti = np.asarray(hourly["global_tilted_irradiance"], dtype=float)[1:]
    temp = np.asarray(hourly["temperature_2m"], dtype=float)[1:]
    # 2020 is a leap year: 8784 hours. label at t+1 is mean over [t, t+1).
    n = 8784
    if len(times) < n + 1:
        raise ValueError(f"expected at least {n + 1} Open-Meteo labels, got {len(times)}")
    gti = gti[:n]
    temp = temp[:n]
    tcell = temp + gti / 800.0 * 25.0
    p_w = np.clip(gti, 0.0, None) / 1000.0 * (1.0 - 0.14) * (
        1.0 - 0.004 * (tcell - 25.0)
    )
    p_w = np.clip(p_w, 0.0, None) * 1000.0
    return url, p_w


def read_pvgis_2020():
    env = os.environ.get("MGEMS_PVGIS_2020_CSV")
    if env:
        path = Path(env)
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        source = path.name
    else:
        source = PVGIS_PUBLIC_URL
        request = urllib.request.Request(
            PVGIS_PUBLIC_URL,
            headers={"User-Agent": "mgems/0.1.0 PV validation (educational)"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            text = response.read().decode("utf-8")
        rows = list(csv.DictReader(text.splitlines()))
    values = {}
    for row in rows:
        raw = row["time"].strip()
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        # PVGIS labels hourly values at hh:30; map to the UTC hour start.
        hour_start = dt.replace(minute=0, second=0, microsecond=0)
        values[hour_start] = float(row["P_W"])
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    from datetime import timedelta

    p_w = np.array([values[start + timedelta(hours=h)] for h in range(8784)], dtype=float)
    return source, p_w


def main() -> int:
    url, model_uncal = fetch_openmeteo(2020)
    pvgis_source, pvgis = read_pvgis_2020()
    n = len(pvgis)
    if len(model_uncal) != n:
        raise ValueError(f"length mismatch: model {len(model_uncal)} vs PVGIS {n}")
    calibration_factor = float(pvgis.sum() / model_uncal.sum())
    model_cal = model_uncal * calibration_factor

    lag_entries = []
    for lag in range(-2, 3):
        if lag >= 0:
            a = model_cal[: n - lag]
            b = pvgis[lag:]
            a_uncal = model_uncal[: n - lag]
        else:
            a = model_cal[-lag:]
            b = pvgis[: n + lag]
            a_uncal = model_uncal[-lag:]
        corr = float(np.corrcoef(a, b)[0, 1])
        rmse = float(np.sqrt(np.mean((a - b) ** 2)))
        rmse_uncal = float(np.sqrt(np.mean((a_uncal - b) ** 2)))
        lag_entries.append(
            {
                "lag_hours": lag,
                "correlation": corr,
                "rmse_calibrated_w_per_kwp": rmse,
                "rmse_uncalibrated_w_per_kwp": rmse_uncal,
            }
        )
    best_lag = max(lag_entries, key=lambda row: row["correlation"])["lag_hours"]
    if best_lag != 0:
        raise RuntimeError(f"expected lag 0 to have best correlation, got lag {best_lag}")

    payload = {
        "year": 2020,
        "n_hours": n,
        "openmeteo_url": url,
        "pvgis_2020_source": pvgis_source,
        "model": {
            "tilt_deg": TILT,
            "azimuth_deg": 0,
            "system_loss": 0.14,
            "time_alignment": (
                "Open-Meteo global_tilted_irradiance is the mean of the preceding hour; "
                "labels shifted by one hour so row t is the mean over [t, t+1)"
            ),
        },
        "calibration_factor_used_in_fetch": CALIBRATION_FACTOR,
        "calibration_factor_recomputed": calibration_factor,
        "calibration_method": "ratio of PVGIS 2020 annual yield to uncalibrated model yield",
        "annual_yield_kwh_per_kwp": {
            "uncalibrated_model": float(model_uncal.sum() / 1000.0),
            "pvgis_2020": float(pvgis.sum() / 1000.0),
            "calibrated_model": float(model_cal.sum() / 1000.0),
        },
        "lags": lag_entries,
        "best_lag_hours": best_lag,
        "lag0_correlation": next(r["correlation"] for r in lag_entries if r["lag_hours"] == 0),
        "lag0_rmse_calibrated_w_per_kwp": next(
            r["rmse_calibrated_w_per_kwp"] for r in lag_entries if r["lag_hours"] == 0
        ),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT_PATH.relative_to(ROOT)}")
    print(f"PVGIS 2020 annual yield: {pvgis.sum() / 1000.0:.2f} kWh/kWp")
    print(f"uncalibrated model yield: {model_uncal.sum() / 1000.0:.2f} kWh/kWp")
    print(f"recomputed calibration factor: {calibration_factor:.9f}")
    for row in lag_entries:
        print(
            f"  lag {row['lag_hours']:+d} h: corr {row['correlation']:.6f}, "
            f"RMSE {row['rmse_calibrated_w_per_kwp']:.2f} W/kWp"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
