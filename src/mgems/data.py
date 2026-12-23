"""Load and PV data helpers.

Two kinds of data are supported:

* committed real hourly PV output at Genova from the Open-Meteo / ERA5
  historical archive (shipped as package data under ``mgems/data/pv``), and
  real hourly Italian national load (OPSD shape scaled to the configured
  annual peak);
* :func:`synthetic_year`: a deterministic, clearly illustrative generator used
  by tests, CI and the quickstart so that nothing has to be downloaded.

The OPSD load file is never committed. The loader looks first for the
environment variable ``MGEMS_LOAD_CSV`` (a file with columns
``utc_timestamp,load_mw``), then for
``./data/load/italy_load_hourly.csv`` relative to the current working
directory, which :mod:`tools.fetch_load` rebuilds.
"""

from __future__ import annotations

import csv
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from importlib import resources
from pathlib import Path

import numpy as np

from .config import MicrogridConfig

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOAD_RELATIVE_PATH = Path("data") / "load" / "italy_load_hourly.csv"
PV_PACKAGE_PATH = ("data", "pv")

HOURS_PER_YEAR = 8760
HOURS_PER_DAY = 24
HOURS_PER_WEEK = 168


@dataclass
class YearData:
    """One year (or a slice of it) of hourly load and PV in kW."""

    year: int
    timestamps: list[datetime]  # aware UTC datetimes, hour starts
    load_kw: np.ndarray
    pv_kw: np.ndarray
    source: str = ""

    def __post_init__(self) -> None:
        self.load_kw = np.asarray(self.load_kw, dtype=float)
        self.pv_kw = np.asarray(self.pv_kw, dtype=float)
        n = len(self.timestamps)
        if len(self.load_kw) != n or len(self.pv_kw) != n:
            raise ValueError("timestamps, load and PV must have the same length")
        if np.any(self.load_kw < -1e-9) or np.any(self.pv_kw < -1e-9):
            raise ValueError("load and PV must be non-negative")

    def __len__(self) -> int:
        return len(self.timestamps)

    @property
    def hours(self) -> int:
        return len(self.timestamps)


def year_timestamps(year: int, hours: int = HOURS_PER_YEAR) -> list[datetime]:
    """UTC hour-start timestamps for one year (8760 hours, no DST duplicates)."""
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    return [start + timedelta(hours=h) for h in range(hours)]


def slice_data(data: YearData, start: int, stop: int) -> YearData:
    """Return a contiguous slice of a :class:`YearData` object."""
    return YearData(
        year=data.year,
        timestamps=list(data.timestamps[start:stop]),
        load_kw=data.load_kw[start:stop].copy(),
        pv_kw=data.pv_kw[start:stop].copy(),
        source=f"{data.source}[{start}:{stop}]" if data.source else "slice",
    )


def _parse_timestamp(text: str) -> datetime:
    text = text.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _load_csv_path() -> Path:
    env = os.environ.get("MGEMS_LOAD_CSV")
    if env:
        return Path(env)
    return Path.cwd() / DEFAULT_LOAD_RELATIVE_PATH


def _read_load_table(path: Path) -> dict[datetime, float]:
    if not path.exists():
        raise FileNotFoundError(
            f"Load file not found: {path}. Set MGEMS_LOAD_CSV or run tools/fetch_load.py "
            "from the repository root."
        )
    values: dict[datetime, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("load file has no header")
        timestamp_col = None
        for candidate in ("utc_timestamp", "utc_time", "time"):
            if candidate in reader.fieldnames:
                timestamp_col = candidate
                break
        value_col = None
        for candidate in ("load_mw", "IT_load_actual_entsoe_transparency"):
            if candidate in reader.fieldnames:
                value_col = candidate
                break
        if timestamp_col is None or value_col is None:
            raise ValueError(
                "load file must have columns utc_timestamp (or time) and load_mw "
                "(or IT_load_actual_entsoe_transparency)"
            )
        for row in reader:
            raw_ts = (row.get(timestamp_col) or "").strip()
            raw_val = (row.get(value_col) or "").strip()
            if not raw_ts or raw_val == "":
                continue
            ts = _parse_timestamp(raw_ts)
            # Normalise to the UTC hour start (the source data are hour-start stamps)
            ts = ts.replace(minute=0, second=0, microsecond=0)
            values[ts] = float(raw_val)
    return values


def _interpolate_short_gaps(
    values: np.ndarray, timestamps: list[datetime], max_gap: int = 3
) -> tuple[np.ndarray, int]:
    """Linearly interpolate missing (NaN) runs of length <= max_gap.

    Every missing hour is reported on stderr. Longer gaps or edge gaps raise
    ``ValueError`` instead of being filled silently.
    """
    filled = values.copy()
    missing = np.flatnonzero(np.isnan(filled))
    if missing.size == 0:
        return filled, 0
    for idx in missing:
        print(
            f"[mgems.data] missing load hour: {timestamps[idx].isoformat()}",
            file=sys.stderr,
        )
    interpolated = 0
    i = 0
    while i < len(filled):
        if not np.isnan(filled[i]):
            i += 1
            continue
        j = i
        while j < len(filled) and np.isnan(filled[j]):
            j += 1
        run = j - i
        if run > max_gap:
            raise ValueError(
                f"load data has a gap of {run} hours starting at "
                f"{timestamps[i].isoformat()}; refusing to fill gaps longer than {max_gap} h"
            )
        if i == 0 or j == len(filled):
            raise ValueError("cannot linearly interpolate a gap at the edge of the year")
        left = filled[i - 1]
        right = filled[j]
        for k in range(i, j):
            weight = (k - i + 1) / (run + 1)
            filled[k] = left + weight * (right - left)
            interpolated += 1
        print(
            f"[mgems.data] interpolated {run} missing hour(s) starting at "
            f"{timestamps[i].isoformat()}",
            file=sys.stderr,
        )
        i = j
    return filled, interpolated


def load_year_mw(year: int, path: Path | None = None) -> tuple[np.ndarray, int]:
    """Read one calendar year of Italian load in MW, reporting/filling gaps <=3 h."""
    path = path or _load_csv_path()
    table = _read_load_table(path)
    timestamps = year_timestamps(year)
    values = np.array([table.get(ts, np.nan) for ts in timestamps], dtype=float)
    filled, interpolated = _interpolate_short_gaps(values, timestamps, max_gap=3)
    if np.any(np.isnan(filled)):
        raise ValueError(f"load year {year} still contains missing values")
    return filled, interpolated


def load_year_kw(year: int, config: MicrogridConfig | None = None) -> np.ndarray:
    """Load profile scaled so that its maximum in ``year`` equals ``load_peak_kw``."""
    config = config or MicrogridConfig()
    raw_mw, _ = load_year_mw(year)
    peak = float(np.max(raw_mw))
    if peak <= 0:
        raise ValueError("load series peak must be positive")
    return raw_mw / peak * config.load_peak_kw


def pv_year_power_w(year: int) -> np.ndarray:
    """Read hourly PV power in W for 1 kWp from package data ``data/pv``."""
    resource = resources.files("mgems").joinpath(*PV_PACKAGE_PATH, f"genova_{year}.csv")
    if not resource.is_file():
        raise FileNotFoundError(
            f"PV package data not found for {year}. Run tools/fetch_openmeteo.py."
        )
    table: dict[datetime, float] = {}
    with resource.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "time" not in reader.fieldnames:
            raise ValueError(f"PV data for {year} must have columns time,P_W")
        power_col = "P_W" if "P_W" in reader.fieldnames else "P_kw_per_kwp"
        for row in reader:
            ts = _parse_timestamp(row["time"]).replace(minute=0, second=0, microsecond=0)
            table[ts] = float(row[power_col])
    timestamps = year_timestamps(year)
    values = np.array([table.get(ts, np.nan) for ts in timestamps], dtype=float)
    if np.any(np.isnan(values)):
        missing = sum(np.isnan(values))
        raise ValueError(f"PV data for {year} is missing {missing} hour(s)")
    return np.clip(values, 0.0, None)


def pv_year_kw(year: int, config: MicrogridConfig | None = None) -> np.ndarray:
    """PV output in kW for the configured plant (input CSV is W per 1 kWp)."""
    config = config or MicrogridConfig()
    power_w = pv_year_power_w(year)
    return power_w / 1000.0 * config.pv_kwp


def real_year(year: int, config: MicrogridConfig | None = None) -> YearData:
    """Load real load and PV arrays for 2017, 2018 or 2019."""
    config = config or MicrogridConfig()
    timestamps = year_timestamps(year)
    load_kw = load_year_kw(year, config)
    pv_kw = pv_year_kw(year, config)
    source = f"real year {year}"
    env = os.environ.get("MGEMS_LOAD_CSV")
    if env:
        source += " (load from MGEMS_LOAD_CSV), PV from Open-Meteo/ERA5 package data"
    else:
        source += " (load from ./data/load), PV from Open-Meteo/ERA5 package data"
    return YearData(
        year=year,
        timestamps=timestamps,
        load_kw=load_kw,
        pv_kw=pv_kw,
        source=source,
    )


def synthetic_year(
    seed: int = 0,
    year: int = 2019,
    config: MicrogridConfig | None = None,
    hours: int = HOURS_PER_YEAR,
) -> YearData:
    """Deterministic, clearly ILLUSTRATIVE synthetic load and PV for tests/CI.

    The shapes are simple teaching approximations (daily/weekly/seasonal load
    pattern and a clear-sky-plus-cloud PV pattern for a mid-latitude site).
    They are not measurements and not a replacement for the real data files.
    """
    config = config or MicrogridConfig()
    rng = np.random.default_rng(seed)
    timestamps = year_timestamps(year, hours=hours)
    h = np.arange(hours, dtype=float)
    hour = h % 24.0
    day = h / 24.0
    doy = day + 1.0
    weekday = np.array([ts.weekday() for ts in timestamps])

    # --- Illustrative load shape -------------------------------------------
    morning = np.exp(-(((hour - 9.0) / 2.6) ** 2))
    evening = np.exp(-(((hour - 19.0) / 3.0) ** 2))
    daily_shape = 0.62 + 0.20 * morning + 0.24 * evening
    seasonal = 1.0 + 0.12 * np.cos(2.0 * math.pi * (doy - 15.0) / 365.0)
    weekend = np.where(weekday >= 5, 0.90, 1.0)
    noise = rng.normal(0.0, 1.0, hours)
    kernel = np.ones(6) / 6.0
    smooth_noise = np.convolve(noise, kernel, mode="same")
    load = daily_shape * seasonal * weekend * (1.0 + 0.04 * smooth_noise)
    load = np.clip(load, 0.05, None)
    load = load / np.max(load) * config.load_peak_kw

    # --- Illustrative PV shape ---------------------------------------------
    lat = math.radians(44.41)
    decl = np.radians(23.44) * np.sin(2.0 * math.pi * (284.0 + doy) / 365.0)
    solar_hour = hour + 0.5 + 1.0  # centre of hour, local solar time ~ UTC+1
    hour_angle = np.radians(15.0 * (solar_hour - 12.0))
    sin_elev = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    clear = np.clip(sin_elev, 0.0, None) ** 0.95
    # Smoothly varying cloud transmittance in [0.35, 1.0]
    cloud_raw = rng.normal(0.0, 1.0, hours)
    cloud_smooth = np.convolve(cloud_raw, np.ones(4) / 4.0, mode="same")
    cloud = np.clip(0.72 + 0.22 * cloud_smooth + 0.08 * rng.normal(0.0, 1.0, hours), 0.30, 1.0)
    pv = config.pv_kwp * np.clip(0.95 * clear * cloud, 0.0, 1.0)

    return YearData(
        year=year,
        timestamps=timestamps,
        load_kw=load,
        pv_kw=pv,
        source=f"synthetic(seed={seed}) - ILLUSTRATIVE",
    )
