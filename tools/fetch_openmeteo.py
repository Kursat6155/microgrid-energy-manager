#!/usr/bin/env python3
"""Build the committed hourly PV series from Open-Meteo / ERA5 reanalysis.

The Open-Meteo historical archive API reports ``global_tilted_irradiance`` as
the **preceding hour mean** (see the Open-Meteo historical weather API
documentation). Open-Meteo labels that mean with the END of the interval. This
script requests one extra day and shifts the series by one label so that each
written row with timestamp ``t`` is the mean over ``[t, t + 1)``.

Conversion to AC output per 1 kWp (fixed tilt 35 deg, azimuth 0, south):

    T_cell = T_air + (GTI / 800) * 25
    P_W = max(0, GTI / 1000 * (1 - 0.14) * (1 - 0.004 * (T_cell - 25))) * 1000
          * CALIBRATION_FACTOR

``CALIBRATION_FACTOR`` was recomputed by ``tools/validate_pv_2020.py`` as the
ratio of the real PVGIS v5.3 Genova 2020 annual yield to this uncalibrated
model's 2020 annual yield (see ``results/pv_validation_2020.json``).

Writes ``data/pv/genova_<year>.csv`` (and the package-data copy under
``src/mgems/data/pv/``) with columns ``time,P_W`` where ``time`` is the UTC
hour start and ``P_W`` is AC output in W for 1 kWp.

Data attribution: Open-Meteo historical weather API (licensed CC BY 4.0).
Contains modified Copernicus Climate Change Service information; neither the
European Commission nor ECMWF is responsible for any use of this information.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "pv"
PACKAGE_DATA_DIR = ROOT / "src" / "mgems" / "data" / "pv"
API_URL = "https://archive-api.open-meteo.com/v1/archive"
YEARS = (2017, 2018, 2019)
LAT, LON = 44.41, 8.93
TILT = 35.0
CALIBRATION_FACTOR = 1.0510149379783398
DEFINITION = (
    "Open-Meteo / ERA5 hourly global_tilted_irradiance and temperature_2m; "
    "radiation labels shifted by +1 h so each row is the mean over [t, t+1)"
)
ATTRIBUTION = (
    "Open-Meteo historical weather API, licensed CC BY 4.0. "
    "Contains modified Copernicus Climate Change Service information; "
    "neither the European Commission nor ECMWF is responsible for any use "
    "of this information."
)


def hours_in_year(year: int) -> int:
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    return int((end - start).total_seconds() // 3600)


def build_url(year: int) -> str:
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
    return f"{API_URL}?{urllib.parse.urlencode(params)}"


def fetch_year(year: int):
    url = build_url(year)
    request = urllib.request.Request(
        url, headers={"User-Agent": "mgems/0.1.0 Open-Meteo ERA5 fetcher (educational)"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read().decode("utf-8"))
    hourly = payload["hourly"]
    times = hourly["time"]
    gti_all = np.asarray(hourly["global_tilted_irradiance"], dtype=float)
    temp_all = np.asarray(hourly["temperature_2m"], dtype=float)
    n = hours_in_year(year)
    if len(times) < n + 1:
        raise ValueError(
            f"expected at least {n + 1} hourly labels for {year}, got {len(times)}"
        )
    # Row timestamp t (hour start) uses label t+1: Open-Meteo's label at t+1 is
    # the mean over the preceding hour [t, t+1). Temperature is paired at the
    # same (end-of-interval) label.
    gti = gti_all[1 : n + 1]
    temp = temp_all[1 : n + 1]
    tcell = temp + gti / 800.0 * 25.0
    p_w = (
        np.clip(gti, 0.0, None)
        / 1000.0
        * (1.0 - 0.14)
        * (1.0 - 0.004 * (tcell - 25.0))
    )
    p_w = np.clip(p_w, 0.0, None) * 1000.0 * CALIBRATION_FACTOR
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    rows = []
    for h in range(n):
        ts = start + timedelta(hours=h)
        rows.append((ts.strftime("%Y-%m-%dT%H:%M:%SZ"), float(p_w[h])))
    meta = {
        "url": url,
        "latitude": payload.get("latitude"),
        "longitude": payload.get("longitude"),
        "elevation": payload.get("elevation"),
        "calibration_factor": CALIBRATION_FACTOR,
        "rows": len(rows),
    }
    return meta, rows


def write_csv(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "P_W"])
        for ts, value in rows:
            writer.writerow([ts, f"{value:.2f}"])


def write_sources(entries, fetched_on: str) -> None:
    lines = [
        "# PV data sources",
        "",
        "The committed hourly PV series in `data/pv/` (mirrored as package data",
        "in `src/mgems/data/pv/`) come from the **Open-Meteo historical weather",
        "archive API** using the **ERA5** reanalysis model. They are not PVGIS",
        "output.",
        "",
        "- **Fetched:** " + fetched_on,
        "- **Licence / attribution:** " + ATTRIBUTION + ".",
        "- **Location:** latitude 44.41, longitude 8.93; fixed tilt 35 deg,",
        "  azimuth 0 (south).",
        "- **Variables:** hourly `global_tilted_irradiance` and `temperature_2m`",
        "  in UTC for 2017-2019 (8760 rows per year).",
        "- **Time labels:** Open-Meteo radiation values are the mean of the",
        "  preceding hour; the series is shifted by one label so row `t` is the",
        "  mean over `[t, t+1)` and `time` is the UTC hour start.",
        "- **Conversion:** NOCT cell-temperature model with 14 % system loss and",
        f"  calibration factor {CALIBRATION_FACTOR:.6f}, computed by",
        "  `tools/validate_pv_2020.py` as the ratio of the real PVGIS v5.3 Genova",
        "  2020 annual yield to the uncalibrated 2020 model yield. See",
        "  `results/pv_validation_2020.json` and `docs/01_model.md`.",
        "- **Units:** `P_W` is AC output in W for 1 kWp.",
        "",
        "`tools/fetch_pvgis.py` remains an optional alternative fetcher that",
        "writes PVGIS output to different filenames (`pvgis_genova_<year>.csv`)",
        "and does not overwrite these files.",
        "",
        "## Files",
        "",
    ]
    for entry in entries:
        lines.extend(
            [
                f"### `{entry['file']}` (year {entry['year']})",
                "",
                f"- Request URL: <{entry['url']}>",
                f"- Archive grid point reported: lat {entry['latitude']}, lon {entry['longitude']}",
                f"- Elevation (m): {entry['elevation']}",
                f"- Rows: {entry['rows']}",
                "",
            ]
        )
    text = "\n".join(lines)
    (DATA_DIR / "SOURCES.md").write_text(text, encoding="utf-8")
    (PACKAGE_DATA_DIR / "SOURCES.md").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    entries = []
    for year in YEARS:
        meta, rows = fetch_year(year)
        for target_dir in (DATA_DIR, PACKAGE_DATA_DIR):
            path = target_dir / f"genova_{year}.csv"
            write_csv(path, rows)
        entries.append({"year": year, "file": path.name, "rows": len(rows), **meta})
        print(f"wrote data/pv/genova_{year}.csv ({len(rows)} Open-Meteo ERA5 rows)")
    write_sources(entries, date.today().isoformat())
    print("wrote data/pv/SOURCES.md (Open-Meteo / ERA5 provenance)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
