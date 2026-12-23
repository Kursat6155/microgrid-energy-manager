#!/usr/bin/env python3
"""Download hourly PVGIS v5.3 seriescalc PV output for Genova (44.41, 8.93).

Requested setup (matching the study):
  * 1 kWp, system loss 14 %, optimal tilt/azimuth (optimalangles=1),
    radiation database PVGIS-ERA5, years 2017, 2018 and 2019.

Writes optional PVGIS output to ``data/pv/pvgis_genova_<year>.csv`` with
columns ``time,P_W`` (leaving the committed Open-Meteo files untouched).
Also writes ``data/pv/PVGIS_SOURCES.md`` with request URLs and attribution
(leaving the committed Open-Meteo provenance in ``data/pv/SOURCES.md``
untouched): PVGIS © European Union. The script uses only the Python standard
library.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "pv"
SOURCES_PATH = DATA_DIR / "PVGIS_SOURCES.md"
API_URL = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"
YEARS = (2017, 2018, 2019)
LAT, LON = 44.41, 8.93
ATTRIBUTION = "PVGIS © European Union"


def build_url(year: int) -> str:
    params = {
        "lat": f"{LAT}",
        "lon": f"{LON}",
        "startyear": str(year),
        "endyear": str(year),
        "pvcalculation": "1",
        "peakpower": "1",
        "loss": "14",
        "optimalangles": "1",
        "raddatabase": "PVGIS-ERA5",
        "outputformat": "json",
    }
    return f"{API_URL}?{urllib.parse.urlencode(params)}"


def parse_payload(payload: dict, year: int) -> tuple[str, list[tuple[str, float]]]:
    try:
        database = str(payload["inputs"]["meteo_data"]["radiation_db"])
        hourly = payload["outputs"]["hourly"]
    except (KeyError, TypeError) as exc:
        raise ValueError("unexpected PVGIS response structure") from exc
    rows: list[tuple[str, float]] = []
    for record in hourly:
        raw = str(record["time"])  # e.g. "20170101:0030" or "20170101:0010"
        if len(raw) < 13 or raw[8] != ":":
            raise ValueError(f"unexpected PVGIS time format: {raw!r}")
        year_part, rest = raw.split(":")
        hour = int(rest[:2])
        # PVGIS records are hourly values; floor to the UTC hour start.
        ts = datetime(
            int(year_part[0:4]),
            int(year_part[4:6]),
            int(year_part[6:8]),
            hour,
            tzinfo=timezone.utc,
        )
        # Last record must stay inside the requested calendar year
        if ts.year != year:
            continue
        rows.append((ts.strftime("%Y-%m-%dT%H:%M:%SZ"), float(record["P"])))
    if len(rows) != 8760:
        raise ValueError(f"expected 8760 hourly records for {year}, got {len(rows)}")
    return database, rows


def fetch_year(year: int) -> tuple[str, str, list[tuple[str, float]]]:
    url = build_url(year)
    request = urllib.request.Request(
        url, headers={"User-Agent": "mgems/0.1.0 PVGIS fetcher (educational)"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        raw = response.read().decode("utf-8")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        snippet = " ".join(raw[:200].split())
        raise RuntimeError(
            f"PVGIS did not return JSON for {url} (first bytes: {snippet!r}). "
            "The PVGIS service may be temporarily unavailable."
        ) from exc
    database, rows = parse_payload(payload, year)
    return url, database, rows


def write_csv(path: Path, rows: list[tuple[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "P_W"])
        for ts, power_w in rows:
            writer.writerow([ts, f"{power_w:.2f}"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    fetched_on = date.today().isoformat()
    entries = []
    try:
        for year in YEARS:
            url, database, rows = fetch_year(year)
            path = DATA_DIR / f"pvgis_genova_{year}.csv"
            write_csv(path, rows)
            entries.append(
                {
                    "year": year,
                    "url": url,
                    "database": database,
                    "file": path.name,
                    "rows": len(rows),
                }
            )
            print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows, db={database})")
    except Exception as exc:  # noqa: BLE001 - report the real failure and stop
        print(f"ERROR: PVGIS fetch failed: {exc}", file=sys.stderr)
        return 1

    lines = [
        "# PVGIS data sources",
        "",
        "Hourly PV output for Genova (latitude 44.41, longitude 8.93), requested",
        "from the European Commission Joint Research Centre PVGIS v5.3",
        "`seriescalc` API with 1 kWp, 14 % system loss, optimal angles and the",
        "PVGIS-ERA5 radiation database. `P_W` is AC output in W for 1 kWp.",
        "",
        f"- **Date fetched:** {fetched_on}",
        f"- **Licence / attribution:** {ATTRIBUTION}",
        "- **Timestamps:** UTC hour starts (`time` column).",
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
                f"- Database reported in response: `{entry['database']}`",
                f"- Rows: {entry['rows']}",
                "",
            ]
        )
    SOURCES_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {SOURCES_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
