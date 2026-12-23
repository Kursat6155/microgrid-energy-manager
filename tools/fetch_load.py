#!/usr/bin/env python3
"""Rebuild ``data/load/italy_load_hourly.csv`` (git-ignored).

Source: OPSD time series 2020-10-06, column
``IT_load_actual_entsoe_transparency`` (UTC hour start). If the environment
variable ``MGEMS_LOAD_CSV`` is set, that local file with columns
``utc_timestamp,load_mw`` is used instead of downloading the large OPSD file.

The script writes only the years 2017-2019 and reports missing hours; it does
not silently fill gaps (the loader reports/interpolates gaps <= 3 h when
loading a specific year).
"""

from __future__ import annotations

import argparse
import csv
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "load" / "italy_load_hourly.csv"
OPSD_URL = (
    "https://data.open-power-system-data.org/time_series/2020-10-06/"
    "time_series_60min_singleindex.csv"
)
OPSD_COLUMN = "IT_load_actual_entsoe_transparency"
YEARS = (2017, 2018, 2019)
HOURS = 8760


def _source_path() -> Path | None:
    env = os.environ.get("MGEMS_LOAD_CSV")
    return Path(env) if env else None


def _read_rows(source: Path | None) -> list[tuple[str, float]]:
    """Read (utc_timestamp, load_mw) rows for 2017-2019 from local or OPSD CSV."""
    wanted_start = datetime(2017, 1, 1, tzinfo=timezone.utc)
    wanted_end = datetime(2020, 1, 1, tzinfo=timezone.utc)
    rows: list[tuple[str, float]] = []

    def handle_reader(reader):
        fields = reader.fieldnames or []
        if "utc_timestamp" not in fields:
            raise ValueError("input CSV lacks utc_timestamp column")
        if "load_mw" in fields:
            value_col = "load_mw"
        elif OPSD_COLUMN in fields:
            value_col = OPSD_COLUMN
        else:
            raise ValueError(
                f"input CSV lacks load_mw / {OPSD_COLUMN} column (found {fields[:8]})"
            )
        for row in reader:
            raw_ts = (row.get("utc_timestamp") or "").strip()
            raw_val = (row.get(value_col) or "").strip()
            if not raw_ts or raw_val == "":
                continue
            ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            ts = ts.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
            if not (wanted_start <= ts < wanted_end):
                continue
            rows.append((ts.strftime("%Y-%m-%dT%H:%M:%SZ"), float(raw_val)))

    if source is not None:
        print(f"Reading local load source: {source}")
        with source.open(newline="", encoding="utf-8") as handle:
            handle_reader(csv.DictReader(handle))
    else:
        print(f"Downloading OPSD time series from {OPSD_URL} ...")
        request = urllib.request.Request(
            OPSD_URL, headers={"User-Agent": "mgems/0.1.0 load fetcher (educational)"}
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            # OPSD file is UTF-8; wrap for csv.DictReader
            import io

            text = io.TextIOWrapper(response, encoding="utf-8")
            handle_reader(csv.DictReader(text))
    rows.sort(key=lambda item: item[0])
    return rows


def _report_missing(rows: list[tuple[str, float]]) -> None:
    by_year: dict[int, set[datetime]] = {}
    for ts_str, _ in rows:
        ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        by_year.setdefault(ts.year, set()).add(ts)
    for year in YEARS:
        start = datetime(year, 1, 1, tzinfo=timezone.utc)
        missing = [
            start + timedelta(hours=h)
            for h in range(HOURS)
            if (start + timedelta(hours=h)) not in by_year.get(year, set())
        ]
        if missing:
            print(f"{year}: {len(missing)} missing hour(s), first: {missing[0].isoformat()}")
        else:
            print(f"{year}: 0 missing hours")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    source = _source_path()
    rows = _read_rows(source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["utc_timestamp", "load_mw"])
        for ts, val in rows:
            writer.writerow([ts, f"{val:.3f}"])
    print(f"wrote {args.out} ({len(rows)} rows)")
    _report_missing(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
