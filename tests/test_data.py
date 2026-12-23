from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from mgems.config import MicrogridConfig
from mgems.data import load_year_kw, load_year_mw, pv_year_power_w, synthetic_year


def _write_load_csv(path, missing_hours=()):
    start = datetime(2019, 1, 1, tzinfo=timezone.utc)
    missing = set(missing_hours)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["utc_timestamp", "load_mw"])
        for h in range(8760):
            if h in missing:
                continue
            ts = start + timedelta(hours=h)
            writer.writerow([ts.strftime("%Y-%m-%dT%H:%M:%SZ"), 100.0 + h % 24])


def test_short_gap_is_interpolated_and_reported(tmp_path, capsys) -> None:
    path = tmp_path / "load.csv"
    _write_load_csv(path, missing_hours=(10, 11))
    values, interpolated = load_year_mw(2019, path=path)
    assert interpolated == 2
    assert values[9] == pytest.approx(109.0)
    assert values[10] == pytest.approx(110.0, abs=1e-6)
    assert values[11] == pytest.approx(111.0, abs=1e-6)
    assert values[12] == pytest.approx(112.0)
    err = capsys.readouterr().err
    assert "missing load hour" in err
    assert "interpolated 2" in err


def test_long_gap_raises(tmp_path) -> None:
    path = tmp_path / "load.csv"
    _write_load_csv(path, missing_hours=(10, 11, 12, 13))
    with pytest.raises(ValueError):
        load_year_mw(2019, path=path)


def test_mgems_load_csv_env_and_scaling(tmp_path, monkeypatch) -> None:
    path = tmp_path / "load.csv"
    _write_load_csv(path)
    monkeypatch.setenv("MGEMS_LOAD_CSV", str(path))
    cfg = MicrogridConfig()
    load_kw = load_year_kw(2019, cfg)
    assert len(load_kw) == 8760
    assert np.max(load_kw) == pytest.approx(cfg.load_peak_kw)
    assert np.min(load_kw) >= 0.0


def test_committed_pv_file_shape_and_synthetic_year() -> None:
    pv_w = pv_year_power_w(2019)
    assert len(pv_w) == 8760
    assert np.all(pv_w >= 0.0)
    assert 800.0 <= np.max(pv_w) <= 1100.0
    syn = synthetic_year(seed=0, hours=168)
    assert len(syn) == 168
    assert np.max(syn.load_kw) == pytest.approx(MicrogridConfig().load_peak_kw)
    assert np.all(syn.pv_kw >= 0.0)


def test_pv_validation_2020_lag_zero_is_best() -> None:
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "pv_validation_2020.json"
    if not path.is_file():
        pytest.skip("source tree results/ is absent (installed-package test run)")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["best_lag_hours"] == 0
    assert payload["lag0_correlation"] > 0.98
    lags = {row["lag_hours"]: row["correlation"] for row in payload["lags"]}
    assert lags[0] == max(lags.values())
    assert payload["calibration_factor_recomputed"] == pytest.approx(1.05101, abs=2e-3)
    yields = payload["annual_yield_kwh_per_kwp"]
    assert yields["pvgis_2020"] == pytest.approx(1389.16, abs=0.1)
    assert yields["calibrated_model"] == pytest.approx(yields["pvgis_2020"], abs=0.1)


def test_committed_pv_files_match_package_data() -> None:
    from importlib import resources
    from pathlib import Path

    root_data = Path(__file__).resolve().parents[1] / "data" / "pv"
    if not root_data.is_dir():
        pytest.skip(
            "source tree data/pv/ is absent (installed-package test run); "
            "package PV data are still checked by test_committed_pv_file_shape_and_synthetic_year"
        )
    for year in (2017, 2018, 2019):
        committed = (root_data / f"genova_{year}.csv").read_bytes()
        resource = resources.files("mgems").joinpath("data", "pv", f"genova_{year}.csv")
        with resource.open("rb") as handle:
            packaged = handle.read()
        assert committed == packaged
