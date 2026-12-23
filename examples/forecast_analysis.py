#!/usr/bin/env python3
"""Forecast errors by lead time and the July 2019 generator-stays-on check.

Computes, over the 2019 test year, the MAE by lead time (1..23 h) of the
simple causal load/PV forecast and the intraday-corrected PV forecast, and
checks how often the simple-forecast MPC kept the generator running at minimum
load while exporting on 16-17 July 2019 (it should show the bias mechanism).

Writes ``results/forecast_analysis_2019.json``.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mgems.config import MicrogridConfig  # noqa: E402
from mgems.controllers import (  # noqa: E402
    DEFAULT_MPC_TERMINAL_VALUE,
    MpcMilp,
    forecast_load_pv_intraday,
)
from mgems.data import real_year, slice_data  # noqa: E402
from mgems.forecast import causal_forecasts  # noqa: E402
from mgems.runner import Observation, simulate  # noqa: E402
from mgems.sim import State  # noqa: E402


def forecast_errors(year: int = 2019, horizon: int = 24):
    cfg = MicrogridConfig()
    data = real_year(year, cfg)
    n = len(data)
    load_err = np.zeros(horizon)
    pv_base_err = np.zeros(horizon)
    pv_intra_err = np.zeros(horizon)
    counts = np.zeros(horizon)
    for t in range(0, n - horizon + 1):
        load_hist = data.load_kw[: t + 1]
        pv_hist = data.pv_kw[: t + 1]
        load_fc, pv_base = causal_forecasts(load_hist, pv_hist, t, horizon)
        obs_stub = Observation(
            t=t,
            timestamp=data.timestamps[t],
            state=State(1000.0, False),
            config=cfg,
            total_hours=n,
            year=year,
            band="F1",
            price_now=0.0,
            load_history=load_hist,
            pv_history=pv_hist,
            load_now=float(data.load_kw[t]),
            pv_now=float(data.pv_kw[t]),
            prices_forecast=np.zeros(horizon),
        )
        _, pv_intra = forecast_load_pv_intraday(obs_stub)
        actual_load = data.load_kw[t : t + horizon]
        actual_pv = data.pv_kw[t : t + horizon]
        for j in range(horizon):
            load_err[j] += abs(load_fc[j] - actual_load[j])
            pv_base_err[j] += abs(pv_base[j] - actual_pv[j])
            pv_intra_err[j] += abs(pv_intra[j] - actual_pv[j])
            counts[j] += 1
    load_mae = load_err / counts
    pv_base_mae = pv_base_err / counts
    pv_intra_mae = pv_intra_err / counts
    return {
        "year": year,
        "horizon_hours": horizon,
        "n_windows": int(counts[0]),
        "load_mae_kw": [float(x) for x in load_mae],
        "pv_base_mae_kw": [float(x) for x in pv_base_mae],
        "pv_intraday_mae_kw": [float(x) for x in pv_intra_mae],
    }


def july_generator_check(year: int = 2019):
    cfg = MicrogridConfig()
    data = real_year(year, cfg)
    start_ts = datetime(year, 7, 16, 0, 0, tzinfo=timezone.utc)
    end_ts = datetime(year, 7, 18, 0, 0, tzinfo=timezone.utc)
    idx_start = data.timestamps.index(start_ts)
    idx_end = data.timestamps.index(end_ts)
    warmup = 192
    slice_ = slice_data(data, idx_start - warmup, idx_end)
    res = simulate(
        MpcMilp(terminal_value_eur_per_kwh=DEFAULT_MPC_TERMINAL_VALUE), slice_, cfg
    )
    sl = slice(warmup, None)
    times = slice_.timestamps[sl]
    pv = res.pv_available_kw[sl]
    load = res.load_kw[sl]
    gen_on = res.generator_on[sl]
    gen_kw = res.generator_kw[sl]
    exp = res.grid_export_kw[sl]
    imp = res.grid_import_kw[sl]
    flagged = []
    for i, ts in enumerate(times):
        if pv[i] > load[i] and gen_on[i] and gen_kw[i] <= cfg.gen_min_kw + 1e-6 and exp[i] > 1e-6:
            flagged.append(
                {
                    "utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "load_kw": float(load[i]),
                    "pv_kw": float(pv[i]),
                    "generator_kw": float(gen_kw[i]),
                    "export_kw": float(exp[i]),
                    "import_kw": float(imp[i]),
                }
            )
    per_hour = (
        cfg.gen_fuel_eur_per_kwh * cfg.gen_min_kw
        + cfg.gen_no_load_eur_per_h
        - cfg.export_price_eur_per_kwh * cfg.gen_min_kw
    )
    return {
        "year": year,
        "window_utc": ["2019-07-16T00:00:00Z", "2019-07-17T23:59:59Z"],
        "criterion": "PV available > load, generator on at minimum 160 kW, export > 0",
        "hours_meeting_criterion": len(flagged),
        "events": flagged,
        "marginal_cost_per_minimum_generator_hour_with_export_eur": float(per_hour),
        "mpc_off_restart_cost_eur": float(cfg.gen_startup_eur),
        "explanation": (
            "Running the generator for one surplus hour adds fuel and no-load cost "
            "but sells the extra output at the export price; it is cheaper than an "
            "off/on cycle if the controller expects a deficit next hour."
        ),
    }


def main() -> int:
    payload = {
        "forecast_errors": forecast_errors(2019),
        "july_2019_generator_check": july_generator_check(2019),
    }
    out = ROOT / "results" / "forecast_analysis_2019.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    errs = payload["forecast_errors"]
    for j in (1, 3, 6, 12, 18, 23):
        print(
            f"lead {j:2d} h: PV MAE base {errs['pv_base_mae_kw'][j]:6.1f} kW, "
            f"intraday {errs['pv_intraday_mae_kw'][j]:6.1f} kW, "
            f"load {errs['load_mae_kw'][j]:6.1f} kW"
        )
    chk = payload["july_2019_generator_check"]
    marginal = chk["marginal_cost_per_minimum_generator_hour_with_export_eur"]
    print(
        f"16-17 July 2019 flagged hours: {chk['hours_meeting_criterion']} "
        f"(marginal surplus hour {marginal:.2f} EUR "
        f"vs restart {chk['mpc_off_restart_cost_eur']:.2f} EUR)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
