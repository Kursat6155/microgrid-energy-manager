#!/usr/bin/env python3
"""Tune the causal intraday PV ratio on 2017/2018 sample weeks only.

The search covers the ratio window, clipping bounds and decay with lead time.
Each candidate is scored by simulating ``MpcMilpIntraday`` over six sample
weeks (three from 2017, three from 2018), each preceded by a 192 h warm-up so
that the causal weekly and intraday forecasts have full history. 2019 is never
read by this script.

Writes ``results/tuned_parameters.json`` and mirrors it into package data so
that the controller and RL observation builder load the same parameters.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mgems.config import MicrogridConfig  # noqa: E402
from mgems.controllers import MpcMilpIntraday  # noqa: E402
from mgems.data import real_year, slice_data  # noqa: E402
from mgems.forecast import IntradayForecastParams  # noqa: E402
from mgems.runner import simulate  # noqa: E402
from mgems.tuned import TUNED_PARAMETERS, update_tuned_parameters  # noqa: E402

WARMUP_HOURS = 192
SAMPLE_WEEKS = [
    (2017, 15),
    (2017, 105),
    (2017, 195),
    (2018, 25),
    (2018, 105),
    (2018, 195),
]
WINDOW_GRID = [4, 6, 8]
CLIP_GRID = [(0.3, 1.7), (0.5, 1.5), (0.7, 1.3)]
DECAY_GRID = [0.70, 0.85, 0.95]

_WORKER: dict = {}


def _init_worker() -> None:
    cfg = MicrogridConfig()
    _WORKER["config"] = cfg
    cache: dict[int, object] = {}
    slices = []
    for year, start_day in SAMPLE_WEEKS:
        if year not in cache:
            cache[year] = real_year(year, cfg)
        start = start_day * 24
        slices.append(slice_data(cache[year], start - WARMUP_HOURS, start + 168))
    _WORKER["slices"] = slices
    _WORKER["terminal_value"] = float(
        TUNED_PARAMETERS["mpc"]["terminal_value_eur_per_kwh"]
    )


def _evaluate(combo: tuple[int, float, float, float]):
    window, rmin, rmax, decay = combo
    params = IntradayForecastParams(
        window_hours=int(window),
        ratio_min=float(rmin),
        ratio_max=float(rmax),
        decay=float(decay),
    )
    cfg = _WORKER["config"]
    controller = MpcMilpIntraday(
        terminal_value_eur_per_kwh=_WORKER["terminal_value"],
        intraday_params=params,
    )
    total = 0.0
    per_week = []
    for data in _WORKER["slices"]:
        cost = float(simulate(controller, data, cfg).total_cost)
        total += cost
        per_week.append(cost)
        # fresh controller per week (stateless, but keep evaluation explicit)
        controller = MpcMilpIntraday(
            terminal_value_eur_per_kwh=_WORKER["terminal_value"],
            intraday_params=params,
        )
    return (total, window, rmin, rmax, decay, per_week)


def _search(combos, workers: int = 4):
    with ProcessPoolExecutor(
        max_workers=min(4, workers), initializer=_init_worker
    ) as pool:
        results = list(pool.map(_evaluate, combos))
    results.sort(key=lambda item: item[0])
    return results


def main() -> int:
    combos = [
        (window, rmin, rmax, decay)
        for window in WINDOW_GRID
        for (rmin, rmax) in CLIP_GRID
        for decay in DECAY_GRID
    ]
    results = _search(combos)
    best = results[0]
    total, window, rmin, rmax, decay, per_week = best
    print("Top 5 on 2017/2018 sample weeks:")
    for row in results[:5]:
        t_cost, w, lo, hi, dec, _ = row
        print(
            f"  window={w} clip=[{lo:.2f},{hi:.2f}] decay={dec:.2f} "
            f"-> {t_cost:.2f} EUR"
        )
    print(
        f"Selected: window={window}, clip=[{rmin:.2f},{rmax:.2f}], "
        f"decay={decay:.2f} ({total:.2f} EUR)"
    )
    print("2019 was not read or evaluated by this script.")

    section = {
        "window_hours": int(window),
        "ratio_min": float(rmin),
        "ratio_max": float(rmax),
        "decay": float(decay),
        "tuned_on_years": [2017, 2018],
        "sample_weeks": [
            {"year": year, "start_day": day, "hours": 168, "warmup_hours": WARMUP_HOURS}
            for year, day in SAMPLE_WEEKS
        ],
        "training_total_cost_eur": float(total),
        "per_week_costs_eur": [float(c) for c in per_week],
        "grid": {
            "window_hours": WINDOW_GRID,
            "clip_pairs": [list(c) for c in CLIP_GRID],
            "decay": DECAY_GRID,
            "combinations": len(results),
        },
        "top5": [
            {
                "window_hours": int(w),
                "ratio_min": float(lo),
                "ratio_max": float(hi),
                "decay": float(dec),
                "total_cost_eur": float(c),
            }
            for c, w, lo, hi, dec, _ in results[:5]
        ],
    }
    update_tuned_parameters("mpc_intraday", section, ROOT)
    print("wrote results/tuned_parameters.json and src/mgems/tuned_parameters.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
