#!/usr/bin/env python3
"""Tune the MPC end-of-horizon SoC value on 2017/2018 only.

The grid search uses four sample weeks (two from 2017, two from 2018) with the
simulator's real terminal settlement included in the scored cost. 2019 is
never read by this script. Writes ``results/tuned_parameters.json`` and the
package-data copy so that ``mpc_milp`` / ``oracle_mpc`` load the same default.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mgems.config import MicrogridConfig  # noqa: E402
from mgems.controllers import MpcMilp  # noqa: E402
from mgems.data import real_year, slice_data  # noqa: E402
from mgems.runner import simulate  # noqa: E402
from mgems.tuned import update_tuned_parameters  # noqa: E402

VALUES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
# (year, start day of a 168 h sample week)
SAMPLE_WEEKS = [(2017, 15), (2017, 195), (2018, 105), (2018, 285)]


def _evaluate(value: float) -> tuple[float, float]:
    cfg = MicrogridConfig()
    total = 0.0
    for year, start_day in SAMPLE_WEEKS:
        data = real_year(year, cfg)
        start = start_day * 24
        week = slice_data(data, start, start + 168)
        res = simulate(MpcMilp(terminal_value_eur_per_kwh=value), week, cfg)
        total += res.total_cost
    return value, total


def main() -> int:
    with ProcessPoolExecutor(max_workers=min(4, len(VALUES))) as pool:
        results = list(pool.map(_evaluate, VALUES))
    for value, cost in sorted(results, key=lambda item: item[1]):
        print(f"terminal value {value:.2f} EUR/kWh -> sample total {cost:.2f} EUR")
    best_value, best_cost = min(results, key=lambda item: item[1])
    print(f"Best on 2017/2018 sample weeks: {best_value:.2f} EUR/kWh")
    print("2019 was not read or evaluated by this script.")
    section = {
        "terminal_value_eur_per_kwh": best_value,
        "tuned_on_years": [2017, 2018],
        "sample_weeks": [
            {"year": year, "start_day": day, "hours": 168} for year, day in SAMPLE_WEEKS
        ],
        "training_total_cost_eur": best_cost,
        "grid_values": VALUES,
    }
    update_tuned_parameters("mpc", section, ROOT)
    print("wrote results/tuned_parameters.json and src/mgems/tuned_parameters.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
