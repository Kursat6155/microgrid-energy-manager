#!/usr/bin/env python3
"""Compute 2018 reference costs: lower bound, tuned tariff rule and both MPCs.

These validation-year numbers are used for the RL learning-curve figure and to
compare 2018 and 2019 gaps against the same-year references. 2019 is not read
by this script.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mgems.config import MicrogridConfig  # noqa: E402
from mgems.controllers import (  # noqa: E402
    DEFAULT_MPC_TERMINAL_VALUE,
    MpcMilp,
    MpcMilpIntraday,
    RuleTOU,
)
from mgems.data import real_year  # noqa: E402
from mgems.lp import lower_bound_lp  # noqa: E402
from mgems.runner import simulate  # noqa: E402


def _run(name: str):
    cfg = MicrogridConfig()
    data = real_year(2018, cfg)
    t0 = time.perf_counter()
    if name == "lower_bound_lp":
        lp = lower_bound_lp(data, cfg)
        return name, float(lp.total_cost), time.perf_counter() - t0
    if name == "rule_tou":
        res = simulate(RuleTOU(), data, cfg)
    elif name == "mpc_milp":
        res = simulate(
            MpcMilp(terminal_value_eur_per_kwh=DEFAULT_MPC_TERMINAL_VALUE), data, cfg
        )
    elif name == "mpc_milp_intraday":
        res = simulate(
            MpcMilpIntraday(terminal_value_eur_per_kwh=DEFAULT_MPC_TERMINAL_VALUE),
            data,
            cfg,
        )
    else:
        raise ValueError(name)
    return name, float(res.total_cost), time.perf_counter() - t0


def main() -> int:
    names = ["lower_bound_lp", "rule_tou", "mpc_milp", "mpc_milp_intraday"]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        raw = list(pool.map(_run, names))
    costs = {name: cost for name, cost, _ in raw}
    times = {name: elapsed for name, _, elapsed in raw}
    lb = costs["lower_bound_lp"]
    payload = {
        "year": 2018,
        "lower_bound_cost_eur": lb,
        "costs_eur": costs,
        "solve_time_s": times,
        "gap_to_lb_pct": {
            name: 100.0 * (cost - lb) / abs(lb) for name, cost in costs.items()
        },
        "note": (
            "2018 validation references used for RL checkpoint selection and "
            "same-year gap comparison."
        ),
    }
    out = ROOT / "results" / "reference_2018.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    for name in names:
        print(
            f"{name:20s} {costs[name]:12.2f} EUR  "
            f"gap {payload['gap_to_lb_pct'][name]:6.2f}%  {times[name]:7.1f} s"
        )
    print(f"wall time: {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
