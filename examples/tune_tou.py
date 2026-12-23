#!/usr/bin/env python3
"""Grid-search rule_tou thresholds on 2017 and confirm the choice on 2018.

The search covers the F3 night-charging target SoC and separate F1 / F2
generator thresholds. If the best value lies on a grid edge, the grid is
widened and the search repeated. Never touches 2019 (the test year).

Writes ``results/tuned_parameters.json`` and mirrors it into package data so
that controllers load the exact selected values.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mgems.config import MicrogridConfig  # noqa: E402
from mgems.controllers import RuleTOU  # noqa: E402
from mgems.data import real_year  # noqa: E402
from mgems.runner import simulate  # noqa: E402
from mgems.tuned import update_tuned_parameters  # noqa: E402

_WORKER = {}


def _init_worker(year: int) -> None:
    cfg = MicrogridConfig()
    _WORKER["config"] = cfg
    _WORKER["data"] = real_year(year, cfg)


def _evaluate(combo: tuple[float, float, float]) -> tuple[float, float, float, float]:
    target, threshold_f1, threshold_f2 = combo
    res = simulate(
        RuleTOU(
            f3_target_soc=target,
            f1_gen_threshold_kw=threshold_f1,
            f2_gen_threshold_kw=threshold_f2,
        ),
        _WORKER["data"],
        _WORKER["config"],
    )
    return float(res.total_cost), float(target), float(threshold_f1), float(threshold_f2)


def _search(
    target_grid: list[float],
    threshold_grid: list[float],
    workers: int = 4,
) -> tuple[tuple[float, float, float, float], list[tuple[float, float, float, float]]]:
    combos = [
        (target, t1, t2)
        for target in target_grid
        for t1 in threshold_grid
        for t2 in threshold_grid
    ]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(2017,)
    ) as pool:
        results = list(pool.map(_evaluate, combos, chunksize=max(1, len(combos) // 64)))
    results.sort(key=lambda item: item[0])
    return results[0], results


def main(argv: list[str] | None = None) -> int:
    target_grid = [0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]
    threshold_grid = [
        160.0,
        200.0,
        250.0,
        300.0,
        350.0,
        400.0,
        450.0,
        500.0,
        600.0,
        700.0,
        800.0,
        900.0,
        1000.0,
        1200.0,
    ]
    best, results = _search(target_grid, threshold_grid)
    # Widen if the optimum sits on a grid edge (thresholds or target SoC).
    for _ in range(3):
        best_cost, best_target, best_t1, best_t2 = best
        at_target_edge = best_target in (target_grid[0], target_grid[-1])
        at_t_edge = best_t1 in (threshold_grid[0], threshold_grid[-1]) or best_t2 in (
            threshold_grid[0],
            threshold_grid[-1],
        )
        if not at_target_edge and not at_t_edge:
            break
        if at_target_edge:
            if best_target == target_grid[0]:
                new = max(0.10, target_grid[0] - 0.10)
                if new not in target_grid:
                    target_grid = sorted(set(target_grid + [new]))
            if best_target == target_grid[-1]:
                new = min(0.90, target_grid[-1] + 0.05)
                if new not in target_grid:
                    target_grid = sorted(set(target_grid + [new]))
        if at_t_edge:
            low = threshold_grid[0]
            high = threshold_grid[-1]
            if best_t1 == low or best_t2 == low:
                threshold_grid = sorted(set(threshold_grid + [0.0, 80.0, 120.0]))
            if best_t1 == high or best_t2 == high:
                threshold_grid = sorted(set(threshold_grid + [1500.0, 2000.0]))
        print(
            "Best value on a grid edge; widening grid to "
            f"{len(target_grid)} targets x {len(threshold_grid)}^2 thresholds"
        )
        best, results = _search(target_grid, threshold_grid)

    best_cost, best_target, best_t1, best_t2 = best
    print("Top 5 on 2017 (training):")
    for cost, target, t1, t2 in results[:5]:
        print(
            f"  target={target:.2f} f1={t1:.0f} kW f2={t2:.0f} kW -> {cost:.2f} EUR"
        )
    print(
        f"Selected on 2017: target={best_target:.2f}, f1={best_t1:.0f} kW, "
        f"f2={best_t2:.0f} kW ({best_cost:.2f} EUR)"
    )
    cfg = MicrogridConfig()
    data_2018 = real_year(2018, cfg)
    cost_2018 = float(
        simulate(
            RuleTOU(
                f3_target_soc=best_target,
                f1_gen_threshold_kw=best_t1,
                f2_gen_threshold_kw=best_t2,
            ),
            data_2018,
            cfg,
        ).total_cost
    )
    print(f"Confirmation on 2018 (not used for selection): {cost_2018:.2f} EUR")
    print("2019 was not read or evaluated by this script.")

    section = {
        "f3_target_soc": best_target,
        "f1_gen_threshold_kw": best_t1,
        "f2_gen_threshold_kw": best_t2,
        "tuned_on_year": 2017,
        "training_cost_2017_eur": best_cost,
        "confirmation_cost_2018_eur": cost_2018,
        "search": {
            "target_grid": target_grid,
            "threshold_grid_kw": threshold_grid,
            "combinations": len(results),
        },
        "top5_2017": [
            {
                "f3_target_soc": target,
                "f1_gen_threshold_kw": t1,
                "f2_gen_threshold_kw": t2,
                "total_cost_2017_eur": cost,
            }
            for cost, target, t1, t2 in results[:5]
        ],
    }
    update_tuned_parameters("rule_tou", section, ROOT)
    print("wrote results/tuned_parameters.json and src/mgems/tuned_parameters.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
