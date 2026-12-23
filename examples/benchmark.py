#!/usr/bin/env python3
"""Run all controllers on one unseen year and write CSV + JSON results.

Usage: python examples/benchmark.py --year 2019
Controllers run in parallel processes (at most 4 workers). The DQN controller
is evaluated once for each of its five frozen seeds; the reported DQN row is
the mean and sample standard deviation across those seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mgems.config import MicrogridConfig  # noqa: E402
from mgems.controllers import (  # noqa: E402
    DEFAULT_MPC_TERMINAL_VALUE,
    MpcMilp,
    MpcMilpIntraday,
    OracleMpc,
    RuleNoBattery,
    RuleSelfConsumption,
    RuleTOU,
)
from mgems.data import real_year  # noqa: E402
from mgems.discrete import OracleDiscrete  # noqa: E402
from mgems.dp import DpOracleDayController  # noqa: E402
from mgems.lp import lower_bound_lp  # noqa: E402
from mgems.report import RESULT_COLUMNS  # noqa: E402
from mgems.rl.numpy_policy import DQNController, load_policy  # noqa: E402
from mgems.runner import simulate  # noqa: E402

CONTROLLER_NAMES = [
    "rule_no_battery",
    "rule_self_consumption",
    "rule_tou",
    "mpc_milp",
    "mpc_milp_intraday",
    "oracle_mpc",
    "dp_oracle_day",
    "oracle_discrete",
    "dqn",
    "lower_bound_lp",
]
DQN_SEEDS = [0, 1, 2, 3, 4]
COMPONENT_KEYS = [
    "cost_import_eur",
    "export_revenue_eur",
    "cost_fuel_eur",
    "cost_no_load_eur",
    "cost_startup_eur",
    "cost_battery_wear_eur",
    "cost_unserved_eur",
    "terminal_cost_eur",
]


def _make_controller(name: str, seed: int | None = None):
    if name == "rule_no_battery":
        return RuleNoBattery()
    if name == "rule_self_consumption":
        return RuleSelfConsumption()
    if name == "rule_tou":
        return RuleTOU()
    if name == "mpc_milp":
        return MpcMilp(terminal_value_eur_per_kwh=DEFAULT_MPC_TERMINAL_VALUE)
    if name == "mpc_milp_intraday":
        return MpcMilpIntraday(terminal_value_eur_per_kwh=DEFAULT_MPC_TERMINAL_VALUE)
    if name == "oracle_mpc":
        return OracleMpc(terminal_value_eur_per_kwh=DEFAULT_MPC_TERMINAL_VALUE)
    if name == "dp_oracle_day":
        return DpOracleDayController()
    if name == "oracle_discrete":
        return OracleDiscrete()
    if name == "dqn":
        return DQNController(policy=load_policy(0 if seed is None else seed))
    raise ValueError(name)


def _run_one(task):
    name, year, config, seed = task
    data = real_year(year, config)
    t0 = time.perf_counter()
    if name == "lower_bound_lp":
        lp = lower_bound_lp(data, config)
        elapsed = time.perf_counter() - t0
        return {
            "controller": name,
            "seed": seed,
            "total_cost_eur": lp.total_cost,
            "import_mwh": lp.import_kwh / 1000.0,
            "export_mwh": lp.export_kwh / 1000.0,
            "curtailed_mwh": lp.curtailed_kwh / 1000.0,
            "unserved_mwh": lp.unserved_kwh / 1000.0,
            "generator_hours": lp.generator_hours,
            "generator_starts": lp.generator_starts,
            "battery_equivalent_full_cycles": lp.battery_equivalent_full_cycles,
            "solve_time_s": elapsed,
            "per_decision_ms": None,
            "max_abs_balance_residual_kw": None,
            **{k: None for k in COMPONENT_KEYS},
        }
    controller = _make_controller(name, seed=seed)
    res = simulate(controller, data, config)
    elapsed = time.perf_counter() - t0
    m = res.metrics(config)
    return {
        "controller": name,
        "seed": seed,
        "total_cost_eur": m["total_cost_eur"],
        "import_mwh": m["import_kwh"] / 1000.0,
        "export_mwh": m["export_kwh"] / 1000.0,
        "curtailed_mwh": m["curtailed_kwh"] / 1000.0,
        "unserved_mwh": m["unserved_kwh"] / 1000.0,
        "generator_hours": m["generator_hours"],
        "generator_starts": m["generator_starts"],
        "battery_equivalent_full_cycles": m["battery_equivalent_full_cycles"],
        "solve_time_s": elapsed,
        "per_decision_ms": elapsed / max(1, len(data)) * 1000.0,
        "max_abs_balance_residual_kw": m["max_abs_balance_residual_kw"],
        "cost_import_eur": m["cost_import_eur"],
        "export_revenue_eur": m["export_revenue_eur"],
        "cost_fuel_eur": m["cost_fuel_eur"],
        "cost_no_load_eur": m["cost_no_load_eur"],
        "cost_startup_eur": m["cost_startup_eur"],
        "cost_battery_wear_eur": m["cost_battery_wear_eur"],
        "cost_unserved_eur": m["cost_unserved_eur"],
        "terminal_cost_eur": m["terminal_cost_eur"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, default=2019)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    workers = max(1, min(4, args.workers))
    config = MicrogridConfig()
    try:
        data_check = real_year(args.year, config)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR loading year {args.year}: {exc}", file=sys.stderr)
        return 1
    n_hours = len(data_check)

    tasks = []
    for name in CONTROLLER_NAMES:
        if name == "dqn":
            for seed in DQN_SEEDS:
                tasks.append((name, args.year, config, seed))
        else:
            tasks.append((name, args.year, config, None))

    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        raw_rows = list(pool.map(_run_one, tasks))

    rows_by_name: dict[str, list[dict]] = {}
    for row in raw_rows:
        rows_by_name.setdefault(row["controller"], []).append(row)

    def aggregate(name: str) -> dict:
        group = rows_by_name[name]
        if name != "dqn":
            row = dict(group[0])
            row.pop("seed", None)
            cost = float(row["total_cost_eur"])
            row["total_cost_std_eur"] = None
            row["gap_to_lb_std_pct"] = None
            row["n_seeds"] = 1
            row["per_seed_costs_eur"] = [cost]
            return row
        costs = np.array([float(r["total_cost_eur"]) for r in group], dtype=float)
        out = {"controller": "dqn"}
        out["total_cost_eur"] = float(np.mean(costs))
        out["total_cost_std_eur"] = float(np.std(costs, ddof=1))
        out["total_cost_min_eur"] = float(np.min(costs))
        out["total_cost_max_eur"] = float(np.max(costs))
        for key in (
            "import_mwh",
            "export_mwh",
            "curtailed_mwh",
            "unserved_mwh",
            "generator_hours",
            "generator_starts",
            "battery_equivalent_full_cycles",
            "solve_time_s",
            "per_decision_ms",
            *COMPONENT_KEYS,
        ):
            vals = [float(r[key]) for r in group]
            out[key] = float(np.mean(vals))
            if key == "solve_time_s":
                out["solve_time_std_s"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out["max_abs_balance_residual_kw"] = float(
            max(float(r["max_abs_balance_residual_kw"]) for r in group)
        )
        out["n_seeds"] = len(group)
        out["per_seed_costs_eur"] = [float(c) for c in costs]
        out["per_seed_gaps_to_lb_pct"] = None  # filled after lower bound known
        return out

    aggregated = {name: aggregate(name) for name in CONTROLLER_NAMES}
    lb_cost = float(aggregated["lower_bound_lp"]["total_cost_eur"])
    results = []
    for name in CONTROLLER_NAMES:
        row = aggregated[name]
        gap_eur = float(row["total_cost_eur"]) - lb_cost
        row["gap_to_lb_eur"] = gap_eur
        row["gap_to_lb_pct"] = 100.0 * gap_eur / abs(lb_cost) if lb_cost else 0.0
        if name == "dqn":
            row["gap_to_lb_std_pct"] = 100.0 * float(row["total_cost_std_eur"]) / abs(lb_cost)
            row["per_seed_gaps_to_lb_pct"] = [
                100.0 * (c - lb_cost) / abs(lb_cost) for c in row["per_seed_costs_eur"]
            ]
        ordered = {key: row.get(key) for key in RESULT_COLUMNS}
        # Keep extra DQN detail in JSON but not in the flat CSV columns.
        for extra in (
            "total_cost_min_eur",
            "total_cost_max_eur",
            "solve_time_std_s",
            "per_seed_gaps_to_lb_pct",
            *COMPONENT_KEYS,
        ):
            if extra in row:
                ordered[extra] = row[extra]
        results.append(ordered)

    dqn_row = next(r for r in results if r["controller"] == "dqn")
    mpc_candidates = [
        r for r in results if r["controller"] in ("mpc_milp", "mpc_milp_intraday")
    ]
    mpc_row = min(mpc_candidates, key=lambda r: float(r["total_cost_eur"]))
    signed_component_names = [
        "import_eur",
        "export_revenue_negated_eur",
        "fuel_eur",
        "no_load_eur",
        "startup_eur",
        "battery_wear_eur",
        "unserved_eur",
        "terminal_eur",
    ]
    raw_diffs = [
        float(dqn_row["cost_import_eur"]) - float(mpc_row["cost_import_eur"]),
        -(float(dqn_row["export_revenue_eur"]) - float(mpc_row["export_revenue_eur"])),
        float(dqn_row["cost_fuel_eur"]) - float(mpc_row["cost_fuel_eur"]),
        float(dqn_row["cost_no_load_eur"]) - float(mpc_row["cost_no_load_eur"]),
        float(dqn_row["cost_startup_eur"]) - float(mpc_row["cost_startup_eur"]),
        float(dqn_row["cost_battery_wear_eur"]) - float(mpc_row["cost_battery_wear_eur"]),
        float(dqn_row["cost_unserved_eur"]) - float(mpc_row["cost_unserved_eur"]),
        float(dqn_row["terminal_cost_eur"]) - float(mpc_row["terminal_cost_eur"]),
    ]
    breakdown = dict(zip(signed_component_names, raw_diffs))
    total_diff = float(dqn_row["total_cost_eur"]) - float(mpc_row["total_cost_eur"])
    sum_diff = float(sum(raw_diffs))
    if abs(total_diff - sum_diff) > 1e-4:
        raise RuntimeError(
            f"cost breakdown does not add up: total {total_diff} vs sum {sum_diff}"
        )
    dqn_minus_mpc = {
        "reference_controller": mpc_row["controller"],
        "total_cost_difference_eur": total_diff,
        "components_eur": breakdown,
        "sum_components_eur": sum_diff,
    }

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"benchmark_{args.year}.csv"
    json_path = out_dir / f"benchmark_{args.year}.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in RESULT_COLUMNS})
    payload = {
        "year": args.year,
        "lower_bound_controller": "lower_bound_lp",
        "lower_bound_cost_eur": lb_cost,
        "n_hours": n_hours,
        "results": results,
        "dqn_minus_mpc": dqn_minus_mpc,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"wall time: {time.perf_counter() - t_start:.1f} s")
    for row in results:
        if row.get("total_cost_std_eur") is not None:
            cost_text = f"{row['total_cost_eur']:.2f} +/- {row['total_cost_std_eur']:.2f}"
        else:
            cost_text = f"{row['total_cost_eur']:.2f}"
        print(
            f"{row['controller']:22s} {cost_text:>24s} EUR "
            f"gap {row['gap_to_lb_pct']:6.2f}%  time {row['solve_time_s']:7.1f} s"
        )
    # Check that no controller (and no DQN seed) beats the rigorous lower bound.
    for row in results:
        if row["controller"] == "lower_bound_lp":
            continue
        costs = row.get("per_seed_costs_eur") or [row["total_cost_eur"]]
        for cost in costs:
            if cost < lb_cost - 1e-6 * max(1.0, abs(lb_cost)):
                print(
                    f"WARNING: {row['controller']} is below the LP lower bound! {cost} < {lb_cost}",
                    file=sys.stderr,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
