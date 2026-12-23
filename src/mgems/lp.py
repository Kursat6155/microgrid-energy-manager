"""Full-year LP relaxation with perfect information.

This is a rigorous lower bound on the total cost of any non-anticipative
controller for the same data and cost function, not an implementable schedule.
All binary variables of the MILP formulation are relaxed to continuous
variables in [0, 1], and the terminal settlement uses the same price as the
simulator.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .config import MicrogridConfig
from .data import YearData
from .milp import BCH, BDIS, DIR, EXP, GEN, IMP, PVUSE, UNSERVED, UON, USTART, VARS_PER_HOUR, E
from .tariff import tariff_series


@dataclass
class LpBoundResult:
    total_cost: float
    objective_value: float
    terminal_constant: float
    import_kwh: float
    export_kwh: float
    curtailed_kwh: float
    unserved_kwh: float
    generator_hours: float
    generator_starts: float
    battery_equivalent_full_cycles: float
    solve_time_s: float
    status: int
    success: bool


def lower_bound_lp(
    data: YearData,
    config: MicrogridConfig | None = None,
    time_limit_s: float | None = None,
) -> LpBoundResult:
    """Solve the full-period LP relaxation with perfect foresight."""
    config = config or MicrogridConfig()
    t0 = time.perf_counter()
    n_hours = len(data)
    if n_hours == 0:
        raise ValueError("empty data")
    dt = config.dt_hours
    load = data.load_kw
    pv = data.pv_kw
    _, prices = tariff_series(data.timestamps, config)
    prices = np.asarray(prices, dtype=float)

    nvar = VARS_PER_HOUR * n_hours
    lb = np.zeros(nvar)
    ub = np.zeros(nvar)
    c = np.zeros(nvar)

    for k in range(n_hours):
        b = VARS_PER_HOUR * k
        lb[b + IMP], ub[b + IMP] = 0.0, config.grid_import_limit_kw
        lb[b + EXP], ub[b + EXP] = 0.0, config.grid_export_limit_kw
        lb[b + PVUSE], ub[b + PVUSE] = 0.0, max(0.0, pv[k])
        lb[b + BCH], ub[b + BCH] = 0.0, config.battery_power_kw
        lb[b + BDIS], ub[b + BDIS] = 0.0, config.battery_power_kw
        lb[b + GEN], ub[b + GEN] = 0.0, config.gen_max_kw
        lb[b + UON], ub[b + UON] = 0.0, 1.0
        lb[b + USTART], ub[b + USTART] = 0.0, 1.0
        lb[b + DIR], ub[b + DIR] = 0.0, 1.0
        lb[b + UNSERVED], ub[b + UNSERVED] = 0.0, np.inf
        lb[b + E], ub[b + E] = config.soc_min_kwh, config.soc_max_kwh

        c[b + IMP] = prices[k] * dt
        c[b + EXP] = -config.export_price_eur_per_kwh * dt
        c[b + BCH] = config.battery_wear_eur_per_kwh * dt
        c[b + BDIS] = config.battery_wear_eur_per_kwh * dt
        c[b + GEN] = config.gen_fuel_eur_per_kwh * dt
        c[b + UON] = config.gen_no_load_eur_per_h * dt
        c[b + USTART] = config.gen_startup_eur
        c[b + UNSERVED] = config.unserved_penalty_eur_per_kwh * dt
    c[VARS_PER_HOUR * (n_hours - 1) + E] = -config.terminal_settlement_eur_per_kwh

    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_vals: list[float] = []
    b_eq: list[float] = []
    eq_row = 0

    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_vals: list[float] = []
    b_ub: list[float] = []
    ub_row = 0

    def add_eq_entries(entries, rhs: float) -> None:
        nonlocal eq_row
        for col, val in entries:
            if val != 0.0:
                eq_rows.append(eq_row)
                eq_cols.append(col)
                eq_vals.append(val)
        b_eq.append(rhs)
        eq_row += 1

    def add_ub_entries(entries, rhs: float) -> None:
        nonlocal ub_row
        for col, val in entries:
            if val != 0.0:
                ub_rows.append(ub_row)
                ub_cols.append(col)
                ub_vals.append(val)
        b_ub.append(rhs)
        ub_row += 1

    soc0 = config.soc_start_kwh
    gen0 = 1.0 if config.gen_initial_on else 0.0

    for k in range(n_hours):
        b = VARS_PER_HOUR * k
        # Balance equality
        add_eq_entries(
            [
                (b + PVUSE, 1.0),
                (b + GEN, 1.0),
                (b + BDIS, 1.0),
                (b + IMP, 1.0),
                (b + UNSERVED, 1.0),
                (b + BCH, -1.0),
                (b + EXP, -1.0),
            ],
            float(load[k]),
        )
        # SoC equality
        entries = [
            (b + E, 1.0),
            (b + BCH, -config.eta_charge * dt),
            (b + BDIS, dt / config.eta_discharge),
        ]
        if k == 0:
            add_eq_entries(entries, soc0)
        else:
            entries.append((b - VARS_PER_HOUR + E, -1.0))
            add_eq_entries(entries, 0.0)
        # gen - gen_min*uon >=0  =>  -gen + gen_min*uon <= 0
        add_ub_entries([(b + GEN, -1.0), (b + UON, config.gen_min_kw)], 0.0)
        # gen - gen_max*uon <=0
        add_ub_entries([(b + GEN, 1.0), (b + UON, -config.gen_max_kw)], 0.0)
        # startup >= uon - uon_prev
        if k == 0:
            # ustart - uon >= -gen0  =>  -ustart + uon <= gen0
            add_ub_entries([(b + USTART, -1.0), (b + UON, 1.0)], gen0)
        else:
            # -ustart + uon - uon_prev <= 0
            add_ub_entries(
                [
                    (b + USTART, -1.0),
                    (b + UON, 1.0),
                    (b - VARS_PER_HOUR + UON, -1.0),
                ],
                0.0,
            )
        # battery direction
        add_ub_entries([(b + BDIS, 1.0), (b + DIR, -config.battery_power_kw)], 0.0)
        add_ub_entries(
            [(b + BCH, 1.0), (b + DIR, config.battery_power_kw)],
            config.battery_power_kw,
        )

    A_eq = coo_matrix((eq_vals, (eq_rows, eq_cols)), shape=(eq_row, nvar)).tocsc()
    A_ub = coo_matrix((ub_vals, (ub_rows, ub_cols)), shape=(ub_row, nvar)).tocsc()
    options = {"presolve": True}
    if time_limit_s is not None:
        options["time_limit"] = float(time_limit_s)
    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=np.asarray(b_ub),
        A_eq=A_eq,
        b_eq=np.asarray(b_eq),
        bounds=np.column_stack((lb, ub)),
        method="highs",
        options=options,
    )
    if res.x is None:
        raise RuntimeError(f"LP lower bound failed: status={res.status}, message={res.message}")
    x = res.x
    imp = x[IMP::VARS_PER_HOUR]
    exp = x[EXP::VARS_PER_HOUR]
    pvuse = x[PVUSE::VARS_PER_HOUR]
    bch = x[BCH::VARS_PER_HOUR]
    bdis = x[BDIS::VARS_PER_HOUR]
    uon = x[UON::VARS_PER_HOUR]
    ustart = x[USTART::VARS_PER_HOUR]
    unserved = x[UNSERVED::VARS_PER_HOUR]
    terminal_constant = config.terminal_settlement_eur_per_kwh * soc0
    total_cost = float(res.fun + terminal_constant)
    throughput = float(np.sum(bch + bdis) * dt)
    return LpBoundResult(
        total_cost=total_cost,
        objective_value=float(res.fun),
        terminal_constant=float(terminal_constant),
        import_kwh=float(np.sum(imp) * dt),
        export_kwh=float(np.sum(exp) * dt),
        curtailed_kwh=float(np.sum(np.maximum(0.0, pv - pvuse)) * dt),
        unserved_kwh=float(np.sum(unserved) * dt),
        generator_hours=float(np.sum(uon) * dt),
        generator_starts=float(np.sum(ustart)),
        battery_equivalent_full_cycles=float(
            throughput / (2.0 * config.battery_capacity_kwh)
        ),
        solve_time_s=float(time.perf_counter() - t0),
        status=int(res.status),
        success=bool(res.success),
    )
