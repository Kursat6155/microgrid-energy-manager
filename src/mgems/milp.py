"""Small rolling-horizon MILP for generator and battery scheduling.

The same model is used by ``mpc_milp`` (with forecasts) and ``oracle_mpc``
(with true future values). Binaries are used for generator on/off, generator
start-up and battery charge/discharge direction. The problem is solved with
SciPy's HiGHS interface :func:`scipy.optimize.milp`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .config import MicrogridConfig
from .sim import Action

# Variable offsets inside each hourly block of 11 variables
IMP, EXP, PVUSE, BCH, BDIS, GEN, UON, USTART, DIR, UNSERVED, E = range(11)
VARS_PER_HOUR = 11


@dataclass
class MilpResult:
    status: int
    success: bool
    objective: float
    action: Action
    battery_kw: np.ndarray
    generator_kw: np.ndarray
    grid_import_kw: np.ndarray
    grid_export_kw: np.ndarray
    pv_used_kw: np.ndarray
    pv_curtailed_kw: np.ndarray
    unserved_kw: np.ndarray
    soc_end_kwh: np.ndarray
    generator_on: np.ndarray
    generator_started: np.ndarray


def solve_milp(
    load_kw: np.ndarray,
    pv_kw: np.ndarray,
    prices: np.ndarray,
    config: MicrogridConfig,
    soc0_kwh: float | None = None,
    gen_on0: bool | None = None,
    terminal_value_eur_per_kwh: float = 0.0,
    mip_rel_gap: float = 1e-4,
) -> MilpResult:
    """Solve the horizon MILP and return the full solution plus first action.

    Parameters
    ----------
    load_kw, pv_kw, prices:
        Arrays of length ``H`` for the rolling horizon.
    soc0_kwh, gen_on0:
        Initial state; defaults are ``config.soc_start_kwh`` and
        ``config.gen_initial_on``.
    terminal_value_eur_per_kwh:
        Credit per kWh of stored energy at the end of the horizon (only the
        final SoC variable enters the objective).
    """
    load = np.asarray(load_kw, dtype=float)
    pv = np.asarray(pv_kw, dtype=float)
    price = np.asarray(prices, dtype=float)
    H = len(load)
    if H == 0:
        raise ValueError("MILP horizon must be non-empty")
    if len(pv) != H or len(price) != H:
        raise ValueError("load, pv and prices must have the same length")

    cfg = config
    dt = cfg.dt_hours
    soc0 = cfg.soc_start_kwh if soc0_kwh is None else float(soc0_kwh)
    gen0 = cfg.gen_initial_on if gen_on0 is None else bool(gen_on0)

    n = VARS_PER_HOUR * H
    lb = np.zeros(n)
    ub = np.zeros(n)
    c = np.zeros(n)
    integrality = np.zeros(n, dtype=int)

    for k in range(H):
        base = VARS_PER_HOUR * k
        # Bounds
        lb[base + IMP], ub[base + IMP] = 0.0, cfg.grid_import_limit_kw
        lb[base + EXP], ub[base + EXP] = 0.0, cfg.grid_export_limit_kw
        lb[base + PVUSE], ub[base + PVUSE] = 0.0, max(0.0, pv[k])
        lb[base + BCH], ub[base + BCH] = 0.0, cfg.battery_power_kw
        lb[base + BDIS], ub[base + BDIS] = 0.0, cfg.battery_power_kw
        lb[base + GEN], ub[base + GEN] = 0.0, cfg.gen_max_kw
        lb[base + UON], ub[base + UON] = 0.0, 1.0
        lb[base + USTART], ub[base + USTART] = 0.0, 1.0
        lb[base + DIR], ub[base + DIR] = 0.0, 1.0
        lb[base + UNSERVED], ub[base + UNSERVED] = 0.0, np.inf
        lb[base + E], ub[base + E] = cfg.soc_min_kwh, cfg.soc_max_kwh
        # Integrality
        integrality[base + UON] = 1
        integrality[base + USTART] = 1
        integrality[base + DIR] = 1
        # Objective
        c[base + IMP] = price[k] * dt
        c[base + EXP] = -cfg.export_price_eur_per_kwh * dt
        c[base + BCH] = cfg.battery_wear_eur_per_kwh * dt
        c[base + BDIS] = cfg.battery_wear_eur_per_kwh * dt
        c[base + GEN] = cfg.gen_fuel_eur_per_kwh * dt
        c[base + UON] = cfg.gen_no_load_eur_per_h * dt
        c[base + USTART] = cfg.gen_startup_eur
        c[base + UNSERVED] = cfg.unserved_penalty_eur_per_kwh * dt
    c[VARS_PER_HOUR * (H - 1) + E] = -terminal_value_eur_per_kwh

    # Build sparse constraint matrix
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    row_lb: list[float] = []
    row_ub: list[float] = []
    row = 0

    def add_row(entries: list[tuple[int, float]], lo: float, hi: float) -> None:
        nonlocal row
        for col, val in entries:
            if val != 0.0:
                rows.append(row)
                cols.append(col)
                vals.append(val)
        row_lb.append(lo)
        row_ub.append(hi)
        row += 1

    for k in range(H):
        b = VARS_PER_HOUR * k
        # Energy balance
        add_row(
            [
                (b + PVUSE, 1.0),
                (b + GEN, 1.0),
                (b + BDIS, 1.0),
                (b + IMP, 1.0),
                (b + UNSERVED, 1.0),
                (b + BCH, -1.0),
                (b + EXP, -1.0),
            ],
            load[k],
            load[k],
        )
        # SoC dynamics
        entries = [
            (b + E, 1.0),
            (b + BCH, -cfg.eta_charge * dt),
            (b + BDIS, dt / cfg.eta_discharge),
        ]
        if k == 0:
            add_row(entries, soc0, soc0)
        else:
            entries.append((b - VARS_PER_HOUR + E, -1.0))
            add_row(entries, 0.0, 0.0)
        # Generator min/max
        add_row([(b + GEN, 1.0), (b + UON, -cfg.gen_min_kw)], 0.0, np.inf)
        add_row([(b + GEN, 1.0), (b + UON, -cfg.gen_max_kw)], -np.inf, 0.0)
        # Start-up: ustart - uon + uon_prev >= 0
        if k == 0:
            add_row([(b + USTART, 1.0), (b + UON, -1.0)], -float(gen0), np.inf)
        else:
            add_row(
                [
                    (b + USTART, 1.0),
                    (b + UON, -1.0),
                    (b - VARS_PER_HOUR + UON, 1.0),
                ],
                0.0,
                np.inf,
            )
        # Battery direction: dir=1 -> discharge only; dir=0 -> charge only
        add_row([(b + BDIS, 1.0), (b + DIR, -cfg.battery_power_kw)], -np.inf, 0.0)
        add_row([(b + BCH, 1.0), (b + DIR, cfg.battery_power_kw)], -np.inf, cfg.battery_power_kw)

    A = coo_matrix((vals, (rows, cols)), shape=(row, n)).tocsc()
    constraints = LinearConstraint(A, np.array(row_lb), np.array(row_ub))
    result = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"presolve": True, "mip_rel_gap": mip_rel_gap},
    )
    if result.x is None:
        raise RuntimeError(f"MILP failed: status={result.status}, message={result.message}")
    x = result.x
    bch = x[BCH::VARS_PER_HOUR]
    bdis = x[BDIS::VARS_PER_HOUR]
    gen = x[GEN::VARS_PER_HOUR]
    uon = x[UON::VARS_PER_HOUR]
    ustart = x[USTART::VARS_PER_HOUR]
    pvuse = x[PVUSE::VARS_PER_HOUR]
    first_battery = float(bdis[0] - bch[0])
    first_gen = float(gen[0]) if uon[0] > 0.5 else 0.0
    return MilpResult(
        status=int(result.status),
        success=bool(result.success),
        objective=float(result.fun),
        action=Action(battery_kw=first_battery, generator_kw=first_gen),
        battery_kw=bdis - bch,
        generator_kw=gen,
        grid_import_kw=x[IMP::VARS_PER_HOUR],
        grid_export_kw=x[EXP::VARS_PER_HOUR],
        pv_used_kw=pvuse,
        pv_curtailed_kw=np.maximum(0.0, pv - pvuse),
        unserved_kw=x[UNSERVED::VARS_PER_HOUR],
        soc_end_kwh=x[E::VARS_PER_HOUR],
        generator_on=uon > 0.5,
        generator_started=ustart > 0.5,
    )
