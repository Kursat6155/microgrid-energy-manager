#!/usr/bin/env python3
"""Generate the README and documentation figures under docs/img.

* summer_week_dispatch.png: one illustrative summer week of 2019 dispatch
  under the better of the two rolling MPC controllers (simple or intraday PV
  forecast), with readable display names in the title.
* cost_gap_to_lower_bound.png: horizontal bars of the 2019 cost gap to the LP
  lower bound, using readable controller names, no zero-gap lower-bound bar
  and a labelled zero reference line.
* dqn_learning_curves.png: 2018 validation cost of the five final Double DQN
  seeds against gradient updates, with 2018 reference costs as horizontal
  lines.

Run after ``examples/benchmark.py --year 2019`` and ``examples/reference_2018.py``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mgems.config import MicrogridConfig  # noqa: E402
from mgems.controllers import (  # noqa: E402
    DEFAULT_MPC_TERMINAL_VALUE,
    MpcMilp,
    MpcMilpIntraday,
)
from mgems.data import real_year, slice_data  # noqa: E402
from mgems.report import display_name  # noqa: E402
from mgems.runner import simulate  # noqa: E402

IMG_DIR = ROOT / "docs" / "img"

# Colour-blind-safe Okabe-Ito palette
C_PV = "#E69F00"
C_BATT = "#0072B2"
C_GEN = "#D55E00"
C_IMPORT = "#999999"
C_CHARGE = "#56B4E9"
C_EXPORT = "#4D4D4D"
C_LOAD = "#000000"
C_SOC = "#009E73"
C_TARIFF = "#CC79A7"
SEED_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]


def _best_mpc_name(year: int = 2019) -> str:
    payload = json.loads(
        (ROOT / "results" / f"benchmark_{year}.json").read_text(encoding="utf-8")
    )
    costs = {
        r["controller"]: float(r["total_cost_eur"])
        for r in payload["results"]
        if r["controller"] in ("mpc_milp", "mpc_milp_intraday")
    }
    return min(costs, key=costs.get)


def make_dispatch_figure(year: int = 2019) -> Path:
    cfg = MicrogridConfig()
    full = real_year(year, cfg)
    name = _best_mpc_name(year)
    controller = (
        MpcMilpIntraday(terminal_value_eur_per_kwh=DEFAULT_MPC_TERMINAL_VALUE)
        if name == "mpc_milp_intraday"
        else MpcMilp(terminal_value_eur_per_kwh=DEFAULT_MPC_TERMINAL_VALUE)
    )
    label = display_name(name)
    start = 195 * 24
    warmup = 192
    stop = start + 7 * 24
    week_data = slice_data(full, start - warmup, stop)
    result = simulate(controller, week_data, cfg)
    sl = slice(warmup, None)
    times = [ts.replace(tzinfo=None) for ts in week_data.timestamps[sl]]
    pv = result.pv_used_kw[sl]
    bdis = result.battery_discharge_kw[sl]
    gen = result.generator_kw[sl]
    imp = result.grid_import_kw[sl]
    bch = result.battery_charge_kw[sl]
    exp = result.grid_export_kw[sl]
    load = result.load_kw[sl]
    soc = result.soc_kwh[sl]
    price = result.price_eur_per_kwh[sl]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 8.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 0.9, 0.8]},
        layout="constrained",
    )
    ax1, ax2, ax3 = axes

    ax1.stackplot(
        times,
        pv,
        bdis,
        gen,
        imp,
        labels=["PV used", "Battery discharge", "Generator", "Grid import"],
        colors=[C_PV, C_BATT, C_GEN, C_IMPORT],
        step="post",
        alpha=0.9,
    )
    ax1.stackplot(
        times,
        -bch,
        -exp,
        labels=["Battery charging (below 0)", "Grid export (below 0)"],
        colors=[C_CHARGE, C_EXPORT],
        step="post",
        alpha=0.85,
    )
    ax1.plot(times, load, color=C_LOAD, lw=1.8, label="Load")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_ylabel("Power (kW)\n(+ supply / - charge, export)")
    ax1.set_title(
        f"Illustrative summer week (15-21 July {year}, UTC): {label} "
        "with Open-Meteo/ERA5 PV data"
    )
    max_below = max(np_max(bch), np_max(exp))
    ax1.set_ylim(bottom=-max(100.0, min(700.0, max_below * 1.15)))
    ax1.grid(axis="y", alpha=0.25)

    ax2.plot(times, soc, color=C_SOC, lw=1.6)
    ax2.axhline(cfg.soc_min_kwh, color="#555555", ls="--", lw=0.9)
    ax2.axhline(cfg.soc_max_kwh, color="#555555", ls="--", lw=0.9)
    ax2.set_ylabel("Battery SoC (kWh)")
    ax2.set_ylim(0, cfg.battery_capacity_kwh)
    ax2.grid(axis="y", alpha=0.25)

    ax3.step(times, price, where="post", color=C_TARIFF, lw=1.6)
    ax3.set_ylabel("Import price\n(EUR/kWh)")
    ax3.set_yticks([0.15, 0.22, 0.28])
    ax3.set_ylim(0.12, 0.31)
    ax3.set_xlabel("Time (UTC)")
    ax3.grid(axis="y", alpha=0.25)

    ax3.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    for ax in axes:
        ax.set_xlim(times[0], times[-1])

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside right center",
        frameon=False,
        fontsize=8,
    )

    out = IMG_DIR / "summer_week_dispatch.png"
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def np_max(arr) -> float:
    return float(max(arr)) if len(arr) else 0.0


def make_gap_figure(year: int = 2019) -> Path:
    json_path = ROOT / "results" / f"benchmark_{year}.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    rows = [
        r for r in payload["results"] if r["controller"] != "lower_bound_lp"
    ]
    rows = sorted(rows, key=lambda r: float(r["total_cost_eur"]))
    names = [display_name(r["controller"]) for r in rows]
    gaps = [float(r["gap_to_lb_pct"]) for r in rows]
    stds = [
        None if r.get("gap_to_lb_std_pct") is None else float(r["gap_to_lb_std_pct"])
        for r in rows
    ]
    colors = []
    for r in rows:
        name = r["controller"]
        if name.startswith("rule_"):
            colors.append("#E69F00")
        elif name.startswith("oracle_") or name.startswith("dp_oracle"):
            colors.append("#009E73")
        elif name == "dqn":
            colors.append("#CC79A7")
        else:
            colors.append("#0072B2")

    fig, ax = plt.subplots(figsize=(10.2, 5.2), layout="constrained")
    bars = ax.barh(names, gaps, color=colors, height=0.62)
    ax.invert_yaxis()
    ax.axvline(
        0.0,
        color="black",
        lw=1.3,
        ls="--",
        label="LP lower bound (0 % gap)",
    )
    ax.set_xlabel(f"Cost gap to LP lower bound in {year} (%)")
    ax.set_title(f"Controller cost gap to the LP lower bound, {year} test year")
    xmax = max(gaps) if gaps else 1.0
    if xmax <= 0:
        xmax = 1.0
    ax.set_xlim(0, xmax * 1.30)
    for bar, gap, std in zip(bars, gaps, stds):
        y = bar.get_y() + bar.get_height() / 2
        if std is not None and std > 0:
            ax.errorbar(
                gap,
                y,
                xerr=std,
                fmt="none",
                ecolor="black",
                elinewidth=1.1,
                capsize=3.5,
            )
            text = f"{gap:.2f} ± {std:.2f}%"
            offset = std
        else:
            text = f"{gap:.2f}%"
            offset = 0.0
        ax.text(
            gap + offset + xmax * 0.015,
            y,
            text,
            va="center",
            fontsize=8,
        )
    ax.legend(loc="center right", frameon=False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    out = IMG_DIR / "cost_gap_to_lower_bound.png"
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_learning_curves_figure() -> Path:
    csv_path = ROOT / "results" / "rl_validation_2018.csv"
    ref_path = ROOT / "results" / "reference_2018.json"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows = [
        r
        for r in rows
        if r.get("version") == "v2" and r.get("phase") == "final"
    ]
    by_seed: dict[int, list[dict]] = {}
    for r in rows:
        by_seed.setdefault(int(r["seed"]), []).append(r)
    ref = json.loads(ref_path.read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(10.4, 5.6), layout="constrained")
    for idx, seed in enumerate(sorted(by_seed)):
        seed_rows = sorted(by_seed[seed], key=lambda r: int(r["checkpoint_step"]))
        xs = [int(r["checkpoint_step"]) for r in seed_rows]
        ys = [float(r["validation_2018_cost_eur"]) for r in seed_rows]
        color = SEED_COLORS[idx % len(SEED_COLORS)]
        ax.plot(xs, ys, marker="o", ms=4, lw=1.5, color=color, label=f"seed {seed}")
        for r, x, y in zip(seed_rows, xs, ys):
            if str(r.get("selected", "")).lower() == "true":
                ax.scatter(
                    [x],
                    [y],
                    s=90,
                    facecolors="none",
                    edgecolors="black",
                    linewidths=1.4,
                    zorder=5,
                )

    ref_costs = ref["costs_eur"]
    ax.axhline(
        ref_costs["rule_tou"],
        color="#E69F00",
        ls="--",
        lw=1.4,
        label=f"{display_name('rule_tou')} (2018)",
    )
    for name in ("mpc_milp", "mpc_milp_intraday"):
        if name in ref_costs:
            ax.axhline(
                ref_costs[name],
                color="#0072B2" if name == "mpc_milp" else "#56B4E9",
                ls=":",
                lw=1.5,
                label=f"{display_name(name)} (2018)",
            )
    ax.set_xlabel("Gradient updates")
    ax.set_ylabel("2018 validation cost (EUR)")
    ax.set_title("Double DQN learning curves on the 2018 validation year")
    ax.grid(alpha=0.25)
    fig.legend(loc="outside right upper", frameon=False, fontsize=8)
    out = IMG_DIR / "dqn_learning_curves.png"
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> int:
    paths = [
        make_dispatch_figure(2019),
        make_gap_figure(2019),
        make_learning_curves_figure(),
    ]
    for path in paths:
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
