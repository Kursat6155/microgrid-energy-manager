"""Formatting helpers shared by the benchmark, figures and README check."""

from __future__ import annotations

import math

TABLE_START = "<!-- BENCHMARK_TABLE_START -->"
TABLE_END = "<!-- BENCHMARK_TABLE_END -->"
RESULTS_TABLE_START = "<!-- RESULTS_TABLE_START -->"
RESULTS_TABLE_END = "<!-- RESULTS_TABLE_END -->"
BREAKDOWN_TABLE_START = "<!-- BREAKDOWN_TABLE_START -->"
BREAKDOWN_TABLE_END = "<!-- BREAKDOWN_TABLE_END -->"

RESULT_COLUMNS = [
    "controller",
    "total_cost_eur",
    "total_cost_std_eur",
    "gap_to_lb_eur",
    "gap_to_lb_pct",
    "gap_to_lb_std_pct",
    "import_mwh",
    "export_mwh",
    "curtailed_mwh",
    "unserved_mwh",
    "generator_hours",
    "generator_starts",
    "battery_equivalent_full_cycles",
    "solve_time_s",
    "per_decision_ms",
    "max_abs_balance_residual_kw",
    "n_seeds",
    "per_seed_costs_eur",
]

CONTROLLER_DISPLAY_NAMES = {
    "rule_no_battery": "No-battery rule",
    "rule_self_consumption": "Self-consumption rule",
    "rule_tou": "Tuned tariff rule",
    "mpc_milp": "MPC, simple forecast",
    "mpc_milp_intraday": "MPC, intraday PV forecast",
    "oracle_mpc": "Oracle MPC",
    "dp_oracle_day": "Oracle daily DP",
    "oracle_discrete": "Oracle 18-action DP",
    "dqn": "Double DQN (5 seeds)",
    "lower_bound_lp": "LP lower bound",
}

BREAKDOWN_COMPONENTS = [
    ("import_eur", "Import", "cost_import_eur", 1.0),
    ("export_revenue_negated_eur", "Export revenue", "export_revenue_eur", -1.0),
    ("fuel_eur", "Fuel", "cost_fuel_eur", 1.0),
    ("no_load_eur", "No-load", "cost_no_load_eur", 1.0),
    ("startup_eur", "Start-up", "cost_startup_eur", 1.0),
    ("battery_wear_eur", "Battery wear", "cost_battery_wear_eur", 1.0),
    ("unserved_eur", "Unserved energy", "cost_unserved_eur", 1.0),
    ("terminal_eur", "Terminal settlement", "terminal_cost_eur", 1.0),
]


def display_name(controller: str) -> str:
    return CONTROLLER_DISPLAY_NAMES.get(controller, controller)


def _missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _mean_std(mean, std, digits: int) -> str:
    if _missing(std):
        return f"{float(mean):.{digits}f}"
    return f"{float(mean):.{digits}f} ± {float(std):.{digits}f}"


def format_short_table(results: list[dict]) -> str:
    """Build the README short table: readable name, total cost, gap."""
    lines = [
        "| Controller | Total cost (EUR) | Gap to LB (%) |",
        "|---|---:|---:|",
    ]
    for row in results:
        cost_text = _mean_std(
            row["total_cost_eur"], row.get("total_cost_std_eur"), digits=2
        )
        gap_text = _mean_std(
            row["gap_to_lb_pct"], row.get("gap_to_lb_std_pct"), digits=2
        )
        lines.append(
            f"| {display_name(row['controller'])} | {cost_text} | {gap_text} |"
        )
    return "\n".join(lines)


def format_results_table(results: list[dict]) -> str:
    """Build the full docs/results.md table with controller code names."""
    header = (
        "| Controller code | Total cost (EUR) | Gap to LB (%) | Import (MWh) | "
        "Export (MWh) | Curtailed (MWh) | Unserved (MWh) | Gen hours | Gen starts | "
        "Battery EFC | Solve time (s) | Per decision (ms) | Max residual (kW) |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in results:
        cost_text = _mean_std(
            row["total_cost_eur"], row.get("total_cost_std_eur"), digits=2
        )
        gap_text = _mean_std(
            row["gap_to_lb_pct"], row.get("gap_to_lb_std_pct"), digits=2
        )
        per_dec = (
            "n/a"
            if _missing(row.get("per_decision_ms"))
            else f"{float(row['per_decision_ms']):.3f}"
        )
        residual = (
            "n/a"
            if _missing(row.get("max_abs_balance_residual_kw"))
            else f"{float(row['max_abs_balance_residual_kw']):.2e}"
        )
        lines.append(
            "| {name} | {cost} | {gap} | {imp:.2f} | {exp:.2f} | {curt:.2f} | "
            "{uns:.2f} | {gh:.1f} | {gs:.1f} | {efc:.1f} | {time:.1f} | "
            "{per_dec} | {residual} |".format(
                name=row["controller"],
                cost=cost_text,
                gap=gap_text,
                imp=float(row["import_mwh"]),
                exp=float(row["export_mwh"]),
                curt=float(row["curtailed_mwh"]),
                uns=float(row["unserved_mwh"]),
                gh=float(row["generator_hours"]),
                gs=float(row["generator_starts"]),
                efc=float(row["battery_equivalent_full_cycles"]),
                time=float(row["solve_time_s"]),
                per_dec=per_dec,
                residual=residual,
            )
        )
    return "\n".join(lines)


def format_breakdown_table(payload: dict) -> str:
    """Build the DQN minus MPC cost-component breakdown table."""
    rows = {r["controller"]: r for r in payload["results"]}
    ref = payload["dqn_minus_mpc"]["reference_controller"]
    dqn = rows["dqn"]
    mpc = rows[ref]
    lines = [
        f"| Cost component (EUR) | Double DQN | {display_name(ref)} | Difference |",
        "|---|---:|---:|---:|",
    ]
    total_dqn = 0.0
    total_mpc = 0.0
    total_diff = 0.0
    for key, label, field, sign in BREAKDOWN_COMPONENTS:
        d_val = sign * float(dqn[field])
        m_val = sign * float(mpc[field])
        diff = d_val - m_val
        total_dqn += d_val
        total_mpc += m_val
        total_diff += diff
        lines.append(
            f"| {label} | {d_val:.2f} | {m_val:.2f} | {diff:+.2f} |"
        )
    lines.append(
        f"| **Total** | **{total_dqn:.2f}** | **{total_mpc:.2f}** | **{total_diff:+.2f}** |"
    )
    return "\n".join(lines)
