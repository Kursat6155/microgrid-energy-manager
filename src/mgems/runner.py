"""Rolling simulation of a controller through a :class:`mgems.data.YearData`.

Non-oracle controllers receive only:
  * calendar information (timestamps and the deterministic tariff schedule),
  * current SoC and generator state,
  * load and PV history up to and including the current hour.

The current-hour load and PV are treated as measured at the start of the hour,
which is the same information assumption stated in the documentation.
Oracle controllers are explicitly named ``oracle_*`` and additionally receive
the full load and PV arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .config import MicrogridConfig
from .data import YearData
from .sim import Action, State, StepResult, step
from .tariff import tariff_band, tariff_price


@dataclass
class Observation:
    """Information available to a controller at the start of hour ``t``."""

    t: int
    timestamp: datetime
    state: State
    config: MicrogridConfig
    total_hours: int
    year: int
    band: str
    price_now: float
    load_history: np.ndarray  # indices 0..t inclusive
    pv_history: np.ndarray  # indices 0..t inclusive
    load_now: float
    pv_now: float
    prices_forecast: np.ndarray  # calendar-derived prices for t..t+H-1
    # Calendar timestamps for the full simulated period (no load/PV leakage)
    full_timestamps: list | None = None
    # Only populated for explicitly named oracle controllers
    full_load: np.ndarray | None = None
    full_pv: np.ndarray | None = None

    @property
    def horizon(self) -> int:
        return len(self.prices_forecast)


class Controller:
    """Base class for all controllers."""

    name = "controller"
    sees_future = False

    def act(self, obs: Observation) -> Action:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class SimulationResult:
    """Full trajectory and costs of one simulated period."""

    name: str
    total_cost: float
    terminal_cost: float
    cost_import_eur: float
    export_revenue_eur: float
    cost_fuel_eur: float
    cost_no_load_eur: float
    cost_startup_eur: float
    cost_battery_wear_eur: float
    cost_unserved_eur: float
    soc_start_kwh: float
    soc_end_kwh: float
    hourly_cost: np.ndarray
    load_kw: np.ndarray
    pv_available_kw: np.ndarray
    pv_used_kw: np.ndarray
    pv_curtailed_kw: np.ndarray
    battery_charge_kw: np.ndarray
    battery_discharge_kw: np.ndarray
    generator_kw: np.ndarray
    generator_on: np.ndarray
    generator_started: np.ndarray
    grid_import_kw: np.ndarray
    grid_export_kw: np.ndarray
    unserved_kw: np.ndarray
    price_eur_per_kwh: np.ndarray
    soc_kwh: np.ndarray
    bands: list[str] = field(default_factory=list)
    max_abs_balance_residual_kw: float = 0.0

    def metrics(self, config: MicrogridConfig) -> dict:
        """Aggregate benchmark metrics for this simulation."""
        dt = config.dt_hours
        throughput = float(
            np.sum(self.battery_charge_kw + self.battery_discharge_kw) * dt
        )
        return {
            "total_cost_eur": float(self.total_cost),
            "terminal_cost_eur": float(self.terminal_cost),
            "cost_import_eur": float(self.cost_import_eur),
            "export_revenue_eur": float(self.export_revenue_eur),
            "cost_fuel_eur": float(self.cost_fuel_eur),
            "cost_no_load_eur": float(self.cost_no_load_eur),
            "cost_startup_eur": float(self.cost_startup_eur),
            "cost_battery_wear_eur": float(self.cost_battery_wear_eur),
            "cost_unserved_eur": float(self.cost_unserved_eur),
            "import_kwh": float(np.sum(self.grid_import_kw) * dt),
            "export_kwh": float(np.sum(self.grid_export_kw) * dt),
            "curtailed_kwh": float(np.sum(self.pv_curtailed_kw) * dt),
            "unserved_kwh": float(np.sum(self.unserved_kw) * dt),
            "generator_hours": float(np.sum(self.generator_on) * dt),
            "generator_starts": int(np.sum(self.generator_started)),
            "battery_throughput_kwh": throughput,
            "battery_equivalent_full_cycles": float(
                throughput / (2.0 * config.battery_capacity_kwh)
            ),
            "max_abs_balance_residual_kw": float(self.max_abs_balance_residual_kw),
        }


def simulate(
    controller: Controller,
    data: YearData,
    config: MicrogridConfig | None = None,
) -> SimulationResult:
    """Run ``controller`` through ``data`` and return costs and trajectories."""
    config = config or MicrogridConfig()
    n = len(data)
    timestamps = data.timestamps
    prices = np.array([tariff_price(ts, config) for ts in timestamps], dtype=float)
    bands = [tariff_band(ts) for ts in timestamps]

    state = State(soc_kwh=config.soc_start_kwh, gen_on=config.gen_initial_on)
    soc_start = state.soc_kwh

    arrays = {
        "hourly_cost": np.zeros(n),
        "pv_used": np.zeros(n),
        "pv_curtailed": np.zeros(n),
        "battery_charge": np.zeros(n),
        "battery_discharge": np.zeros(n),
        "generator": np.zeros(n),
        "generator_on": np.zeros(n, dtype=bool),
        "generator_started": np.zeros(n, dtype=bool),
        "grid_import": np.zeros(n),
        "grid_export": np.zeros(n),
        "unserved": np.zeros(n),
        "soc_end": np.zeros(n),
    }
    max_residual = 0.0
    component_totals = {
        "cost_import": 0.0,
        "export_revenue": 0.0,
        "cost_fuel": 0.0,
        "cost_no_load": 0.0,
        "cost_startup": 0.0,
        "cost_battery_wear": 0.0,
        "cost_unserved": 0.0,
    }

    for t in range(n):
        h = min(t + 24, n)
        obs = Observation(
            t=t,
            timestamp=timestamps[t],
            state=state,
            config=config,
            total_hours=n,
            year=data.year,
            band=bands[t],
            price_now=float(prices[t]),
            load_history=data.load_kw[: t + 1],
            pv_history=data.pv_kw[: t + 1],
            load_now=float(data.load_kw[t]),
            pv_now=float(data.pv_kw[t]),
            prices_forecast=prices[t:h],
            full_timestamps=timestamps,
            full_load=data.load_kw if controller.sees_future else None,
            full_pv=data.pv_kw if controller.sees_future else None,
        )
        action = controller.act(obs)
        res: StepResult = step(
            state,
            action,
            load_kw=float(data.load_kw[t]),
            pv_available_kw=float(data.pv_kw[t]),
            price_eur_per_kwh=float(prices[t]),
            config=config,
        )
        arrays["hourly_cost"][t] = res.cost_total
        arrays["pv_used"][t] = res.pv_used_kw
        arrays["pv_curtailed"][t] = res.pv_curtailed_kw
        arrays["battery_charge"][t] = res.battery_charge_kw
        arrays["battery_discharge"][t] = res.battery_discharge_kw
        arrays["generator"][t] = res.generator_kw
        arrays["generator_on"][t] = res.generator_on
        arrays["generator_started"][t] = res.generator_started
        arrays["grid_import"][t] = res.grid_import_kw
        arrays["grid_export"][t] = res.grid_export_kw
        arrays["unserved"][t] = res.unserved_kw
        arrays["soc_end"][t] = res.state.soc_kwh
        component_totals["cost_import"] += res.cost_import
        component_totals["export_revenue"] += res.cost_export_revenue
        component_totals["cost_fuel"] += res.cost_fuel
        component_totals["cost_no_load"] += res.cost_no_load
        component_totals["cost_startup"] += res.cost_startup
        component_totals["cost_battery_wear"] += res.cost_battery_wear
        component_totals["cost_unserved"] += res.cost_unserved
        max_residual = max(max_residual, abs(res.energy_balance_residual_kw))
        state = res.state

    terminal_cost = config.terminal_settlement_eur_per_kwh * (soc_start - state.soc_kwh)
    total_cost = float(np.sum(arrays["hourly_cost"]) + terminal_cost)
    return SimulationResult(
        name=controller.name,
        total_cost=total_cost,
        terminal_cost=float(terminal_cost),
        cost_import_eur=float(component_totals["cost_import"]),
        export_revenue_eur=float(component_totals["export_revenue"]),
        cost_fuel_eur=float(component_totals["cost_fuel"]),
        cost_no_load_eur=float(component_totals["cost_no_load"]),
        cost_startup_eur=float(component_totals["cost_startup"]),
        cost_battery_wear_eur=float(component_totals["cost_battery_wear"]),
        cost_unserved_eur=float(component_totals["cost_unserved"]),
        soc_start_kwh=float(soc_start),
        soc_end_kwh=float(state.soc_kwh),
        hourly_cost=arrays["hourly_cost"],
        load_kw=data.load_kw.copy(),
        pv_available_kw=data.pv_kw.copy(),
        pv_used_kw=arrays["pv_used"],
        pv_curtailed_kw=arrays["pv_curtailed"],
        battery_charge_kw=arrays["battery_charge"],
        battery_discharge_kw=arrays["battery_discharge"],
        generator_kw=arrays["generator"],
        generator_on=arrays["generator_on"],
        generator_started=arrays["generator_started"],
        grid_import_kw=arrays["grid_import"],
        grid_export_kw=arrays["grid_export"],
        unserved_kw=arrays["unserved"],
        price_eur_per_kwh=prices,
        soc_kwh=arrays["soc_end"],
        bands=bands,
        max_abs_balance_residual_kw=float(max_residual),
    )
