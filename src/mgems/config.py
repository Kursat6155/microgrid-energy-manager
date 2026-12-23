"""Illustrative microgrid parameters.

Every number in :class:`MicrogridConfig` is an ILLUSTRATIVE teaching value,
not a measured or contractual parameter of any real site. They are kept in a
single frozen dataclass so that changing the case means changing one object.
"""

from __future__ import annotations

from dataclasses import dataclass

TIMEZONE_NAME = "Europe/Rome"


@dataclass(frozen=True)
class MicrogridConfig:
    """All physical and economic parameters of the illustrative microgrid."""

    # Time step
    dt_hours: float = 1.0

    # PV plant (peak at standard test conditions)
    pv_kwp: float = 1500.0

    # Load is a national shape scaled to this annual peak
    load_peak_kw: float = 1000.0

    # Battery, AC-side power limits, one-way efficiencies
    battery_capacity_kwh: float = 2000.0
    battery_power_kw: float = 500.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    soc_min_frac: float = 0.10
    soc_max_frac: float = 0.90
    soc_start_frac: float = 0.50
    battery_wear_eur_per_kwh: float = 0.02

    # Generator
    gen_min_kw: float = 160.0
    gen_max_kw: float = 400.0
    gen_fuel_eur_per_kwh: float = 0.17
    gen_no_load_eur_per_h: float = 4.0
    gen_startup_eur: float = 20.0
    gen_initial_on: bool = False

    # Grid
    grid_import_limit_kw: float = 800.0
    grid_export_limit_kw: float = 800.0
    export_price_eur_per_kwh: float = 0.08

    # Time-of-use import tariffs in local Europe/Rome time (illustrative,
    # Italian F1/F2/F3-like structure; public holidays are ignored)
    tariff_f1_eur_per_kwh: float = 0.28
    tariff_f2_eur_per_kwh: float = 0.22
    tariff_f3_eur_per_kwh: float = 0.15

    # Penalties / settlement
    unserved_penalty_eur_per_kwh: float = 3.0
    terminal_settlement_eur_per_kwh: float = 0.15

    @property
    def soc_min_kwh(self) -> float:
        return self.soc_min_frac * self.battery_capacity_kwh

    @property
    def soc_max_kwh(self) -> float:
        return self.soc_max_frac * self.battery_capacity_kwh

    @property
    def soc_start_kwh(self) -> float:
        return self.soc_start_frac * self.battery_capacity_kwh

    @property
    def usable_capacity_kwh(self) -> float:
        return self.soc_max_kwh - self.soc_min_kwh
