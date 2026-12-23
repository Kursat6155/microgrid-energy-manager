#!/usr/bin/env python3
"""Small self-contained quickstart on illustrative synthetic data."""

from __future__ import annotations

from mgems.config import MicrogridConfig
from mgems.controllers import RuleSelfConsumption
from mgems.data import slice_data, synthetic_year
from mgems.runner import simulate

cfg = MicrogridConfig()
# One illustrative synthetic year, first week only (no downloads needed)
week = slice_data(synthetic_year(seed=0), 0, 168)
result = simulate(RuleSelfConsumption(), week, cfg)
metrics = result.metrics(cfg)
print(f"week cost: {result.total_cost:.2f} EUR")
print(f"unserved: {metrics['unserved_kwh']:.2f} kWh")
