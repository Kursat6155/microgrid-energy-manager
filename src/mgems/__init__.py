"""mgems: one microgrid simulator and cost function for controller comparison.

The package is deliberately small: all physical and economic parameters live in
:class:`mgems.config.MicrogridConfig`, all controllers are scored by
:mod:`mgems.sim`, and the data helpers live in :mod:`mgems.data`.
"""

from .config import MicrogridConfig
from .runner import Controller, Observation, SimulationResult, simulate
from .sim import Action, State, step

__all__ = [
    "Action",
    "Controller",
    "MicrogridConfig",
    "Observation",
    "SimulationResult",
    "State",
    "simulate",
    "step",
]

__version__ = "0.1.0"
