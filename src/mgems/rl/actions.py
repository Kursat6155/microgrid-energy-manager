"""Discrete action set for the DQN controller.

The 18 actions are the Cartesian product of

* battery request levels ``{-500, -250, 0, +250, +500}`` kW and
* generator requests ``{0, 200, 400}`` kW,

plus three "follow net load" battery options (one per generator level) where
the battery request is the net load after the requested generator output:
``battery_request = load - pv - generator_projected`` (positive = discharge).
The simulator projects every request onto the feasible power/SoC/generator
set, so feasibility is never decided by the action table itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import MicrogridConfig

BATTERY_LEVELS_KW = (-500.0, -250.0, 0.0, 250.0, 500.0)
GENERATOR_LEVELS_KW = (0.0, 200.0, 400.0)


@dataclass(frozen=True)
class ActionSpec:
    """One discrete action: fixed battery request or follow-net-load."""

    battery_kw: float | None  # None means follow net load after generator
    generator_kw: float

    @property
    def is_follow(self) -> bool:
        return self.battery_kw is None


ACTION_TABLE: list[ActionSpec] = [
    ActionSpec(battery_kw=b, generator_kw=g)
    for g in GENERATOR_LEVELS_KW
    for b in BATTERY_LEVELS_KW
] + [ActionSpec(battery_kw=None, generator_kw=g) for g in GENERATOR_LEVELS_KW]
N_ACTIONS = len(ACTION_TABLE)
assert N_ACTIONS == 18


def follow_net_load_kw(
    load_kw: float | np.ndarray,
    pv_kw: float | np.ndarray,
    generator_kw: float,
    config: MicrogridConfig | None = None,
) -> float | np.ndarray:
    """Battery AC request equal to net load after the projected generator."""
    cfg = config or MicrogridConfig()
    gen_req = float(generator_kw)
    if gen_req <= 0.0:
        gen_eff = 0.0
    else:
        gen_eff = min(max(gen_req, cfg.gen_min_kw), cfg.gen_max_kw)
    return load_kw - pv_kw - gen_eff


def action_requests(
    action_index: int | np.ndarray,
    load_kw: float | np.ndarray,
    pv_kw: float | np.ndarray,
    config: MicrogridConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(battery_kw_request, generator_kw_request)`` arrays.

    Works for a scalar action index with scalar or array load/PV, or an array
    of action indices with matching broadcastable load/PV arrays.
    """
    cfg = config or MicrogridConfig()
    idx = np.asarray(action_index, dtype=int)
    load = np.asarray(load_kw, dtype=float)
    pv = np.asarray(pv_kw, dtype=float)
    battery_vals = np.array(
        [np.nan if spec.is_follow else spec.battery_kw for spec in ACTION_TABLE],
        dtype=float,
    )
    gen_vals = np.array([spec.generator_kw for spec in ACTION_TABLE], dtype=float)
    follow_mask = np.array([spec.is_follow for spec in ACTION_TABLE], dtype=bool)

    b_req = battery_vals[idx]
    g_req = np.broadcast_to(gen_vals[idx], np.broadcast(idx, load, pv).shape).astype(float)
    b_req = np.broadcast_to(b_req, g_req.shape).astype(float).copy()
    is_follow = follow_mask[idx]
    is_follow = np.broadcast_to(is_follow, g_req.shape)
    if np.any(is_follow):
        load_b = np.broadcast_to(load, g_req.shape)
        pv_b = np.broadcast_to(pv, g_req.shape)
        gen_eff = np.where(
            g_req > 0.0,
            np.clip(g_req, cfg.gen_min_kw, cfg.gen_max_kw),
            0.0,
        )
        follow_vals = load_b - pv_b - gen_eff
        b_req = np.where(is_follow, follow_vals, b_req)
    return b_req, g_req
