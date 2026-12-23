"""Perfect-information DP restricted to the same 18 actions as the DQN.

This is a benchmark diagnostic, not an RL agent: it uses the exact simulator
transition (through the vectorised :func:`mgems.rl.env.batch_step`) on a SoC
grid and chooses among the same 18 discrete actions as the DQN. Comparing its
cost with the continuous LP lower bound and with the continuous rolling MILP
separates the cost of the coarse action set from the cost of forecasting and
learning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MicrogridConfig
from .rl.actions import N_ACTIONS, action_requests
from .rl.env import batch_step
from .runner import Controller, Observation
from .sim import Action
from .tariff import tariff_price


@dataclass
class DiscreteDpResult:
    policy: np.ndarray  # shape (H, n_soc, 2), action indices
    dp_objective: float  # includes -terminal_value * end SoC
    soc_grid: np.ndarray


def solve_discrete_dp(
    load_kw: np.ndarray,
    pv_kw: np.ndarray,
    prices: np.ndarray,
    config: MicrogridConfig | None = None,
    *,
    soc_start_kwh: float | None = None,
    terminal_value_eur_per_kwh: float = 0.15,
    n_soc: int = 641,
) -> DiscreteDpResult:
    """Backward induction on ``(SoC grid, generator on/off)`` over 18 actions."""
    cfg = config or MicrogridConfig()
    load = np.asarray(load_kw, dtype=float)
    pv = np.asarray(pv_kw, dtype=float)
    price = np.asarray(prices, dtype=float)
    H = len(load)
    if H == 0:
        raise ValueError("empty horizon")
    if len(pv) != H or len(price) != H:
        raise ValueError("load, pv and prices must have equal length")
    soc0 = cfg.soc_start_kwh if soc_start_kwh is None else float(soc_start_kwh)
    soc_grid = np.linspace(cfg.soc_min_kwh, cfg.soc_max_kwh, int(n_soc))
    S = len(soc_grid)
    policy = np.zeros((H, S, 2), dtype=np.uint8)
    action_idx = np.arange(N_ACTIONS, dtype=int)
    soc_base = soc_grid[:, None, None]
    gen_base = np.array([False, True])[None, :, None]

    # Value at the end of the horizon (terminal settlement up to a constant).
    V_next = np.tile((-terminal_value_eur_per_kwh * soc_grid)[:, None], (1, 2))

    for t in range(H - 1, -1, -1):
        b_req, g_req = action_requests(
            action_idx, float(load[t]), float(pv[t]), cfg
        )
        b_arr = np.broadcast_to(b_req.reshape(1, 1, N_ACTIONS), (1, 2, N_ACTIONS))
        g_arr = np.broadcast_to(g_req.reshape(1, 1, N_ACTIONS), (1, 2, N_ACTIONS))
        out = batch_step(
            soc_base,
            gen_base,
            b_arr,
            g_arr,
            float(load[t]),
            float(pv[t]),
            float(price[t]),
            cfg,
        )
        next_soc = out.state_soc_kwh
        next_gen = out.state_gen_on
        v0 = np.interp(next_soc, soc_grid, V_next[:, 0])
        v1 = np.interp(next_soc, soc_grid, V_next[:, 1])
        v_after = np.where(next_gen, v1, v0)
        q = out.cost_total + v_after
        best = np.argmin(q, axis=2)
        policy[t] = best.astype(np.uint8)
        V_next = np.take_along_axis(q, best[:, :, None], axis=2)[:, :, 0]

    start_idx = int(np.argmin(np.abs(soc_grid - soc0)))
    objective = float(V_next[start_idx, 0] + terminal_value_eur_per_kwh * soc0)
    return DiscreteDpResult(policy=policy, dp_objective=objective, soc_grid=soc_grid)


class OracleDiscrete(Controller):
    """Perfect-information DP limited to the 18 DQN actions."""

    name = "oracle_discrete"
    sees_future = True

    def __init__(
        self,
        terminal_value_eur_per_kwh: float = 0.15,
        n_soc: int = 641,
    ) -> None:
        self.terminal_value_eur_per_kwh = float(terminal_value_eur_per_kwh)
        self.n_soc = int(n_soc)
        self._policy: np.ndarray | None = None
        self._soc_grid: np.ndarray | None = None
        self._expected_hours: int | None = None

    def _compute(self, obs: Observation) -> None:
        if obs.full_load is None or obs.full_pv is None:
            raise RuntimeError("OracleDiscrete requires full data")
        if obs.full_timestamps is None:
            raise RuntimeError("OracleDiscrete requires full_timestamps")
        prices = np.array(
            [tariff_price(ts, obs.config) for ts in obs.full_timestamps], dtype=float
        )
        res = solve_discrete_dp(
            obs.full_load,
            obs.full_pv,
            prices,
            obs.config,
            terminal_value_eur_per_kwh=self.terminal_value_eur_per_kwh,
            n_soc=self.n_soc,
        )
        self._policy = res.policy
        self._soc_grid = res.soc_grid
        self._expected_hours = int(obs.total_hours)

    def act(self, obs: Observation) -> Action:
        if self._policy is None:
            self._compute(obs)
        assert self._policy is not None and self._soc_grid is not None
        grid = self._soc_grid
        S = len(grid)
        frac = (float(obs.state.soc_kwh) - grid[0]) / (grid[-1] - grid[0])
        idx = int(np.clip(np.rint(frac * (S - 1)), 0, S - 1))
        gen_idx = 1 if obs.state.gen_on else 0
        action_idx = int(self._policy[obs.t, idx, gen_idx])
        b_req, g_req = action_requests(
            action_idx, float(obs.load_now), float(obs.pv_now), obs.config
        )
        return Action(battery_kw=float(b_req), generator_kw=float(g_req))
