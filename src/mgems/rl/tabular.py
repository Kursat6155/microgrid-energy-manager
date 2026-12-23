"""Tabular Q-learning teaching example on a tiny deterministic microgrid MDP.

The toy problem is a short deterministic day on a small discrete SoC grid
(5 SoC levels x 2 generator states x H hours). The transition function calls
the real :func:`mgems.sim.step` simulator and snaps the resulting SoC to the
nearest grid level, so the DP and tabular Q-learning see exactly the same
finite MDP.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import MicrogridConfig
from ..sim import Action, State, step

SOC_GRID_KWH = np.array([200.0, 600.0, 1000.0, 1400.0, 1800.0])
TOY_LOAD_KW = np.array([600.0, 700.0, 500.0, 800.0, 400.0, 300.0])
TOY_PV_KW = np.array([0.0, 100.0, 400.0, 300.0, 0.0, 0.0])
TOY_PRICES = np.array([0.28, 0.28, 0.22, 0.15, 0.15, 0.28])
TOY_ACTIONS = [
    Action(battery_kw=-250.0, generator_kw=0.0),
    Action(battery_kw=0.0, generator_kw=0.0),
    Action(battery_kw=250.0, generator_kw=0.0),
    Action(battery_kw=-250.0, generator_kw=200.0),
    Action(battery_kw=0.0, generator_kw=200.0),
    Action(battery_kw=250.0, generator_kw=200.0),
]
N_SOC = len(SOC_GRID_KWH)
N_GEN = 2
N_ACTIONS = len(TOY_ACTIONS)


@dataclass
class ToyMDP:
    config: MicrogridConfig

    def __post_init__(self) -> None:
        self.H = len(TOY_LOAD_KW)
        # trans[hour, soc_idx, gen_on, action] = (next_soc_idx, next_gen_on, cost)
        self.next_soc = np.zeros((self.H, N_SOC, N_GEN, N_ACTIONS), dtype=int)
        self.next_gen = np.zeros((self.H, N_SOC, N_GEN, N_ACTIONS), dtype=int)
        self.cost = np.zeros((self.H, N_SOC, N_GEN, N_ACTIONS), dtype=float)
        for h in range(self.H):
            for si, soc in enumerate(SOC_GRID_KWH):
                for gi in range(N_GEN):
                    for ai, action in enumerate(TOY_ACTIONS):
                        res = step(
                            State(float(soc), bool(gi)),
                            action,
                            load_kw=float(TOY_LOAD_KW[h]),
                            pv_available_kw=float(TOY_PV_KW[h]),
                            price_eur_per_kwh=float(TOY_PRICES[h]),
                            config=self.config,
                        )
                        self.next_soc[h, si, gi, ai] = int(
                            np.argmin(np.abs(SOC_GRID_KWH - res.state.soc_kwh))
                        )
                        self.next_gen[h, si, gi, ai] = int(res.state.gen_on)
                        self.cost[h, si, gi, ai] = float(res.cost_total)

    def dp_optimal(self) -> tuple[float, np.ndarray]:
        """Backward-induction optimal cost and reward-valued Q table.

        The returned Q values use the RL sign convention (reward = -cost).
        """
        Q = np.zeros((self.H, N_SOC, N_GEN, N_ACTIONS))
        V_next = np.zeros((N_SOC, N_GEN))
        for h in range(self.H - 1, -1, -1):
            for si in range(N_SOC):
                for gi in range(N_GEN):
                    for ai in range(N_ACTIONS):
                        ns = self.next_soc[h, si, gi, ai]
                        ng = self.next_gen[h, si, gi, ai]
                        Q[h, si, gi, ai] = -self.cost[h, si, gi, ai] + V_next[ns, ng]
            V_next = np.max(Q[h], axis=2)
        start_soc_idx = int(np.argmin(np.abs(SOC_GRID_KWH - 1000.0)))
        return float(-V_next[start_soc_idx, 0]), Q

    def greedy_cost(self, Q: np.ndarray, start_soc_idx: int = 2, start_gen: int = 0) -> float:
        total = 0.0
        si, gi = start_soc_idx, start_gen
        for h in range(self.H):
            ai = int(np.argmax(Q[h, si, gi]))
            total += self.cost[h, si, gi, ai]
            si = int(self.next_soc[h, si, gi, ai])
            gi = int(self.next_gen[h, si, gi, ai])
        return float(total)

    def q_learning(
        self,
        episodes: int = 4000,
        alpha: float = 0.2,
        gamma: float = 1.0,
        seed: int = 0,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
    ) -> np.ndarray:
        """Tabular Q-learning with deterministic transitions and exploration."""
        rng = np.random.default_rng(seed)
        Q = np.zeros((self.H, N_SOC, N_GEN, N_ACTIONS))
        for ep in range(episodes):
            eps = eps_start + (eps_end - eps_start) * ep / max(1, episodes - 1)
            # Random starting state ensures every state/action pair is visited.
            si = int(rng.integers(0, N_SOC))
            gi = int(rng.integers(0, N_GEN))
            for h in range(self.H):
                if rng.random() < eps:
                    ai = int(rng.integers(0, N_ACTIONS))
                else:
                    ai = int(np.argmax(Q[h, si, gi]))
                r = -self.cost[h, si, gi, ai]
                ns = int(self.next_soc[h, si, gi, ai])
                ng = int(self.next_gen[h, si, gi, ai])
                if h + 1 < self.H:
                    target = r + gamma * float(np.max(Q[h + 1, ns, ng]))
                else:
                    target = r
                Q[h, si, gi, ai] += alpha * (target - Q[h, si, gi, ai])
                si, gi = ns, ng
        return Q
