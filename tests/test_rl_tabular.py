from __future__ import annotations

import numpy as np
import pytest

from mgems.config import MicrogridConfig
from mgems.rl.tabular import ToyMDP

CFG = MicrogridConfig()


def test_tabular_q_learning_matches_dynamic_programming_on_toy_microgrid() -> None:
    mdp = ToyMDP(CFG)
    dp_cost, q_star = mdp.dp_optimal()
    assert dp_cost > 0.0
    # DP greedy policy reproduces the DP optimal cost.
    assert mdp.greedy_cost(q_star) == pytest.approx(dp_cost, abs=1e-9)

    q_learned = mdp.q_learning(episodes=15_000, alpha=0.2, seed=0)
    assert mdp.greedy_cost(q_learned) == pytest.approx(dp_cost, abs=1e-6)
    # Deterministic toy transitions let tabular Q-learning converge to Q*.
    assert np.max(np.abs(q_learned - q_star)) < 0.5
    assert np.mean(np.abs(q_learned - q_star)) < 0.05
