from __future__ import annotations

from importlib import resources

import numpy as np
import pytest

from mgems.config import MicrogridConfig
from mgems.data import synthetic_year
from mgems.rl.numpy_policy import DQNController, load_policy
from mgems.rl.observations import OBS_DIM, compute_norm_stats
from mgems.runner import simulate

CFG = MicrogridConfig()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_saved_dqn_weights_are_small_and_run_without_torch(seed: int) -> None:
    resource = resources.files("mgems").joinpath("rl", "weights", f"dqn_seed{seed}.npz")
    assert resource.is_file()
    with resource.open("rb") as handle:
        blob = handle.read()
    assert len(blob) < 1_000_000
    policy = load_policy(seed)
    data = synthetic_year(seed=seed, year=2019, hours=72)
    res = simulate(DQNController(policy=policy), data, CFG)
    assert np.isfinite(res.total_cost)
    assert res.max_abs_balance_residual_kw < 1e-6
    # Observation dimension sanity via norm stats
    assert policy.w0.shape[1] == OBS_DIM
    assert compute_norm_stats(synthetic_year(seed=0, hours=48), CFG).load_std > 0
