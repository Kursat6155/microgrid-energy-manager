from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mgems.config import MicrogridConfig  # noqa: E402
from mgems.data import synthetic_year  # noqa: E402
from mgems.rl.dqn import (  # noqa: E402
    DQNConfig,
    QNetwork,
    network_to_policy,
    save_policy_npz,
    train_dqn,
)
from mgems.rl.numpy_policy import DQNController, DQNPolicy, load_policy  # noqa: E402
from mgems.rl.observations import OBS_DIM, compute_norm_stats  # noqa: E402
from mgems.runner import simulate  # noqa: E402

CFG = MicrogridConfig()


def test_numpy_policy_matches_torch_forward() -> None:
    torch.manual_seed(0)
    net = QNetwork(OBS_DIM, 32, 18)
    norm = compute_norm_stats(synthetic_year(seed=0, hours=200), CFG)
    policy = network_to_policy(net, norm)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, OBS_DIM)).astype(np.float32)
    with torch.no_grad():
        expected = net(torch.from_numpy(x)).numpy()
    got = policy.q_values(x)
    assert np.max(np.abs(got - expected)) < 1e-5
    assert policy.act(x[0]) == int(np.argmax(expected[0]))


def test_short_smoke_training_and_numpy_inference(tmp_path) -> None:
    data_2017 = synthetic_year(seed=5, year=2017, hours=400)
    norm = compute_norm_stats(data_2017, CFG)
    config = DQNConfig(
        config_id="smoke",
        hidden=16,
        total_updates=24,
        warmup_transitions=64,
        updates_per_vec_step=4,
        n_envs=8,
        target_sync_steps=8,
        eps_decay_updates=10,
        checkpoint_updates=(24,),
        replay_size=1000,
    )
    seen = []
    net, fitted_norm, stats = train_dqn(
        seed=0,
        config=config,
        data_2017=data_2017,
        config_env=CFG,
        norm_stats=norm,
        on_checkpoint=lambda step, policy: seen.append((step, policy)),
    )
    assert stats["updates"] == 24
    assert stats["env_steps"] == stats["vec_steps"] * config.n_envs
    assert len(seen) == 1
    step, policy = seen[0]
    assert step == 24
    assert policy.metadata["env_steps"] == stats["env_steps"]
    assert isinstance(policy, DQNPolicy)
    assert all(np.all(np.isfinite(arr)) for arr in (policy.w0, policy.b0, policy.w2, policy.b2))

    path = tmp_path / "smoke.npz"
    save_policy_npz(path, policy)
    assert path.stat().st_size < 1_000_000
    loaded = load_policy(str(path))
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, OBS_DIM)).astype(np.float32)
    assert np.allclose(loaded.q_values(x), policy.q_values(x), atol=1e-6)

    # Run the NumPy controller on a short synthetic slice through the simulator.
    slice_data = synthetic_year(seed=7, year=2019, hours=48)
    res = simulate(DQNController(policy=loaded), slice_data, CFG)
    assert np.isfinite(res.total_cost)
    assert res.max_abs_balance_residual_kw < 1e-6
