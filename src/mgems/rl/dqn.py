"""Double DQN training in PyTorch CPU (imported only by RL training/tests).

The agent sees the same causal observations as :mod:`mgems.rl.observations`
and acts through the same simulator physics as :func:`mgems.sim.step` via the
vectorised environment. Training uses random 168 h windows from 2017 with
random initial SoC and reward ``-hourly_cost / reward_scale``; the episode
ending is a time-limit truncation and is bootstrapped, never treated as
terminal. Terminal settlement enters only in full-year evaluation.

The improved version supports n-step returns, a larger replay buffer, larger
batches, learning-rate decay, soft (or hard) target updates, an exponential
moving average of online weights for evaluation, and an optional wall-clock
training budget per seed.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import MicrogridConfig
from ..data import YearData
from ..tariff import tariff_series
from .actions import N_ACTIONS, action_requests
from .env import VectorMicrogridEnv
from .numpy_policy import DQNPolicy
from .observations import (
    OBS_DIM,
    NormStats,
    build_observation_table,
    compute_norm_stats,
)


@dataclass
class DQNConfig:
    config_id: str = "c1"
    version: str = "v2"
    hidden: int = 128
    lr: float = 3e-4
    lr_final_frac: float = 0.1
    gamma: float = 0.99
    batch_size: int = 256
    replay_size: int = 300_000
    n_envs: int = 32
    episode_hours: int = 168
    reward_scale: float = 100.0
    reward_baseline_eur_per_hour: float = 0.0
    warmup_transitions: int = 8_000
    total_updates: int = 80_000
    updates_per_vec_step: int = 4
    target_update_mode: str = "soft"  # "soft" or "hard"
    target_tau: float = 0.005
    target_sync_steps: int = 1_000
    ema_decay: float = 0.995
    n_step: int = 4
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_updates: int = 40_000
    checkpoint_updates: tuple[int, ...] = (20_000, 40_000, 60_000, 80_000)
    double_dqn: bool = True
    forecast_mode: str = "intraday"
    max_train_seconds: float = 660.0

    def metadata(self) -> dict:
        d = asdict(self)
        d["checkpoint_updates"] = list(self.checkpoint_updates)
        return d


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 128, n_actions: int = N_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Replay buffer storing n-step returns with a per-transition discount."""

    def __init__(self, capacity: int, obs_dim: int = OBS_DIM):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        # discount already includes gamma^(number of n-step transitions)
        self.discounts = np.zeros(self.capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add_batch(self, obs, actions, rewards, next_obs, discounts) -> None:
        n = len(actions)
        if n == 0:
            return
        idx = (self.pos + np.arange(n)) % self.capacity
        self.obs[idx] = obs
        self.actions[idx] = actions
        self.rewards[idx] = rewards
        self.next_obs[idx] = next_obs
        self.discounts[idx] = discounts
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            self.obs[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_obs[idx],
            self.discounts[idx],
        )


def network_to_policy(
    net: QNetwork,
    norm: NormStats,
    metadata: dict | None = None,
) -> DQNPolicy:
    state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    return DQNPolicy(
        state["net.0.weight"],
        state["net.0.bias"],
        state["net.2.weight"],
        state["net.2.bias"],
        state["net.4.weight"],
        state["net.4.bias"],
        norm,
        metadata=metadata,
    )


def _soft_update(target: QNetwork, online: QNetwork, tau: float) -> None:
    with torch.no_grad():
        for t_param, o_param in zip(target.parameters(), online.parameters()):
            t_param.mul_(1.0 - tau).add_(o_param, alpha=tau)


def save_policy_npz(path, policy: DQNPolicy) -> None:
    meta = policy.metadata
    payload = {
        "w0": policy.w0,
        "b0": policy.b0,
        "w1": policy.w1,
        "b1": policy.b1,
        "w2": policy.w2,
        "b2": policy.b2,
        "norm_stats": policy.norm.as_array(),
        "seed": np.array(int(meta.get("seed", 0))),
        "config_id": np.array(str(meta.get("config_id", ""))),
        "version": np.array(str(meta.get("version", ""))),
        "forecast_mode": np.array(str(meta.get("forecast_mode", "intraday"))),
        "env_steps": np.array(int(meta.get("env_steps", 0))),
        "training_updates": np.array(int(meta.get("training_updates", 0))),
        "gamma": np.array(float(meta.get("gamma", 0.0))),
        "hidden": np.array(int(meta.get("hidden", policy.w0.shape[0]))),
    }
    np.savez_compressed(path, **payload)


def train_dqn(
    seed: int,
    config: DQNConfig,
    data_2017: YearData,
    config_env: MicrogridConfig | None = None,
    norm_stats: NormStats | None = None,
    on_checkpoint=None,
) -> tuple[QNetwork, NormStats, dict]:
    """Train a Double DQN on random 2017 windows and return the final network."""
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    cfg_env = config_env or MicrogridConfig()
    norm = norm_stats or compute_norm_stats(data_2017, cfg_env)
    base_obs = build_observation_table(
        data_2017, cfg_env, norm, forecast_mode=config.forecast_mode
    )
    _, prices = tariff_series(data_2017.timestamps, cfg_env)
    prices = np.asarray(prices, dtype=float)
    env = VectorMicrogridEnv(
        data_2017.load_kw,
        data_2017.pv_kw,
        prices,
        cfg_env,
        batch_size=config.n_envs,
        horizon=config.episode_hours,
        reward_scale=config.reward_scale,
        reward_baseline_eur_per_hour=config.reward_baseline_eur_per_hour,
        seed=int(seed),
    )
    online = QNetwork(OBS_DIM, config.hidden, N_ACTIONS)
    target = QNetwork(OBS_DIM, config.hidden, N_ACTIONS)
    target.load_state_dict(online.state_dict())
    target.eval()
    ema = QNetwork(OBS_DIM, config.hidden, N_ACTIONS)
    ema.load_state_dict(online.state_dict())
    ema.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=config.lr)
    replay = ReplayBuffer(config.replay_size, OBS_DIM)
    rng_np = np.random.default_rng(int(seed) + 10_000)

    checkpoint_set = set(int(x) for x in config.checkpoint_updates)
    if config.updates_per_vec_step <= 0:
        raise ValueError("updates_per_vec_step must be positive")
    if config.n_step < 1:
        raise ValueError("n_step must be at least 1")
    if config.target_update_mode not in ("soft", "hard"):
        raise ValueError("target_update_mode must be 'soft' or 'hard'")
    updates = 0
    vec_steps = 0
    episodes_completed = 0
    episode_returns = np.zeros(config.n_envs, dtype=float)
    last_episode_returns: list[float] = []
    last_loss = float("nan")
    t_start = time.perf_counter()
    config_meta = config.metadata()
    config_meta["seed"] = int(seed)
    config_meta["gamma"] = config.gamma
    config_meta["hidden"] = config.hidden
    config_meta["version"] = config.version
    config_meta["forecast_mode"] = config.forecast_mode
    pending: list[list[tuple]] = [[] for _ in range(config.n_envs)]

    def current_env_steps() -> int:
        return int(vec_steps * config.n_envs)

    def checkpoint_policy(step: int, eval_net: QNetwork) -> None:
        if on_checkpoint is not None:
            meta = dict(config_meta)
            meta["training_updates"] = int(step)
            meta["env_steps"] = current_env_steps()
            policy = network_to_policy(eval_net, norm, metadata=meta)
            on_checkpoint(int(step), policy)

    def lr_at(step: int) -> float:
        frac = min(1.0, step / max(1, config.total_updates))
        return config.lr * (
            1.0 - (1.0 - config.lr_final_frac) * frac
        )

    while updates < config.total_updates:
        elapsed = time.perf_counter() - t_start
        if elapsed >= config.max_train_seconds:
            break
        t_now = env.t
        obs = base_obs[t_now].copy()
        obs[:, 0] = (env.soc_kwh / cfg_env.battery_capacity_kwh).astype(np.float32)
        obs[:, 1] = env.gen_on.astype(np.float32)

        eps = config.eps_start + (config.eps_end - config.eps_start) * min(
            1.0, updates / max(1, config.eps_decay_updates)
        )
        random_mask = rng_np.random(config.n_envs) < eps
        with torch.no_grad():
            q_vals = online(torch.from_numpy(obs)).cpu().numpy()
        greedy_actions = np.argmax(q_vals, axis=1)
        random_actions = rng_np.integers(0, N_ACTIONS, size=config.n_envs)
        actions = np.where(random_mask, random_actions, greedy_actions).astype(int)

        b_req, g_req = action_requests(
            actions, env.load[t_now], env.pv[t_now], cfg_env
        )
        out = env.step(b_req, g_req)
        res = out["result"]
        rewards = out["reward"].astype(np.float32)
        next_t = out["next_t"]
        next_obs = base_obs[next_t].copy()
        next_obs[:, 0] = (
            res.state_soc_kwh / cfg_env.battery_capacity_kwh
        ).astype(np.float32)
        next_obs[:, 1] = res.state_gen_on.astype(np.float32)
        truncated = np.asarray(out["truncated"], dtype=bool)
        vec_steps += 1

        episode_returns += rewards
        if bool(truncated[0]):
            last_episode_returns = episode_returns.tolist()
            episodes_completed += config.n_envs
            episode_returns = np.zeros(config.n_envs, dtype=float)

        emit_obs, emit_act, emit_rew, emit_next, emit_disc = [], [], [], [], []
        for i in range(config.n_envs):
            pending[i].append((obs[i], int(actions[i]), float(rewards[i]), next_obs[i]))
            if truncated[i]:
                # Flush all remaining transitions to the boundary state.
                queue = pending[i]
                L = len(queue)
                boundary_next = queue[-1][3]
                for k in range(L):
                    r_sum = 0.0
                    for j in range(k, L):
                        r_sum += (config.gamma ** (j - k)) * queue[j][2]
                    emit_obs.append(queue[k][0])
                    emit_act.append(queue[k][1])
                    emit_rew.append(r_sum)
                    emit_next.append(boundary_next)
                    emit_disc.append(config.gamma ** (L - k))
                pending[i] = []
            elif len(pending[i]) == config.n_step:
                queue = pending[i]
                r_sum = 0.0
                for j in range(config.n_step):
                    r_sum += (config.gamma ** j) * queue[j][2]
                emit_obs.append(queue[0][0])
                emit_act.append(queue[0][1])
                emit_rew.append(r_sum)
                emit_next.append(queue[-1][3])
                emit_disc.append(config.gamma ** config.n_step)
                del queue[0]
        if emit_obs:
            replay.add_batch(
                np.asarray(emit_obs, dtype=np.float32),
                np.asarray(emit_act, dtype=np.int64),
                np.asarray(emit_rew, dtype=np.float32),
                np.asarray(emit_next, dtype=np.float32),
                np.asarray(emit_disc, dtype=np.float32),
            )

        if bool(truncated[0]):
            env.reset()

        if replay.size >= config.warmup_transitions:
            for _ in range(config.updates_per_vec_step):
                if updates >= config.total_updates:
                    break
                if time.perf_counter() - t_start >= config.max_train_seconds:
                    break
                lr_now = lr_at(updates)
                for group in optimizer.param_groups:
                    group["lr"] = lr_now
                b_obs, b_act, b_rew, b_next, b_disc = replay.sample(
                    config.batch_size, rng_np
                )
                obs_t = torch.from_numpy(b_obs)
                act_t = torch.from_numpy(b_act)
                rew_t = torch.from_numpy(b_rew)
                next_tensor = torch.from_numpy(b_next)
                disc_t = torch.from_numpy(b_disc)
                q = online(obs_t).gather(1, act_t.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    if config.double_dqn:
                        next_actions = online(next_tensor).argmax(dim=1, keepdim=True)
                        next_q = target(next_tensor).gather(1, next_actions).squeeze(1)
                    else:
                        next_q = target(next_tensor).max(dim=1).values
                    y = rew_t + disc_t * next_q
                loss = F.smooth_l1_loss(q, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                last_loss = float(loss.item())
                if config.target_update_mode == "soft":
                    _soft_update(target, online, config.target_tau)
                else:
                    if (updates + 1) % config.target_sync_steps == 0:
                        target.load_state_dict(online.state_dict())
                if config.ema_decay > 0.0:
                    with torch.no_grad():
                        for e_param, o_param in zip(ema.parameters(), online.parameters()):
                            e_param.mul_(config.ema_decay).add_(
                                o_param, alpha=1.0 - config.ema_decay
                            )
                updates += 1
                if updates in checkpoint_set:
                    eval_net = ema if config.ema_decay > 0.0 else online
                    checkpoint_policy(updates, eval_net)

    # Ensure the final state is always offered as a checkpoint candidate.
    if updates not in checkpoint_set and on_checkpoint is not None:
        eval_net = ema if config.ema_decay > 0.0 else online
        checkpoint_policy(updates, eval_net)
    stats = {
        "updates": updates,
        "vec_steps": vec_steps,
        "env_steps": current_env_steps(),
        "episodes_completed": episodes_completed,
        "last_episode_returns": last_episode_returns,
        "last_loss": last_loss,
        "train_seconds": time.perf_counter() - t_start,
        "stopped_by_time_limit": updates < config.total_updates,
    }
    return online, norm, stats
