"""Pure-NumPy DQN inference and the simulator-Controller wrapper."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np

from ..runner import Controller, Observation
from ..sim import Action
from .actions import action_requests
from .observations import NormStats, build_observation

DEFAULT_WEIGHTS_DIR = ("rl", "weights")


class DQNPolicy:
    """Two-hidden-layer ReLU MLP stored as NumPy arrays."""

    def __init__(
        self,
        w0: np.ndarray,
        b0: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        norm: NormStats,
        metadata: dict | None = None,
    ) -> None:
        self.w0 = np.asarray(w0, dtype=np.float32)
        self.b0 = np.asarray(b0, dtype=np.float32)
        self.w1 = np.asarray(w1, dtype=np.float32)
        self.b1 = np.asarray(b1, dtype=np.float32)
        self.w2 = np.asarray(w2, dtype=np.float32)
        self.b2 = np.asarray(b2, dtype=np.float32)
        self.norm = norm
        self.metadata = metadata or {}

    def q_values(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        h = np.maximum(0.0, x @ self.w0.T + self.b0)
        h = np.maximum(0.0, h @ self.w1.T + self.b1)
        return h @ self.w2.T + self.b2

    def act(self, x: np.ndarray) -> int:
        q = self.q_values(x)
        return int(np.argmax(q[0]))

    @classmethod
    def from_npz(cls, path) -> "DQNPolicy":
        with np.load(path, allow_pickle=False) as data:
            meta = _read_metadata(data)
            norm = NormStats.from_array(data["norm_stats"])
            return cls(
                data["w0"],
                data["b0"],
                data["w1"],
                data["b1"],
                data["w2"],
                data["b2"],
                norm,
                metadata=meta,
            )


def package_weights_path(seed: int) -> object:
    name = f"dqn_seed{seed}.npz"
    resource = resources.files("mgems").joinpath(*DEFAULT_WEIGHTS_DIR, name)
    if not resource.is_file():
        raise FileNotFoundError(
            f"DQN weights not found in package data: {name}. "
            "Run tools/train_rl.py to create them."
        )
    return resource


def load_policy(source: int | str | Path) -> DQNPolicy:
    if isinstance(source, int):
        resource = package_weights_path(source)
        # importlib.resources Traversable supports np.load via an open binary handle.
        with resource.open("rb") as handle:
            return _policy_from_file_like(handle)
    path = Path(source)
    return DQNPolicy.from_npz(path)


def _read_metadata(data) -> dict:
    meta = {}
    for key in ("seed", "config_id", "env_steps", "hidden", "gamma", "forecast_mode"):
        if key in data:
            val = data[key]
            meta[key] = val.item() if np.ndim(val) == 0 else val
    # Legacy first-version weights have no forecast_mode field and were
    # trained on the base causal forecast.
    meta.setdefault("forecast_mode", "base")
    return meta


def _policy_from_file_like(handle) -> DQNPolicy:
    with np.load(handle, allow_pickle=False) as data:
        meta = _read_metadata(data)
        norm = NormStats.from_array(data["norm_stats"])
        return DQNPolicy(
            data["w0"],
            data["b0"],
            data["w1"],
            data["b1"],
            data["w2"],
            data["b2"],
            norm,
            metadata=meta,
        )


class DQNController(Controller):
    """Simulator controller using pure-NumPy inference from saved weights."""

    name = "dqn"
    sees_future = False

    def __init__(self, policy: DQNPolicy | None = None, seed: int = 0) -> None:
        self.policy = policy if policy is not None else load_policy(seed)

    def act(self, obs: Observation) -> Action:
        mode = str(self.policy.metadata.get("forecast_mode", "intraday"))
        x = build_observation(obs, self.policy.norm, obs.config, forecast_mode=mode)
        action_idx = self.policy.act(x)
        battery_kw, generator_kw = action_requests(
            action_idx, obs.load_now, obs.pv_now, obs.config
        )
        return Action(battery_kw=float(battery_kw), generator_kw=float(generator_kw))
