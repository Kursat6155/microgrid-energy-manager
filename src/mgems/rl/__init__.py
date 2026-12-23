"""Reinforcement-learning utilities (NumPy-only import surface).

Importing :mod:`mgems.rl` does not import PyTorch. The Double DQN training
code lives in :mod:`mgems.rl.dqn` and imports ``torch`` lazily; policy
inference uses pure NumPy (:mod:`mgems.rl.numpy_policy`).
"""

from .actions import ACTION_TABLE, N_ACTIONS, action_requests, follow_net_load_kw
from .env import BatchStepResult, VectorMicrogridEnv, batch_step
from .observations import OBS_DIM, build_observation, build_observation_table, compute_norm_stats

__all__ = [
    "ACTION_TABLE",
    "N_ACTIONS",
    "OBS_DIM",
    "BatchStepResult",
    "VectorMicrogridEnv",
    "action_requests",
    "batch_step",
    "build_observation",
    "build_observation_table",
    "compute_norm_stats",
    "follow_net_load_kw",
]
