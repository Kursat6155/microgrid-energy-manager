#!/usr/bin/env python3
"""Train and validate the Double DQN controller (PyTorch CPU, 1 thread/worker).

Protocol
--------
* Training data: 2017 only (random 168 h windows, random initial SoC).
* Hyperparameters and checkpoints are selected ONLY by full-year 2018 cost.
* Every configuration/checkpoint evaluated is logged to
  ``results/rl_validation_2018.csv`` (first-version rows are kept and marked
  ``version=v1`` with corrected ``env_steps``; new runs are ``version=v2``).
* Final frozen weights for seeds 0..4 are written to
  ``src/mgems/rl/weights/dqn_seed<k>.npz`` as pure-NumPy inference data.
* 2019 is never touched by this script.

Usage:
  nohup python tools/train_rl.py --phase search > .../rl_search.log 2>&1 &
  nohup python tools/train_rl.py --phase final > .../rl_final.log 2>&1 &
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from mgems.config import MicrogridConfig  # noqa: E402
from mgems.data import real_year  # noqa: E402
from mgems.rl.dqn import DQNConfig, save_policy_npz, train_dqn  # noqa: E402
from mgems.rl.numpy_policy import DQNController, DQNPolicy  # noqa: E402
from mgems.rl.observations import compute_norm_stats  # noqa: E402
from mgems.runner import simulate  # noqa: E402

VALIDATION_CSV = ROOT / "results" / "rl_validation_2018.csv"
SELECTION_JSON = ROOT / "results" / "rl_selection.json"
WEIGHTS_DIR = ROOT / "src" / "mgems" / "rl" / "weights"

CSV_COLUMNS = [
    "version",
    "phase",
    "config_id",
    "seed",
    "checkpoint_step",
    "env_steps",
    "hidden",
    "lr",
    "lr_final_frac",
    "gamma",
    "batch_size",
    "replay_size",
    "n_step",
    "updates_per_vec_step",
    "target_update_mode",
    "target_sync_steps",
    "target_tau",
    "ema_decay",
    "eps_decay_updates",
    "n_envs",
    "episode_hours",
    "reward_scale",
    "reward_baseline_eur_per_hour",
    "total_updates",
    "forecast_mode",
    "validation_2018_cost_eur",
    "train_seconds",
    "selected",
]

INT_FIELDS = {
    "seed",
    "checkpoint_step",
    "env_steps",
    "hidden",
    "batch_size",
    "replay_size",
    "n_step",
    "updates_per_vec_step",
    "target_sync_steps",
    "eps_decay_updates",
    "n_envs",
    "episode_hours",
    "total_updates",
}
FLOAT_FIELDS = {
    "lr",
    "lr_final_frac",
    "gamma",
    "target_tau",
    "ema_decay",
    "reward_scale",
    "reward_baseline_eur_per_hour",
    "validation_2018_cost_eur",
    "train_seconds",
}
STR_FIELDS = {
    "version",
    "phase",
    "config_id",
    "target_update_mode",
    "forecast_mode",
}

_WORKER = {}


def _configs() -> dict[str, DQNConfig]:
    return {
        "v2a": DQNConfig(
            config_id="v2a",
            hidden=64,
            lr=1e-4,
            lr_final_frac=0.1,
            gamma=0.99,
            batch_size=512,
            replay_size=150_000,
            n_step=3,
            target_update_mode="hard",
            target_sync_steps=2000,
            ema_decay=0.995,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_updates=8000,
            reward_baseline_eur_per_hour=70.0,
            total_updates=80_000,
            checkpoint_updates=(10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000),
            forecast_mode="intraday",
        ),
        "v2b": DQNConfig(
            config_id="v2b",
            hidden=128,
            lr=1e-4,
            lr_final_frac=0.1,
            gamma=0.99,
            batch_size=512,
            replay_size=150_000,
            n_step=3,
            target_update_mode="hard",
            target_sync_steps=2000,
            ema_decay=0.995,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_updates=8000,
            reward_baseline_eur_per_hour=70.0,
            total_updates=80_000,
            checkpoint_updates=(10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000),
            forecast_mode="intraday",
        ),
        "v2c": DQNConfig(
            config_id="v2c",
            hidden=128,
            lr=1e-4,
            lr_final_frac=0.1,
            gamma=0.99,
            batch_size=512,
            replay_size=120_000,
            n_step=3,
            target_update_mode="hard",
            target_sync_steps=2000,
            ema_decay=0.995,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_updates=8000,
            reward_baseline_eur_per_hour=70.0,
            total_updates=80_000,
            checkpoint_updates=(10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000),
            forecast_mode="intraday",
        ),
        "v2d": DQNConfig(
            config_id="v2d",
            hidden=128,
            lr=1e-4,
            lr_final_frac=0.1,
            gamma=0.97,
            batch_size=512,
            replay_size=150_000,
            n_step=3,
            target_update_mode="hard",
            target_sync_steps=2000,
            ema_decay=0.995,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_updates=8000,
            reward_baseline_eur_per_hour=70.0,
            total_updates=80_000,
            checkpoint_updates=(10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000),
            forecast_mode="intraday",
        ),
        "v2e": DQNConfig(
            config_id="v2e",
            hidden=128,
            lr=1e-4,
            lr_final_frac=0.1,
            gamma=0.99,
            batch_size=256,
            replay_size=150_000,
            n_step=3,
            target_update_mode="hard",
            target_sync_steps=2000,
            ema_decay=0.995,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_updates=8000,
            reward_baseline_eur_per_hour=70.0,
            total_updates=80_000,
            checkpoint_updates=(10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000),
            forecast_mode="intraday",
        ),
        "v2f": DQNConfig(
            config_id="v2f",
            hidden=128,
            lr=2e-4,
            lr_final_frac=0.1,
            gamma=0.99,
            batch_size=512,
            replay_size=150_000,
            n_step=3,
            target_update_mode="hard",
            target_sync_steps=2000,
            ema_decay=0.995,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_updates=8000,
            reward_baseline_eur_per_hour=70.0,
            total_updates=80_000,
            checkpoint_updates=(10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000),
            forecast_mode="intraday",
        ),
        "v2g": DQNConfig(
            config_id="v2g",
            hidden=128,
            lr=1e-4,
            lr_final_frac=0.1,
            gamma=0.99,
            batch_size=512,
            replay_size=150_000,
            n_step=4,
            target_update_mode="hard",
            target_sync_steps=2000,
            ema_decay=0.995,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_updates=8000,
            reward_baseline_eur_per_hour=70.0,
            total_updates=80_000,
            checkpoint_updates=(10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000),
            forecast_mode="intraday",
        ),
        "v2h": DQNConfig(
            config_id="v2h",
            hidden=128,
            lr=1e-4,
            lr_final_frac=0.05,
            gamma=0.99,
            batch_size=512,
            replay_size=200_000,
            n_step=3,
            target_update_mode="hard",
            target_sync_steps=1000,
            ema_decay=0.999,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_updates=8000,
            reward_baseline_eur_per_hour=70.0,
            total_updates=80_000,
            checkpoint_updates=(10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000),
            forecast_mode="intraday",
        ),
    }

def _init_worker() -> None:
    cfg = MicrogridConfig()
    d2017 = real_year(2017, cfg)
    d2018 = real_year(2018, cfg)
    norm = compute_norm_stats(d2017, cfg)
    _WORKER["cfg"] = cfg
    _WORKER["data_2017"] = d2017
    _WORKER["data_2018"] = d2018
    _WORKER["norm"] = norm


def _run_job(args: tuple[str, str, int]):
    phase, config_id, seed = args
    cfg = _WORKER["cfg"]
    data_2017 = _WORKER["data_2017"]
    data_2018 = _WORKER["data_2018"]
    norm = _WORKER["norm"]
    dqn_cfg = _configs()[config_id]
    rows: list[dict] = []
    best = {"cost": float("inf"), "step": None, "policy": None}
    t0 = time.perf_counter()

    def on_checkpoint(step: int, policy: DQNPolicy) -> None:
        res = simulate(DQNController(policy=policy), data_2018, cfg)
        cost = float(res.total_cost)
        elapsed = time.perf_counter() - t0
        row = {
            "version": dqn_cfg.version,
            "phase": phase,
            "config_id": config_id,
            "seed": int(seed),
            "checkpoint_step": int(step),
            "env_steps": int(policy.metadata.get("env_steps", 0)),
            "hidden": dqn_cfg.hidden,
            "lr": dqn_cfg.lr,
            "lr_final_frac": dqn_cfg.lr_final_frac,
            "gamma": dqn_cfg.gamma,
            "batch_size": dqn_cfg.batch_size,
            "replay_size": dqn_cfg.replay_size,
            "n_step": dqn_cfg.n_step,
            "updates_per_vec_step": dqn_cfg.updates_per_vec_step,
            "target_update_mode": dqn_cfg.target_update_mode,
            "target_sync_steps": dqn_cfg.target_sync_steps,
            "target_tau": dqn_cfg.target_tau,
            "ema_decay": dqn_cfg.ema_decay,
            "eps_decay_updates": dqn_cfg.eps_decay_updates,
            "n_envs": dqn_cfg.n_envs,
            "episode_hours": dqn_cfg.episode_hours,
            "reward_scale": dqn_cfg.reward_scale,
            "reward_baseline_eur_per_hour": dqn_cfg.reward_baseline_eur_per_hour,
            "total_updates": dqn_cfg.total_updates,
            "forecast_mode": dqn_cfg.forecast_mode,
            "validation_2018_cost_eur": cost,
            "train_seconds": elapsed,
            "selected": False,
        }
        rows.append(row)
        print(
            f"[{phase} {config_id} seed {seed}] step {step} "
            f"env_steps {row['env_steps']}: 2018 cost {cost:.2f} EUR "
            f"({elapsed:.1f} s)",
            flush=True,
        )
        if cost < best["cost"]:
            best.update(cost=cost, step=int(step), policy=policy)

    net, _norm, stats = train_dqn(
        seed=int(seed),
        config=dqn_cfg,
        data_2017=data_2017,
        config_env=cfg,
        norm_stats=norm,
        on_checkpoint=on_checkpoint,
    )
    for row in rows:
        if row["checkpoint_step"] == best["step"]:
            row["selected"] = True
    total_elapsed = time.perf_counter() - t0
    print(
        f"[{phase} {config_id} seed {seed}] done: updates={stats['updates']} "
        f"env_steps={stats['env_steps']} best_step={best['step']} "
        f"best_2018={best['cost']:.2f} EUR wall={total_elapsed:.1f} s "
        f"time_limited={stats['stopped_by_time_limit']}",
        flush=True,
    )
    return phase, config_id, int(seed), rows, best["policy"], best["step"], best["cost"]


def _migrate_v1_env_steps(updates: int, n_envs: int = 32, updates_per_vec_step: int = 4) -> int:
    """True environment steps of the first-version training loop.

    That loop advanced the vectorised env once per while iteration and applied
    ``updates_per_vec_step`` gradient updates per iteration after 4000 stored
    transitions (32 environments), so updates = 4 * (vec_steps - 124).
    """
    warmup_vec_steps = math.ceil(4000 / n_envs)
    vec_steps = (warmup_vec_steps - 1) + math.ceil(updates / updates_per_vec_step)
    return int(vec_steps * n_envs)


def _normalise_row(row: dict) -> dict:
    version = str(row.get("version") or "v1")
    out = {
        "version": version,
        "phase": str(row.get("phase")),
        "config_id": str(row.get("config_id")),
        "target_update_mode": str(row.get("target_update_mode") or "hard"),
        "forecast_mode": str(row.get("forecast_mode") or "base"),
    }
    for key in INT_FIELDS:
        if key in row and row.get(key) not in (None, ""):
            out[key] = int(float(row[key]))
    for key in FLOAT_FIELDS:
        if key in row and row.get(key) not in (None, ""):
            out[key] = float(row[key])
    out.setdefault("lr_final_frac", 1.0)
    out.setdefault("replay_size", 100_000)
    out.setdefault("n_step", 1)
    out.setdefault("updates_per_vec_step", 4)
    out.setdefault("target_tau", 0.0)
    out.setdefault("ema_decay", 1.0)
    out.setdefault("forecast_mode", "base")
    out.setdefault("reward_baseline_eur_per_hour", 0.0)
    if version == "v1":
        out["target_update_mode"] = "hard"
        out["forecast_mode"] = "base"
        out["env_steps"] = _migrate_v1_env_steps(
            int(out.get("checkpoint_step", 0)),
            int(out.get("n_envs", 32)),
            int(out.get("updates_per_vec_step", 4)),
        )
    sel = row.get("selected", False)
    if isinstance(sel, str):
        sel = sel.strip().lower() == "true"
    out["selected"] = bool(sel)
    return out


def _merge_rows(existing: list[dict], new_rows: list[dict]) -> list[dict]:
    merged: dict[tuple, dict] = {}
    for row in existing + new_rows:
        row = _normalise_row(row)
        key = (
            row.get("version"),
            row.get("phase"),
            row.get("config_id"),
            int(row.get("seed", -1)),
            int(row.get("checkpoint_step", -1)),
        )
        merged[key] = row
    best_by_group: dict[tuple, tuple[float, tuple]] = {}
    for key, row in merged.items():
        group = (
            row.get("version"),
            row.get("phase"),
            row.get("config_id"),
            int(row.get("seed", -1)),
        )
        cost = float(row.get("validation_2018_cost_eur", "nan"))
        if group not in best_by_group or cost < best_by_group[group][0]:
            best_by_group[group] = (cost, key)
    for key, row in merged.items():
        group = (
            row.get("version"),
            row.get("phase"),
            row.get("config_id"),
            int(row.get("seed", -1)),
        )
        row["selected"] = key == best_by_group[group][1]
    return sorted(
        merged.values(),
        key=lambda r: (
            str(r.get("version")),
            str(r.get("phase")),
            str(r.get("config_id")),
            int(r.get("seed", -1)),
            int(r.get("checkpoint_step", -1)),
        ),
    )


def _read_existing_rows() -> list[dict]:
    if not VALIDATION_CSV.exists():
        return []
    with VALIDATION_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [_normalise_row(row) for row in rows]


def _write_rows(rows: list[dict]) -> None:
    VALIDATION_CSV.parent.mkdir(parents=True, exist_ok=True)
    with VALIDATION_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in CSV_COLUMNS})


def _best_search_config(rows: list[dict], version: str = "v2") -> str:
    search_rows = [
        r
        for r in rows
        if r.get("phase") == "search"
        and r.get("version") == version
        and r.get("config_id") in _configs()
    ]
    if not search_rows:
        raise RuntimeError("no v2 search rows found; run --phase search first")
    best = min(search_rows, key=lambda r: float(r["validation_2018_cost_eur"]))
    return str(best["config_id"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phase", choices=["search", "final"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--config-id", default=None)
    parser.add_argument(
        "--search-configs",
        default=None,
        help="comma-separated v2 config ids to run in --phase search (default: all)",
    )
    parser.add_argument("--seed", type=int, default=None, help="override search seed")
    args = parser.parse_args(argv)
    workers = max(1, min(4, args.workers))
    configs = _configs()

    if args.phase == "search":
        chosen = (
            [c.strip() for c in args.search_configs.split(",") if c.strip()]
            if args.search_configs
            else list(configs.keys())
        )
        search_seed = 99 if args.seed is None else int(args.seed)
        jobs = [("search", cid, search_seed) for cid in chosen]
    else:
        existing = _read_existing_rows()
        cid = args.config_id or _best_search_config(existing)
        if cid not in configs:
            raise ValueError(f"unknown config id {cid}")
        jobs = [("final", cid, seed) for seed in range(5)]
        print(f"Using frozen config {cid} from 2018 search", flush=True)

    t_start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker
    ) as pool:
        results = list(pool.map(_run_job, jobs))

    new_rows = []
    selection_info = {"phase": args.phase, "jobs": []}
    for phase, cid, seed, rows, policy, best_step, best_cost in results:
        new_rows.extend(rows)
        selection_info["jobs"].append(
            {
                "config_id": cid,
                "seed": seed,
                "best_checkpoint_step": best_step,
                "validation_2018_cost_eur": best_cost,
            }
        )
        if phase == "final" and policy is not None:
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            out = WEIGHTS_DIR / f"dqn_seed{seed}.npz"
            save_policy_npz(out, policy)
            size = out.stat().st_size
            print(f"saved {out.relative_to(ROOT)} ({size} bytes)", flush=True)
            if size >= 1_000_000:
                raise RuntimeError(f"weights file too large: {size} bytes")

    existing = _read_existing_rows()
    merged = _merge_rows(existing, new_rows)
    _write_rows(merged)
    print(f"wrote {VALIDATION_CSV.relative_to(ROOT)} ({len(merged)} rows)")

    if args.phase == "final":
        cid = jobs[0][1]
        final_rows = [
            r
            for r in merged
            if r.get("version") == "v2"
            and r["phase"] == "final"
            and r["config_id"] == cid
        ]
        selected_rows = [r for r in final_rows if r["selected"]]
        summary = {
            "version": "v2",
            "selected_config_id": cid,
            "selection_metric": "full-year 2018 total cost (EUR)",
            "validation_rows_csv": "results/rl_validation_2018.csv",
            "seeds": {
                int(r["seed"]): {
                    "checkpoint_step": int(r["checkpoint_step"]),
                    "training_updates": int(r["checkpoint_step"]),
                    "env_steps": int(r["env_steps"]),
                    "validation_2018_cost_eur": float(r["validation_2018_cost_eur"]),
                    "train_seconds": float(r["train_seconds"]),
                    "weights_file": f"src/mgems/rl/weights/dqn_seed{int(r['seed'])}.npz",
                }
                for r in selected_rows
            },
            "mean_validation_2018_cost_eur": float(
                np.mean([float(r["validation_2018_cost_eur"]) for r in selected_rows])
            ),
        }
        SELECTION_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {SELECTION_JSON.relative_to(ROOT)}")
    else:
        best = _best_search_config(merged)
        best_row = min(
            [
                r
                for r in merged
                if r["version"] == "v2"
                and r["phase"] == "search"
                and r["config_id"] == best
            ],
            key=lambda r: float(r["validation_2018_cost_eur"]),
        )
        print(
            f"Best v2 search config: {best} (step {best_row['checkpoint_step']}) "
            f"2018 cost {best_row['validation_2018_cost_eur']:.2f} EUR"
        )
    print(f"total wall time: {time.perf_counter() - t_start:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
