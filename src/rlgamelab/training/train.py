"""
Train an RL agent from a YAML config.

Usage:
  python -m rlgamelab.training.train --config configs/ppo_snake.yaml
  python -m rlgamelab.training.train --config configs/ppo_maze_quick.yaml --n-envs 4

RL concept — vectorized envs:
  Several game copies run in parallel so PPO collects more experience per update.
  Faster wall-clock training; same algorithm.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from rlgamelab.envs import register_envs
from rlgamelab.training.callbacks import EvalMetricsBridge
from rlgamelab.training.tracking import Tracker
from rlgamelab.utils.config import deep_merge, load_yaml, save_yaml
from rlgamelab.utils.device import DeviceChoice, resolve_device
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def make_env_fn(
    env_id: str,
    env_kwargs: dict[str, Any],
    seed: int,
    rank: int,
) -> Callable[[], gym.Env]:
    def _thunk() -> gym.Env:
        register_envs()
        env = gym.make(env_id, **env_kwargs)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    return _thunk


def build_vec_env(
    env_id: str,
    env_kwargs: dict[str, Any],
    seed: int,
    n_envs: int,
    kind: str,
) -> VecEnv:
    fns = [make_env_fn(env_id, env_kwargs, seed, i) for i in range(n_envs)]
    if kind == "subproc" and n_envs > 1:
        return SubprocVecEnv(fns)
    return DummyVecEnv(fns)


def train(cfg: dict[str, Any], overrides: dict[str, Any]) -> Path:
    merged = deep_merge(cfg, {k: v for k, v in overrides.items() if v is not None})
    env_cfg = merged.get("env", {}) if isinstance(merged.get("env"), dict) else {}
    ppo_cfg = merged.get("ppo", {}) if isinstance(merged.get("ppo"), dict) else {}
    log_cfg = merged.get("logging", {}) if isinstance(merged.get("logging"), dict) else {}
    track_cfg = merged.get("tracking", {}) if isinstance(merged.get("tracking"), dict) else {}

    seed = int(merged.get("seed", 42))
    device_pref: DeviceChoice = merged.get("device", "auto")  # type: ignore[assignment]
    device = resolve_device(device_pref)

    env_id = str(env_cfg.get("id", "Snake-v0"))
    # Pass only kwargs the env accepts (filter common keys)
    env_kwargs: dict[str, Any] = {}
    for key in ("grid_size", "max_steps", "size"):
        if key in env_cfg:
            env_kwargs[key] = env_cfg[key]

    total_timesteps = int(merged.get("total_timesteps", 100_000))
    experiment = str(merged.get("experiment_name", "ppo_run"))
    n_envs = int(merged.get("n_envs", 1))
    vec_kind = str(merged.get("vec_env", "dummy")).lower()

    models_dir = Path("models") / experiment
    tb_dir = Path(log_cfg.get("tensorboard_log", "logs/tb")) / experiment
    models_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    saved_cfg = {**merged, "resolved_device": device}
    save_yaml(saved_cfg, models_dir / "config_resolved.yaml")

    tracker = Tracker(
        enabled=bool(track_cfg.get("mlflow", False)),
        experiment_name=experiment,
        tracking_uri=track_cfg.get("mlflow_uri"),
    )
    tracker.log_params(
        {
            "env_id": env_id,
            "seed": seed,
            "device": device,
            "total_timesteps": total_timesteps,
            "n_envs": n_envs,
            "algorithm": merged.get("algorithm", "PPO"),
        }
    )

    train_env = build_vec_env(env_id, env_kwargs, seed, n_envs, vec_kind)
    eval_env = build_vec_env(env_id, env_kwargs, seed + 10_000, 1, "dummy")

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
        n_steps=int(ppo_cfg.get("n_steps", 2048)),
        batch_size=int(ppo_cfg.get("batch_size", 64)),
        gamma=float(ppo_cfg.get("gamma", 0.99)),
        verbose=1,
        seed=seed,
        device=device,
        tensorboard_log=str(tb_dir),
    )

    # Checkpoint frequency is per env-step across vectorized envs
    save_freq = max(5_000, total_timesteps // 5)
    checkpoint_cb = CheckpointCallback(
        save_freq=max(1, save_freq // max(1, n_envs)),
        save_path=str(models_dir / "checkpoints"),
        name_prefix="agent",
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(models_dir / "best"),
        log_path=str(models_dir / "eval"),
        eval_freq=max(1, max(2_500, total_timesteps // 10) // max(1, n_envs)),
        n_eval_episodes=5,
        deterministic=True,
    )
    bridge = EvalMetricsBridge(tracker)

    logger.info(
        "Training start experiment=%s env=%s timesteps=%s device=%s n_envs=%s vec=%s",
        experiment,
        env_id,
        total_timesteps,
        device,
        n_envs,
        vec_kind,
    )
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_cb, eval_cb, bridge],
        )
    finally:
        final_path = models_dir / "agent_final.zip"
        model.save(str(final_path))
        # Keep snake-friendly alias when training Snake
        if env_id.startswith("Snake"):
            shutil.copy2(final_path, models_dir / "ppo_snake_final.zip")
        logger.info("Training end — saved %s", final_path.resolve())

        best = models_dir / "best" / "best_model.zip"
        if best.exists():
            shutil.copy2(best, models_dir / "agent_best.zip")
            if env_id.startswith("Snake"):
                shutil.copy2(best, models_dir / "ppo_snake_best.zip")
            tracker.log_artifact(best)

        tracker.log_artifact(models_dir / "config_resolved.yaml")
        tracker.close()
        train_env.close()
        eval_env.close()

    return models_dir / "agent_final.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO from YAML config")
    parser.add_argument("--config", type=Path, default=Path("configs/ppo_snake.yaml"))
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--mlflow", action="store_true", help="Enable MLflow tracking")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    cfg = load_yaml(args.config if args.config.exists() else None)
    overrides: dict[str, Any] = {
        "total_timesteps": args.timesteps,
        "seed": args.seed,
        "device": args.device,
        "n_envs": args.n_envs,
    }
    if args.mlflow:
        overrides["tracking"] = {"mlflow": True}
    train(cfg, overrides)


if __name__ == "__main__":
    main()
