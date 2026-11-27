"""
Train an RL agent (default: PPO on Snake-v0).

RL concept — PPO (Proximal Policy Optimization):
  A policy-gradient algorithm. It updates the policy a little each batch, but
  clips updates so one bad batch cannot wreck a good policy. Stable-Baselines3
  implements it; we wrap env creation + device + logging.

Usage:
  python -m rlgamelab.training.train --config configs/ppo_snake.yaml
  python -m rlgamelab.training.train --timesteps 50000 --seed 42
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path
from typing import Any

import gymnasium as gym
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from rlgamelab.envs import register_envs
from rlgamelab.utils.device import DeviceChoice, resolve_device
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return data


def make_env(grid_size: int, max_steps: int, seed: int, rank: int = 0):
    def _thunk():
        register_envs()
        env = gym.make("Snake-v0", grid_size=grid_size, max_steps=max_steps)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    return _thunk


def train(cfg: dict[str, Any], overrides: dict[str, Any]) -> Path:
    merged = {**cfg, **{k: v for k, v in overrides.items() if v is not None}}
    env_cfg = merged.get("env", {}) if isinstance(merged.get("env"), dict) else {}
    ppo_cfg = merged.get("ppo", {}) if isinstance(merged.get("ppo"), dict) else {}
    log_cfg = merged.get("logging", {}) if isinstance(merged.get("logging"), dict) else {}

    seed = int(merged.get("seed", 42))
    device_pref: DeviceChoice = merged.get("device", "auto")  # type: ignore[assignment]
    # Small MLP on vector obs: CPU is often faster; still honor config.
    device = resolve_device(device_pref)

    grid_size = int(env_cfg.get("grid_size", 16))
    max_steps = int(env_cfg.get("max_steps", 1000))
    total_timesteps = int(merged.get("total_timesteps", 100_000))
    experiment = str(merged.get("experiment_name", "ppo_snake"))

    models_dir = Path("models") / experiment
    tb_dir = Path(log_cfg.get("tensorboard_log", "logs/tb")) / experiment
    models_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved config next to models (reproducibility)
    saved_cfg = {
        **merged,
        "resolved_device": device,
    }
    with (models_dir / "config_resolved.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(saved_cfg, f, sort_keys=False)

    train_env = DummyVecEnv([make_env(grid_size, max_steps, seed, 0)])
    eval_env = DummyVecEnv([make_env(grid_size, max_steps, seed + 10_000, 0)])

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

    checkpoint_cb = CheckpointCallback(
        save_freq=max(10_000, total_timesteps // 5),
        save_path=str(models_dir / "checkpoints"),
        name_prefix="ppo_snake",
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(models_dir / "best"),
        log_path=str(models_dir / "eval"),
        eval_freq=max(5_000, total_timesteps // 10),
        n_eval_episodes=5,
        deterministic=True,
    )

    logger.info(
        "Training start experiment=%s timesteps=%s device=%s grid=%s",
        experiment,
        total_timesteps,
        device,
        grid_size,
    )
    model.learn(total_timesteps=total_timesteps, callback=[checkpoint_cb, eval_cb])

    final_path = models_dir / "ppo_snake_final.zip"
    model.save(str(final_path))
    logger.info("Training end — saved %s", final_path.resolve())

    # Also copy best if it exists
    best = models_dir / "best" / "best_model.zip"
    if best.exists():
        shutil.copy2(best, models_dir / "ppo_snake_best.zip")
        logger.info("Best eval model copied to %s", models_dir / "ppo_snake_best.zip")

    train_env.close()
    eval_env.close()
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on Snake (or config env)")
    parser.add_argument("--config", type=Path, default=Path("configs/ppo_snake.yaml"))
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    cfg = load_config(args.config if args.config.exists() else None)
    overrides = {
        "total_timesteps": args.timesteps,
        "seed": args.seed,
        "device": args.device,
    }
    train(cfg, overrides)


if __name__ == "__main__":
    main()
