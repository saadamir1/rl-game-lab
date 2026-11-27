"""Reward shaping + observation mode studies."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from rlgamelab.evaluation.evaluate import evaluate
from rlgamelab.training.train import train
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def reward_study(timesteps: int, seed: int, out: Path) -> None:
    results = []
    for mode in ("sparse", "dense", "survival"):
        name = f"phase4_reward_{mode}"
        cfg = {
            "experiment_name": name,
            "seed": seed,
            "device": "cpu",
            "algorithm": "PPO",
            "total_timesteps": timesteps,
            "n_envs": 2,
            "env": {
                "id": "Snake-v0",
                "grid_size": 10,
                "max_steps": 300,
                "reward_mode": mode,
            },
            "ppo": {"learning_rate": 3e-4, "n_steps": 512, "batch_size": 64, "gamma": 0.99},
            "tracking": {"mlflow": False},
            "logging": {"tensorboard_log": "logs/tb"},
        }
        train(cfg, {})
        model = Path("models") / name / "agent_best.zip"
        if not model.exists():
            model = Path("models") / name / "agent_final.zip"
        # Evaluate with same reward mode so return is comparable; also report apples
        stats = evaluate(model, 25, 10, 300, seed + 7, reward_mode=mode, obs_mode="vector")
        results.append({"reward_mode": mode, **stats})
        logger.info("reward_mode=%s mean_score=%.2f", mode, stats["mean_score"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")


def obs_study(timesteps: int, seed: int, out: Path) -> None:
    results = []
    for mode, policy in (("vector", "MlpPolicy"), ("grid", "CnnPolicy")):
        name = f"phase4_obs_{mode}"
        cfg = {
            "experiment_name": name,
            "seed": seed,
            "device": "cpu",
            "algorithm": "PPO",
            "policy": policy,
            "total_timesteps": timesteps,
            "n_envs": 2 if mode == "vector" else 1,
            "env": {
                "id": "Snake-v0",
                "grid_size": 8,
                "max_steps": 200,
                "obs_mode": mode,
            },
            "ppo": {"learning_rate": 3e-4, "n_steps": 512, "batch_size": 64, "gamma": 0.99},
            "tracking": {"mlflow": False},
            "logging": {"tensorboard_log": "logs/tb"},
        }
        train(cfg, {})
        model = Path("models") / name / "agent_best.zip"
        if not model.exists():
            model = Path("models") / name / "agent_final.zip"
        stats = evaluate(model, 20, 8, 200, seed + 11, obs_mode=mode, reward_mode="sparse")
        results.append({"obs_mode": mode, "policy": policy, **stats})
        logger.info("obs_mode=%s mean_score=%.2f", mode, stats["mean_score"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["reward", "obs", "both"], default="both")
    parser.add_argument("--timesteps", type=int, default=15_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/phase4"))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(args.log_level)
    if args.study in ("reward", "both"):
        reward_study(args.timesteps, args.seed, args.out_dir / "reward_study.json")
    if args.study in ("obs", "both"):
        obs_study(args.timesteps, args.seed, args.out_dir / "obs_study.json")


if __name__ == "__main__":
    main()
