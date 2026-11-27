"""
Curriculum learning: train on small grid, then continue on larger grid.

Usage:
  python -m rlgamelab.training.curriculum --small 8 --large 12 --steps-each 15000
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from stable_baselines3 import PPO

from rlgamelab.evaluation.evaluate import evaluate
from rlgamelab.training.train import train
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def run_curriculum(small: int, large: int, steps_each: int, seed: int, out: Path) -> None:
    # Stage 1: small grid from scratch
    cfg_small = {
        "experiment_name": f"curriculum_small_{small}",
        "seed": seed,
        "device": "cpu",
        "algorithm": "PPO",
        "total_timesteps": steps_each,
        "n_envs": 2,
        "env": {"id": "Snake-v0", "grid_size": small, "max_steps": 250},
        "ppo": {"learning_rate": 3e-4, "n_steps": 512, "batch_size": 64, "gamma": 0.99},
        "tracking": {"mlflow": False},
        "logging": {"tensorboard_log": "logs/tb"},
    }
    train(cfg_small, {})
    small_model = Path("models") / cfg_small["experiment_name"] / "agent_final.zip"
    small_stats = evaluate(small_model, 25, small, 250, seed + 10)

    # Stage 2: continue learning on larger grid (fresh env size → new policy head obs same dim)
    # Vector obs is fixed 12-dim, so we can warm-start weights.
    cfg_large = {
        **cfg_small,
        "experiment_name": f"curriculum_large_{large}",
        "env": {"id": "Snake-v0", "grid_size": large, "max_steps": 350},
    }
    # Train large from scratch for baseline
    train({**cfg_large, "experiment_name": f"curriculum_scratch_{large}"}, {})
    scratch_model = Path("models") / f"curriculum_scratch_{large}" / "agent_final.zip"
    scratch_stats = evaluate(scratch_model, 25, large, 350, seed + 20)

    # Warm-start: load small weights into new env via SB3 set_env after make
    from rlgamelab.training.train import build_vec_env

    env_kwargs = {"grid_size": large, "max_steps": 350}
    venv = build_vec_env("Snake-v0", env_kwargs, seed, 2, "dummy", False)
    model = PPO.load(str(small_model), env=venv, device="cpu")
    model.learn(total_timesteps=steps_each)
    warm_dir = Path("models") / f"curriculum_warm_{large}"
    warm_dir.mkdir(parents=True, exist_ok=True)
    warm_path = warm_dir / "agent_final.zip"
    model.save(str(warm_path))
    shutil.copy2(small_model, warm_dir / "from_small.zip")
    venv.close()
    warm_stats = evaluate(warm_path, 25, large, 350, seed + 20)

    report = {
        "small_grid": small,
        "large_grid": large,
        "steps_each": steps_each,
        "small_eval": small_stats,
        "scratch_large_eval": scratch_stats,
        "curriculum_large_eval": warm_stats,
        "gain_mean_score": warm_stats["mean_score"] - scratch_stats["mean_score"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Curriculum gain mean_score: warm=%.2f scratch=%.2f delta=%.2f",
        warm_stats["mean_score"],
        scratch_stats["mean_score"],
        report["gain_mean_score"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", type=int, default=8)
    parser.add_argument("--large", type=int, default=12)
    parser.add_argument("--steps-each", type=int, default=15_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("docs/phase4/curriculum.json"))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(args.log_level)
    run_curriculum(args.small, args.large, args.steps_each, args.seed, args.out)


if __name__ == "__main__":
    main()
