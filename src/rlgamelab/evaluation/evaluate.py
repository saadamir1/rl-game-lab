"""
Evaluate a policy (or random baseline) over N episodes.

Usage:
  python -m rlgamelab.evaluation.evaluate --random --episodes 30
  python -m rlgamelab.evaluation.evaluate --model models/ppo_snake_v0/ppo_snake_final.zip
"""

from __future__ import annotations

import argparse
import logging
import statistics
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO

from rlgamelab.envs import register_envs
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def evaluate(
    model_path: Path | None,
    episodes: int,
    grid_size: int,
    max_steps: int,
    seed: int,
    deterministic: bool = True,
    env_id: str = "Snake-v0",
) -> dict[str, float]:
    register_envs()
    kwargs: dict = {"max_steps": max_steps}
    if env_id.startswith("Snake") or env_id.startswith("Maze"):
        kwargs["grid_size"] = grid_size
    elif env_id.startswith("Example"):
        kwargs = {"size": grid_size, "max_steps": max_steps}
    env = gym.make(env_id, **kwargs)
    model = None
    if model_path is not None:
        model = PPO.load(str(model_path))

    scores: list[int] = []
    lengths: list[int] = []
    ep_returns: list[float] = []

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        terminated = truncated = False
        ep_ret = 0.0
        while not (terminated or truncated):
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_ret += float(reward)
        scores.append(int(info["score"]))
        lengths.append(int(info["length"]))
        ep_returns.append(ep_ret)

    env.close()
    summary = {
        "episodes": float(episodes),
        "mean_score": float(statistics.mean(scores)),
        "max_score": float(max(scores)),
        "mean_length": float(statistics.mean(lengths)),
        "mean_return": float(statistics.mean(ep_returns)),
    }
    logger.info(
        "eval model=%s mean_score=%.2f max_score=%.0f mean_return=%.2f mean_len=%.2f (n=%d)",
        model_path or "RANDOM",
        summary["mean_score"],
        summary["max_score"],
        summary["mean_return"],
        summary["mean_length"],
        episodes,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--env-id", default="Snake-v0")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    if not args.random and args.model is None:
        raise SystemExit("Pass --model PATH or --random")
    evaluate(
        None if args.random else args.model,
        args.episodes,
        args.grid_size,
        args.max_steps,
        args.seed,
        env_id=args.env_id,
    )


if __name__ == "__main__":
    main()
