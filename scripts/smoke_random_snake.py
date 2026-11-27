"""Run random actions in Snake-v0 and print a short summary.

Usage (from project root, venv active):
  python scripts/smoke_random_snake.py
  python scripts/smoke_random_snake.py --episodes 20 --grid-size 12
"""

from __future__ import annotations

import argparse
import logging
import statistics

import gymnasium as gym

from rlgamelab.envs import register_envs
from rlgamelab.utils.logging_setup import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Random-action smoke test for Snake")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    setup_logging("INFO")
    log = logging.getLogger("smoke_random_snake")

    register_envs()
    env = gym.make(
        "Snake-v0",
        grid_size=args.grid_size,
        max_steps=args.max_steps,
    )

    scores: list[int] = []
    lengths: list[int] = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        assert env.observation_space.contains(obs)
        terminated = truncated = False
        while not (terminated or truncated):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
        scores.append(int(info["score"]))
        lengths.append(int(info["length"]))
        log.info(
            "episode %d score=%s length=%s steps=%s",
            ep + 1,
            info["score"],
            info["length"],
            info["steps"],
        )

    env.close()
    log.info(
        "random baseline over %d eps — mean_score=%.2f max_score=%d mean_len=%.2f",
        args.episodes,
        statistics.mean(scores),
        max(scores),
        statistics.mean(lengths),
    )


if __name__ == "__main__":
    main()
