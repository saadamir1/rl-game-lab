"""
Benchmark random + greedy baselines vs an RL checkpoint.

Usage:
  python -m rlgamelab.evaluation.benchmark --model models/ppo_snake_quick/ppo_snake_best.zip
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import gymnasium as gym

from rlgamelab.agents.baselines import run_baseline
from rlgamelab.envs import register_envs
from rlgamelab.evaluation.evaluate import evaluate
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--grid-size", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("docs/phase4/benchmark.json"))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(args.log_level)

    register_envs()
    env = gym.make(
        "Snake-v0",
        grid_size=args.grid_size,
        max_steps=args.max_steps,
    )
    random_stats = run_baseline(env, "random", args.episodes, args.seed)
    greedy_stats = run_baseline(env, "greedy", args.episodes, args.seed + 1000)
    env.close()
    rl_stats = evaluate(
        args.model,
        args.episodes,
        args.grid_size,
        args.max_steps,
        args.seed + 2000,
    )
    report = {"random": random_stats, "greedy": greedy_stats, "rl": rl_stats}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Benchmark mean apples — random=%.2f greedy=%.2f rl=%.2f",
        random_stats["mean_score"],
        greedy_stats["mean_score"],
        rl_stats["mean_score"],
    )


if __name__ == "__main__":
    main()
