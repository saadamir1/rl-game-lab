"""Evaluate an SB3 model vs greedy on the same held-out seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym

from rlgamelab.agents.baselines import run_baseline
from rlgamelab.envs import register_envs
from rlgamelab.evaluation.evaluate import evaluate


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--grid-size", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=50_000)
    p.add_argument("--out", type=Path, default=Path("docs/phase4/long_ppo_vs_greedy.json"))
    args = p.parse_args()

    register_envs()
    rl = evaluate(args.model, args.episodes, args.grid_size, args.max_steps, args.seed)
    env = gym.make("Snake-v0", grid_size=args.grid_size, max_steps=args.max_steps)
    greedy = run_baseline(env, "greedy", args.episodes, args.seed)
    env.close()

    payload = {
        "rl": rl,
        "greedy": greedy,
        "beats_greedy": rl["mean_score"] > greedy["mean_score"],
        "gap": rl["mean_score"] - greedy["mean_score"],
        "model": str(args.model),
        "seed_base": args.seed,
        "episodes": args.episodes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
