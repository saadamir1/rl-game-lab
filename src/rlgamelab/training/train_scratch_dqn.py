"""Train from-scratch DQN and compare briefly to SB3 DQN checkpoint if present."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import gymnasium as gym
import numpy as np

from rlgamelab.agents.dqn_scratch import ScratchDQNConfig, train_scratch_dqn
from rlgamelab.envs import register_envs
from rlgamelab.utils.device import resolve_device
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def eval_scratch(agent, env, episodes: int, seed: int) -> dict[str, float]:
    scores = []
    returns = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        ep_ret = 0.0
        while not done:
            action = agent.act(obs, deterministic=True)
            obs, reward, term, trunc, info = env.step(action)
            ep_ret += float(reward)
            done = term or trunc
        scores.append(int(info["score"]))
        returns.append(ep_ret)
    return {
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "mean_return": float(np.mean(returns)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--out", type=Path, default=Path("docs/phase4/scratch_dqn.json"))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(args.log_level)

    register_envs()
    device = resolve_device("cpu")
    env = gym.make(
        "Snake-v0",
        grid_size=args.grid_size,
        max_steps=args.max_steps,
        obs_mode="vector",
    )
    cfg = ScratchDQNConfig(device=device)
    agent = train_scratch_dqn(env, args.timesteps, cfg, seed=args.seed)
    out_model = Path("models/scratch_dqn/qnet.pt")
    agent.save(out_model)
    # Held-out eval seeds — training uses seed+ep (0,1,2,…), so seed+99 overlaps
    # once the run lasts a few hundred episodes. Use a far base instead.
    eval_seed = args.seed + 50_000
    stats = eval_scratch(agent, env, args.episodes, eval_seed)
    env.close()

    payload = {
        "scratch_dqn": stats,
        "timesteps": args.timesteps,
        "model": str(out_model),
        "eval_seed_base": eval_seed,
        "note": "eval seeds are held-out (train uses seed+ep starting at --seed)",
    }
    # Optional SB3 DQN compare if trained
    sb3 = Path("models/phase4_dqn_snake/agent_best.zip")
    if not sb3.exists():
        sb3 = Path("models/phase4_dqn_snake/agent_final.zip")
    if sb3.exists():
        from rlgamelab.evaluation.evaluate import evaluate

        payload["sb3_dqn"] = evaluate(sb3, args.episodes, args.grid_size, args.max_steps, eval_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Scratch DQN mean_score=%.2f — wrote %s", stats["mean_score"], args.out)


if __name__ == "__main__":
    main()
