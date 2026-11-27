"""Diagnose inflated scratch DQN score (train/eval seed overlap)."""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from rlgamelab.agents.baselines import run_baseline
from rlgamelab.agents.dqn_scratch import ScratchDQNAgent, ScratchDQNConfig
from rlgamelab.envs import register_envs
from rlgamelab.evaluation.evaluate import evaluate

GRID, MAXS = 10, 300


def eval_scratch(agent, env, seed_base: int, n: int) -> dict[str, float]:
    scores: list[int] = []
    for i in range(n):
        obs, info = env.reset(seed=seed_base + i)
        done = False
        while not done:
            action = agent.act(obs, deterministic=True)
            obs, _reward, term, trunc, info = env.step(action)
            done = term or trunc
        scores.append(int(info["score"]))
    return {
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "std_score": float(np.std(scores)),
        "episodes": float(n),
        "seed_base": float(seed_base),
    }


def main() -> None:
    register_envs()
    cfg = ScratchDQNConfig(device="cpu")
    env = gym.make("Snake-v0", grid_size=GRID, max_steps=MAXS)
    obs, _ = env.reset(seed=0)
    agent = ScratchDQNAgent(int(np.prod(obs.shape)), int(env.action_space.n), cfg)
    pt = Path("models/scratch_dqn/qnet.pt")
    agent.load(pt)

    results = {
        "orig_eval_seeds_99_n25": eval_scratch(agent, env, 99, 25),
        "heldout_50000_n50": eval_scratch(agent, env, 50_000, 50),
        "heldout_123456_n50": eval_scratch(agent, env, 123_456, 50),
    }

    env_g = gym.make("Snake-v0", grid_size=GRID, max_steps=MAXS)
    results["greedy_heldout_50000_n50"] = run_baseline(env_g, "greedy", 50, 50_000)
    env_g.close()

    sb3 = Path("models/phase4_dqn_snake/agent_best.zip")
    if not sb3.exists():
        sb3 = Path("models/phase4_dqn_snake/agent_final.zip")
    if sb3.exists():
        results["sb3_dqn_heldout_50000_n50"] = evaluate(sb3, 50, GRID, MAXS, 50_000)

    results["explanation"] = (
        "train_scratch_dqn resets with seed=0+ep each episode. "
        "At 15k steps (~200–400 eps) training sees seeds 0..N including 99..123. "
        "Phase-4 eval used seed_base=99 → train/eval seed overlap (memorization risk). "
        "Held-out seeds are the honest number."
    )

    out = Path("docs/phase4/scratch_dqn_diagnosis.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print("Wrote", out)
    env.close()


if __name__ == "__main__":
    main()
