"""Held-out eval for hard Lunar (wind + tight pad + optional VecNormalize)."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rlgamelab.envs.lunar_wrappers import LunarRobustWrapper

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "ppo_lunar_hard" / "agent_best.zip"
DEFAULT_VEC = ROOT / "models" / "ppo_lunar_hard" / "vecnormalize.pkl"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--vec", type=Path, default=DEFAULT_VEC)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--tight-pad", type=float, default=0.10)
    args = p.parse_args()

    model = PPO.load(str(args.model), device="cpu")
    vec = None
    if args.vec.exists():
        dummy = DummyVecEnv([lambda: gym.make("LunarLander-v3", enable_wind=True)])
        vec = VecNormalize.load(str(args.vec), dummy)
        vec.training = False
        vec.norm_reward = False

    returns: list[float] = []
    lands = misses = crashes = 0

    for ep in range(args.episodes):
        env = LunarRobustWrapper(
            gym.make("LunarLander-v3", enable_wind=True, wind_power=15.0, turbulence_power=1.5),
            wind_low=8.0,
            wind_high=18.0,
            turb_low=0.8,
            turb_high=1.8,
            tight_pad=args.tight_pad,
        )
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        ep_ret = 0.0
        while not done:
            obs_in = obs
            if vec is not None:
                obs_in = vec.normalize_obs(
                    np.asarray(obs, dtype=np.float32).reshape(1, -1)
                ).reshape(-1)
            action, _ = model.predict(obs_in, deterministic=True)
            obs, reward, term, trunc, info = env.step(int(action))
            ep_ret += float(reward)
            done = bool(term or trunc)
        returns.append(ep_ret)
        u = env.unwrapped
        if u.game_over:
            crashes += 1
        elif abs(float(obs[0])) > args.tight_pad:
            misses += 1
        else:
            lands += 1
        env.close()

    print(
        {
            "episodes": args.episodes,
            "mean_return": round(statistics.mean(returns), 2),
            "stdev": round(statistics.stdev(returns), 2) if len(returns) > 1 else 0.0,
            "land_rate": lands / args.episodes,
            "miss_rate": misses / args.episodes,
            "crash_rate": crashes / args.episodes,
        }
    )


if __name__ == "__main__":
    main()
