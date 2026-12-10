"""Record a LunarLander GIF from a trained SB3 checkpoint (rgb_array)."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rlgamelab.envs.lunar_wrappers import LunarRobustWrapper
from rlgamelab.viewer.gif_util import save_gif


def main() -> None:
    p = argparse.ArgumentParser(description="Record LunarLander demo GIF")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--vec", type=Path, default=None, help="Optional VecNormalize.pkl")
    p.add_argument("--out", type=Path, default=Path("assets/lunar_demo.gif"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--max-frames", type=int, default=800)
    p.add_argument("--hard", action="store_true", help="Wind + tight-pad wrapper")
    args = p.parse_args()

    if args.hard:
        base = gym.make(
            "LunarLander-v3",
            render_mode="rgb_array",
            enable_wind=True,
            wind_power=15.0,
            turbulence_power=1.5,
        )
        env = LunarRobustWrapper(
            base,
            wind_low=8.0,
            wind_high=18.0,
            turb_low=0.8,
            turb_high=1.8,
            tight_pad=0.10,
        )
    else:
        env = gym.make("LunarLander-v3", render_mode="rgb_array")

    model = PPO.load(str(args.model))
    vec = None
    vec_path = args.vec
    if vec_path is None:
        cand = args.model.parent / "vecnormalize.pkl"
        if cand.exists():
            vec_path = cand
    if vec_path is not None and Path(vec_path).exists():
        dummy = DummyVecEnv([lambda: gym.make("LunarLander-v3", enable_wind=True)])
        vec = VecNormalize.load(str(vec_path), dummy)
        vec.training = False
        vec.norm_reward = False

    frames: list[np.ndarray] = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        while not done and len(frames) < args.max_frames:
            obs_in = obs
            if vec is not None:
                obs_in = vec.normalize_obs(np.asarray(obs, dtype=np.float32).reshape(1, -1)).reshape(
                    -1
                )
            action, _ = model.predict(obs_in, deterministic=True)
            obs, _reward, terminated, truncated, _info = env.step(int(action))
            frame = env.render()
            if frame is not None:
                frames.append(np.asarray(frame, dtype=np.uint8))
            done = bool(terminated or truncated)

    env.close()
    out = save_gif(frames, args.out, fps=args.fps)
    print(f"saved {out} ({len(frames)} frames)", flush=True)


if __name__ == "__main__":
    main()
