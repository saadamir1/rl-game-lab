"""Record a LunarLander GIF from a trained SB3 checkpoint (rgb_array)."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from rlgamelab.viewer.gif_util import save_gif


def main() -> None:
    p = argparse.ArgumentParser(description="Record LunarLander demo GIF")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("assets/lunar_demo.gif"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--max-frames", type=int, default=800)
    args = p.parse_args()

    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    model = PPO.load(str(args.model))
    frames: list[np.ndarray] = []

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        while not done and len(frames) < args.max_frames:
            action, _ = model.predict(obs, deterministic=True)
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
