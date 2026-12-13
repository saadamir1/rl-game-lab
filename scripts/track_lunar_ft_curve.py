"""
Track Storm Lunar fine-tune land-rate at multiple checkpoints.

Industry practice: eval the same held-out protocol as train (DR wind + tight pad + VecNorm)
so the curve is honest — not a different MDP.

Usage:
  # Baseline + poll while training:
  .venv/Scripts/python.exe scripts/track_lunar_ft_curve.py --watch
  # One-shot after train:
  .venv/Scripts/python.exe scripts/track_lunar_ft_curve.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rlgamelab.envs.lunar_wrappers import LunarRobustWrapper

ROOT = Path(__file__).resolve().parents[1]
FT_DIR = ROOT / "models" / "ppo_lunar_hard_ft"
BASE_MODEL = ROOT / "models" / "ppo_lunar_hard" / "best" / "best_model.zip"
BASE_VEC = ROOT / "models" / "ppo_lunar_hard" / "vecnormalize.pkl"
CURVE_PATH = FT_DIR / "ft_curve.jsonl"


def _eval_one(
    model_path: Path,
    vec_path: Path | None,
    *,
    episodes: int,
    seed: int,
    tight_pad: float,
    label: str,
) -> dict:
    model = PPO.load(str(model_path), device="cpu")
    vec = None
    if vec_path and vec_path.exists():
        dummy = DummyVecEnv([lambda: gym.make("LunarLander-v3", enable_wind=True)])
        vec = VecNormalize.load(str(vec_path), dummy)
        vec.training = False
        vec.norm_reward = False

    returns: list[float] = []
    lands = misses = crashes = 0
    for ep in range(episodes):
        env = LunarRobustWrapper(
            gym.make("LunarLander-v3", enable_wind=True, wind_power=15.0, turbulence_power=1.5),
            wind_low=8.0,
            wind_high=18.0,
            turb_low=0.8,
            turb_high=1.8,
            tight_pad=tight_pad,
        )
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_ret = 0.0
        while not done:
            obs_in = obs
            if vec is not None:
                obs_in = vec.normalize_obs(
                    np.asarray(obs, dtype=np.float32).reshape(1, -1)
                ).reshape(-1)
            action, _ = model.predict(obs_in, deterministic=True)
            obs, reward, term, trunc, _info = env.step(int(action))
            ep_ret += float(reward)
            done = bool(term or trunc)
        returns.append(ep_ret)
        u = env.unwrapped
        if u.game_over:
            crashes += 1
        elif abs(float(obs[0])) > tight_pad:
            misses += 1
        else:
            lands += 1
        env.close()

    row = {
        "label": label,
        "model": str(model_path.as_posix()),
        "episodes": episodes,
        "mean_return": round(statistics.mean(returns), 2),
        "stdev": round(statistics.stdev(returns), 2) if len(returns) > 1 else 0.0,
        "land_rate": round(lands / episodes, 4),
        "miss_rate": round(misses / episodes, 4),
        "crash_rate": round(crashes / episodes, 4),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return row


def _append(row: dict) -> None:
    FT_DIR.mkdir(parents=True, exist_ok=True)
    with CURVE_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def _done_labels() -> set[str]:
    if not CURVE_PATH.exists():
        return set()
    out: set[str] = set()
    for line in CURVE_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.add(json.loads(line)["label"])
        except (json.JSONDecodeError, KeyError):
            continue
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--seed", type=int, default=20_000)
    p.add_argument("--tight-pad", type=float, default=0.10)
    p.add_argument("--watch", action="store_true", help="Poll FT checkpoints until train ends")
    p.add_argument("--poll-sec", type=float, default=45.0)
    p.add_argument("--max-wait-min", type=float, default=120.0)
    args = p.parse_args()

    done = _done_labels()
    # Baseline = pre-finetune best
    if "baseline_0" not in done and BASE_MODEL.exists():
        row = _eval_one(
            BASE_MODEL,
            BASE_VEC if BASE_VEC.exists() else None,
            episodes=args.episodes,
            seed=args.seed,
            tight_pad=args.tight_pad,
            label="baseline_0",
        )
        _append(row)
        done.add("baseline_0")

    def scan_once() -> bool:
        """Return True if agent_final appeared (train finished)."""
        ckpt_dir = FT_DIR / "checkpoints"
        vec_ft = FT_DIR / "vecnormalize.pkl"
        vec_use = vec_ft if vec_ft.exists() else (BASE_VEC if BASE_VEC.exists() else None)

        if ckpt_dir.exists():
            for zip_path in sorted(ckpt_dir.glob("agent_*_steps.zip")):
                # agent_100000_steps.zip → label steps_100000
                name = zip_path.stem  # agent_100000_steps
                parts = name.split("_")
                steps = parts[1] if len(parts) >= 2 else name
                label = f"steps_{steps}"
                if label in done:
                    continue
                row = _eval_one(
                    zip_path,
                    vec_use,
                    episodes=args.episodes,
                    seed=args.seed,
                    tight_pad=args.tight_pad,
                    label=label,
                )
                _append(row)
                done.add(label)

        best = FT_DIR / "best" / "best_model.zip"
        if best.exists() and "best_live" not in done:
            # Refresh best periodically under watch by using timestamped labels
            pass

        final = FT_DIR / "agent_final.zip"
        if final.exists() and "final" not in done:
            row = _eval_one(
                final,
                vec_use,
                episodes=args.episodes,
                seed=args.seed,
                tight_pad=args.tight_pad,
                label="final",
            )
            _append(row)
            done.add("final")
            best_zip = FT_DIR / "agent_best.zip"
            if not best_zip.exists():
                best_zip = FT_DIR / "best" / "best_model.zip"
            if best_zip.exists() and "best" not in done:
                row_b = _eval_one(
                    best_zip,
                    vec_use,
                    episodes=args.episodes,
                    seed=args.seed,
                    tight_pad=args.tight_pad,
                    label="best",
                )
                _append(row_b)
                done.add("best")
            return True
        return False

    if not args.watch:
        scan_once()
        return

    t0 = time.time()
    while True:
        if scan_once():
            print("Train finished — curve complete.", flush=True)
            break
        if (time.time() - t0) / 60.0 > args.max_wait_min:
            print("Max wait reached — stopping watch.", flush=True)
            break
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
