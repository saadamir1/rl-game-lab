"""
Plot smoothed learning curve from SB3 EvalCallback evaluations.npz.

Usage:
  python -m rlgamelab.evaluation.plot \\
    --npz models/ppo_snake_quick/eval/evaluations.npz \\
    --out assets/learning_curve.png
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def smooth(values: np.ndarray, window: int = 3) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(values, kernel, mode="same")


def plot_learning_curve(
    npz_path: Path,
    out_path: Path,
    window: int = 3,
    title: str = "Snake PPO — eval mean reward",
) -> Path:
    data = np.load(npz_path)
    # SB3 EvalCallback keys: timesteps, results (n_evals, n_episodes), ep_lengths
    timesteps = data["timesteps"]
    results = data["results"]  # shape (n, n_eval_episodes)
    means = results.mean(axis=1)
    stds = results.std(axis=1)
    smoothed = smooth(means, window=window)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    ax.fill_between(
        timesteps,
        means - stds,
        means + stds,
        color="#4caf7a",
        alpha=0.25,
        label="±1 std (eval episodes)",
    )
    ax.plot(timesteps, means, color="#2e7d4f", alpha=0.35, linewidth=1, label="raw mean")
    ax.plot(timesteps, smoothed, color="#1b5e20", linewidth=2.2, label=f"smoothed (w={window})")
    ax.axhline(0.0, color="#888", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Episode return (eval)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Wrote plot %s", out_path.resolve())
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--npz",
        type=Path,
        default=Path("models/ppo_snake_quick/eval/evaluations.npz"),
    )
    parser.add_argument("--out", type=Path, default=Path("assets/learning_curve.png"))
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(args.log_level)
    if not args.npz.exists():
        raise SystemExit(f"missing {args.npz} — train first")
    plot_learning_curve(args.npz, args.out, window=args.window)


if __name__ == "__main__":
    main()
