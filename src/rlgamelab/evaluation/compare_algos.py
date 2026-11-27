"""
Train/evaluate PPO vs DQN vs A2C and write a report + chart.

Usage:
  python -m rlgamelab.evaluation.compare_algos --timesteps 25000
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import yaml

from rlgamelab.evaluation.evaluate import evaluate
from rlgamelab.training.train import train
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)

ALGOS = ("PPO", "DQN", "A2C")


def _base_cfg(algo: str, timesteps: int, seed: int) -> dict:
    return {
        "experiment_name": f"phase4_{algo.lower()}_snake",
        "seed": seed,
        "device": "cpu",
        "algorithm": algo,
        "total_timesteps": timesteps,
        "n_envs": 2 if algo != "DQN" else 1,
        "vec_env": "dummy",
        "env": {"id": "Snake-v0", "grid_size": 10, "max_steps": 300, "reward_mode": "sparse"},
        "ppo": {"learning_rate": 3e-4, "n_steps": 1024, "batch_size": 64, "gamma": 0.99},
        "dqn": {
            "learning_rate": 1e-4,
            "buffer_size": 30_000,
            "learning_starts": 1_000,
            "batch_size": 64,
            "gamma": 0.99,
        },
        "a2c": {"learning_rate": 7e-4, "n_steps": 5, "gamma": 0.99},
        "tracking": {"mlflow": False},
        "logging": {"tensorboard_log": "logs/tb"},
    }


def run_compare(timesteps: int, episodes: int, seed: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for algo in ALGOS:
        cfg = _base_cfg(algo, timesteps, seed)
        logger.info("=== training %s ===", algo)
        train(cfg, {})
        model = Path("models") / cfg["experiment_name"] / "agent_best.zip"
        if not model.exists():
            model = Path("models") / cfg["experiment_name"] / "agent_final.zip"
        stats = evaluate(
            model,
            episodes=episodes,
            grid_size=10,
            max_steps=300,
            seed=seed + 100,
            env_id="Snake-v0",
        )
        rows.append({"algorithm": algo, **stats, "model": str(model)})
        logger.info("%s mean_score=%.2f", algo, stats["mean_score"])

    report = {
        "timesteps": timesteps,
        "eval_episodes": episodes,
        "seed": seed,
        "results": rows,
    }
    json_path = out_dir / "algo_compare.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # chart
    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    names = [r["algorithm"] for r in rows]
    means = [r["mean_score"] for r in rows]
    maxes = [r["max_score"] for r in rows]
    x = range(len(names))
    ax.bar([i - 0.15 for i in x], means, width=0.3, label="mean apples", color="#2e7d4f")
    ax.bar([i + 0.15 for i in x], maxes, width=0.3, label="max apples", color="#81c784")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("Apples")
    ax.set_title(f"Snake algo compare ({timesteps} steps, {episodes} eval eps)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    chart = out_dir / "algo_compare.png"
    fig.savefig(chart)
    plt.close(fig)

    md = out_dir / "algo_compare.md"
    lines = [
        "# Algorithm comparison (Phase 4)",
        "",
        f"Trained each algo for **{timesteps}** steps on Snake grid=10.",
        f"Evaluated **{episodes}** episodes (seed={seed}+100).",
        "",
        "| Algo | Mean apples | Max | Mean return |",
        "|------|-------------|-----|-------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['algorithm']} | {r['mean_score']:.2f} | "
            f"{r['max_score']:.0f} | {r['mean_return']:.2f} |"
        )
    lines += ["", f"![chart]({chart.name})", ""]
    md.write_text("\n".join(lines), encoding="utf-8")
    # also dump yaml used for reproducibility
    yaml.safe_dump(report, (out_dir / "algo_compare.yaml").open("w", encoding="utf-8"))
    logger.info("Wrote %s and %s", md, chart)
    return md


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=25_000)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("docs/phase4"))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(args.log_level)
    run_compare(args.timesteps, args.episodes, args.seed, args.out)


if __name__ == "__main__":
    main()
