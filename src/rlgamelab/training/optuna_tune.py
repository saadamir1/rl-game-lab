"""
Optuna hyperparameter search for PPO on Snake.

Usage:
  python -m rlgamelab.training.optuna_tune --trials 6 --timesteps 12000
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import optuna

from rlgamelab.evaluation.evaluate import evaluate
from rlgamelab.training.train import train
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def objective(trial: optuna.Trial, timesteps: int, seed: int) -> float:
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-3, log=True)
    n_steps = trial.suggest_categorical("n_steps", [256, 512, 1024])
    batch = trial.suggest_categorical("batch_size", [32, 64, 128])
    gamma = trial.suggest_float("gamma", 0.95, 0.999)

    name = f"optuna_ppo_t{trial.number}"
    cfg = {
        "experiment_name": name,
        "seed": seed,
        "device": "cpu",
        "algorithm": "PPO",
        "total_timesteps": timesteps,
        "n_envs": 2,
        "vec_env": "dummy",
        "env": {"id": "Snake-v0", "grid_size": 10, "max_steps": 300},
        "ppo": {
            "learning_rate": lr,
            "n_steps": n_steps,
            "batch_size": batch,
            "gamma": gamma,
        },
        "tracking": {"mlflow": False},
        "logging": {"tensorboard_log": "logs/tb"},
    }
    train(cfg, {})
    model = Path("models") / name / "agent_best.zip"
    if not model.exists():
        model = Path("models") / name / "agent_final.zip"
    stats = evaluate(model, 20, 10, 300, seed + 50)
    trial.set_user_attr("mean_score", stats["mean_score"])
    return float(stats["mean_score"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--timesteps", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("docs/phase4/optuna_results.json"))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(args.log_level)

    study = optuna.create_study(direction="maximize", study_name="ppo_snake")
    study.optimize(
        lambda t: objective(t, args.timesteps, args.seed),
        n_trials=args.trials,
    )
    payload = {
        "best_value": study.best_value,
        "best_params": study.best_params,
        "trials": [
            {
                "number": t.number,
                "value": t.value,
                "params": t.params,
                "mean_score": t.user_attrs.get("mean_score"),
            }
            for t in study.trials
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Best mean_score=%.2f params=%s", study.best_value, study.best_params)
    logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
