"""Train PPO on several seeds and compare each to greedy (held-out eval)."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import gymnasium as gym
import yaml

from rlgamelab.agents.baselines import run_baseline
from rlgamelab.envs import register_envs
from rlgamelab.evaluation.evaluate import evaluate
from rlgamelab.training.train import train
from rlgamelab.utils.logging_setup import setup_logging


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/ppo_snake_long.yaml"))
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--eval-seed", type=int, default=50_000)
    p.add_argument("--reuse-existing", action="store_true")
    p.add_argument("--out", type=Path, default=Path("docs/phase4/multi_seed_ppo_vs_greedy.json"))
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()
    setup_logging(args.log_level)

    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    grid = int(base["env"]["grid_size"])
    max_steps = int(base["env"]["max_steps"])
    register_envs()

    rows: list[dict] = []
    for seed in args.seeds:
        name = f"ppo_snake_long_s{seed}"
        cfg = {
            **base,
            "experiment_name": name,
            "seed": seed,
        }
        if args.timesteps is not None:
            cfg["total_timesteps"] = args.timesteps

        model = Path("models") / name / "agent_best.zip"
        if not model.exists():
            model = Path("models") / name / "agent_final.zip"
        # Reuse seed-42 long run folder if present
        if args.reuse_existing and seed == 42:
            alt = Path("models/ppo_snake_long/agent_best.zip")
            if not alt.exists():
                alt = Path("models/ppo_snake_long/agent_final.zip")
            if alt.exists():
                model = alt

        if not (args.reuse_existing and model.exists()):
            train(cfg, {})
            model = Path("models") / name / "agent_best.zip"
            if not model.exists():
                model = Path("models") / name / "agent_final.zip"

        rl = evaluate(model, args.episodes, grid, max_steps, args.eval_seed)
        env = gym.make("Snake-v0", grid_size=grid, max_steps=max_steps)
        greedy = run_baseline(env, "greedy", args.episodes, args.eval_seed)
        env.close()
        row = {
            "seed": seed,
            "model": str(model),
            "rl_mean": rl["mean_score"],
            "rl_max": rl["max_score"],
            "greedy_mean": greedy["mean_score"],
            "gap": rl["mean_score"] - greedy["mean_score"],
            "beats_greedy": rl["mean_score"] > greedy["mean_score"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    gaps = [r["gap"] for r in rows]
    means = [r["rl_mean"] for r in rows]
    summary = {
        "seeds": args.seeds,
        "episodes": args.episodes,
        "eval_seed_base": args.eval_seed,
        "rows": rows,
        "rl_mean_of_means": statistics.mean(means),
        "rl_stdev": statistics.stdev(means) if len(means) > 1 else 0.0,
        "gap_mean": statistics.mean(gaps),
        "gap_stdev": statistics.stdev(gaps) if len(gaps) > 1 else 0.0,
        "all_beat_greedy": all(r["beats_greedy"] for r in rows),
        "n_beat_greedy": sum(1 for r in rows if r["beats_greedy"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("Wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
