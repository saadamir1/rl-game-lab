"""Train free-space PPO 1M × 3 seeds; compare to greedy + old vector 20.9."""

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
    p.add_argument("--config", type=Path, default=Path("configs/ppo_snake_freespace_long.yaml"))
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--eval-seed", type=int, default=50_000)
    p.add_argument("--reuse-existing", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("docs/phase6/multi_seed_freespace_long.json"),
    )
    args = p.parse_args()
    setup_logging("INFO")

    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    grid = int(base["env"]["grid_size"])
    max_steps = int(base["env"]["max_steps"])
    obs_mode = str(base["env"].get("obs_mode", "vector_fs"))
    reward_mode = str(base["env"].get("reward_mode", "sparse"))
    register_envs()

    rows: list[dict] = []
    for seed in args.seeds:
        name = f"ppo_snake_freespace_long_s{seed}"
        # Keep a clean folder for seed 42 as the showcase default
        if seed == 42:
            name = "ppo_snake_freespace_long"
        cfg = {**base, "experiment_name": name, "seed": seed}
        if args.timesteps is not None:
            cfg["total_timesteps"] = args.timesteps

        model = Path("models") / name / "agent_best.zip"
        if not model.exists():
            model = Path("models") / name / "agent_final.zip"

        if not (args.reuse_existing and model.exists()):
            train(cfg, {})
            model = Path("models") / name / "agent_best.zip"
            if not model.exists():
                model = Path("models") / name / "agent_final.zip"

        rl = evaluate(
            model,
            args.episodes,
            grid,
            max_steps,
            args.eval_seed,
            reward_mode=reward_mode,
            obs_mode=obs_mode,
        )
        env = gym.make("Snake-v0", grid_size=grid, max_steps=max_steps)
        greedy = run_baseline(env, "greedy", args.episodes, args.eval_seed)
        env.close()
        row = {
            "seed": seed,
            "model": str(model),
            "obs_mode": obs_mode,
            "rl_mean": rl["mean_score"],
            "rl_max": rl["max_score"],
            "greedy_mean": greedy["mean_score"],
            "gap": rl["mean_score"] - greedy["mean_score"],
            "beats_greedy": rl["mean_score"] > greedy["mean_score"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    means = [r["rl_mean"] for r in rows]
    gaps = [r["gap"] for r in rows]
    summary = {
        "protocol": "freespace_long_1M",
        "compare_to_old_vector_mean": 20.9,
        "compare_to_old_vector_stdev": 0.75,
        "seeds": args.seeds,
        "episodes": args.episodes,
        "eval_seed_base": args.eval_seed,
        "obs_mode": obs_mode,
        "rows": rows,
        "rl_mean_of_means": statistics.mean(means),
        "rl_stdev": statistics.stdev(means) if len(means) > 1 else 0.0,
        "gap_mean": statistics.mean(gaps),
        "all_beat_greedy": all(r["beats_greedy"] for r in rows),
        "n_beat_greedy": sum(1 for r in rows if r["beats_greedy"]),
        "beats_old_vector_20_9": statistics.mean(means) > 20.9,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = args.out.with_suffix(".md")
    lines = [
        "# Free-space long PPO (1M × 3 seeds)",
        "",
        f"| Seed | Freespace mean | Greedy | Beats? |",
        f"|------|----------------|--------|--------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {r['rl_mean']:.2f} | {r['greedy_mean']:.2f} | "
            f"{'yes' if r['beats_greedy'] else 'no'} |"
        )
    lines += [
        "",
        f"**Mean ± stdev:** {summary['rl_mean_of_means']:.2f} ± {summary['rl_stdev']:.2f}",
        f"**Old vector 1M:** 20.9 ± 0.75",
        f"**Beats old?** {'yes' if summary['beats_old_vector_20_9'] else 'no'}",
        "",
    ]
    md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("Wrote", args.out, "and", md, flush=True)


if __name__ == "__main__":
    main()
