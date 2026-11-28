"""
One-command leaderboard: random, greedy, and every available zoo model.

Usage:
  python -m rlgamelab.evaluation.benchmark_suite --episodes 30
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import gymnasium as gym

from rlgamelab.agents.baselines import run_baseline
from rlgamelab.envs import register_envs
from rlgamelab.evaluation.evaluate import evaluate
from rlgamelab.utils.logging_setup import setup_logging
from rlgamelab.zoo.catalog import list_models

logger = logging.getLogger(__name__)


def run_suite(
    episodes: int,
    seed: int,
    grid_size: int,
    max_steps: int,
    out_json: Path,
    out_md: Path,
) -> list[dict]:
    register_envs()
    rows: list[dict] = []

    env = gym.make("Snake-v0", grid_size=grid_size, max_steps=max_steps)
    for policy in ("random", "greedy"):
        stats = run_baseline(env, policy, episodes, seed)
        rows.append(
            {
                "agent": policy,
                "kind": "baseline",
                "mean_score": stats["mean_score"],
                "max_score": stats["max_score"],
                "mean_return": stats["mean_return"],
                "available": True,
            }
        )
        logger.info("%s mean_score=%.2f", policy, stats["mean_score"])
    env.close()

    for m in list_models():
        avail = m.available()
        path = None
        if avail["sb3"] and m.sb3_path is not None:
            path = m.sb3_path
        elif avail["onnx"] and m.onnx_path is not None:
            # evaluate() needs SB3 zip — skip pure-ONNX for suite unless sb3 exists
            rows.append(
                {
                    "agent": m.id,
                    "kind": "rl",
                    "mean_score": None,
                    "max_score": None,
                    "mean_return": None,
                    "available": False,
                    "note": "onnx-only — use API/browser; suite needs SB3 zip",
                }
            )
            continue
        if path is None:
            rows.append(
                {
                    "agent": m.id,
                    "kind": "rl",
                    "mean_score": None,
                    "max_score": None,
                    "mean_return": None,
                    "available": False,
                    "note": "weights missing locally",
                }
            )
            continue
        stats = evaluate(
            path,
            episodes,
            m.grid_size or grid_size,
            m.max_steps or max_steps,
            seed,
            obs_mode=m.obs_mode,
        )
        rows.append(
            {
                "agent": m.id,
                "kind": "rl",
                "algorithm": m.algorithm,
                "mean_score": stats["mean_score"],
                "max_score": stats["max_score"],
                "mean_return": stats["mean_return"],
                "available": True,
            }
        )
        logger.info("%s mean_score=%.2f", m.id, stats["mean_score"])

    scored = [r for r in rows if r.get("mean_score") is not None]
    scored.sort(key=lambda r: float(r["mean_score"]), reverse=True)

    payload = {
        "episodes": episodes,
        "seed": seed,
        "grid_size": grid_size,
        "max_steps": max_steps,
        "leaderboard": scored,
        "all_rows": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Benchmark suite leaderboard",
        "",
        f"Episodes={episodes}, seed_base={seed}, grid={grid_size}, max_steps={max_steps}.",
        "",
        "| Rank | Agent | Mean apples | Max |",
        "|------|-------|-------------|-----|",
    ]
    for i, r in enumerate(scored, start=1):
        lines.append(f"| {i} | `{r['agent']}` | {r['mean_score']:.2f} | {r['max_score']:.0f} |")
    missing = [r for r in rows if not r.get("available")]
    if missing:
        lines += ["", "## Skipped (no local SB3 weights)", ""]
        for r in missing:
            lines.append(f"- `{r['agent']}` — {r.get('note', 'n/a')}")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote %s and %s", out_json, out_md)
    return scored


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed", type=int, default=50_000)
    p.add_argument("--grid-size", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--out-json", type=Path, default=Path("docs/phase5/leaderboard.json"))
    p.add_argument("--out-md", type=Path, default=Path("docs/phase5/leaderboard.md"))
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()
    setup_logging(args.log_level)
    run_suite(
        args.episodes,
        args.seed,
        args.grid_size,
        args.max_steps,
        args.out_json,
        args.out_md,
    )


if __name__ == "__main__":
    main()
