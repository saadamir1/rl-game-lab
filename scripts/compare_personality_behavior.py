"""Compare personality agents on survival / proximity / death mix (not score alone)."""

from __future__ import annotations

import json
from pathlib import Path

from rlgamelab.evaluation.behavior_metrics import analyze_policy
from rlgamelab.utils.logging_setup import setup_logging

AGENTS = [
    ("aggressive", Path("models/ppo_snake_aggressive/agent_best.zip"), "sparse"),
    ("safe", Path("models/ppo_snake_safe/agent_best.zip"), "sparse"),
    ("hunter", Path("models/ppo_snake_hunter/agent_best.zip"), "sparse"),
    ("long_ppo", Path("models/ppo_snake_long/agent_best.zip"), "sparse"),
]


def main() -> None:
    setup_logging("INFO")
    rows = []
    for label, path, _reward in AGENTS:
        if not path.exists():
            print(f"skip missing {path}")
            continue
        # Eval under sparse so scores are comparable; personality was only in training reward
        row = analyze_policy(
            path,
            episodes=50,
            grid_size=10,
            max_steps=300,
            seed=50_000,
            reward_mode="sparse",
            obs_mode="vector",
            label=label,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)

    out = Path("docs/phase6/personality_behavior.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")

    md = Path("docs/phase6/personality_behavior.md")
    lines = [
        "# Personality behavior (held-out n=50, sparse eval)",
        "",
        "Training used different rewards; eval uses sparse so apples are comparable.",
        "",
        (
            "| Agent | Mean apples | Mean steps | Mean wall dist | "
            "Mean body dist | Body death % | Wall % | Timeout % |"
        ),
        (
            "|-------|-------------|------------|----------------|"
            "----------------|--------------|--------|-----------|"
        ),
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['mean_score']:.2f} | {r['mean_steps']:.1f} | "
            f"{r['mean_wall_proximity']:.2f} | {r['mean_body_proximity']:.2f} | "
            f"{r['death_body_pct']:.0f} | {r['death_wall_pct']:.0f} | "
            f"{r['death_timeout_pct']:.0f} |"
        )
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", out, "and", md)


if __name__ == "__main__":
    main()
