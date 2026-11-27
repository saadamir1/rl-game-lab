"""Stitch Phase 4 JSON results into docs/phase4/REPORT.md."""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path("docs/phase4")


def load(name: str):
    p = OUT / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 4 report — RL depth",
        "",
        "Auto-generated after `scripts/run_phase4.py`.",
        "",
        "## 1. Algorithm comparison (PPO vs DQN vs A2C)",
        "",
    ]
    algo_md = OUT / "algo_compare.md"
    if algo_md.exists():
        lines.append(algo_md.read_text(encoding="utf-8").split("\n", 1)[-1])
        lines.append("")
        lines.append("![algo compare](algo_compare.png)")
        lines.append("")
    else:
        lines.append("_missing algo_compare.md_")
        lines.append("")

    bench = load("benchmark.json")
    lines += ["## 2. Baselines vs RL", ""]
    if bench:
        lines += [
            "| Agent | Mean apples | Max |",
            "|-------|-------------|-----|",
            (
                f"| Random | {bench['random']['mean_score']:.2f} | "
                f"{bench['random']['max_score']:.0f} |"
            ),
            (
                f"| Greedy shortest-path | {bench['greedy']['mean_score']:.2f} | "
                f"{bench['greedy']['max_score']:.0f} |"
            ),
            (f"| RL (PPO) | {bench['rl']['mean_score']:.2f} | {bench['rl']['max_score']:.0f} |"),
            "",
        ]
    else:
        lines.append("_missing benchmark.json_")
        lines.append("")

    reward = load("reward_study.json")
    lines += ["## 3. Reward shaping", ""]
    if reward:
        lines += ["| Mode | Mean apples | Mean return |", "|------|-------------|-------------|"]
        for r in reward:
            lines.append(f"| {r['reward_mode']} | {r['mean_score']:.2f} | {r['mean_return']:.2f} |")
        lines += [
            "",
            "- **sparse**: +1 food / −1 death (default)",
            "- **dense**: + progress toward food",
            "- **survival**: tiny alive bonus",
            "",
        ]
    else:
        lines.append("_missing reward_study.json_")
        lines.append("")

    obs = load("obs_study.json")
    lines += ["## 4. Observation study (vector MLP vs grid CNN)", ""]
    if obs:
        lines += ["| Obs | Policy | Mean apples |", "|-----|--------|-------------|"]
        for r in obs:
            lines.append(f"| {r['obs_mode']} | {r['policy']} | {r['mean_score']:.2f} |")
        lines.append("")
    else:
        lines.append("_missing obs_study.json_")
        lines.append("")

    opt = load("optuna_results.json")
    lines += ["## 5. Optuna (PPO)", ""]
    if opt:
        lines += [
            f"- Best mean apples: **{opt['best_value']:.2f}**",
            f"- Best params: `{opt['best_params']}`",
            "",
        ]
    else:
        lines.append("_missing optuna_results.json_")
        lines.append("")

    cur = load("curriculum.json")
    lines += ["## 6. Curriculum learning", ""]
    if cur:
        lines += [
            f"- Small grid eval mean: {cur['small_eval']['mean_score']:.2f}",
            f"- Large from scratch: {cur['scratch_large_eval']['mean_score']:.2f}",
            f"- Large after curriculum: {cur['curriculum_large_eval']['mean_score']:.2f}",
            f"- Gain (curriculum − scratch): **{cur['gain_mean_score']:.2f}**",
            "",
        ]
    else:
        lines.append("_missing curriculum.json_")
        lines.append("")

    scratch = load("scratch_dqn.json")
    lines += ["## 7. From-scratch DQN vs SB3", ""]
    if scratch:
        lines.append(f"- Scratch DQN mean apples: **{scratch['scratch_dqn']['mean_score']:.2f}**")
        if "sb3_dqn" in scratch:
            lines.append(f"- SB3 DQN mean apples: **{scratch['sb3_dqn']['mean_score']:.2f}**")
        lines.append("")
    else:
        lines.append("_missing scratch_dqn.json_")
        lines.append("")

    lines += [
        "## Takeaways",
        "",
        "- Prefer apples (`mean_score`) over return when comparing reward modes.",
        "- Short study budgets are directional; re-run with more steps for final claims.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", OUT / "REPORT.md")


if __name__ == "__main__":
    main()
