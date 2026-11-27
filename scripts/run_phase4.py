"""Run a condensed Phase 4 study suite (CPU-friendly timings)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)


def run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.check_call(args, cwd=ROOT)


def main() -> None:
    py = str(PY)
    # 1) algo compare
    run(
        [
            py,
            "-m",
            "rlgamelab.evaluation.compare_algos",
            "--timesteps",
            "20000",
            "--episodes",
            "25",
        ]
    )
    # 2) baselines vs best PPO from compare
    model = ROOT / "models" / "phase4_ppo_snake" / "agent_best.zip"
    if not model.exists():
        model = ROOT / "models" / "phase4_ppo_snake" / "agent_final.zip"
    run(
        [
            py,
            "-m",
            "rlgamelab.evaluation.benchmark",
            "--model",
            str(model),
            "--grid-size",
            "10",
            "--max-steps",
            "300",
            "--episodes",
            "30",
        ]
    )
    # 3) reward + obs
    run([py, "-m", "rlgamelab.evaluation.reward_obs_study", "--timesteps", "12000"])
    # 4) optuna (short)
    run([py, "-m", "rlgamelab.training.optuna_tune", "--trials", "5", "--timesteps", "10000"])
    # 5) curriculum
    run([py, "-m", "rlgamelab.training.curriculum", "--steps-each", "12000"])
    # 6) scratch DQN
    run([py, "-m", "rlgamelab.training.train_scratch_dqn", "--timesteps", "15000"])
    # 7) stitch report
    run([py, str(ROOT / "scripts" / "write_phase4_report.py")])
    print("Phase 4 suite complete → docs/phase4/", flush=True)


if __name__ == "__main__":
    main()
