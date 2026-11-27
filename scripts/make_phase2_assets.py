"""Generate Phase 2 demo assets (plot + GIFs) non-interactively."""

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
    run(
        [
            str(PY),
            "-m",
            "rlgamelab.evaluation.plot",
            "--npz",
            "models/ppo_snake_quick/eval/evaluations.npz",
            "--out",
            "assets/learning_curve.png",
        ]
    )
    run(
        [
            str(PY),
            "-m",
            "rlgamelab.viewer.play",
            "--model",
            "models/ppo_snake_quick/ppo_snake_best.zip",
            "--grid-size",
            "12",
            "--max-steps",
            "400",
            "--seed",
            "28",
            "--fps",
            "12",
            "--episodes",
            "1",
            "--gif",
            "assets/snake_demo.gif",
            "--gif-max-frames",
            "350",
            "--board-px",
            "360",
        ]
    )
    run(
        [
            str(PY),
            "-m",
            "rlgamelab.viewer.compare",
            "--early",
            "models/ppo_snake_quick/checkpoints/ppo_snake_10000_steps.zip",
            "--late",
            "models/ppo_snake_quick/ppo_snake_best.zip",
            "--grid-size",
            "12",
            "--max-steps",
            "400",
            "--seed",
            "23",
            "--fps",
            "12",
            "--episodes",
            "1",
            "--gif",
            "assets/compare_early_vs_final.gif",
            "--gif-max-frames",
            "350",
            "--board-px",
            "280",
        ]
    )
    print("Phase 2 assets ready under assets/", flush=True)


if __name__ == "__main__":
    main()
