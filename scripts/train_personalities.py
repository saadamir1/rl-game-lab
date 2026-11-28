"""Train aggressive / safe / hunter Snake personalities (short CPU budgets)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from rlgamelab.evaluation.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)

JOBS = [
    ("configs/ppo_snake_aggressive.yaml", "ppo_snake_aggressive"),
    ("configs/ppo_snake_safe.yaml", "ppo_snake_safe"),
    ("configs/ppo_snake_hunter.yaml", "ppo_snake_hunter"),
]


def main() -> None:
    rows = []
    for cfg, exp in JOBS:
        cmd = [str(PY), "-m", "rlgamelab.training.train", "--config", cfg]
        print("+", " ".join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=ROOT)
        model = ROOT / "models" / exp / "agent_best.zip"
        if not model.exists():
            model = ROOT / "models" / exp / "agent_final.zip"
        stats = evaluate(model, 25, 10, 300, 50_000)
        rows.append({"experiment": exp, "config": cfg, "model": str(model), **stats})
        print(json.dumps(rows[-1]), flush=True)

    out = ROOT / "docs" / "phase6" / "personalities.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
