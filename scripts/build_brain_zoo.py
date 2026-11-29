"""
Build web/models brain zoo: Final + early/mid checkpoints + personality ONNX.

Usage:
  # Export Final / Early / Mid from existing free-space 1M (fast)
  .\.venv\Scripts\python.exe scripts\build_brain_zoo.py --export-only

  # Train personalities 1M each on vector_fs, then export + behavior eval
  .\.venv\Scripts\python.exe scripts\build_brain_zoo.py --train-personalities
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)

WEB = ROOT / "web" / "models"
MAIN = ROOT / "models" / "ppo_snake_freespace_long"
CKPT = MAIN / "checkpoints"

# Early / mid of the main free-space run (already on disk)
CHECKPOINT_BRAINS = [
    {
        "id": "final",
        "label": "Final (best)",
        "blurb": "1M free-space PPO — resume agent.",
        "zip": MAIN / "agent_best.zip",
        "onnx": "snake_ppo.onnx",
        "kind": "main",
    },
    {
        "id": "early",
        "label": "Early (200k)",
        "blurb": "Same run at 200k steps — still learning.",
        "zip": CKPT / "agent_200000_steps.zip",
        "onnx": "snake_ppo_early.onnx",
        "kind": "checkpoint",
    },
    {
        "id": "mid",
        "label": "Mid (600k)",
        "blurb": "Same run at 600k steps — getting stronger.",
        "zip": CKPT / "agent_600000_steps.zip",
        "onnx": "snake_ppo_mid.onnx",
        "kind": "checkpoint",
    },
]

PERSONALITY_JOBS = [
    {
        "id": "hunter",
        "label": "Hunter",
        "blurb": "Chases food hard — often dies into its own body.",
        "config": "configs/ppo_snake_hunter_fs.yaml",
        "exp": "ppo_snake_hunter_fs",
        "onnx": "snake_ppo_hunter.onnx",
        "kind": "personality",
    },
    {
        "id": "safe",
        "label": "Safe",
        "blurb": "Avoids death — often times out instead of crashing.",
        "config": "configs/ppo_snake_safe_fs.yaml",
        "exp": "ppo_snake_safe_fs",
        "onnx": "snake_ppo_safe.onnx",
        "kind": "personality",
    },
    {
        "id": "aggressive",
        "label": "Aggressive",
        "blurb": "Big food reward, light death cost — risky play.",
        "config": "configs/ppo_snake_aggressive_fs.yaml",
        "exp": "ppo_snake_aggressive_fs",
        "onnx": "snake_ppo_aggressive.onnx",
        "kind": "personality",
    },
]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def export_onnx(zip_path: Path, onnx_name: str) -> Path:
    out = WEB / onnx_name
    run(
        [
            str(PY),
            "-m",
            "rlgamelab.export.onnx_export",
            "--model",
            str(zip_path),
            "--out",
            str(out),
            "--obs-dim",
            "17",
            "--smoke",
        ]
    )
    return out


def behavior_eval(zip_path: Path) -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from rlgamelab.evaluation.behavior_metrics import analyze_policy

    return analyze_policy(
        zip_path,
        episodes=50,
        grid_size=10,
        max_steps=300,
        seed=50_000,
        reward_mode="sparse",
        obs_mode="vector_fs",
    )


def enrich(entry: dict, zip_path: Path) -> dict:
    stats = behavior_eval(zip_path)
    deaths = stats.get("deaths") or {}
    total = max(1, sum(int(deaths.get(k, 0)) for k in ("body", "wall", "timeout")))
    row = {
        **{k: entry[k] for k in ("id", "label", "blurb", "onnx", "kind")},
        "obs_dim": 17,
        "obs_mode": "vector_fs",
        "mean_apples": round(float(stats.get("mean_score", 0)), 2),
        "mean_steps": round(float(stats.get("mean_steps", 0)), 1),
        "body_pct": round(100.0 * int(deaths.get("body", 0)) / total),
        "wall_pct": round(100.0 * int(deaths.get("wall", 0)) / total),
        "timeout_pct": round(100.0 * int(deaths.get("timeout", 0)) / total),
        "source_zip": str(zip_path).replace("\\", "/"),
    }
    return row


def export_main_brains() -> list[dict]:
    WEB.mkdir(parents=True, exist_ok=True)
    rows = []
    for b in CHECKPOINT_BRAINS:
        z = b["zip"]
        if not z.exists():
            print("SKIP missing", z, flush=True)
            continue
        export_onnx(z, b["onnx"])
        rows.append(enrich(b, z))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def train_personalities() -> list[dict]:
    rows = []
    for job in PERSONALITY_JOBS:
        run([str(PY), "-m", "rlgamelab.training.train", "--config", job["config"]])
        z = ROOT / "models" / job["exp"] / "agent_best.zip"
        if not z.exists():
            z = ROOT / "models" / job["exp"] / "agent_final.zip"
        export_onnx(z, job["onnx"])
        rows.append(enrich(job, z))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def write_catalog(rows: list[dict]) -> Path:
    # Merge with existing catalog so a partial run does not wipe personalities
    out = WEB / "brains.json"
    by_id = {}
    if out.exists():
        try:
            for r in json.loads(out.read_text(encoding="utf-8")).get("brains", []):
                by_id[r["id"]] = r
        except json.JSONDecodeError:
            pass
    for r in rows:
        by_id[r["id"]] = r
    order = ["final", "early", "mid", "hunter", "safe", "aggressive"]
    brains = [by_id[i] for i in order if i in by_id]
    for i, r in by_id.items():
        if i not in order:
            brains.append(r)
    payload = {
        "default": "final",
        "obs_dim": 17,
        "note": "All brains use vector_fs (17). Offline scores = sparse held-out n=50 seed 50000.",
        "brains": brains,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Wrote", out, flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--export-only", action="store_true", help="Final + early + mid only")
    p.add_argument("--train-personalities", action="store_true")
    p.add_argument("--personalities-only", action="store_true", help="Skip main exports")
    args = p.parse_args()

    rows: list[dict] = []
    if not args.personalities_only:
        rows.extend(export_main_brains())
    if args.train_personalities:
        rows.extend(train_personalities())
    if not rows and args.export_only:
        rows.extend(export_main_brains())
    write_catalog(rows)


if __name__ == "__main__":
    main()
