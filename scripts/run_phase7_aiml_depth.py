"""
Phase 7 AIML depth: behavioral cloning (greedy) + fair scratch DQN on vector_fs.

Writes docs/phase7/REPORT.md + results JSON, exports ONNX, merges brains.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlgamelab.agents.baselines import run_baseline
from rlgamelab.agents.dqn_scratch import ScratchDQNConfig, train_scratch_dqn
from rlgamelab.envs import register_envs
from rlgamelab.evaluation.evaluate import evaluate
from rlgamelab.export.scratch_onnx import export_scratch_dqn_onnx
from rlgamelab.imitation.bc import (
    BCConfig,
    collect_greedy_dataset,
    eval_bc,
    export_bc_onnx,
    load_bc,
    train_bc,
)
from rlgamelab.training.train_scratch_dqn import eval_scratch
from rlgamelab.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)

EVAL_SEED = 50_000
EPISODES = 50
GRID = 10
MAX_STEPS = 300
OBS = "vector_fs"


def merge_brain(entry: dict) -> None:
    catalog_path = ROOT / "web" / "models" / "brains.json"
    payload = {"default": "final", "obs_dim": 17, "note": "", "brains": []}
    if catalog_path.exists():
        payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    by_id = {b["id"]: b for b in payload.get("brains", [])}
    by_id[entry["id"]] = entry
    order = ["final", "early", "mid", "hunter", "safe", "aggressive", "bc_greedy", "scratch_dqn"]
    brains = [by_id[i] for i in order if i in by_id]
    for i, b in by_id.items():
        if i not in order:
            brains.append(b)
    payload["brains"] = brains
    payload["obs_dim"] = 17
    payload["note"] = (
        "All brains use vector_fs (17). Offline scores = sparse held-out n=50 seed 50000."
    )
    catalog_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Updated %s with %s", catalog_path, entry["id"])


def run_bc(skip_train: bool) -> dict:
    cfg = BCConfig(
        obs_mode=OBS,
        collect_steps=80_000,
        epochs=12,
        seed=11,
    )
    data_path = ROOT / "data" / "bc" / "greedy_vector_fs.npz"
    model_path = ROOT / "models" / "bc_greedy" / "bc.pt"
    onnx_path = ROOT / "web" / "models" / "snake_bc_greedy.onnx"

    if skip_train and model_path.exists():
        logger.info("Reusing BC model %s", model_path)
    else:
        x, y = collect_greedy_dataset(cfg, out_path=data_path)
        train_bc(x, y, cfg, model_path)

    net = load_bc(model_path)
    stats = eval_bc(net, episodes=EPISODES, seed=EVAL_SEED, obs_mode=OBS)
    export_bc_onnx(model_path, onnx_path)

    # quick action agreement vs greedy on held-out rolls
    register_envs()
    env = gym.make("Snake-v0", grid_size=GRID, max_steps=MAX_STEPS, reward_mode="sparse", obs_mode=OBS)
    match = total = 0
    from rlgamelab.agents.baselines import greedy_shortest_path_action
    import torch

    obs, _ = env.reset(seed=EVAL_SEED + 1000)
    for _ in range(2000):
        g = greedy_shortest_path_action(env)
        with torch.no_grad():
            pred = int(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax(1).item())
        match += int(pred == g)
        total += 1
        obs, _, term, trunc, _ = env.step(g)
        if term or trunc:
            obs, _ = env.reset(seed=EVAL_SEED + 1000 + total)
    env.close()
    agree = match / max(1, total)
    stats["greedy_action_agree"] = round(agree, 4)

    merge_brain(
        {
            "id": "bc_greedy",
            "label": "BC (greedy)",
            "blurb": "Supervised clone of greedy — not RL.",
            "onnx": "snake_bc_greedy.onnx",
            "kind": "imitation",
            "obs_dim": 17,
            "obs_mode": OBS,
            "mean_apples": round(stats["mean_score"], 2),
            "mean_steps": round(stats["mean_steps"], 1),
            "body_pct": None,
            "wall_pct": None,
            "timeout_pct": None,
            "greedy_action_agree": stats["greedy_action_agree"],
            "source_zip": str(model_path).replace("\\", "/"),
        }
    )
    return {"bc": stats, "model": str(model_path), "onnx": str(onnx_path)}


def run_scratch(skip_train: bool, timesteps: int) -> dict:
    model_path = ROOT / "models" / "scratch_dqn_fs" / "qnet.pt"
    onnx_path = ROOT / "web" / "models" / "snake_scratch_dqn.onnx"
    train_seed = 7

    register_envs()
    env = gym.make(
        "Snake-v0",
        grid_size=GRID,
        max_steps=MAX_STEPS,
        reward_mode="sparse",
        obs_mode=OBS,
    )
    cfg = ScratchDQNConfig(
        gamma=0.979,
        lr=5e-4,
        batch_size=64,
        buffer_size=50_000,
        start_learning=1_000,
        target_sync=500,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=max(20_000, timesteps // 3),
        device="cpu",
    )

    if skip_train and model_path.exists():
        from rlgamelab.export.scratch_onnx import load_scratch_agent

        logger.info("Reusing scratch DQN %s", model_path)
        agent = load_scratch_agent(model_path)
    else:
        agent = train_scratch_dqn(env, timesteps, cfg, seed=train_seed)
        agent.save(model_path)

    stats = eval_scratch(agent, env, EPISODES, EVAL_SEED)
    env.close()

    export_scratch_dqn_onnx(model_path, onnx_path)
    playable = stats["mean_score"] >= 12.0
    if playable:
        merge_brain(
            {
                "id": "scratch_dqn",
                "label": "Scratch DQN",
                "blurb": "From-scratch PyTorch DQN (fair held-out) — not SB3.",
                "onnx": "snake_scratch_dqn.onnx",
                "kind": "scratch",
                "obs_dim": 17,
                "obs_mode": OBS,
                "mean_apples": round(stats["mean_score"], 2),
                "mean_steps": None,
                "body_pct": None,
                "wall_pct": None,
                "timeout_pct": None,
                "source_zip": str(model_path).replace("\\", "/"),
            }
        )
    else:
        logger.warning(
            "Scratch DQN mean_score=%.2f < 12 — ONNX exported but not added to Brain dropdown",
            stats["mean_score"],
        )

    return {
        "scratch_dqn": stats,
        "timesteps": timesteps,
        "train_seed": train_seed,
        "eval_seed_base": EVAL_SEED,
        "model": str(model_path),
        "onnx": str(onnx_path),
        "in_brain_dropdown": playable,
    }


def baselines() -> dict:
    register_envs()
    env = gym.make(
        "Snake-v0",
        grid_size=GRID,
        max_steps=MAX_STEPS,
        reward_mode="sparse",
        obs_mode=OBS,
    )
    out = {
        "random": run_baseline(env, "random", EPISODES, EVAL_SEED),
        "greedy": run_baseline(env, "greedy", EPISODES, EVAL_SEED),
    }
    env.close()
    ppo = ROOT / "models" / "ppo_snake_freespace_long" / "agent_best.zip"
    if ppo.exists():
        out["ppo_freespace_1m"] = evaluate(
            ppo,
            EPISODES,
            GRID,
            MAX_STEPS,
            EVAL_SEED,
            obs_mode=OBS,
            reward_mode="sparse",
        )
    return out


def write_report(payload: dict) -> Path:
    out_dir = ROOT / "docs" / "phase7"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "aiml_depth_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    b = payload["baselines"]
    bc = payload["bc_run"]["bc"]
    sc = payload["scratch_run"]["scratch_dqn"]
    ppo = b.get("ppo_freespace_1m", {})

    md = f"""# Phase 7 — AIML depth (imitation + scratch DQN)

Close-out slice: two learning methods beyond SB3 PPO defaults.  
Same board: grid 10, `vector_fs` (17), sparse apples, **held-out** eval seed base **{EVAL_SEED}**, n={EPISODES}.

## Results

| Agent | Method | Mean apples | Notes |
|-------|--------|-------------|-------|
| Random | baseline | {b['random']['mean_score']:.2f} | — |
| Greedy | rule | {b['greedy']['mean_score']:.2f} | Expert for BC |
| BC (greedy) | supervised imitation | **{bc['mean_score']:.2f}** | action agree vs greedy {bc.get('greedy_action_agree', '—')} |
| Scratch DQN | from-scratch PyTorch | **{sc['mean_score']:.2f}** | train seed 7; eval {EVAL_SEED}+ |
| PPO free-space 1M | SB3 PPO | {ppo.get('mean_score', float('nan')):.2f} | Resume agent |

Raw JSON: [`aiml_depth_results.json`](aiml_depth_results.json).

## What this proves

1. **Imitation ≠ RL.** BC copies greedy from `(obs, action)` labels. No reward loop. Score should track greedy if cloning works; PPO can still beat both with free-space + long training.
2. **From-scratch DQN is real ML work** — replay buffer, target net, epsilon-greedy — evaluated on **non-overlapping** seeds (train uses seed+episode from 7; eval starts at 50000).
3. **Honest eval** matters more than a flashy number (phase 4 seed-leak lesson).

## Files

| Piece | Path |
|-------|------|
| BC collect/train/eval/ONNX | `src/rlgamelab/imitation/bc.py` |
| Scratch DQN | `src/rlgamelab/agents/dqn_scratch.py` |
| Orchestrator | `scripts/run_phase7_aiml_depth.py` |
| Learner page | [`../learn/07-imitation-vs-rl.md`](../learn/07-imitation-vs-rl.md) |
| Demo brains | `web/models/brains.json` (`bc_greedy`, optional `scratch_dqn`) |

## Park

After this report, Snake AIML depth for portfolio is **closed**. Next learning project should be a new domain (e.g. supervised tabular), not more Snake UI.
"""
    report = out_dir / "REPORT.md"
    report.write_text(md, encoding="utf-8")
    logger.info("Wrote %s", report)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-train", action="store_true", help="Reuse saved BC / scratch weights if present")
    p.add_argument("--scratch-steps", type=int, default=200_000)
    p.add_argument("--bc-only", action="store_true")
    p.add_argument("--scratch-only", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()
    setup_logging(args.log_level)

    payload: dict = {"eval_seed_base": EVAL_SEED, "episodes": EPISODES, "obs_mode": OBS}

    if not args.scratch_only:
        payload["bc_run"] = run_bc(args.skip_train)
    if not args.bc_only:
        payload["scratch_run"] = run_scratch(args.skip_train, args.scratch_steps)

    payload["baselines"] = baselines()

    # allow partial runs to still write something useful
    if "bc_run" not in payload:
        payload["bc_run"] = {"bc": {"mean_score": float("nan"), "greedy_action_agree": None}}
    if "scratch_run" not in payload:
        payload["scratch_run"] = {"scratch_dqn": {"mean_score": float("nan")}}

    write_report(payload)
    print(json.dumps({k: payload[k] for k in ("baselines", "bc_run", "scratch_run") if k in payload}, indent=2))


if __name__ == "__main__":
    main()
