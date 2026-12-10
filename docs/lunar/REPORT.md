# Lunar Lander — second showcase game

**Date:** 2026-12-10  
**Env:** Gymnasium `LunarLander-v3` (Farama Box2D)  
**Algo:** SB3 PPO · `MlpPolicy` · 8-dim vector obs · 4 discrete actions  
**Config:** `configs/ppo_lunar.yaml` (500k steps, 4 envs)

## Why this game

Snake already covers grid + ONNX browser. Lunar Lander is the LinkedIn / portfolio clip: continuous physics, clear win/lose (land vs crash), same train/eval pipeline with **no custom env class**.

## Deps (Windows)

Install **`Box2D==2.3.10`** (prebuilt wheels). Do **not** rely on `box2d-py` + SWIG source builds on Windows.

## Results (held-out)

| Agent | Episodes | Seed start | Mean return |
|-------|----------|------------|-------------|
| Random | 5 | 0 | ≈ −155 |
| PPO 500k (`agent_best`) | **50** | **10000** | **249.8** |

Farama “solved” bar is mean return **≥ 200** over consecutive episodes. This run clears it on a held-out seed block.

Assets: `assets/lunar_demo.gif`, `assets/lunar_learning_curve.png`.

## Reproduce

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m rlgamelab.training.train --config configs/ppo_lunar.yaml
.\.venv\Scripts\python.exe -m rlgamelab.evaluation.evaluate --model models/ppo_lunar/agent_best.zip --env-id LunarLander-v3 --episodes 50 --seed 10000
.\.venv\Scripts\python.exe scripts\record_lunar_gif.py --model models/ppo_lunar/agent_best.zip --out assets/lunar_demo.gif
```

## Live test UI

```powershell
python -m rlgamelab.api.app
# http://127.0.0.1:8000/  → web/lunar.html
```

- API: `GET /v1/lunar/status`, `POST /v1/lunar/reset`, `POST /v1/lunar/step`
- Agent auto-run or human thrusters (W/A/D / arrows)
- Canvas telemetry from live obs (physics stays on the server)

## Limits

- Static GitHub Pages cannot run Box2D — Lunar live UI needs the local API.
- Snake remains the offline ONNX Pages game.
- Single seed train (42); multi-seed not run in this slice.
- Model zip stays local (`models/` gitignored).
