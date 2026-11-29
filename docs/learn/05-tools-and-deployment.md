# 05 — Tools and deployment

**In short:** Train with Python (Gymnasium + SB3 + PyTorch). Ship a static ONNX demo on GitHub Pages. FastAPI is local-only unless you host it elsewhere.

## Training stack

| Tool | What it is | Role here |
|------|------------|-----------|
| **Python** | Language | Train, eval, export |
| **Gymnasium** | Env API (`reset` / `step`) | Snake (+ Maze) environments |
| **Stable-Baselines3** | RL algorithm library | PPO (main), also DQN / A2C |
| **PyTorch** | Autograd / tensors | Backend for SB3 policies |
| **Optuna** | Hyperparameter search | Phase 4: tried lr, n_steps, batch, gamma |
| **MLflow** (optional) | Experiment tracking | Config flag / CLI |

PPO was chosen as the reliable default for discrete, small-action games like Snake.

## Export and browser

| Tool | Role |
|------|------|
| **ONNX** | Portable frozen policy graph |
| **onnxruntime-web** | Run ONNX in the browser (WASM) |
| **Vanilla JS** | Game loop + UI (`web/snake.js`) — no React |

Visitor needs **no Python**. The page does **not** train; it only runs the exported policy.

Export: `python -m rlgamelab.export.onnx_export --model … --out web/models/….onnx --obs-dim 17`

## Hosting

| Surface | What runs | Where |
|---------|-----------|--------|
| **GitHub Pages** | Static `web/` (HTML/CSS/JS + ONNX) | Public demo |
| **FastAPI** | `/v1/predict`, explain, etc. | **localhost** only in this setup |

Pages cannot host a Python API. To expose the API publicly you would need a host such as Render or Fly.io (not configured here).

## Brain zoo

[`scripts/build_brain_zoo.py`](../../scripts/build_brain_zoo.py) exports Final / Early / Mid and can train personality configs, then writes [`web/models/brains.json`](../../web/models/brains.json) for the demo dropdown.

## Local quick start

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\Activate.ps1
python -m rlgamelab.training.train --config configs/ppo_snake_quick.yaml
# optional API:
uvicorn rlgamelab.api.app:app --reload --port 8000
```

Serve the demo folder with any static server, or push `web/` via Pages as in this repo.
