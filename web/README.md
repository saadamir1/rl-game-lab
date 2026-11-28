# Browser ONNX demo

Static page: trained PPO Snake plays in the browser with **onnxruntime-web**.

## Live

https://saadamir1.github.io/rl-game-lab/

## Run locally

```powershell
cd D:\MYAPPS\rl-game-lab
# (re)export if needed
.\.venv\Scripts\python.exe -m rlgamelab.export.onnx_export --model models\ppo_snake_long\agent_best.zip --out web\models\snake_ppo.onnx --smoke

# serve the folder (any static server)
.\.venv\Scripts\python.exe -m http.server 8765 --directory web
```

Open http://127.0.0.1:8765/

## Notes

- Observation = same 12-dim vector as Python `SnakeEnv` (`obs_mode=vector`).
- Model file: `web/models/snake_ppo.onnx` (from the 1M-step PPO that beat greedy).
- Human mode uses arrow keys / WASD.
