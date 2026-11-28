# Browser ONNX demo

Static page: trained PPO Snake plays in the browser with **onnxruntime-web**.

## Live

https://saadamir1.github.io/rl-game-lab/

## Run locally

```powershell
cd D:\MYAPPS\rl-game-lab
# (re)export free-space 17-dim agent
.\.venv\Scripts\python.exe -m rlgamelab.export.onnx_export --model models\ppo_snake_freespace_long\agent_best.zip --out web\models\snake_ppo.onnx --obs-dim 17 --smoke

# serve the folder (any static server)
.\.venv\Scripts\python.exe -m http.server 8765 --directory web
```

Open http://127.0.0.1:8765/

## Notes

- Observation = **17-dim** `vector_fs` (12 base + 4 flood-fill free-space + tail distance).
- Model file: `web/models/snake_ppo.onnx` — outputs **softmax probs** (browser argmax + bars).
- Smooth UI: RAF + eased motion, rounded snake, apple pulse, speed/pause, swipe, HiDPI.
- Human: arrows / WASD / swipe.
