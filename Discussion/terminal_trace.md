# Terminal trace — RL Game Lab

Keep short. Newest on top. For other agents / resume.

## 2026-12-11 — Starfall Web Audio SFX

```text
# lunar.js: engage / thruster pulse / land·crash·miss·timeout + mute (rlgl_starfall_mute)
# Cache bust ?v=starfall13
```

## 2026-12-11 — Clean accidental web/npm junk

```powershell
Remove-Item -Recurse -Force web\node_modules, web\planck-1.1.2.tgz
# Planck stays CDN ESM in lunar_env.js — no commit of node_modules
```

## 2026-12-11 — Browser LunarLander Planck port

```text
# Added web/lunar_env.js (Gymnasium LunarLander-v3 physics, Planck CDN ESM)
# Dev-only: npm install planck@1.1.2 --no-save under web/ for local API smoke (Node can't load https CDN import)
```

## 2026-12-11 — Starfall Pages-only ONNX

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -c "from rlgamelab.export.onnx_export import export_ppo_onnx, smoke_compare; ..."
# → web/models/lunar_ppo_hard.onnx (~22KB) smoke 100%
# http://127.0.0.1:8000/demo/lunar.html  pill=ONNX  (no API needed)
# Pages: https://saadamir1.github.io/rl-game-lab/lunar.html
```

## 2026-12-11 — Snake Starfall shell + mobile check

```powershell
cd D:\MYAPPS\rl-game-lab
# http://127.0.0.1:8000/demo/?v=snake2
# http://127.0.0.1:8000/demo/lunar.html?v=starfall11
# Mobile 390: Snake You → D-pad above Next move; Starfall Manual → thrusters
```

## 2026-12-11 — Snake lean UI

```powershell
cd D:\MYAPPS\rl-game-lab
# API already on :8000 — hard-refresh Snake
# http://127.0.0.1:8000/demo/?v=snake2
```

## 2026-12-11 — Starfall demo chapter close

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m rlgamelab.api.app
# http://127.0.0.1:8000/  hard-refresh starfall8
# Reel → Showcase  |  Duel drop → Engage → R (agent replay)
# docs/lunar/DEMO_REEL.md
```

## 2026-12-10 — Feet-on-deck + Place drop

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m rlgamelab.api.app
# hard-refresh http://127.0.0.1:8000/  (lunar.js?v=starfall3)
# Spawn → Place drop → click sky → Engage
```

## 2026-12-10 — Landing settle + smooth UI

```powershell
cd D:\MYAPPS\rl-game-lab
# killed old :8000, restarted API after lunar_play settle + lunar.js lerp
.\.venv\Scripts\python.exe -m rlgamelab.api.app
# hard-refresh http://127.0.0.1:8000/lunar.html?v=starfall2
```

## 2026-12-10 — Hard robust train + Starfall

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m rlgamelab.training.train --config configs/ppo_lunar_hard.yaml
# → models/ppo_lunar_hard/ + vecnormalize.pkl
.\.venv\Scripts\python.exe scripts\eval_lunar_hard.py --episodes 50 --seed 10000
# → mean 172.58 land_rate 0.88
.\.venv\Scripts\python.exe -m rlgamelab.api.app   # http://127.0.0.1:8000/ Starfall
```

## 2026-12-10 — Lunar live UI

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m rlgamelab.api.app
# http://127.0.0.1:8000/ → lunar.html (API physics)
# http://127.0.0.1:8000/demo/ → Snake ONNX
```

## 2026-12-10 — Lunar Lander E2E (personal gh)

```powershell
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir1
# Box2D: pip install Box2D==2.3.10  (NOT box2d-py — no Win SWIG build)
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -c "import gymnasium as gym; e=gym.make('LunarLander-v3'); print(e.observation_space)"
.\.venv\Scripts\python.exe -m rlgamelab.training.train --config configs/ppo_lunar.yaml
# log: logs/lunar_train.log  → models/ppo_lunar/
# after: eval + scripts/record_lunar_gif.py
```

## 2026-11-29 — Personality 1M train (background)

```powershell
cd D:\MYAPPS\rl-game-lab
# Background (log: logs/personality_train.log)
.\.venv\Scripts\python.exe scripts\build_brain_zoo.py --personalities-only --train-personalities
# hunter → safe → aggressive, each 1M vector_fs; merges brains.json
# Pages push: aceccbc (Brain Final/Early/Mid) — personalities land after train finishes
```

## 2026-11-29 — UI regression push

```powershell
# commit 6b8645c then:
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir1
git push origin main   # 3b4a14d..6b8645c
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir-ds
```

- Pages: hard refresh https://saadamir1.github.io/rl-game-lab/

## 2026-11-28 — Free-space 1M + ONNX Pages

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe scripts\multi_seed_freespace_long.py --seeds 7 42 123
# → 30.66 / 29.20 / 30.04 → mean 30.0 ± 0.73 (vs old 20.9)
.\.venv\Scripts\python.exe -m rlgamelab.export.onnx_export --model models\ppo_snake_freespace_long\agent_best.zip --out web\models\snake_ppo.onnx --obs-dim 17 --smoke
# → 100% agreement dim=17
```

## 2026-11-28 — Anti-trap study resume + finish

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\pip.exe install "sb3-contrib>=2.3.0,<3.0.0"   # MaskablePPO
.\.venv\Scripts\python.exe scripts\compare_personality_behavior.py
.\.venv\Scripts\python.exe scripts\anti_trap_study.py --timesteps 200000 --seeds 7 42 123
# reuses finished zips; freespace winner 22.72±0.59 vs baseline 19.88±2.82
```

## 2026-11-28 — Phase 6 train + heatmap + push

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m rlgamelab.evaluation.death_heatmap --episodes 100
.\.venv\Scripts\python.exe scripts\train_personalities.py
.\.venv\Scripts\python.exe -m pytest tests/ -q   # 20 passed
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir1
git push origin main   # 88802f9
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir-ds
```

Caches: `$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"` (prefer D:, not C:).

## 2026-12-13 � Starfall thruster audit

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe scripts\test_lunar_thrusters.py
# ALL THRUSTER CONTRACTS OK (left=+angle nose left; right=-angle; main lifts)
# Hard PPO Storm 40eps: land 77.5%, near-pad peak |?| mean 0.72
python -m http.server 8765   # cwd web/
# Browser Planck: leftAngle>0, rightAngle<0, mainVy>noopVy
```

Fix: `web/lunar.js` `ctx.rotate(-pose.angle)` (canvas y-down mirror). Cache `?v=starfall19`.

## 2026-12-13 � Storm PPO fine-tune (+1M continue)

```powershell
cd D:\MYAPPS\rl-game-lab
# resume best + VecNorm, LR 1e-4, ckpt every 100k
.\.venv\Scripts\python.exe -m rlgamelab.training.train --config configs/ppo_lunar_hard_ft.yaml
.\.venv\Scripts\python.exe scripts\track_lunar_ft_curve.py --watch --episodes 40
# logs: models/ppo_lunar_hard_ft/train.log | curve.log | ft_curve.jsonl
```
