# RL Game Lab

Reusable platform to **train, compare, explain, and showcase** game-playing RL agents.

Starts with **Snake**, plus **Maze** (custom) and **Lunar Lander** (Farama Box2D) to prove new games plug in cleanly.

> Personal portfolio project by [Saad Amir](https://github.com/saadamir1)

**Repo:** https://github.com/saadamir1/rl-game-lab

## Live demo (GitHub Pages)

- **[Snake](https://saadamir1.github.io/rl-game-lab/)** — ONNX in the browser  
- **[Starfall](https://saadamir1.github.io/rl-game-lab/lunar.html)** — ONNX + Planck physics in the browser (no API)

No install. See `docs/lunar/PAGES_ONLY.md` for Starfall architecture.

## Demo clips

![Trained PPO Snake](assets/snake_demo.gif)

| Agent | Mean apples (30 eps, grid 12) | Max |
|-------|-------------------------------|-----|
| Random | 0.43 | 3 |
| PPO 40k steps (best) | **18.7** | **30** |

![Eval learning curve](assets/learning_curve.png)

![Early vs best](assets/compare_early_vs_final.gif)

### Held-out vs greedy (free-space PPO 1M, grid 10, 3 seeds)

| Seed | Freespace mean | Greedy | Beats? |
|------|----------------|--------|--------|
| 7 | 30.66 | 17.66 | yes |
| 42 | 29.20 | 17.66 | yes |
| 123 | 30.04 | 17.66 | yes |
| **Mean ± stdev** | **30.0 ± 0.73** | 17.66 | **3/3** |

Old vector obs 1M was **20.9 ± 0.75**. Free-space flood-fill obs → **+9 apples**. Study: [`docs/phase6/multi_seed_freespace_long.md`](docs/phase6/multi_seed_freespace_long.md).

**Write-up:** [Snake that stops trapping itself](docs/writeup-snake-antitrap.md) — death analysis → five fixes → freespace win → 1M number.

**Learn path (start here):** [docs/learn/](docs/learn/00-overview.md) — overview → RL basics → training → design → experiments → tools → glossary → [imitation vs RL](docs/learn/07-imitation-vs-rl.md).  
**Cheatsheet + quiz:** [How it works](docs/HOW_IT_WORKS.md).  
**AIML depth (phase 7):** [BC + scratch DQN report](docs/phase7/REPORT.md) — BC≈greedy **17.3**; scratch DQN **29.7**; PPO **29.2** (held-out).

### Lunar Lander / Starfall (physics showcase)

![Hard robust PPO](assets/lunar_hard_demo.gif)

| Profile | Mean return (50 eps) | Land rate |
|---------|----------------------|-----------|
| Calm PPO 500k (no wind) | **249.8** | — |
| **Storm robust PPO 1M** (wind DR + tight pad) | **172.6** | **88%** |

Stack: **domain randomization** · **VecNormalize** · **precision-pad shaping** · PPO.  
Live UI **Starfall** (cinematic descent): [`docs/lunar/HARD_ROBUST.md`](docs/lunar/HARD_ROBUST.md) · [`docs/lunar/REPORT.md`](docs/lunar/REPORT.md).

```powershell
python -m rlgamelab.training.train --config configs/ppo_lunar_hard.yaml
python -m rlgamelab.api.app
# http://127.0.0.1:8000/  → Starfall live Box2D + robust PPO
```

Windows: `Box2D==2.3.10` (not `box2d-py`).

## Status

| Phase | Status |
|-------|--------|
| 1 Core agent | Done |
| 2 Viewer / GIF / plots | Done |
| 3 Engineering foundation | Done (CI, Docker, MLflow, vec envs, Maze + guide) |
| 4 RL depth | Done — [phase4 report](docs/phase4/REPORT.md) |
| 5 Product | **Done** — [Pages demo](https://saadamir1.github.io/rl-game-lab/) · API · dashboard · model zoo · [leaderboard](docs/phase5/leaderboard.md) |
| 6 Creative extras | **Done** — personalities · explain API · death heatmap · [phase6 notes](docs/phase6/README.md) |
| Anti-trap depth | **Done** — freespace wins @200k; **1M resume number 30.0±0.73** ([long](docs/phase6/multi_seed_freespace_long.md)) · Pages ONNX updated |
| 7 AIML depth | **Done** — BC + scratch DQN ([report](docs/phase7/REPORT.md)) |
| Lunar Lander | **Done** — PPO 500k · return **249.8** · [report](docs/lunar/REPORT.md) · GIF |

## Setup

```powershell
cd D:\MYAPPS\rl-game-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"
pip install -r requirements.txt
pip install -e .
pre-commit install   # optional local hooks
```

## Train (config-driven)

```powershell
python -m rlgamelab.training.train --config configs/ppo_snake_quick.yaml
python -m rlgamelab.training.train --config configs/ppo_maze_quick.yaml
python -m rlgamelab.training.train --config configs/ppo_lunar.yaml
python -m rlgamelab.training.train --config configs/ppo_maze_quick.yaml --mlflow
# mlflow ui --backend-store-uri logs/mlruns
```

## Viewer / eval

```powershell
python -m rlgamelab.viewer.play --model models/ppo_snake_quick/ppo_snake_best.zip --grid-size 12
python -m rlgamelab.viewer.compare --early models/ppo_snake_quick/checkpoints/ppo_snake_10000_steps.zip --late models/ppo_snake_quick/ppo_snake_best.zip
python -m rlgamelab.evaluation.evaluate --model models/ppo_snake_quick/ppo_snake_best.zip --episodes 10 --grid-size 12
python -m rlgamelab.evaluation.evaluate --model models/ppo_lunar/agent_best.zip --env-id LunarLander-v3 --episodes 50 --seed 10000
python scripts/record_lunar_gif.py --model models/ppo_lunar/agent_best.zip --out assets/lunar_demo.gif
```

## API + dashboard (Phase 5)

```powershell
python -m rlgamelab.api.app
# Dashboard:  http://127.0.0.1:8000/
# OpenAPI:    http://127.0.0.1:8000/docs
```

```powershell
# Predict from state
curl -s -X POST http://127.0.0.1:8000/v1/predict -H "Content-Type: application/json" -d "{\"model_id\":\"ppo_snake_long\",\"state\":{\"grid_size\":10,\"snake\":[[5,4],[5,5],[5,6]],\"food\":[2,2],\"direction\":1,\"steps\":0,\"max_steps\":300}}"
```

Model zoo: [`model_zoo/catalog.yaml`](model_zoo/catalog.yaml). Benchmark: `python -m rlgamelab.evaluation.benchmark_suite`. Details: [`docs/phase5/README.md`](docs/phase5/README.md).

## Phase 6 — personalities + explain + failure map

```powershell
python scripts/train_personalities.py
python -m rlgamelab.evaluation.death_heatmap --episodes 100
# Dashboard shows action-prob bars via POST /v1/explain
```

| Personality | Mean apples (25 eps) |
|-------------|----------------------|
| hunter | **9.8** |
| safe | 4.92 |
| aggressive | 4.88 |

Death heatmap (long PPO, 100 eps): mostly **body** collisions (78) vs wall (18). Asset: `assets/death_heatmap.png`. Notes: [`docs/phase6/README.md`](docs/phase6/README.md).

### Anti-trap (what worked)

Self-collisions were ~78–93% of deaths. Controlled A/B (200k × 3 seeds): only **flood-fill free-space observation** helped.

| Change | Mean apples | Keep? |
|--------|-------------|-------|
| matched baseline | 19.88 ± 2.82 | — |
| free-space + tail dist | **22.72 ± 0.59** | yes |
| body distances / MaskablePPO / trap penalty / high γ | ≤20.2 | no |

Details: [`docs/phase6/anti_trap_study.md`](docs/phase6/anti_trap_study.md). Train: `configs/ppo_snake_freespace.yaml`.

### Leaderboard (held-out seed 50k, n=30)

| Rank | Agent | Mean apples |
|------|-------|-------------|
| 1 | `ppo_snake_long` | **22.07** |
| 2 | greedy | 17.00 |
| 3 | `ppo_snake_quick` | 15.43 |
| 4 | `phase4_ppo` | 8.00 |
| 5 | `phase4_dqn` | 7.67 |
| 6 | random | 0.17 |

## Browser demo (local / re-export)

```powershell
python -m rlgamelab.export.onnx_export --model models/ppo_snake_long/agent_best.zip --out web/models/snake_ppo.onnx --smoke
python -m http.server 8765 --directory web
```

Details: [`web/README.md`](web/README.md).

## Phase 4 studies

```powershell
python scripts/run_phase4.py
python scripts/multi_seed_ppo_vs_greedy.py --seeds 7 42 123 --reuse-existing
```

## Quality

```powershell
ruff check src tests scripts
ruff format --check src tests scripts
pytest -q
```

## Docker

```powershell
docker build -t rlgamelab .
docker run --rm -v ${PWD}/models:/app/models -v ${PWD}/logs:/app/logs rlgamelab
```

## Add a new game

See [`docs/add_a_new_game.md`](docs/add_a_new_game.md). Templates: `envs/example_env.py`, `envs/maze_env.py`.

## License

MIT
