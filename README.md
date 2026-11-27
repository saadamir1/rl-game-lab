# RL Game Lab

Reusable platform to **train, compare, explain, and showcase** game-playing RL agents.

Starts with **Snake**, plus a **Maze** env to prove new games plug in cleanly.

> Personal portfolio project by [Saad Amir](https://github.com/saadamir1)

**Repo:** https://github.com/saadamir1/rl-game-lab

## Demo (Snake)

![Trained PPO Snake](assets/snake_demo.gif)

| Agent | Mean apples (30 eps, grid 12) | Max |
|-------|-------------------------------|-----|
| Random | 0.43 | 3 |
| PPO 40k steps (best) | **18.7** | **30** |

![Eval learning curve](assets/learning_curve.png)

![Early vs best](assets/compare_early_vs_final.gif)

## Status

| Phase | Status |
|-------|--------|
| 1 Core agent | Done |
| 2 Viewer / GIF / plots | Done |
| 3 Engineering foundation | Done (CI, Docker, MLflow, vec envs, Maze + guide) |
| 4 RL depth | **Done** — [phase4 report](docs/phase4/REPORT.md) (algos, Optuna, shaping, CNN, curriculum, scratch DQN) |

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
# Snake (vectorized n_envs from YAML)
python -m rlgamelab.training.train --config configs/ppo_snake_quick.yaml

# Maze (second game)
python -m rlgamelab.training.train --config configs/ppo_maze_quick.yaml

# With MLflow (logs under logs/mlruns)
python -m rlgamelab.training.train --config configs/ppo_maze_quick.yaml --mlflow
# mlflow ui --backend-store-uri logs/mlruns
```

## Viewer / eval

```powershell
python -m rlgamelab.viewer.play --model models/ppo_snake_quick/ppo_snake_best.zip --grid-size 12
python -m rlgamelab.viewer.compare --early models/ppo_snake_quick/checkpoints/ppo_snake_10000_steps.zip --late models/ppo_snake_quick/ppo_snake_best.zip
python -m rlgamelab.evaluation.evaluate --model models/ppo_snake_quick/ppo_snake_best.zip --episodes 10 --grid-size 12
```

## Phase 4 studies

```powershell
# Full condensed suite → docs/phase4/REPORT.md
python scripts/run_phase4.py

# Or individually:
python -m rlgamelab.evaluation.compare_algos --timesteps 20000
python -m rlgamelab.evaluation.reward_obs_study --timesteps 12000
python -m rlgamelab.training.optuna_tune --trials 5 --timesteps 10000
python -m rlgamelab.training.curriculum --steps-each 12000
python -m rlgamelab.training.train_scratch_dqn --timesteps 15000
```

Extra configs: `configs/dqn_snake_quick.yaml`, `configs/a2c_snake_quick.yaml`.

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
# or: docker compose run --rm train
```

## Add a new game

See [`docs/add_a_new_game.md`](docs/add_a_new_game.md). Templates: `envs/example_env.py`, `envs/maze_env.py`.

## GitHub note (personal vs office)

```powershell
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir1
git push
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir-ds
```

## License

MIT
