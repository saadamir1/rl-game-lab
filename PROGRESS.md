# Progress log

Read this at the start of each session. Newest entries on top.

---

## 2026-11-28 — Phase 3: engineering foundation

**Done**
- Config deep-merge (`utils/config.py`); train reads `env.id`, `n_envs`, `vec_env`, tracking flags.
- Vectorized envs (DummyVecEnv / SubprocVecEnv) — maze smoke used `n_envs=4` (~1k+ FPS).
- MLflow optional (`--mlflow` / `tracking.mlflow`) → `logs/mlruns`.
- Ruff + pre-commit config; 15 pytest (Snake, Maze, ExampleCatch, registry `check_env`, config).
- GitHub Actions CI (lint + format + pytest).
- Dockerfile + docker-compose.
- New-game readiness: `example_env.py`, `Maze-v0`, `docs/add_a_new_game.md`.
- Maze quick train: eval mean reward **0.93** (goal in 8 steps).

**Note**
- Personal `gh` token may lack `workflow` scope — if CI file push fails, refresh scopes for `saadamir1`.

**Next**
- Phase 4 when asked (PPO vs DQN vs A2C, Optuna, …).

---

## 2026-11-28 — Phase 2: viewer, plot, GIFs

**Done**
- `viewer/play.py` — pygame window, score/len/step HUD, pause/quit, optional `--gif`.
- `viewer/compare.py` — early (10k) vs best side-by-side + GIF.
- `evaluation/plot.py` — smoothed eval curve from `evaluations.npz` → `assets/learning_curve.png`.
- Demo assets: `snake_demo.gif` (score 26), `compare_early_vs_final.gif` (seed 23), learning curve.
- README embeds GIFs + curve; `scripts/make_phase2_assets.py` regenerates them.

**Key decisions**
- Pillow GIF (no extra dep). Shared `render_pygame.py` for play + compare.
- Commit small assets; keep `models/` gitignored.

**Next**
- Phase 3 when asked (YAML polish already started; CI/Docker/tests expansion).

---

## 2026-11-28 — Moved project Desktop → D: (C: nearly full)

**Done**
- Copied repo to `D:\MYAPPS\rl-game-lab` (git history + models kept).
- Deleted `C:\Users\DELL\Desktop\rl-game-lab` (~855 MB was almost all `.venv`).
- Recreated `.venv` on D: with pip cache at `D:\MYAPPS\caches\pip`.
- Updated README / milestones / terminal-trace paths.

**Why**
- C: had ~4.7 GB free; D: had ~211 GB free.

**Next**
- Open this folder in Cursor from `D:\MYAPPS\rl-game-lab` (old Desktop path is gone).
- Phase 2 still waiting for ask.

---

## 2026-11-28 — Phase 1 complete (env + PPO beats random)

**Done**
- `SnakeEnv` (Gymnasium): 12-dim vector obs, Discrete(4), rewards +1 food / −1 death, reverse ignored.
- `register_envs()` → `Snake-v0`.
- `check_env` + 8 pytest cases (all passed).
- Random smoke script; PPO `train.py` + `evaluate.py`; YAML configs.
- Quick train 40k steps (grid 12, CPU, ~70s): eval mean reward −0.6 → **17.6**.
- Held-out eval 30 eps: random mean apples **0.43** (max 3) vs PPO best **18.7** (max 30).
- `.cursor/rules/rl-game-lab.mdc` added.

**Key decisions**
- Vector obs (not grid image) for Phase 1 MLP — simpler + CPU-friendly.
- Truncation via env `max_steps` (not gym wrapper) so info stays consistent.
- Models gitignored; only code/configs committed.

**RL notes for learning**
- Env = step loop returning obs, reward, terminated, truncated, info.
- PPO = clipped policy updates (SB3); stable default for continuous training on discrete actions.

**Next (Phase 2 — wait for ask)**
- `play.py` pygame viewer, plots, GIF, README polish.

---

## 2026-11-28 — Phase 1 step 1: project scaffold

**Done**
- Created project at `C:\Users\DELL\Desktop\rl-game-lab` (Desktop, not MYAPPS).
- Folder layout per `PROJECT.md` (envs/agents/training/evaluation/viewer/utils, configs, tests, models, logs, assets, docs).
- Copied `PROJECT.md` from Downloads.
- Added `pyproject.toml`, `requirements.txt`, `.gitignore`, README.
- Device helper (`utils/device.py`) + logging helper (`utils/logging_setup.py`) from day one.
- Git init with **local** personal identity only (`saadamir070@gmail.com` / Saad Amir). Global office git config left unchanged.
- GitHub repo under **@saadamir1** (personal). Office account `saadamir-ds` switched back to active after push.
- Discussion Area + Milestones + terminal-trace started.

**Key decisions**
- Desktop location (user request) instead of `D:\MYAPPS`.
- Pip cache directed to `D:\MYAPPS\caches\pip` to spare C: drive.
- YAML configs later (Phase 3); no Hydra yet — keep Phase 1 simple.
- Python 3.11.9 on this machine (meets ≥3.10).

**Results**
- Import OK: gymnasium 1.0.0, SB3, pygame, torch **2.15.0+cpu**, package `rlgamelab` 0.1.0.
- Device helper: `auto` → **cpu** (pip installed CPU torch wheel; CUDA build can be added later for RTX A2000).
- Remote: https://github.com/saadamir1/rl-game-lab (public) · commit `b75b6a9` as `Saad Amir <saadamir070@gmail.com>`.
- Office restored: active gh = `saadamir-ds`; global email still `saad.amir@innovotechnologies.com`; Innovo portal branch untouched.

**Problems**
- System `gh` not on PATH; using `D:\MYAPPS\tools\gh\gh.exe`.
- Slow pip (torch ~127 MB) + a couple resume retries — OK eventually.
- Before future pushes to this repo: switch `gh` → `saadamir1`, push, switch back to `saadamir-ds`.

**Next**
- Phase 1 step 2: build `snake_env.py`, random-action smoke test.
- Then Gymnasium `check_env`, then PPO `train.py`.
