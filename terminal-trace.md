# Terminal trace — RL Game Lab

Critical commands for other agents. Keep updated.

## Tool paths

- `gh`: `D:\MYAPPS\tools\gh\gh.exe` (not on system PATH)
- Python: `Python 3.11.9` (`python`)
- Pip cache (prefer D:): `D:\MYAPPS\caches\pip`

## GitHub accounts (machine)

| Login | Use | Notes |
|-------|-----|-------|
| `saadamir1` | **this project** | personal; switch on before push |
| `saadamir-ds` | Innovo office | restore as active after personal work |

```powershell
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir1
# ... personal git push ...
& "D:\MYAPPS\tools\gh\gh.exe" auth switch --user saadamir-ds
```

## 2026-11-28 session — Phase 1 step 1 done

1. Switched active gh → `saadamir1`
2. Created Desktop scaffold (later moved → `D:\MYAPPS\rl-game-lab`)
3. `python -m venv .venv` in project
4. `$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"` then `pip install -r requirements.txt` + `pip install -e .`
5. Verified: torch CPU, device=cpu, imports OK
6. `git init -b main` + **local** `user.email=saadamir070@gmail.com`
7. `gh repo create saadamir1/rl-game-lab --public --source=. --remote=origin --push`
8. Switched active gh → `saadamir-ds` (office safe)

**Repo:** https://github.com/saadamir1/rl-game-lab  
**Initial commit:** `b75b6a9`

### Phase 1 train / eval (same day)

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe -m rlgamelab.training.train --config configs/ppo_snake_quick.yaml
.\.venv\Scripts\python.exe -m rlgamelab.evaluation.evaluate --random --episodes 30 --grid-size 12 --max-steps 400 --seed 100
.\.venv\Scripts\python.exe -m rlgamelab.evaluation.evaluate --model models/ppo_snake_quick/ppo_snake_best.zip --episodes 30 --grid-size 12 --max-steps 400 --seed 100
```

Result: random mean_score 0.43 vs PPO 18.7 (max 30).

### 2026-11-28 — Phase 4

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe scripts\run_phase4.py
# Mid-suite fixes: snake grid obs uint8 + SmallCNN for CnnPolicy
# Outputs: docs/phase4/REPORT.md + *.json
```

### 2026-11-28 — Phase 3

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\ruff.exe check src tests scripts
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m rlgamelab.training.train --config configs/ppo_maze_quick.yaml --mlflow
# If CI workflow push fails (missing workflow scope):
& "D:\MYAPPS\tools\gh\gh.exe" auth refresh -h github.com -s repo,workflow -u saadamir1
```

### 2026-11-28 — Phase 2 assets

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m rlgamelab.evaluation.plot
.\.venv\Scripts\python.exe -m rlgamelab.viewer.play --model models/ppo_snake_quick/ppo_snake_best.zip
.\.venv\Scripts\python.exe scripts/make_phase2_assets.py
```

### 2026-11-28 — move off C:

```powershell
# Desktop copy removed; canonical path:
cd D:\MYAPPS\rl-game-lab
python -m venv .venv
$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```
