# Terminal trace — RL Game Lab

Critical commands for other agents. Keep updated.

## Tool paths

- Python: `Python 3.11.9` (`python`)
- Pip cache (prefer D:): `D:\MYAPPS\caches\pip`
- Private machine notes (gh dual-login, local tool paths): `local/gh-and-machine.md` (gitignored)

## 2026-11-28 session — Phase 1 step 1 done

1. Created Desktop scaffold (later moved → `D:\MYAPPS\rl-game-lab`)
2. `python -m venv .venv` in project
3. `$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"` then `pip install -r requirements.txt` + `pip install -e .`
4. Verified: torch CPU, device=cpu, imports OK
5. `git init -b main` + local personal git identity; public repo under `@saadamir1`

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

### 2026-11-28 — Phase 5 API / dashboard / suite

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m rlgamelab.evaluation.benchmark_suite --episodes 30
.\.venv\Scripts\python.exe -m rlgamelab.api.app --port 8000
# → http://127.0.0.1:8000/  and  /docs
```

### 2026-11-28 — 3-seed + ONNX browser

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe scripts\multi_seed_ppo_vs_greedy.py --seeds 7 42 123 --reuse-existing
.\.venv\Scripts\python.exe -m rlgamelab.export.onnx_export --model models\ppo_snake_long\agent_best.zip --out web\models\snake_ppo.onnx --smoke
.\.venv\Scripts\python.exe -m http.server 8765 --directory web
# → http://127.0.0.1:8765/
```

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
