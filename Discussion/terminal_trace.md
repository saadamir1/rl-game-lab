# Terminal trace — RL Game Lab

Keep short. Newest on top. For other agents / resume.

## 2026-11-28 — Phase 6 train + heatmap

```powershell
cd D:\MYAPPS\rl-game-lab
.\.venv\Scripts\python.exe -m rlgamelab.evaluation.death_heatmap --episodes 100
# → assets/death_heatmap.png · docs/phase6/death_heatmap.json (exit 0)
.\.venv\Scripts\python.exe scripts\train_personalities.py
# → models/ppo_snake_{aggressive,safe,hunter}/ · docs/phase6/personalities.json (exit 0)
.\.venv\Scripts\python.exe -m pytest tests/ -q
# → 20 passed
```

Caches: `$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"` (prefer D:, not C:).
