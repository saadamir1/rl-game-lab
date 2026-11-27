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

## 2026-11-28 session

1. Switched active gh → `saadamir1`
2. Created Desktop scaffold `C:\Users\DELL\Desktop\rl-game-lab`
3. `python -m venv .venv` in project
4. `$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"` then `pip install -r requirements.txt` + `pip install -e .`
5. `git init` + local user.email/name personal
6. `gh repo create saadamir1/rl-game-lab --private/--public` + push
7. Switched active gh → `saadamir-ds` (office safe)
