# Phase 5 — product features

| Piece | Status | How |
|-------|--------|-----|
| ONNX browser | Done | https://saadamir1.github.io/rl-game-lab/ |
| REST API | Done | `python -m rlgamelab.api.app` → http://127.0.0.1:8000 |
| Dashboard | Done | same server `/` (API-backed play + human vs AI) |
| Model zoo | Done | `model_zoo/catalog.yaml` |
| Benchmark suite | Done | `python -m rlgamelab.evaluation.benchmark_suite` |
| Human vs AI | Done | Dashboard mode + public ONNX “Play yourself” |

## API

```powershell
python -m rlgamelab.api.app
# OpenAPI: http://127.0.0.1:8000/docs
```

- `GET /health`
- `GET /v1/models`
- `POST /v1/predict` — `{ "observation": [...12 floats] }` or `{ "state": { snake, food, direction, ... } }`

Default model uses committed ONNX when SB3 zips are absent.

## Leaderboard

```powershell
python -m rlgamelab.evaluation.benchmark_suite --episodes 30
# → docs/phase5/leaderboard.md
```
