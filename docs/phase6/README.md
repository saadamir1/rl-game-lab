# Phase 6 — creative extras

| Feature | What | How |
|---------|------|-----|
| Personalities | aggressive / safe / hunter reward styles | configs + short PPO trains |
| Explainability | action probabilities + value | `POST /v1/explain` · dashboard bars |
| Failure analysis | death heatmap | `python -m rlgamelab.evaluation.death_heatmap` |
| Anti-trap | free-space obs wins A/B | [`anti_trap_study.md`](anti_trap_study.md) |
| Write-up | death → 5 fixes → freespace → 1M | [`../writeup-snake-antitrap.md`](../writeup-snake-antitrap.md) |
| (Parked) | multi-snake self-play, imitation, adaptive difficulty | later picks |

## Personalities

| Mode | Food | Death | Shaping |
|------|------|-------|---------|
| aggressive | +2 | −0.5 | — |
| safe | +0.5 | −3 | +0.01/step alive |
| hunter | +1 | −1 | strong progress to food |

```powershell
python scripts/train_personalities.py
```

## Explain

```powershell
curl -s -X POST http://127.0.0.1:8000/v1/explain -H "Content-Type: application/json" -d "{\"model_id\":\"ppo_snake_long\",\"observation\":[0,0,0,0,0,1,0,0,0.2,-0.1,0.03,1]}"
```

SB3 weights → soft probs + value. ONNX-only → one-hot note.

## Death heatmap

```powershell
python -m rlgamelab.evaluation.death_heatmap --episodes 100
# → assets/death_heatmap.png · docs/phase6/death_heatmap.json
```
