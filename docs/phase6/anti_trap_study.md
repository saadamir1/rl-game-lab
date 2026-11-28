# Anti-trap study (self-collision)

Matched budget: **200,000** steps × seeds `[7, 42, 123]`, held-out n=50.
Eval apples under **sparse** reward (fair compare). One change at a time.

| Variant | Mean apples ± stdev | Body death % | Mean steps | Keep? |
|---------|---------------------|--------------|------------|-------|
| `baseline` | 19.88 ± 2.82 | 93 | 155.6 | — |
| `freespace` | **22.72 ± 0.59** | **79** | **188.2** | **yes** |
| `bodydist` | 18.14 ± 3.25 | 78 | 148.5 | no |
| `maskable` | 18.11 ± 1.92 | 80 | 169.0 | no |
| `antitrap` | 20.16 ± 0.11 | 94 | 156.2 | no |
| `high_gamma` | 18.94 ± 1.63 | 92 | 149.0 | no |

## Takeaway

Flood-fill free space per move + tail distance (`obs_mode=vector_fs`) is the only clear win:
~**+2.8 apples**, lower body-death rate, longer survival. Other levers did not beat matched baseline.

Death heatmap (100 eps, seed 42): baseline body **88** / wall 6 / timeout 6 → freespace body **85** / wall 9 / timeout 6  
(assets: `death_heatmap_baseline_200k.png`, `death_heatmap_freespace.png`).

Config: `configs/ppo_snake_freespace.yaml`. Raw: `anti_trap_study.json`.

## Personality check (scores alone lied)

| Agent | Apples | Steps | Body% | Wall% | Timeout% |
|-------|--------|-------|-------|-------|----------|
| aggressive | 6.60 | 81 | 80 | 14 | 6 |
| safe | 5.32 | **291** | **2** | 10 | **88** |
| hunter | 9.46 | 67 | 96 | 4 | 0 |

Safe ≈ aggressive on apples, but safe mostly **survives until timeout**; hunter/aggressive **self-trap**. See `personality_behavior.md`.
