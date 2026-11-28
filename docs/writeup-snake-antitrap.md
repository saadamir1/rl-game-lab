# Snake that stops trapping itself

Short portfolio note. Full tables live in [`phase6/anti_trap_study.md`](phase6/anti_trap_study.md) and [`phase6/multi_seed_freespace_long.md`](phase6/multi_seed_freespace_long.md).

## The failure mode

Early PPO agents looked fine on apples, then died the same way: **self-collision**. Death heatmaps showed body hits dominating walls and timeouts. The snake painted itself into a corner and had no signal that a move closed the pocket.

## Five fixes tried (matched 200k steps)

| Idea | Result |
|------|--------|
| Body-distance features | No lift |
| Action masking (MaskablePPO) | No lift |
| Anti-trap reward penalty | No lift |
| Higher γ | No lift |
| **Free-space flood-fill per action + tail distance** (`vector_fs`) | **Only clear win** |

Matched study: freespace **22.7** vs baseline **19.9** mean apples, body deaths **93% → 79%**.

## What shipped

- Obs: 17-dim free-space vector (Pages ONNX matches train).
- Long PPO **1M × 3 seeds:** **30.0 ± 0.73** apples vs greedy **17.7**, vs old vector 1M **20.9**.
- Browser demo: frozen ONNX policy — **no live learning** in the tab.
- Personalities: same score can hide different deaths (safe → timeout; aggressive → self-trap).

## Takeaway

More reward tricks did not fix trapping. **Better state** (how much open space each move leaves) did. Depth over feature sprawl.

**Play:** https://saadamir1.github.io/rl-game-lab/
