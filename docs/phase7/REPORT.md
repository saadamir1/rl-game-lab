# Phase 7 — AIML depth (imitation + scratch DQN)

Close-out slice: two learning methods beyond SB3 PPO defaults.  
Same board: grid 10, `vector_fs` (17), sparse apples, **held-out** eval seed base **50000**, n=50.

## Results

| Agent | Method | Mean apples | Notes |
|-------|--------|-------------|-------|
| Random | baseline | 0.10 | — |
| Greedy | rule | 17.66 | Expert for BC |
| BC (greedy) | supervised imitation | **17.32** | action agree vs greedy 0.996 |
| Scratch DQN | from-scratch PyTorch | **29.74** | train seed 7; eval 50000+ |
| PPO free-space 1M | SB3 PPO | 29.20 | Resume agent |

Raw JSON: [`aiml_depth_results.json`](aiml_depth_results.json).

## What this proves

1. **Imitation ≠ RL.** BC copies greedy from `(obs, action)` labels (99.6% action agree). Score tracks greedy (~17). It does **not** invent better-than-expert play.
2. **From-scratch DQN is real ML work** — replay buffer, target net, epsilon-greedy on `vector_fs`. Fair held-out seeds (train from seed 7; eval 50000+). At 200k steps it reached **~29.7** apples — on par with the SB3 PPO 1M resume number on this eval.
3. **Honest eval** matters more than a flashy number (phase 4 seed-leak lesson).

## Files

| Piece | Path |
|-------|------|
| BC collect/train/eval/ONNX | `src/rlgamelab/imitation/bc.py` |
| Scratch DQN | `src/rlgamelab/agents/dqn_scratch.py` |
| Orchestrator | `scripts/run_phase7_aiml_depth.py` |
| Learner page | [`../learn/07-imitation-vs-rl.md`](../learn/07-imitation-vs-rl.md) |
| Demo brains | `web/models/brains.json` (`bc_greedy`, optional `scratch_dqn`) |

## Park

After this report, Snake AIML depth for portfolio is **closed**. Next learning project should be a new domain (e.g. supervised tabular), not more Snake UI.
