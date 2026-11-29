# 07 — Imitation vs RL (and scratch DQN)

**In short:** Behavioral cloning learns from expert **actions**. RL learns from **rewards**. Scratch DQN is RL written by hand in PyTorch, not via Stable-Baselines3.

## Behavioral cloning (BC)

1. Play games with the **greedy** rule bot.  
2. Save each `(observation, action)` pair.  
3. Train a small MLP with **cross-entropy** (supervised classification).  
4. At test time, pick `argmax` of the predicted action probs.

No reward signal. No PPO. Same `vector_fs` (17) inputs as the Pages agent.

Code: [`src/rlgamelab/imitation/bc.py`](../../src/rlgamelab/imitation/bc.py).

**Snake example:** If greedy always turns toward the apple when safe, BC learns “in this dashboard state, turn right” by copying that label — not by discovering that apples give +1.

## Scratch DQN

- Network estimates **Q(s,a)** (how good each move looks).  
- Act with ε-greedy; store transitions; train on replay minibatches; sync a **target** network.  
- Implemented in [`src/rlgamelab/agents/dqn_scratch.py`](../../src/rlgamelab/agents/dqn_scratch.py).

Eval uses held-out seed base **50000** (train seed **7**) so we do not repeat the phase-4 seed-leak mistake.

## How to read the scores

See the table in [`docs/phase7/REPORT.md`](../phase7/REPORT.md).

Typical pattern:

| Method | What you should expect |
|--------|-------------------------|
| BC | Near **greedy** if cloning worked (high action agreement) |
| Scratch DQN | Can approach greedy with enough steps; usually below long PPO |
| PPO free-space 1M | Best apples on this board (~30) |

## Demo

Brain dropdown may include **BC (greedy)** and **Scratch DQN** ONNX policies. Bars still come from the selected model; they do not retrain in the browser.

## Quiz check

If BC scores ~greedy and PPO scores much higher, what did RL add that imitation alone did not get from the expert?
