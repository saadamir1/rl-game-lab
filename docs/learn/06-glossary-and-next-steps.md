# 06 — Glossary and next steps

**In short:** One place for terms used in this repo, plus pointers to go deeper or add a new game.

## Glossary

| Term | Meaning here |
|------|----------------|
| **Action** | One of four moves: up, right, down, left |
| **Episode** | One game from start to terminal |
| **Environment** | Snake rules (`SnakeEnv`) |
| **Gamma (γ)** | Discount on future reward (RL). *Not* XGBoost’s gamma |
| **Held-out eval** | Test games with seeds unused in training |
| **Hyperparameter** | Setting chosen before training (lr, gamma, …) |
| **Observation** | Feature vector the policy reads each step |
| **ONNX** | Exported frozen network for inference |
| **Optuna** | Tool that searches hyperparameters |
| **Personality** | Same algo/obs, different reward → different habits |
| **Policy** | Net mapping observation → action probabilities |
| **PPO** | Proximal Policy Optimization — training algorithm |
| **Reward** | Scalar feedback after a step |
| **Seed** | Starting number for pseudo-random sequences |
| **vector_fs** | 17-dim obs with free-space + tail distance |
| **Weights** | Learned parameters inside the network |

## Name clash: gamma

- **RL gamma** = future discount (this project).  
- **XGBoost gamma** = min loss reduction to split a tree.  
- **SVM RBF gamma** = kernel width.  

Same word, different ideas. Innovo reorder / demand work is mostly **supervised** — RL gamma does not appear unless you frame a sequential control problem.

## Next steps for learners

1. Answer the 5 questions in [`docs/HOW_IT_WORKS.md`](../HOW_IT_WORKS.md) in your own words.  
2. Open `snake_env.py` and find `_food_reward`, free-space helpers, and `vector_fs`.  
3. Switch **Brain** on the [live demo](https://saadamir1.github.io/rl-game-lab/) — Final vs Early vs Safe — and watch death style change.  
4. Read [`docs/writeup-snake-antitrap.md`](../writeup-snake-antitrap.md) for the full anti-trap story.

## Add a new game

Follow the Maze pattern and any `docs/` add-game notes in the repo: register a Gymnasium env, add a YAML config, train with the same `train.py` entrypoint, export ONNX if you want a browser demo.

## Further reading (external)

- Stable-Baselines3 docs (PPO)  
- Gymnasium documentation  
- Sutton & Barto, *Reinforcement Learning: An Introduction* (free online) — chapters on returns and TD  

## Doc map

| File | Topic |
|------|--------|
| [`00-overview.md`](00-overview.md) | What / results / pipeline |
| [`01-rl-basics.md`](01-rl-basics.md) | RL vs other ML |
| [`02-how-training-works.md`](02-how-training-works.md) | PPO, gamma, seeds |
| [`03-project-design.md`](03-project-design.md) | Obs, reward, folders |
| [`04-experiments-and-results.md`](04-experiments-and-results.md) | Numbers and lessons |
| [`05-tools-and-deployment.md`](05-tools-and-deployment.md) | Stack and hosting |
| This file | Glossary + next |
