# Project: RL Game Lab (starting with Snake)

## Vision
A reusable platform to train, compare, explain, and showcase game-playing RL agents. It starts as a Snake agent, but the foundation is built so new games, algorithms, and features plug in easily. Long term it can become a portfolio flagship, a teaching tool, or a product.

No fixed deadline. Work in phases, in order. Finish each step properly before the next.

## How to use this file (for Cursor)
This is a guide, not a strict contract. Use your own judgment. If you see a better design, a simpler approach, or a mistake in this plan, say so briefly and go with the better option. Keep the goals and foundation principles; the details are flexible.

Working style:
- Build step by step. Test each step, then tell me how to run it and what to expect.
- Before big steps, give a short plan (a few lines) and then proceed.
- Do not build later phases until I ask.
- Keep code clean, typed, readable, and simple. Avoid over-engineering.
- Make small, meaningful commits.
- Explain key RL concepts briefly when you introduce them, so I learn while building.
- Flag trade-offs and anything that may break on another machine.
- Keep a progress log in `PROGRESS.md` at the project root. After each step, add a short entry: date, what was done, key decisions and why, results (scores, metrics), problems hit, and the next step. Read it at the start of each session so work continues smoothly across laptops and days.

## Foundation principles (keep these from day one)
- **Env-agnostic design:** the training, evaluation, and viewer code must work with any Gymnasium env, not just Snake.
- **Config-driven:** all settings (grid size, rewards, algorithm, hyperparameters, seed) live in config files, not hard-coded.
- **Reproducible:** fixed seeds, saved configs next to every model, pinned dependencies.
- **Modular:** env, agents, training, evaluation, and UI are separate packages.
- **Tested:** unit tests for the environment logic and reward rules.
- **Device-agnostic:** the same code must run on a machine with a GPU (office laptop, NVIDIA RTX A2000, 4 GB VRAM) and on one without (personal laptop). Auto-detect the device (CUDA if available, else CPU) with a config override (`device: auto | cpu | cuda`). Never hard-code a device. Log which device is used.
- **Logged:** use Python's `logging` module (not print) for app messages: device used, config loaded, training start/end, checkpoint saves, errors. Log levels (INFO/DEBUG), also write to a file in `logs/`. Training metrics are tracked separately (TensorBoard now, MLflow or W&B later).
- **Documented:** README plus short docs for each module.

## Device notes
- Small MLP policies (the Snake vector observation) often train faster on CPU. Default to CPU for those and benchmark both.
- Use GPU where it helps: CNN policies on grid images, from-scratch PyTorch agents, bigger networks, many parallel envs.
- Keep memory use under 4 GB VRAM.
- Results must be reproducible across devices as far as possible (seeds), and models must load on either device.

## Stack
- Python 3.10+, gymnasium, stable-baselines3 (PPO, DQN), numpy
- pygame (viewer), matplotlib (plots)
- Later: PyTorch, Hydra or YAML configs, Optuna, MLflow or Weights & Biases, FastAPI, Docker, pytest, ruff, GitHub Actions, ONNX

## Folder structure
```
rl-game-lab/
  README.md
  PROJECT.md
  pyproject.toml          # or requirements.txt
  configs/                # yaml configs per experiment
  src/rlgamelab/
    envs/
      snake_env.py        # custom Gymnasium env
      registry.py         # register envs so new games plug in
    agents/               # algorithm wrappers
    training/
      train.py
      callbacks.py
    evaluation/
      evaluate.py
      benchmark.py
    viewer/
      play.py             # pygame viewer
    utils/
  tests/
  models/                 # saved models (gitignored if large)
  logs/
  assets/                 # GIFs, plots, screenshots
  docs/
```

---

## PHASE 1: Core agent
1. Set up project, venv, dependencies, git repo, .gitignore.
2. Build `snake_env.py` (see env spec). Test with random actions.
3. Run Gymnasium `check_env`.
4. Write `train.py` with PPO. Confirm score improves over random.
- **End of Phase 1:** create a short `.cursor/rules` file (about 15 lines) from this project's conventions: structure, config-driven design, device-agnostic code, testing, and code style. This keeps later sessions consistent.

## PHASE 2: Demo and polish
5. `evaluate.py`: run N episodes, print mean/max score.
6. `play.py`: pygame viewer, choose any checkpoint, show score on screen.
7. Compare early vs final checkpoint side by side.
8. `plot.py`: smoothed learning curve saved to assets/.
9. Record a GIF of the final agent.
10. README with GIF, curve, and run instructions.

## PHASE 3: Engineering foundation (resume value)
11. Config system (YAML or Hydra). One command per experiment: `python train.py --config configs/ppo_snake.yaml`.
12. Unit tests with pytest (env movement, collision, food, reward).
13. Linting and formatting (ruff), type hints, pre-commit hooks.
14. GitHub Actions CI: run tests and lint on every push.
15. Dockerfile so anyone can run it with one command.
16. Experiment tracking with MLflow or Weights & Biases (metrics, configs, models).
17. Vectorized environments for faster training.
18. **New-game readiness:**
    - Env registry: adding a game means adding one env file and registering its name.
    - A tiny example env (`envs/example_env.py`) as a copy-paste starting point.
    - `docs/add_a_new_game.md`: step-by-step guide (define observation, actions, rewards, register, add config, train).
    - A test that checks any registered env passes Gymnasium `check_env`.
    - Prove it: add a second simple game (e.g. Flappy Bird or a grid maze) using only the guide.

## PHASE 4: RL depth (learning)
19. Compare PPO vs DQN vs A2C. Auto-generate a comparison report and chart.
20. Hyperparameter tuning with Optuna. Log the best config and the improvement.
21. Reward shaping study: run several reward designs and document which works and why.
22. Observation study: vector observation vs grid image (CNN policy). Compare.
23. Implement one algorithm from scratch in PyTorch (start with DQN, later PPO). Verify it against Stable-Baselines3.
24. Curriculum learning: start on a small grid, then grow it. Measure the gain.
25. Add a rule-based baseline (e.g. shortest path to food) and a random baseline. Benchmark the RL agent against them.

## PHASE 5: Product features
26. **Benchmark suite:** one command runs all agents over fixed seeds and outputs a leaderboard table.
27. **Human vs AI mode:** play Snake yourself, compare your score with the agent.
28. **Model zoo:** saved agents with metadata (algorithm, score, training steps, config).
29. **Web dashboard** (Streamlit or FastAPI + simple frontend): pick a model, watch it play, see its stats and learning curve.
30. **Run in the browser:** export the trained policy to ONNX and run it with onnxruntime-web, so anyone can try the agent from a link without installing anything. This is a strong demo for sharing and marketing.
31. **REST API (FastAPI):** send a game state, get the agent's action. Shows how a trained model is served.

## PHASE 6: Out-of-the-box ideas (pick what looks fun)
- **Agent personalities:** train aggressive, safe, and greedy agents by changing reward weights. Let users pick one.
- **Explainability:** show a heatmap of what the agent "sees" or its action probabilities and value estimate for each frame. Helps people understand why it moved.
- **Self-play multi-snake:** two or more snakes compete in the same arena. Introduces multi-agent RL.
- **Adaptive difficulty:** an AI opponent that adjusts to the human's skill level.
- **Automated game testing:** use agents to find bugs and unbalanced rules in a game. This is a real industry use of RL.
- **Plug-in games:** add a second game (Flappy Bird, Pong, Tetris-lite) using the same pipeline to prove the platform is general.
- **Failure analysis:** auto-detect where agents die most and show a death heatmap.
- **Imitation learning:** record human play and train an agent to copy it, then fine-tune with RL.

## Resume bullets this project can earn
- Built a modular RL platform with custom Gymnasium environments and a config-driven training pipeline.
- Benchmarked PPO, DQN, and A2C; tuned with Optuna and improved average score by X%.
- Implemented DQN from scratch in PyTorch and validated against Stable-Baselines3.
- Set up CI/CD with GitHub Actions, Docker, tests, and experiment tracking.
- Deployed trained agents through a FastAPI service and in-browser ONNX demo.
- Added explainability tools and multi-agent self-play.

## Possible product directions (for later)
- **Teaching tool:** an interactive RL playground for students and bootcamps.
- **Game AI service:** train NPC or opponent agents for small game studios.
- **Automated playtesting:** agents that test game balance and find bugs.
- **Open source project:** a clean, well-documented repo that can attract stars and contributors.

## Definition of done per phase
- Phase 1-2: agent clearly beats random, one command to train and one to play, README with GIF.
- Phase 3: CI is green, tests pass, Docker image runs.
- Phase 4: written comparison report with charts.
- Phase 5: a shareable demo link or dashboard.
