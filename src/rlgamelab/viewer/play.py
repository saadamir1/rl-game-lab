"""
Pygame viewer — watch a trained (or random) Snake agent.

Usage:
  python -m rlgamelab.viewer.play --model models/ppo_snake_quick/ppo_snake_best.zip
  python -m rlgamelab.viewer.play --random --fps 8
  python -m rlgamelab.viewer.play --model ... --gif assets/snake_demo.gif --episodes 1

Controls: ESC / window close to quit. Space = pause.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import gymnasium as gym
import pygame
from stable_baselines3 import PPO

from rlgamelab.envs import register_envs
from rlgamelab.utils.logging_setup import setup_logging
from rlgamelab.viewer.gif_util import save_gif
from rlgamelab.viewer.render_pygame import BG, draw_board, surface_to_rgb

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Snake with a checkpoint or random")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--grid-size", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--board-px", type=int, default=420)
    parser.add_argument("--episodes", type=int, default=0, help="0 = loop forever")
    parser.add_argument("--gif", type=Path, default=None, help="Save GIF then exit")
    parser.add_argument("--gif-max-frames", type=int, default=400)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    if not args.random and args.model is None:
        raise SystemExit("Pass --model PATH or --random")

    register_envs()
    env = gym.make("Snake-v0", grid_size=args.grid_size, max_steps=args.max_steps)
    model = None if args.random else PPO.load(str(args.model))

    pygame.init()
    pygame.display.set_caption("RL Game Lab — Snake")
    board = args.board_px
    screen = pygame.display.set_mode((board + 24, board + 72))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)

    frames: list = []
    ep = 0
    paused = False
    obs, info = env.reset(seed=args.seed)
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused

        if not paused:
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))

        screen.fill(BG)
        title = "RANDOM" if model is None else Path(args.model).stem  # type: ignore[arg-type]
        draw_board(screen, env, origin=(12, 12), board_px=board, title=title)
        hint = font.render("Space=pause  Esc=quit", True, (120, 130, 145))
        screen.blit(hint, (12, board + 52))
        pygame.display.flip()

        if args.gif is not None:
            frames.append(surface_to_rgb(screen))
            if len(frames) >= args.gif_max_frames:
                running = False

        if not paused and (terminated or truncated):
            logger.info(
                "episode %d score=%s length=%s steps=%s",
                ep + 1,
                info.get("score"),
                info.get("length"),
                info.get("steps"),
            )
            ep += 1
            if args.episodes and ep >= args.episodes:
                running = False
            elif args.gif is None or ep < max(1, args.episodes or 1):
                obs, info = env.reset(seed=args.seed + ep)

        clock.tick(args.fps)

    if args.gif is not None and frames:
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        save_gif(frames, args.gif, fps=args.fps)
        logger.info("Wrote GIF %s (%d frames)", args.gif.resolve(), len(frames))

    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
