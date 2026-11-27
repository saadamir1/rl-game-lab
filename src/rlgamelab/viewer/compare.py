"""
Side-by-side early vs final checkpoint.

Usage:
  python -m rlgamelab.viewer.compare \\
    --early models/ppo_snake_quick/checkpoints/ppo_snake_10000_steps.zip \\
    --late  models/ppo_snake_quick/ppo_snake_best.zip \\
    --gif assets/compare_early_vs_final.gif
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
from rlgamelab.viewer.render_pygame import BG, TEXT, draw_board, surface_to_rgb

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two Snake checkpoints side by side")
    parser.add_argument("--early", type=Path, required=True)
    parser.add_argument("--late", type=Path, required=True)
    parser.add_argument("--grid-size", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--board-px", type=int, default=320)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--gif", type=Path, default=None)
    parser.add_argument("--gif-max-frames", type=int, default=350)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    register_envs()

    left = gym.make("Snake-v0", grid_size=args.grid_size, max_steps=args.max_steps)
    right = gym.make("Snake-v0", grid_size=args.grid_size, max_steps=args.max_steps)
    m_early = PPO.load(str(args.early))
    m_late = PPO.load(str(args.late))

    pygame.init()
    pygame.display.set_caption("RL Game Lab — early vs final")
    gap = 24
    board = args.board_px
    w = board * 2 + gap + 36
    h = board + 100
    screen = pygame.display.set_mode((w, h))
    clock = pygame.time.Clock()
    title_font = pygame.font.SysFont("consolas", 20)

    frames: list = []
    ep = 0
    obs_l, _ = left.reset(seed=args.seed)
    obs_r, _ = right.reset(seed=args.seed)  # same seed → same food start
    done_l = done_r = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        if not done_l:
            a, _ = m_early.predict(obs_l, deterministic=True)
            obs_l, _, term, trunc, info_l = left.step(int(a))
            done_l = term or trunc
        else:
            info_l = left.unwrapped._info()

        if not done_r:
            a, _ = m_late.predict(obs_r, deterministic=True)
            obs_r, _, term, trunc, info_r = right.step(int(a))
            done_r = term or trunc
        else:
            info_r = right.unwrapped._info()

        screen.fill(BG)
        screen.blit(title_font.render("Early (10k) vs Best", True, TEXT), (18, 10))
        draw_board(
            screen,
            left,
            origin=(12, 40),
            board_px=board,
            title=f"EARLY  score={info_l.get('score', 0)}",
        )
        draw_board(
            screen,
            right,
            origin=(12 + board + gap, 40),
            board_px=board,
            title=f"BEST   score={info_r.get('score', 0)}",
        )
        pygame.display.flip()

        if args.gif is not None:
            frames.append(surface_to_rgb(screen))
            if len(frames) >= args.gif_max_frames:
                running = False

        if done_l and done_r:
            logger.info(
                "episode %d early_score=%s best_score=%s",
                ep + 1,
                info_l.get("score"),
                info_r.get("score"),
            )
            ep += 1
            if ep >= args.episodes:
                # hold last frame a moment for GIF
                if args.gif is not None:
                    for _ in range(min(15, args.gif_max_frames - len(frames))):
                        frames.append(surface_to_rgb(screen))
                running = False
            else:
                obs_l, _ = left.reset(seed=args.seed + ep)
                obs_r, _ = right.reset(seed=args.seed + ep)
                done_l = done_r = False

        clock.tick(args.fps)

    if args.gif is not None and frames:
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        save_gif(frames, args.gif, fps=args.fps)
        logger.info("Wrote GIF %s (%d frames)", args.gif.resolve(), len(frames))

    left.close()
    right.close()
    pygame.quit()


if __name__ == "__main__":
    main()
