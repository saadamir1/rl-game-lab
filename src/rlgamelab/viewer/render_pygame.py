"""Shared pygame drawing helpers for Snake boards."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pygame
from numpy.typing import NDArray

Color = tuple[int, int, int]

BG = (18, 22, 28)
GRID = (32, 38, 48)
SNAKE = (56, 180, 90)
HEAD = (90, 230, 120)
FOOD = (220, 70, 70)
TEXT = (230, 235, 240)
MUTED = (140, 150, 165)
PANEL = (24, 28, 36)


def cell_px(grid_size: int, board_px: int) -> int:
    return max(8, board_px // grid_size)


def draw_board(
    surface: pygame.Surface,
    env: Any,
    *,
    origin: tuple[int, int] = (0, 0),
    board_px: int = 360,
    title: str | None = None,
) -> None:
    """Draw one snake board + HUD into `surface` at `origin`."""
    ox, oy = origin
    g = int(env.unwrapped.grid_size)
    c = cell_px(g, board_px)
    size = c * g

    pygame.draw.rect(surface, PANEL, pygame.Rect(ox, oy, size, size + 48))
    # cells
    for y in range(g):
        for x in range(g):
            r = pygame.Rect(ox + x * c, oy + y * c, c - 1, c - 1)
            pygame.draw.rect(surface, GRID, r)

    fy, fx = env.unwrapped._food
    pygame.draw.rect(
        surface, FOOD, pygame.Rect(ox + fx * c, oy + fy * c, c - 1, c - 1), border_radius=3
    )

    snake: Sequence[tuple[int, int]] = list(env.unwrapped._snake)
    for i, (sy, sx) in enumerate(snake):
        color = HEAD if i == len(snake) - 1 else SNAKE
        pygame.draw.rect(
            surface, color, pygame.Rect(ox + sx * c, oy + sy * c, c - 1, c - 1), border_radius=2
        )

    font = pygame.font.SysFont("consolas", 18)
    small = pygame.font.SysFont("consolas", 14)
    info = env.unwrapped._info() if hasattr(env.unwrapped, "_info") else {}
    score = info.get("score", getattr(env.unwrapped, "_score", 0))
    length = info.get("length", len(snake))
    steps = info.get("steps", getattr(env.unwrapped, "_steps", 0))

    label = title or "Snake"
    surface.blit(font.render(f"{label}", True, TEXT), (ox + 6, oy + size + 6))
    surface.blit(
        small.render(f"score {score}  len {length}  step {steps}", True, MUTED),
        (ox + 6, oy + size + 28),
    )


def surface_to_rgb(surface: pygame.Surface) -> NDArray[np.uint8]:
    """pygame surface → HxWx3 RGB uint8 (for GIF frames)."""
    arr = pygame.surfarray.array3d(surface)
    # pygame is (w, h, 3); convert to (h, w, 3)
    return np.transpose(arr, (1, 0, 2)).astype(np.uint8)
