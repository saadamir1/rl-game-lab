"""Save RGB frames as an animated GIF (Pillow — already a dependency)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image


def save_gif(
    frames: Sequence[NDArray[np.uint8]],
    path: Path | str,
    fps: int = 10,
) -> Path:
    if not frames:
        raise ValueError("no frames to save")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE) for f in frames]
    duration_ms = max(20, int(1000 / max(1, fps)))
    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out
