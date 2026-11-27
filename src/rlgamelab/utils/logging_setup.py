"""App logging to console + logs/ file. Training metrics stay on TensorBoard."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_logging(
    level: str = "INFO",
    log_dir: str | Path = "logs",
    filename: str = "rlgamelab.log",
) -> Path:
    """Configure root logger once. Returns the log file path."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    file_path = log_path / filename

    root = logging.getLogger()
    if root.handlers:
        # Already configured (e.g. re-import); just bump level
        root.setLevel(getattr(logging, level.upper(), logging.INFO))
        return file_path

    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    file_handler = logging.FileHandler(file_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    logging.getLogger(__name__).info("Logging to %s", file_path.resolve())
    return file_path
