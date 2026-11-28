"""Load and query the model zoo catalog."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CATALOG = ROOT / "model_zoo" / "catalog.yaml"


@dataclass
class ZooModel:
    id: str
    name: str
    algorithm: str
    env_id: str
    grid_size: int
    max_steps: int
    obs_mode: str
    total_timesteps: int | None
    sb3_path: Path | None
    onnx_path: Path | None
    tags: list[str]
    default: bool
    meta: dict[str, Any]

    def available(self) -> dict[str, bool]:
        return {
            "sb3": bool(self.sb3_path and self.sb3_path.exists()),
            "onnx": bool(self.onnx_path and self.onnx_path.exists()),
        }

    def has_backend(self) -> bool:
        a = self.available()
        return a["sb3"] or a["onnx"]


def load_catalog(path: Path | None = None) -> list[ZooModel]:
    cat = path or DEFAULT_CATALOG
    raw = yaml.safe_load(cat.read_text(encoding="utf-8"))
    models: list[ZooModel] = []
    for row in raw.get("models", []):
        sb3 = row.get("sb3_path")
        onnx = row.get("onnx_path")
        models.append(
            ZooModel(
                id=str(row["id"]),
                name=str(row.get("name", row["id"])),
                algorithm=str(row.get("algorithm", "PPO")),
                env_id=str(row.get("env_id", "Snake-v0")),
                grid_size=int(row.get("grid_size", 10)),
                max_steps=int(row.get("max_steps", 300)),
                obs_mode=str(row.get("obs_mode", "vector")),
                total_timesteps=(
                    int(row["total_timesteps"]) if row.get("total_timesteps") is not None else None
                ),
                sb3_path=(ROOT / sb3) if sb3 else None,
                onnx_path=(ROOT / onnx) if onnx else None,
                tags=list(row.get("tags") or []),
                default=bool(row.get("default", False)),
                meta={
                    k: v
                    for k, v in row.items()
                    if k
                    not in {
                        "id",
                        "name",
                        "algorithm",
                        "env_id",
                        "grid_size",
                        "max_steps",
                        "obs_mode",
                        "total_timesteps",
                        "sb3_path",
                        "onnx_path",
                        "tags",
                        "default",
                    }
                },
            )
        )
    return models


def list_models(path: Path | None = None) -> list[ZooModel]:
    return load_catalog(path)


def get_model(model_id: str, path: Path | None = None) -> ZooModel:
    for m in load_catalog(path):
        if m.id == model_id:
            return m
    raise KeyError(f"Unknown model_id={model_id}")


def default_model(path: Path | None = None) -> ZooModel:
    models = load_catalog(path)
    for m in models:
        if m.default and m.has_backend():
            return m
    for m in models:
        if m.has_backend():
            return m
    raise RuntimeError("No model zoo entry with an available SB3 or ONNX file")
