"""Pydantic request/response models for the serve API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SnakeState(BaseModel):
    """Minimal Snake state → same 12-dim vector obs as the env."""

    grid_size: int = Field(10, ge=4, le=64)
    snake: list[list[int]] = Field(..., min_length=1, description="[[y,x], ...] tail→head")
    food: list[int] = Field(..., min_length=2, max_length=2)
    direction: int = Field(..., ge=0, le=3)
    steps: int = Field(0, ge=0)
    max_steps: int = Field(300, ge=1)


class PredictRequest(BaseModel):
    model_id: str | None = None
    observation: list[float] | None = Field(
        default=None, description="12-dim vector obs (preferred if already computed)"
    )
    state: SnakeState | None = None
    deterministic: bool = True


class PredictResponse(BaseModel):
    action: int
    action_name: Literal["up", "right", "down", "left"]
    model_id: str
    backend: Literal["sb3", "onnx"]


class ExplainResponse(BaseModel):
    action: int
    action_name: Literal["up", "right", "down", "left"]
    action_probs: dict[str, float]
    value: float | None = None
    model_id: str
    backend: Literal["sb3", "onnx"]
    note: str | None = None


class ModelInfo(BaseModel):
    id: str
    name: str
    algorithm: str
    env_id: str
    grid_size: int
    max_steps: int
    obs_mode: str
    total_timesteps: int | None
    tags: list[str]
    available: dict[str, bool]
    meta: dict[str, Any] = Field(default_factory=dict)
    default: bool = False


class HealthResponse(BaseModel):
    status: str
    default_model: str | None
    models_available: int
