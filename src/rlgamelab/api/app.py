"""
FastAPI serve layer for RL Game Lab.

Usage:
  python -m rlgamelab.api.app
  uvicorn rlgamelab.api.app:app --reload --port 8000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rlgamelab.api.inference import ModelServer
from rlgamelab.api.obs_from_state import vector_obs_from_state
from rlgamelab.api.schemas import (
    ExplainResponse,
    HealthResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
)
from rlgamelab.utils.logging_setup import setup_logging
from rlgamelab.zoo.catalog import default_model, list_models

ROOT = Path(__file__).resolve().parents[3]
DASHBOARD_DIR = ROOT / "dashboard"

server = ModelServer()

app = FastAPI(
    title="RL Game Lab API",
    version="0.4.0",
    description="Serve Snake agents: predict, explain (action probs), model zoo.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    models = list_models()
    avail = [m for m in models if m.has_backend()]
    default_id = None
    try:
        default_id = default_model().id
    except RuntimeError:
        pass
    return HealthResponse(
        status="ok",
        default_model=default_id,
        models_available=len(avail),
    )


@app.get("/v1/models", response_model=list[ModelInfo])
def models() -> list[ModelInfo]:
    out: list[ModelInfo] = []
    for m in list_models():
        out.append(
            ModelInfo(
                id=m.id,
                name=m.name,
                algorithm=m.algorithm,
                env_id=m.env_id,
                grid_size=m.grid_size,
                max_steps=m.max_steps,
                obs_mode=m.obs_mode,
                total_timesteps=m.total_timesteps,
                tags=m.tags,
                available=m.available(),
                meta=m.meta,
                default=m.default,
            )
        )
    return out


@app.get("/v1/models/{model_id}", response_model=ModelInfo)
def model_detail(model_id: str) -> ModelInfo:
    for m in list_models():
        if m.id == model_id:
            return ModelInfo(
                id=m.id,
                name=m.name,
                algorithm=m.algorithm,
                env_id=m.env_id,
                grid_size=m.grid_size,
                max_steps=m.max_steps,
                obs_mode=m.obs_mode,
                total_timesteps=m.total_timesteps,
                tags=m.tags,
                available=m.available(),
                meta=m.meta,
                default=m.default,
            )
    raise HTTPException(status_code=404, detail=f"Unknown model_id={model_id}")


def _obs_mode_for(model_id: str | None) -> str:
    try:
        return server.resolve(model_id).obs_mode
    except Exception:  # noqa: BLE001
        return "vector"


def _obs_from_request(req: PredictRequest) -> np.ndarray:
    if req.observation is None and req.state is None:
        raise HTTPException(status_code=422, detail="Provide observation or state")
    obs_mode = _obs_mode_for(req.model_id)
    expected = {"vector": 12, "vector_fs": 17, "vector_body": 16}.get(obs_mode, 12)
    if req.observation is not None:
        obs = np.asarray(req.observation, dtype=np.float32)
        if obs.shape != (expected,):
            raise HTTPException(
                status_code=422,
                detail=f"observation must be length {expected} for obs_mode={obs_mode}",
            )
        return obs
    assert req.state is not None
    st = req.state
    return vector_obs_from_state(
        st.grid_size,
        st.snake,
        st.food,
        st.direction,
        st.steps,
        st.max_steps,
        obs_mode=obs_mode,
    )


@app.post("/v1/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    obs = _obs_from_request(req)
    try:
        action, name, mid, backend = server.predict(
            obs, model_id=req.model_id, deterministic=req.deterministic
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PredictResponse(action=action, action_name=name, model_id=mid, backend=backend)


@app.post("/v1/explain", response_model=ExplainResponse)
def explain(req: PredictRequest) -> ExplainResponse:
    """Action probabilities (+ value for SB3). Useful for explainability UI."""
    obs = _obs_from_request(req)
    try:
        data = server.explain(obs, model_id=req.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ExplainResponse(**data)


@app.get("/")
def root() -> FileResponse:
    index = DASHBOARD_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="dashboard/index.html missing")
    return FileResponse(index)


if DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RL Game Lab API + dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(args.log_level)
    import uvicorn

    uvicorn.run(
        "rlgamelab.api.app:app",
        host=args.host,
        port=args.port,
        log_level=args.log_level.lower(),
    )


if __name__ == "__main__":
    main()
