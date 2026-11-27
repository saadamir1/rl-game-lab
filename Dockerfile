# RL Game Lab — train/eval without local Python setup
# Build:  docker build -t rlgamelab .
# Train:  docker run --rm -v "%cd%/models:/app/models" -v "%cd%/logs:/app/logs" rlgamelab \
#           python -m rlgamelab.training.train --config configs/ppo_snake_quick.yaml

FROM python:3.11-slim-bookworm

WORKDIR /app

# pygame needs these on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsdl2-2.0-0 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -e . \
    && pip install --no-cache-dir mlflow

ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "rlgamelab.training.train", "--config", "configs/ppo_snake_quick.yaml"]
