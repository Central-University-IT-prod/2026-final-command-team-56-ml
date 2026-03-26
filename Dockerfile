FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    MLFLOW_TRACKING_URI=sqlite:////mlflow/mlflow.db \
    MLFLOW_EXPERIMENT_NAME=dating-ml \
    MLFLOW_ARTIFACT_ROOT=file:/mlflow/artifacts \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock /tmp/project/

RUN cd /tmp/project && uv sync --frozen --no-dev

EXPOSE 8000

CMD ["uv", "run", "python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
