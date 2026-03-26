"""Утилиты для lightweight MLflow tracking офлайн-пайплайна."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional

logger = logging.getLogger(__name__)


def get_mlflow_tracking_uri() -> str:
    """Возвращает tracking URI для MLflow."""
    default_path = (Path.cwd() / ".mlflow" / "mlflow.db").resolve()
    return os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{default_path}")


def get_mlflow_experiment_name() -> str:
    """Возвращает имя эксперимента MLflow."""
    return os.getenv("MLFLOW_EXPERIMENT_NAME", "dating-ml")


def get_mlflow_artifact_root() -> str:
    """Возвращает корневой путь для артефактов MLflow."""
    default_path = (Path.cwd() / ".mlflow" / "artifacts").resolve()
    return os.getenv("MLFLOW_ARTIFACT_ROOT", f"file:{default_path}")


def configure_mlflow():
    """Конфигурирует MLflow, если пакет доступен."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except Exception as exc:  # pragma: no cover - fallback path
        logger.warning("MLflow недоступен, tracking отключен: %s", exc)
        return None

    tracking_uri = get_mlflow_tracking_uri()
    artifact_root = get_mlflow_artifact_root()
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.removeprefix("sqlite:///")).expanduser()
        db_path.parent.mkdir(parents=True, exist_ok=True)
    elif tracking_uri.startswith("file:"):
        local_path = Path(tracking_uri.removeprefix("file:")).expanduser()
        local_path.mkdir(parents=True, exist_ok=True)

    if artifact_root.startswith("file:"):
        artifact_path = Path(artifact_root.removeprefix("file:")).expanduser()
        artifact_path.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = get_mlflow_experiment_name()
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        client.create_experiment(experiment_name, artifact_location=artifact_root)
    mlflow.set_experiment(experiment_name)
    return mlflow


@contextmanager
def start_mlflow_run(run_name: str, tags: Optional[Dict[str, str]] = None) -> Iterator[object]:
    """Открывает MLflow run, если tracking доступен."""
    mlflow = configure_mlflow()
    if mlflow is None:
        yield None
        return

    default_tags = {
        "service": "dating-ml",
        "run_name": run_name,
    }
    if tags:
        default_tags.update({key: str(value) for key, value in tags.items()})

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(default_tags)
        yield mlflow


def log_params(mlflow_client, params: Dict[str, object]) -> None:
    """Логирует params в MLflow с безопасной сериализацией."""
    if mlflow_client is None:
        return

    for key, value in params.items():
        if value is None:
            continue
        mlflow_client.log_param(key, value)


def log_metrics(mlflow_client, metrics: Dict[str, object]) -> None:
    """Логирует числовые метрики в MLflow."""
    if mlflow_client is None:
        return

    for key, value in metrics.items():
        if value is None:
            continue
        try:
            mlflow_client.log_metric(key, float(value))
        except (TypeError, ValueError):
            logger.debug("Пропускаем non-numeric metric %s=%r", key, value)


def log_artifacts(mlflow_client, artifact_paths: Iterable[str | Path]) -> None:
    """Логирует артефакты, если они существуют на диске."""
    if mlflow_client is None:
        return

    for artifact_path in artifact_paths:
        path = Path(artifact_path)
        if path.exists():
            mlflow_client.log_artifact(str(path))
