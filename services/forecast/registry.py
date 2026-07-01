from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from shared.db.models import ModelRegistry


def upsert_model_registry(
    session: Session,
    *,
    model_name: str,
    model_type: str,
    task_name: str,
    feature_version: str,
    label_version: str,
    train_range: str | None,
    valid_metrics_json: dict | None,
    artifact_path: str | None,
    status: str,
) -> ModelRegistry:
    existing = session.scalar(select(ModelRegistry).where(ModelRegistry.model_name == model_name))
    payload = {
        "model_type": model_type,
        "task_name": task_name,
        "feature_version": feature_version,
        "label_version": label_version,
        "train_range": train_range,
        "valid_metrics_json": valid_metrics_json,
        "artifact_path": artifact_path,
        "status": status,
    }
    if existing is None:
        existing = ModelRegistry(model_name=model_name, **payload)
        session.add(existing)
    else:
        for key, value in payload.items():
            setattr(existing, key, value)
    return existing


def activate_model_for_task(session: Session, *, task_name: str, model_name: str) -> None:
    rows = session.scalars(select(ModelRegistry).where(ModelRegistry.task_name == task_name)).all()
    for row in rows:
        row.status = "ACTIVE" if row.model_name == model_name else "STAGING"
