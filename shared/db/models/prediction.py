from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import Date, DateTime, Float, Integer, JSON, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from shared.db.base import Base


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(128), index=True)
    model_type: Mapped[str] = mapped_column(String(64), index=True)
    task_name: Mapped[str] = mapped_column(String(64), index=True)
    feature_version: Mapped[str] = mapped_column(String(32), index=True)
    label_version: Mapped[str] = mapped_column(String(32), index=True)
    train_range: Mapped[str | None] = mapped_column(String(128), nullable=True)
    valid_metrics_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    artifact_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="ACTIVE", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PredictionRecord(Base):
    __tablename__ = "prediction_record"
    __table_args__ = (
        UniqueConstraint("security_code", "predict_date", "model_version", name="uq_prediction_record"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    security_code: Mapped[str] = mapped_column(String(32), index=True)
    predict_date: Mapped[date] = mapped_column(Date, index=True)
    model_version: Mapped[str] = mapped_column(String(64), index=True)
    p_up_5: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_up_20: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_up_60: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_excess_20: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_excess_60: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_score: Mapped[float] = mapped_column(Float, default=0.5)
    uncertainty_score: Mapped[float] = mapped_column(Float, default=0.5)
    action_label: Mapped[str] = mapped_column(String(16), index=True)
    reason_summary: Mapped[str | None] = mapped_column(String(255), nullable=True)
    action_reason_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    feature_version: Mapped[str] = mapped_column(String(32), index=True)
    evidence_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
