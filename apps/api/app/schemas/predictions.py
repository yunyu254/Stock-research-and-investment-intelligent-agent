from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict


class PredictionRecordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    security_code: str
    security_name: str | None = None
    predict_date: date
    model_version: str
    p_up_5: float | None
    p_up_20: float | None
    p_up_60: float | None
    p_excess_20: float | None
    p_excess_60: float | None
    risk_score: float
    uncertainty_score: float
    action_label: str
    reason_summary: str | None
    explanation_summary: str | None = None
    positive_signals: list[str] | None = None
    negative_signals: list[str] | None = None
    action_reason_json: dict | None
    feature_version: str
    evidence_version: str | None
    created_at: datetime | None
    ranking_score: float | None = None


class FocusPredictionOut(PredictionRecordOut):
    focus_bucket: str
