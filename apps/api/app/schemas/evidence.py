from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class EvidenceItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    evidence_uuid: str
    doc_id: int
    security_code: str
    publish_time: datetime | None
    effective_time: datetime | None
    event_type: str
    event_subtype: str
    polarity: str
    impact_strength: float
    impact_horizon: str
    confidence: float
    source_weight: float
    evidence_span: str
    fact_json: dict | None
    extract_model: str
    extract_version: str
    status: str
    created_at: datetime | None
