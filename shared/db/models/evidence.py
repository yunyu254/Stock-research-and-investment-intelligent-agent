from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, JSON, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from shared.db.base import Base


class EvidenceItem(Base):
    __tablename__ = "evidence_item"
    __table_args__ = (
        UniqueConstraint("doc_id", "security_code", "event_type", "event_subtype", name="uq_evidence_item"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    evidence_uuid: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    doc_id: Mapped[int] = mapped_column(Integer, index=True)
    security_code: Mapped[str] = mapped_column(String(32), index=True)
    publish_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    effective_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    event_type: Mapped[str] = mapped_column(String(64), index=True)
    event_subtype: Mapped[str] = mapped_column(String(64), index=True)
    polarity: Mapped[str] = mapped_column(String(16), index=True)
    impact_strength: Mapped[float] = mapped_column(Float, default=0.0)
    impact_horizon: Mapped[str] = mapped_column(String(16), default="SHORT")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    source_weight: Mapped[float] = mapped_column(Float, default=0.5)
    evidence_span: Mapped[str] = mapped_column(Text)
    fact_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    extract_model: Mapped[str] = mapped_column(String(64), default="rule-baseline")
    extract_version: Mapped[str] = mapped_column(String(32), default="rule_v1")
    status: Mapped[str] = mapped_column(String(16), default="VALID", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EvidenceAuditLog(Base):
    __tablename__ = "evidence_audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    evidence_uuid: Mapped[str] = mapped_column(String(64), index=True)
    audit_result: Mapped[str] = mapped_column(String(16), index=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewer_type: Mapped[str] = mapped_column(String(16), default="AUTO")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
