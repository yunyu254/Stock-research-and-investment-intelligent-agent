from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, JSON, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from shared.db.base import Base


class RawDocument(Base):
    __tablename__ = "raw_document"
    __table_args__ = (UniqueConstraint("doc_hash", name="uq_raw_document_hash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_hash: Mapped[str] = mapped_column(String(128), index=True)
    source_type: Mapped[str] = mapped_column(String(64), index=True)
    source_name: Mapped[str] = mapped_column(String(128))
    doc_type: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(512))
    url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    publish_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    crawl_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    language: Mapped[str] = mapped_column(String(16), default="zh-CN")
    raw_content: Mapped[str] = mapped_column(Text)
    clean_content: Mapped[str | None] = mapped_column(Text, nullable=True)
    storage_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    meta_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class DocumentSecurityLink(Base):
    __tablename__ = "document_security_link"
    __table_args__ = (
        UniqueConstraint("doc_id", "security_code", name="uq_document_security_link"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[int] = mapped_column(Integer, index=True)
    security_code: Mapped[str] = mapped_column(String(32), index=True)
    link_confidence: Mapped[float] = mapped_column(Float, default=1.0)
    link_method: Mapped[str] = mapped_column(String(64), default="rule")
    is_primary_target: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
