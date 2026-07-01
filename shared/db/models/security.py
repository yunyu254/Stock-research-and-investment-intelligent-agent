from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import Boolean, Date, DateTime, Integer, JSON, Numeric, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from shared.db.base import Base


class SecurityMaster(Base):
    __tablename__ = "security_master"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    security_code: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    security_name: Mapped[str] = mapped_column(String(128), index=True)
    exchange: Mapped[str] = mapped_column(String(16), index=True)
    market_type: Mapped[str] = mapped_column(String(32), index=True)
    security_type: Mapped[str] = mapped_column(String(32), default="STOCK")
    list_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="ACTIVE")
    is_core_pool: Mapped[bool] = mapped_column(Boolean, default=False)
    is_benchmark: Mapped[bool] = mapped_column(Boolean, default=False)
    is_observation_only: Mapped[bool] = mapped_column(Boolean, default=False)
    currency: Mapped[str] = mapped_column(String(16), default="CNY")
    theme_tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )


class SecurityAlias(Base):
    __tablename__ = "security_alias"
    __table_args__ = (UniqueConstraint("security_code", "alias_type", "alias_value", name="uq_security_alias"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    security_code: Mapped[str] = mapped_column(String(32), index=True)
    alias_type: Mapped[str] = mapped_column(String(32))
    alias_value: Mapped[str] = mapped_column(String(128), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SecurityThemeMap(Base):
    __tablename__ = "security_theme_map"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    security_code: Mapped[str] = mapped_column(String(32), index=True)
    theme_code: Mapped[str] = mapped_column(String(64), index=True)
    theme_name: Mapped[str] = mapped_column(String(128), index=True)
    weight: Mapped[float] = mapped_column(Numeric(5, 4), default=1.0)
    version: Mapped[str] = mapped_column(String(32), default="v1")
    effective_from: Mapped[date | None] = mapped_column(Date, nullable=True)
    effective_to: Mapped[date | None] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
