from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import Date, DateTime, Integer, JSON, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from shared.db.base import Base


class FeatureSnapshot(Base):
    __tablename__ = "feature_snapshot"
    __table_args__ = (
        UniqueConstraint("security_code", "trade_date", "feature_version", name="uq_feature_snapshot"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    security_code: Mapped[str] = mapped_column(String(32), index=True)
    trade_date: Mapped[date] = mapped_column(Date, index=True)
    feature_version: Mapped[str] = mapped_column(String(32), index=True)
    price_volume_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    event_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    market_regime_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class LabelSnapshot(Base):
    __tablename__ = "label_snapshot"
    __table_args__ = (
        UniqueConstraint("security_code", "trade_date", "label_version", name="uq_label_snapshot"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    security_code: Mapped[str] = mapped_column(String(32), index=True)
    trade_date: Mapped[date] = mapped_column(Date, index=True)
    label_version: Mapped[str] = mapped_column(String(32), index=True)
    y_up_5: Mapped[int | None] = mapped_column(Integer, nullable=True)
    y_up_20: Mapped[int | None] = mapped_column(Integer, nullable=True)
    y_up_60: Mapped[int | None] = mapped_column(Integer, nullable=True)
    y_excess_20: Mapped[int | None] = mapped_column(Integer, nullable=True)
    y_excess_60: Mapped[int | None] = mapped_column(Integer, nullable=True)
    y_drawdown_20: Mapped[int | None] = mapped_column(Integer, nullable=True)
    y_drawdown_60: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class MarketRegimeDaily(Base):
    __tablename__ = "market_regime_daily"
    __table_args__ = (
        UniqueConstraint("trade_date", name="uq_market_regime_daily"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trade_date: Mapped[date] = mapped_column(Date, index=True)
    regime_type: Mapped[str] = mapped_column(String(32), index=True)
    risk_score: Mapped[float] = mapped_column(default=0.0)
    breadth_score: Mapped[float] = mapped_column(default=0.0)
    liquidity_score: Mapped[float] = mapped_column(default=0.0)
    style_score: Mapped[float] = mapped_column(default=0.0)
    summary: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
