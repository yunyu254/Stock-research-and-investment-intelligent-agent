from __future__ import annotations

from sqlalchemy import desc, select

from shared.db.models import IndexDaily, MarketDaily
from shared.db.session import SessionLocal


def get_market_daily(security_code: str, limit: int = 30) -> list[MarketDaily]:
    with SessionLocal() as session:
        stmt = (
            select(MarketDaily)
            .where(MarketDaily.security_code == security_code)
            .order_by(desc(MarketDaily.trade_date))
            .limit(limit)
        )
        return list(session.scalars(stmt).all())


def get_index_daily(index_code: str, limit: int = 30) -> list[IndexDaily]:
    with SessionLocal() as session:
        stmt = (
            select(IndexDaily)
            .where(IndexDaily.index_code == index_code)
            .order_by(desc(IndexDaily.trade_date))
            .limit(limit)
        )
        return list(session.scalars(stmt).all())
