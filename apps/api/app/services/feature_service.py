from __future__ import annotations

from sqlalchemy import desc, select

from shared.db.models import FeatureSnapshot, LabelSnapshot
from shared.db.session import SessionLocal


def list_feature_snapshots(security_code: str, limit: int = 30) -> list[FeatureSnapshot]:
    with SessionLocal() as session:
        stmt = (
            select(FeatureSnapshot)
            .where(FeatureSnapshot.security_code == security_code)
            .order_by(desc(FeatureSnapshot.trade_date))
            .limit(limit)
        )
        return list(session.scalars(stmt).all())


def list_label_snapshots(security_code: str, limit: int = 30) -> list[LabelSnapshot]:
    with SessionLocal() as session:
        stmt = (
            select(LabelSnapshot)
            .where(LabelSnapshot.security_code == security_code)
            .order_by(desc(LabelSnapshot.trade_date))
            .limit(limit)
        )
        return list(session.scalars(stmt).all())
