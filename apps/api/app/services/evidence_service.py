from __future__ import annotations

from sqlalchemy import desc, select

from shared.db.models import EvidenceItem
from shared.db.session import SessionLocal


def list_evidence(
    security_code: str,
    days_limit: int | None = None,
    event_type: str | None = None,
    polarity: str | None = None,
    limit: int = 50,
) -> list[EvidenceItem]:
    with SessionLocal() as session:
        stmt = select(EvidenceItem).where(EvidenceItem.security_code == security_code)
        if event_type:
            stmt = stmt.where(EvidenceItem.event_type == event_type)
        if polarity:
            stmt = stmt.where(EvidenceItem.polarity == polarity)
        stmt = stmt.order_by(desc(EvidenceItem.publish_time), desc(EvidenceItem.created_at)).limit(limit)
        return list(session.scalars(stmt).all())
