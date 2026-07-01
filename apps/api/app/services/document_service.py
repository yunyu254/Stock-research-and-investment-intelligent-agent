from __future__ import annotations

from sqlalchemy import desc, select

from shared.db.models import RawDocument
from shared.db.session import SessionLocal


def get_document(doc_id: int) -> RawDocument | None:
    with SessionLocal() as session:
        return session.get(RawDocument, doc_id)


def list_documents(doc_type: str | None = None, limit: int = 20) -> list[RawDocument]:
    with SessionLocal() as session:
        stmt = select(RawDocument).order_by(desc(RawDocument.crawl_time)).limit(limit)
        if doc_type:
            stmt = stmt.where(RawDocument.doc_type == doc_type)
        return list(session.scalars(stmt).all())
