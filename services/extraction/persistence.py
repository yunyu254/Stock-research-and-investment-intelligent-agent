from __future__ import annotations

import uuid

from sqlalchemy import select

from services.extraction.engine import extract_evidence
from services.extraction.rule_extractor import audit_extracted_evidence
from shared.db.models import DocumentSecurityLink, EvidenceAuditLog, EvidenceItem, RawDocument
from shared.db.session import SessionLocal


def extract_pending_evidence(limit: int = 100, backend_override: str | None = None) -> dict:
    inserted = 0
    reviewed = 0
    rejected = 0
    batch_id = f"extract-{uuid.uuid4().hex[:8]}"

    with SessionLocal() as session:
        docs_stmt = (
            select(RawDocument)
            .order_by(RawDocument.crawl_time.desc())
            .limit(limit)
        )
        documents = list(session.scalars(docs_stmt).all())

        for document in documents:
            existing = session.scalar(
                select(EvidenceItem.id).where(EvidenceItem.doc_id == document.id)
            )
            if existing is not None:
                continue

            links = list(
                session.scalars(
                    select(DocumentSecurityLink).where(DocumentSecurityLink.doc_id == document.id)
                ).all()
            )
            if not links:
                continue

            extraction_result = extract_evidence(
                source_name=document.source_name,
                publish_time=document.publish_time,
                content=document.clean_content or document.raw_content,
                backend_override=backend_override,
            )
            extracted = extraction_result.evidences

            if not extracted:
                continue

            for link in links:
                for evidence in extracted:
                    evidence_uuid = uuid.uuid4().hex
                    audit_result, reason = audit_extracted_evidence(
                        evidence,
                        document.clean_content or document.raw_content,
                    )
                    session.add(
                        EvidenceAuditLog(
                            evidence_uuid=evidence_uuid,
                            audit_result=audit_result,
                            reason=reason,
                            reviewer_type="AUTO",
                        )
                    )
                    if audit_result == "REJECTED":
                        rejected += 1
                    elif audit_result == "REVIEW":
                        reviewed += 1
                    else:
                        inserted += 1

                    session.add(
                        EvidenceItem(
                            evidence_uuid=evidence_uuid,
                            doc_id=document.id,
                            security_code=link.security_code,
                            publish_time=document.publish_time,
                            effective_time=document.publish_time,
                            event_type=evidence.event_type,
                            event_subtype=evidence.event_subtype,
                            polarity=evidence.polarity,
                            impact_strength=evidence.impact_strength,
                            impact_horizon=evidence.impact_horizon,
                            confidence=evidence.confidence,
                            source_weight=evidence.source_weight * link.link_confidence,
                            evidence_span=evidence.evidence_span,
                            fact_json={
                                **evidence.fact_json,
                                "source_evidence_uuid": evidence.evidence_uuid,
                                "batch_id": batch_id,
                                "extract_backend": extraction_result.backend,
                                "used_fallback": extraction_result.used_fallback,
                                "extract_error": extraction_result.error_message,
                            },
                            extract_model=evidence.extract_model,
                            extract_version=evidence.extract_version,
                            status=audit_result,
                        )
                    )
        session.commit()
    return {"batch_id": batch_id, "inserted": inserted, "reviewed": reviewed, "rejected": rejected}
