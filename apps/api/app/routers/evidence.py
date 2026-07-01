from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from apps.api.app.schemas.common import APIResponse
from apps.api.app.schemas.evidence import EvidenceItemOut
from apps.api.app.services.evidence_service import list_evidence
from shared.db.session import check_database_connection


router = APIRouter(prefix="/api/evidence", tags=["evidence"])


@router.get("/{security_code}", response_model=APIResponse)
def fetch_evidence(
    security_code: str,
    event_type: str | None = Query(default=None),
    polarity: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询证据: {db_message}")
    rows = [
        EvidenceItemOut.model_validate(row)
        for row in list_evidence(
            security_code=security_code,
            event_type=event_type,
            polarity=polarity,
            limit=limit,
        )
    ]
    return APIResponse(data={"items": rows, "count": len(rows)})
