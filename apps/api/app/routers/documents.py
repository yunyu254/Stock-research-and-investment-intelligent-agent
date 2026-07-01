from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from apps.api.app.schemas.common import APIResponse
from apps.api.app.schemas.documents import RawDocumentItem
from apps.api.app.services.document_service import get_document, list_documents
from shared.db.session import check_database_connection


router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.get("", response_model=APIResponse)
def fetch_documents(doc_type: str | None = Query(default=None), limit: int = Query(default=20, ge=1, le=100)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询文档: {db_message}")
    rows = [RawDocumentItem.model_validate(row) for row in list_documents(doc_type=doc_type, limit=limit)]
    return APIResponse(data={"items": rows, "count": len(rows)})


@router.get("/{doc_id}", response_model=APIResponse)
def fetch_document(doc_id: int) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询文档: {db_message}")
    document = get_document(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"未找到文档 {doc_id}")
    return APIResponse(data=RawDocumentItem.model_validate(document))
