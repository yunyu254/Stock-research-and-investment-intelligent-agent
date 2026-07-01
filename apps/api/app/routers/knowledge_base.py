from __future__ import annotations

from fastapi import APIRouter, HTTPException

from apps.api.app.schemas.common import APIResponse
from apps.api.app.schemas.knowledge_base import KnowledgeSearchRequest
from apps.api.app.services.knowledge_base_service import KnowledgeBaseSearchError, search_knowledge_base


router = APIRouter(prefix="/api/knowledge-base", tags=["knowledge-base"])


@router.post("/search", response_model=APIResponse)
def search_knowledge(request_payload: KnowledgeSearchRequest) -> APIResponse:
    try:
        result = search_knowledge_base(request_payload)
    except KnowledgeBaseSearchError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return APIResponse(data=result.model_dump())
