from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from apps.api.app.schemas.common import APIResponse
from apps.api.app.services.security_service import get_security_detail, list_securities


router = APIRouter(prefix="/api/securities", tags=["securities"])


@router.get("", response_model=APIResponse)
def get_securities(
    keyword: str | None = Query(default=None),
    market_type: str | None = Query(default=None),
    core_only: bool = Query(default=False),
) -> APIResponse:
    securities = list_securities(keyword=keyword, market_type=market_type, core_only=core_only)
    return APIResponse(data={"items": securities, "count": len(securities)})


@router.get("/{security_code}", response_model=APIResponse)
def get_security(security_code: str) -> APIResponse:
    detail = get_security_detail(security_code)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"未找到证券代码 {security_code}")
    return APIResponse(data=detail)
