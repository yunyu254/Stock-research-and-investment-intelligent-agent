from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from apps.api.app.schemas.common import APIResponse
from apps.api.app.schemas.market import IndexDailyItem, MarketDailyItem
from apps.api.app.services.market_service import get_index_daily, get_market_daily
from shared.db.session import check_database_connection


router = APIRouter(prefix="/api", tags=["market"])


@router.get("/market/daily/{security_code}", response_model=APIResponse)
def fetch_market_daily(security_code: str, limit: int = Query(default=30, ge=1, le=250)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询行情: {db_message}")
    rows = [MarketDailyItem.model_validate(row) for row in get_market_daily(security_code, limit)]
    return APIResponse(data={"items": rows, "count": len(rows)})


@router.get("/index/daily/{index_code}", response_model=APIResponse)
def fetch_index_daily(index_code: str, limit: int = Query(default=30, ge=1, le=250)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询指数: {db_message}")
    rows = [IndexDailyItem.model_validate(row) for row in get_index_daily(index_code, limit)]
    return APIResponse(data={"items": rows, "count": len(rows)})
