from __future__ import annotations

from collections import Counter

from fastapi import APIRouter, HTTPException, Query

from apps.api.app.schemas.common import APIResponse
from apps.api.app.schemas.predictions import FocusPredictionOut, PredictionRecordOut
from apps.api.app.services.prediction_service import (
    get_prediction_overview,
    list_focus_predictions,
    list_latest_predictions,
    list_prediction_leaderboard,
    list_predictions,
)
from shared.db.session import check_database_connection


router = APIRouter(prefix="/api", tags=["predictions"])


@router.get("/predictions", response_model=APIResponse)
def fetch_latest_prediction_pool(limit: int = Query(default=100, ge=1, le=300)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询预测池: {db_message}")
    rows = [PredictionRecordOut.model_validate(row) for row in list_latest_predictions(limit)]
    action_summary = dict(Counter(row.action_label for row in rows))
    return APIResponse(data={"items": rows, "count": len(rows), "action_summary": action_summary})


@router.get("/predictions/focus-list", response_model=APIResponse)
def fetch_focus_prediction_list(limit: int = Query(default=20, ge=1, le=100)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询重点股票清单: {db_message}")
    rows = [FocusPredictionOut.model_validate(row) for row in list_focus_predictions(limit)]
    return APIResponse(data={"items": rows, "count": len(rows)})


@router.get("/predictions/leaderboard", response_model=APIResponse)
def fetch_prediction_leaderboard(
    limit: int = Query(default=10, ge=1, le=100),
    ascending: bool = Query(default=False, description="是否输出后排榜单"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询预测排行榜: {db_message}")
    rows = [PredictionRecordOut.model_validate(row) for row in list_prediction_leaderboard(limit=limit, ascending=ascending)]
    return APIResponse(data={"items": rows, "count": len(rows), "ascending": ascending})


@router.get("/predictions/overview", response_model=APIResponse)
def fetch_prediction_overview(
    top_limit: int = Query(default=10, ge=1, le=50),
    bottom_limit: int = Query(default=10, ge=1, le=50),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询预测总览: {db_message}")
    overview = get_prediction_overview(top_limit=top_limit, bottom_limit=bottom_limit)
    overview["top_ranked"] = [PredictionRecordOut.model_validate(row) for row in overview["top_ranked"]]
    overview["bottom_ranked"] = [PredictionRecordOut.model_validate(row) for row in overview["bottom_ranked"]]
    overview["focus_top"] = [FocusPredictionOut.model_validate(row) for row in overview["focus_top"]]
    return APIResponse(data=overview)


@router.get("/predictions/{security_code}", response_model=APIResponse)
def fetch_predictions(security_code: str, limit: int = Query(default=30, ge=1, le=200)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询预测: {db_message}")
    rows = [PredictionRecordOut.model_validate(row) for row in list_predictions(security_code, limit)]
    return APIResponse(data={"items": rows, "count": len(rows)})
