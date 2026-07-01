from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from apps.api.app.schemas.common import APIResponse
from apps.api.app.schemas.features import FeatureSnapshotOut, LabelSnapshotOut
from apps.api.app.services.feature_service import list_feature_snapshots, list_label_snapshots
from shared.db.session import check_database_connection


router = APIRouter(prefix="/api", tags=["features"])


@router.get("/features/{security_code}", response_model=APIResponse)
def fetch_features(security_code: str, limit: int = Query(default=30, ge=1, le=200)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询特征: {db_message}")
    rows = [FeatureSnapshotOut.model_validate(row) for row in list_feature_snapshots(security_code, limit)]
    return APIResponse(data={"items": rows, "count": len(rows)})


@router.get("/labels/{security_code}", response_model=APIResponse)
def fetch_labels(security_code: str, limit: int = Query(default=30, ge=1, le=200)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询标签: {db_message}")
    rows = [LabelSnapshotOut.model_validate(row) for row in list_label_snapshots(security_code, limit)]
    return APIResponse(data={"items": rows, "count": len(rows)})
