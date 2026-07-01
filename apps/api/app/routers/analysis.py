from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from apps.api.app.schemas.common import APIResponse
from apps.api.app.services.analysis_memory_service import get_analysis_memory_overview
from apps.api.app.services.market_memory_service import get_market_memory_overview
from apps.api.app.services.analysis_service import (
    get_dify_tool_manifest,
    get_market_analysis_pack,
    get_stock_analysis_pack,
    get_stock_decision_pack,
    get_tool_readiness_overview,
)
from apps.api.app.services.security_service import get_security_detail
from shared.db.session import check_database_connection


router = APIRouter(prefix="/api/analysis", tags=["analysis"])


@router.get("/tool-readiness", response_model=APIResponse)
def fetch_tool_readiness() -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询工具就绪度: {db_message}")
    return APIResponse(data=get_tool_readiness_overview())


@router.get("/dify-tool-manifest", response_model=APIResponse)
def fetch_dify_tool_manifest(
    base_url: str = Query(default="http://127.0.0.1:8000", description="Dify 访问本地 API 的基础地址"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询 Dify 工具清单: {db_message}")
    return APIResponse(data=get_dify_tool_manifest(base_url=base_url))


@router.get("/stock/{security_code}", response_model=APIResponse)
def fetch_stock_analysis_pack(
    security_code: str,
    feature_limit: int = Query(default=5, ge=1, le=30),
    evidence_limit: int = Query(default=10, ge=1, le=50),
    document_limit: int = Query(default=10, ge=1, le=50),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询单股分析包: {db_message}")
    payload = get_stock_analysis_pack(
        security_code=security_code,
        feature_limit=feature_limit,
        evidence_limit=evidence_limit,
        document_limit=document_limit,
    )
    if payload is None:
        raise HTTPException(status_code=404, detail=f"未找到证券代码 {security_code}")
    return APIResponse(data=payload)


@router.get("/decision/{security_code}", response_model=APIResponse)
def fetch_stock_decision_pack(
    security_code: str,
    feature_limit: int = Query(default=5, ge=1, le=30),
    evidence_limit: int = Query(default=10, ge=1, le=50),
    document_limit: int = Query(default=10, ge=1, le=50),
    include_knowledge_overlay: bool = Query(default=True, description="是否自动补入知识约束层"),
    output_mode: str | None = Query(
        default=None,
        description="输出模板模式，可选 brief、standard、deep；未传时自动回退到默认模式",
    ),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询单股决策包: {db_message}")
    payload = get_stock_decision_pack(
        security_code=security_code,
        feature_limit=feature_limit,
        evidence_limit=evidence_limit,
        document_limit=document_limit,
        include_knowledge_overlay=include_knowledge_overlay,
        output_mode=output_mode,
    )
    if payload is None:
        raise HTTPException(status_code=404, detail=f"未找到证券代码 {security_code}")
    return APIResponse(data=payload)


@router.get("/decision-pack", response_model=APIResponse)
def fetch_stock_decision_pack_by_query(
    security_code: str = Query(..., description="证券代码，例如 688981"),
    feature_limit: int = Query(default=5, ge=1, le=30),
    evidence_limit: int = Query(default=10, ge=1, le=50),
    document_limit: int = Query(default=10, ge=1, le=50),
    include_knowledge_overlay: bool = Query(default=True, description="是否自动补入知识约束层"),
    output_mode: str | None = Query(
        default=None,
        description="输出模板模式，可选 brief、standard、deep；未传时自动回退到默认模式",
    ),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询单股决策包: {db_message}")
    payload = get_stock_decision_pack(
        security_code=security_code,
        feature_limit=feature_limit,
        evidence_limit=evidence_limit,
        document_limit=document_limit,
        include_knowledge_overlay=include_knowledge_overlay,
        output_mode=output_mode,
    )
    if payload is None:
        raise HTTPException(status_code=404, detail=f"未找到证券代码 {security_code}")
    return APIResponse(data=payload)


@router.get("/analysis-memory", response_model=APIResponse)
def fetch_analysis_memory_overview(
    security_code: str = Query(..., description="证券代码，例如 688981"),
    limit: int = Query(default=10, ge=1, le=50),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询分析记忆: {db_message}")
    security = get_security_detail(security_code)
    if security is None:
        raise HTTPException(status_code=404, detail=f"未找到证券代码 {security_code}")
    return APIResponse(data=get_analysis_memory_overview(security_code=security_code, limit=limit))


@router.get("/market-overview", response_model=APIResponse)
def fetch_market_analysis_pack(
    top_limit: int = Query(default=10, ge=1, le=50),
    bottom_limit: int = Query(default=10, ge=1, le=50),
    output_mode: str | None = Query(
        default=None,
        description="输出模板模式，可选 brief、standard；未传时自动回退到默认模式",
    ),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询市场总览包: {db_message}")
    return APIResponse(
        data=get_market_analysis_pack(
            top_limit=top_limit,
            bottom_limit=bottom_limit,
            output_mode=output_mode,
        )
    )


@router.get("/market-memory", response_model=APIResponse)
def fetch_market_memory_overview(
    limit: int = Query(default=10, ge=1, le=50),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询市场记忆: {db_message}")
    return APIResponse(data=get_market_memory_overview(limit=limit))
