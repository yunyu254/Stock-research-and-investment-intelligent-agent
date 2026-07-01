from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from apps.api.app.schemas.common import APIResponse
from apps.api.app.services.task_service import (
    backfill_document_links_task,
    backfill_news_metadata_task,
    bootstrap_stock_pool_task,
    build_features_task,
    build_model_predictions_task,
    build_labels_task,
    build_predictions_task,
    cleanup_local_data_task,
    download_baostock_market_task,
    evaluate_forecast_models_task,
    extract_evidence_task,
    export_training_dataset_task,
    get_task_status,
    ingest_index_csv_task,
    ingest_index_task,
    ingest_market_csv_task,
    ingest_market_task,
    ingest_news_task,
    refresh_news_pipeline_task,
    rebuild_from_csv_pipeline_task,
    train_forecast_model_task,
)
from shared.db.session import check_database_connection


router = APIRouter(prefix="/api/tasks", tags=["tasks"])


@router.post("/bootstrap-stock-pool", response_model=APIResponse)
def bootstrap_stock_pool() -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法导入股票池: {db_message}")
    run_id = bootstrap_stock_pool_task()
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/ingest-market", response_model=APIResponse)
def ingest_market(
    limit: int = Query(default=200, ge=1, le=1000),
    wait_for_completion: bool = Query(default=False, description="是否同步等待任务执行完成"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法导入行情: {db_message}")
    run_id = ingest_market_task(limit=limit, background=not wait_for_completion)
    return APIResponse(
        data={
            "run_id": run_id,
            "status": "RUNNING" if not wait_for_completion else "SUCCESS",
            "wait_for_completion": wait_for_completion,
            "limit": limit,
        }
    )


@router.post("/ingest-index", response_model=APIResponse)
def ingest_index(
    wait_for_completion: bool = Query(default=False, description="是否同步等待任务执行完成"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法导入指数: {db_message}")
    run_id = ingest_index_task(background=not wait_for_completion)
    return APIResponse(
        data={
            "run_id": run_id,
            "status": "RUNNING" if not wait_for_completion else "SUCCESS",
            "wait_for_completion": wait_for_completion,
        }
    )


@router.post("/import-market-csv", response_model=APIResponse)
def import_market_csv(file_path: str = Query(..., description="CSV 文件或目录绝对路径")) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法导入行情CSV: {db_message}")
    run_id = ingest_market_csv_task(file_path=file_path)
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/import-index-csv", response_model=APIResponse)
def import_index_csv(file_path: str = Query(..., description="CSV 文件或目录绝对路径")) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法导入指数CSV: {db_message}")
    run_id = ingest_index_csv_task(file_path=file_path)
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/download-baostock-csv", response_model=APIResponse)
def download_baostock_csv(
    start_date: str | None = Query(default=None, description="开始日期，格式 YYYY-MM-DD"),
    end_date: str | None = Query(default=None, description="结束日期，格式 YYYY-MM-DD"),
    core_only: bool = Query(default=True, description="是否只下载核心股票池"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法下载 Baostock CSV: {db_message}")
    run_id = download_baostock_market_task(
        start_date=start_date,
        end_date=end_date,
        core_only=core_only,
    )
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/ingest-news", response_model=APIResponse)
def ingest_news(limit: int = Query(default=50, ge=1, le=200)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法导入新闻: {db_message}")
    run_id = ingest_news_task(limit=limit)
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/backfill-document-links", response_model=APIResponse)
def backfill_document_links(limit: int = Query(default=300, ge=1, le=2000)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法回填文档关联: {db_message}")
    run_id = backfill_document_links_task(limit=limit)
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/backfill-news-metadata", response_model=APIResponse)
def backfill_news_metadata(
    limit: int = Query(default=500, ge=1, le=5000),
    only_missing: bool = Query(default=True, description="是否只回填缺少新元数据字段的新闻"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法回填新闻元数据: {db_message}")
    run_id = backfill_news_metadata_task(limit=limit, only_missing=only_missing)
    return APIResponse(
        data={
            "run_id": run_id,
            "status": "SUCCESS",
            "limit": limit,
            "only_missing": only_missing,
        }
    )


@router.post("/cleanup-local-data", response_model=APIResponse)
def cleanup_local_data(
    dry_run: bool = Query(default=True, description="是否只预览清理结果而不真正删除"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法执行本地清理: {db_message}")
    run_id = cleanup_local_data_task(dry_run=dry_run)
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS", "dry_run": dry_run})


@router.post("/refresh-news-pipeline", response_model=APIResponse)
def refresh_news_pipeline(
    news_limit: int = Query(default=80, ge=1, le=300),
    evidence_limit: int = Query(default=200, ge=1, le=500),
    backend_override: str | None = Query(default=None, description="证据抽取后端，可选 rule 或 dify"),
    wait_for_completion: bool = Query(default=False, description="是否同步等待整条刷新流水线完成"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法刷新新闻证据流水线: {db_message}")
    run_id = refresh_news_pipeline_task(
        news_limit=news_limit,
        evidence_limit=evidence_limit,
        backend_override=backend_override,
        background=not wait_for_completion,
    )
    return APIResponse(
        data={
            "run_id": run_id,
            "status": "RUNNING" if not wait_for_completion else "SUCCESS",
            "wait_for_completion": wait_for_completion,
            "news_limit": news_limit,
            "evidence_limit": evidence_limit,
            "backend_override": backend_override,
        }
    )


@router.post("/extract-evidence", response_model=APIResponse)
def extract_evidence(
    limit: int = Query(default=100, ge=1, le=500),
    backend_override: str | None = Query(default=None, description="证据抽取后端，可选 rule 或 dify"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法抽取证据: {db_message}")
    run_id = extract_evidence_task(limit=limit, backend_override=backend_override)
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/build-labels", response_model=APIResponse)
def build_labels(label_version: str | None = Query(default=None)) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法构建标签: {db_message}")
    run_id = build_labels_task(label_version=label_version)
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/build-features", response_model=APIResponse)
def build_features(
    feature_version: str | None = Query(default=None),
    wait_for_completion: bool = Query(default=False, description="是否同步等待任务执行完成"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法构建特征: {db_message}")
    run_id = build_features_task(feature_version=feature_version, background=not wait_for_completion)
    return APIResponse(
        data={
            "run_id": run_id,
            "status": "RUNNING" if not wait_for_completion else "SUCCESS",
            "wait_for_completion": wait_for_completion,
        }
    )


@router.post("/build-predictions", response_model=APIResponse)
def build_predictions(
    model_version: str | None = Query(default=None),
    feature_version: str | None = Query(default=None),
    wait_for_completion: bool = Query(default=False, description="是否同步等待任务执行完成"),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法构建预测: {db_message}")
    run_id = build_predictions_task(
        model_version=model_version,
        feature_version=feature_version,
        background=not wait_for_completion,
    )
    return APIResponse(
        data={
            "run_id": run_id,
            "status": "RUNNING" if not wait_for_completion else "SUCCESS",
            "wait_for_completion": wait_for_completion,
        }
    )


@router.post("/export-training-dataset", response_model=APIResponse)
def export_training_dataset(
    feature_version: str | None = Query(default=None),
    label_version: str | None = Query(default=None),
    export_name: str | None = Query(default=None),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法导出训练数据集: {db_message}")
    run_id = export_training_dataset_task(
        feature_version=feature_version,
        label_version=label_version,
        export_name=export_name,
    )
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/train-forecast-model", response_model=APIResponse)
def train_forecast_model(
    model_version: str | None = Query(default=None),
    feature_version: str | None = Query(default=None),
    label_version: str | None = Query(default=None),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法训练预测模型: {db_message}")
    run_id = train_forecast_model_task(
        model_version=model_version,
        feature_version=feature_version,
        label_version=label_version,
    )
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/build-model-predictions", response_model=APIResponse)
def build_model_predictions(
    model_version: str | None = Query(default=None),
    feature_version: str | None = Query(default=None),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法生成训练模型预测: {db_message}")
    run_id = build_model_predictions_task(
        model_version=model_version,
        feature_version=feature_version,
    )
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/evaluate-forecast-models", response_model=APIResponse)
def evaluate_forecast_models(
    model_version: str | None = Query(default=None),
    feature_version: str | None = Query(default=None),
    label_version: str | None = Query(default=None),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法执行模型影子评估: {db_message}")
    run_id = evaluate_forecast_models_task(
        model_version=model_version,
        feature_version=feature_version,
        label_version=label_version,
    )
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.post("/rebuild-from-csv", response_model=APIResponse)
def rebuild_from_csv(
    market_file_path: str | None = Query(default=None, description="行情 CSV 文件或目录绝对路径"),
    index_file_path: str | None = Query(default=None, description="指数 CSV 文件或目录绝对路径"),
    label_version: str | None = Query(default=None),
    feature_version: str | None = Query(default=None),
    model_version: str | None = Query(default=None),
) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法执行重建流水线: {db_message}")
    run_id = rebuild_from_csv_pipeline_task(
        market_file_path=market_file_path,
        index_file_path=index_file_path,
        label_version=label_version,
        feature_version=feature_version,
        model_version=model_version,
    )
    return APIResponse(data={"run_id": run_id, "status": "SUCCESS"})


@router.get("/{run_id}", response_model=APIResponse)
def get_task(run_id: str) -> APIResponse:
    db_ok, db_message = check_database_connection()
    if not db_ok:
        raise HTTPException(status_code=503, detail=f"数据库不可用，无法查询任务: {db_message}")

    task = get_task_status(run_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"未找到任务 {run_id}")

    return APIResponse(
        data={
            "run_id": task.run_id,
            "task_name": task.task_name,
            "task_type": task.task_type,
            "status": task.status,
            "started_at": task.started_at,
            "ended_at": task.ended_at,
            "payload_json": task.payload_json,
            "error_message": task.error_message,
        }
    )
