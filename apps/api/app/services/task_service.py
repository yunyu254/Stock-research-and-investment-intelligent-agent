from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from datetime import datetime

from sqlalchemy import delete, select

from apps.api.app.services.cleanup_service import run_local_cleanup
from apps.api.app.services.security_service import load_pool
from services.extraction.persistence import extract_pending_evidence
from services.features.builders import build_feature_snapshots, build_label_snapshots, build_market_regime
from services.forecast.baseline import build_baseline_predictions
from services.forecast.evaluation import evaluate_shadow_models
from services.forecast.trainer import build_trained_predictions, export_training_dataset, train_logistic_models
from services.ingestion.baostock_downloader import download_baostock_market_data
from shared.db.models import SecurityMaster, TaskRunLog
from shared.db.session import SessionLocal
from services.ingestion.persistence import (
    backfill_news_metadata,
    backfill_document_security_links,
    ingest_index_csv,
    ingest_index_snapshot,
    ingest_latest_news,
    ingest_market_csv,
    ingest_market_snapshot,
)


def _create_task(session, task_name: str, task_type: str, payload_json: dict | None = None) -> str:
    run_id = f"{task_name.replace('_', '-')}-{uuid.uuid4().hex[:8]}"
    session.add(
        TaskRunLog(
            task_name=task_name,
            task_type=task_type,
            run_id=run_id,
            status="RUNNING",
            payload_json=payload_json,
            started_at=datetime.utcnow(),
        )
    )
    session.commit()
    return run_id


def _execute_task(
    run_id: str,
    payload_json: dict | None,
    work_fn: Callable[[], dict | None],
) -> None:
    with SessionLocal() as session:
        try:
            result = work_fn()
            _finish_task(session, run_id, "SUCCESS", result)
        except Exception as exc:
            _finish_task(session, run_id, "FAILED", payload_json, str(exc))


def _run_managed_task(
    task_name: str,
    task_type: str,
    payload_json: dict | None,
    work_fn: Callable[[], dict | None],
    *,
    background: bool = False,
) -> str:
    with SessionLocal() as session:
        run_id = _create_task(session, task_name, task_type, payload_json)

    if background:
        worker = threading.Thread(
            target=_execute_task,
            args=(run_id, payload_json, work_fn),
            name=f"task-{task_name}-{run_id}",
            daemon=True,
        )
        worker.start()
    else:
        _execute_task(run_id, payload_json, work_fn)
    return run_id


def _finish_task(session, run_id: str, status: str, payload_json: dict | None = None, error_message: str | None = None) -> None:
    task = session.scalar(select(TaskRunLog).where(TaskRunLog.run_id == run_id))
    if task is None:
        return
    task.status = status
    task.payload_json = payload_json
    task.error_message = error_message
    task.ended_at = datetime.utcnow()
    session.commit()


def bootstrap_stock_pool_task() -> str:
    records = load_pool()

    with SessionLocal() as session:
        run_id = _create_task(session, "bootstrap_stock_pool", "bootstrap", {"count": len(records)})

        session.execute(delete(SecurityMaster))
        for item in records:
            session.add(SecurityMaster(**item))

        session.commit()
        _finish_task(session, run_id, "SUCCESS", {"count": len(records)})
    return run_id


def get_task_status(run_id: str) -> TaskRunLog | None:
    with SessionLocal() as session:
        return session.scalar(select(TaskRunLog).where(TaskRunLog.run_id == run_id))


def _task_snapshot(task: TaskRunLog | None) -> dict:
    if task is None:
        return {"status": "UNKNOWN"}
    return {
        "run_id": task.run_id,
        "task_name": task.task_name,
        "task_type": task.task_type,
        "status": task.status,
        "payload_json": task.payload_json,
        "error_message": task.error_message,
        "started_at": task.started_at.isoformat() if task.started_at else None,
        "ended_at": task.ended_at.isoformat() if task.ended_at else None,
    }


def _refresh_news_pipeline_summary(steps: list[dict]) -> dict:
    news_step = next((step for step in steps if step.get("task_name") == "ingest_latest_news"), None)
    news_payload = news_step.get("payload_json") if isinstance(news_step, dict) else None
    if not isinstance(news_payload, dict):
        return {
            "inserted": 0,
            "linked": 0,
            "doc_type_counts": {},
            "collector_counts": {},
            "source_tier_counts": {},
            "vendor_runtime_status": {},
        }
    return {
        "inserted": int(news_payload.get("inserted") or 0),
        "linked": int(news_payload.get("linked") or 0),
        "doc_type_counts": dict(news_payload.get("doc_type_counts") or {}),
        "collector_counts": dict(news_payload.get("collector_counts") or {}),
        "source_tier_counts": dict(news_payload.get("source_tier_counts") or {}),
        "vendor_runtime_status": dict(news_payload.get("vendor_runtime_status") or {}),
    }


def ingest_market_task(limit: int = 200, *, background: bool = False) -> str:
    payload = {"limit": limit}
    return _run_managed_task(
        "ingest_market_snapshot",
        "ingestion",
        payload,
        lambda: ingest_market_snapshot(limit=limit),
        background=background,
    )


def ingest_index_task(*, background: bool = False) -> str:
    return _run_managed_task(
        "ingest_index_snapshot",
        "ingestion",
        None,
        ingest_index_snapshot,
        background=background,
    )


def ingest_news_task(limit: int = 50) -> str:
    payload = {"limit": limit}
    return _run_managed_task(
        "ingest_latest_news",
        "ingestion",
        payload,
        lambda: ingest_latest_news(limit=limit),
    )


def backfill_document_links_task(limit: int = 300) -> str:
    payload = {"limit": limit}
    return _run_managed_task(
        "backfill_document_security_links",
        "ingestion",
        payload,
        lambda: backfill_document_security_links(limit=limit),
    )


def backfill_news_metadata_task(limit: int = 500, only_missing: bool = True) -> str:
    payload = {"limit": limit, "only_missing": only_missing}
    return _run_managed_task(
        "backfill_news_metadata",
        "ingestion",
        payload,
        lambda: backfill_news_metadata(limit=limit, only_missing=only_missing),
    )


def cleanup_local_data_task(dry_run: bool = True) -> str:
    payload = {"dry_run": dry_run}
    return _run_managed_task(
        "cleanup_local_data",
        "maintenance",
        payload,
        lambda: run_local_cleanup(dry_run=dry_run),
    )


def ingest_market_csv_task(file_path: str) -> str:
    payload = {"file_path": file_path}
    return _run_managed_task(
        "ingest_market_csv",
        "ingestion",
        payload,
        lambda: ingest_market_csv(file_path=file_path),
    )


def ingest_index_csv_task(file_path: str) -> str:
    payload = {"file_path": file_path}
    return _run_managed_task(
        "ingest_index_csv",
        "ingestion",
        payload,
        lambda: ingest_index_csv(file_path=file_path),
    )


def download_baostock_market_task(
    start_date: str | None = None,
    end_date: str | None = None,
    core_only: bool = True,
) -> str:
    payload = {"start_date": start_date, "end_date": end_date, "core_only": core_only}
    return _run_managed_task(
        "download_baostock_market_data",
        "ingestion",
        payload,
        lambda: download_baostock_market_data(
            start_date=start_date,
            end_date=end_date,
            core_only=core_only,
        ),
    )


def extract_evidence_task(limit: int = 100, backend_override: str | None = None) -> str:
    payload = {"limit": limit, "backend_override": backend_override}
    return _run_managed_task(
        "extract_pending_evidence",
        "extraction",
        payload,
        lambda: extract_pending_evidence(limit=limit, backend_override=backend_override),
    )


def build_labels_task(label_version: str | None = None) -> str:
    payload = {"label_version": label_version}
    return _run_managed_task(
        "build_label_snapshots",
        "feature",
        payload,
        lambda: build_label_snapshots(label_version=label_version),
    )


def build_features_task(feature_version: str | None = None, background: bool = False) -> str:
    payload = {"feature_version": feature_version}

    def _work() -> dict:
        regime_result = build_market_regime(feature_version=feature_version)
        feature_result = build_feature_snapshots(feature_version=feature_version)
        return {"market_regime": regime_result, "feature_snapshot": feature_result}

    return _run_managed_task(
        "build_feature_snapshots",
        "feature",
        payload,
        _work,
        background=background,
    )


def build_predictions_task(
    model_version: str | None = None,
    feature_version: str | None = None,
    background: bool = False,
) -> str:
    payload = {"model_version": model_version, "feature_version": feature_version}
    return _run_managed_task(
        "build_baseline_predictions",
        "forecast",
        payload,
        lambda: build_baseline_predictions(model_version=model_version, feature_version=feature_version),
        background=background,
    )


def export_training_dataset_task(
    feature_version: str | None = None,
    label_version: str | None = None,
    export_name: str | None = None,
) -> str:
    with SessionLocal() as session:
        run_id = _create_task(
            session,
            "export_training_dataset",
            "forecast",
            {
                "feature_version": feature_version,
                "label_version": label_version,
                "export_name": export_name,
            },
        )
        try:
            result = export_training_dataset(
                feature_version=feature_version,
                label_version=label_version,
                export_name=export_name,
            )
            _finish_task(session, run_id, "SUCCESS", result)
        except Exception as exc:
            _finish_task(
                session,
                run_id,
                "FAILED",
                {
                    "feature_version": feature_version,
                    "label_version": label_version,
                    "export_name": export_name,
                },
                str(exc),
            )
    return run_id


def train_forecast_model_task(
    model_version: str | None = None,
    feature_version: str | None = None,
    label_version: str | None = None,
) -> str:
    with SessionLocal() as session:
        run_id = _create_task(
            session,
            "train_logistic_forecast_model",
            "forecast",
            {
                "model_version": model_version,
                "feature_version": feature_version,
                "label_version": label_version,
            },
        )
        try:
            result = train_logistic_models(
                model_version=model_version,
                feature_version=feature_version,
                label_version=label_version,
            )
            _finish_task(session, run_id, "SUCCESS", result)
        except Exception as exc:
            _finish_task(
                session,
                run_id,
                "FAILED",
                {
                    "model_version": model_version,
                    "feature_version": feature_version,
                    "label_version": label_version,
                },
                str(exc),
            )
    return run_id


def build_model_predictions_task(
    model_version: str | None = None,
    feature_version: str | None = None,
) -> str:
    with SessionLocal() as session:
        run_id = _create_task(
            session,
            "build_trained_predictions",
            "forecast",
            {"model_version": model_version, "feature_version": feature_version},
        )
        try:
            result = build_trained_predictions(
                model_version=model_version,
                feature_version=feature_version,
            )
            _finish_task(session, run_id, "SUCCESS", result)
        except Exception as exc:
            _finish_task(
                session,
                run_id,
                "FAILED",
                {"model_version": model_version, "feature_version": feature_version},
                str(exc),
            )
    return run_id


def evaluate_forecast_models_task(
    model_version: str | None = None,
    feature_version: str | None = None,
    label_version: str | None = None,
) -> str:
    with SessionLocal() as session:
        run_id = _create_task(
            session,
            "evaluate_shadow_models",
            "forecast",
            {
                "model_version": model_version,
                "feature_version": feature_version,
                "label_version": label_version,
            },
        )
        try:
            result = evaluate_shadow_models(
                model_version=model_version,
                feature_version=feature_version,
                label_version=label_version,
            )
            _finish_task(session, run_id, "SUCCESS", result)
        except Exception as exc:
            _finish_task(
                session,
                run_id,
                "FAILED",
                {
                    "model_version": model_version,
                    "feature_version": feature_version,
                    "label_version": label_version,
                },
                str(exc),
            )
    return run_id


def rebuild_from_csv_pipeline_task(
    market_file_path: str | None = None,
    index_file_path: str | None = None,
    label_version: str | None = None,
    feature_version: str | None = None,
    model_version: str | None = None,
) -> str:
    with SessionLocal() as session:
        run_id = _create_task(
            session,
            "rebuild_from_csv_pipeline",
            "pipeline",
            {
                "market_file_path": market_file_path,
                "index_file_path": index_file_path,
                "label_version": label_version,
                "feature_version": feature_version,
                "model_version": model_version,
            },
        )

    steps: list[dict] = []
    try:
        if market_file_path:
            market_run_id = ingest_market_csv_task(file_path=market_file_path)
            steps.append(_task_snapshot(get_task_status(market_run_id)))
        if index_file_path:
            index_run_id = ingest_index_csv_task(file_path=index_file_path)
            steps.append(_task_snapshot(get_task_status(index_run_id)))

        label_run_id = build_labels_task(label_version=label_version)
        steps.append(_task_snapshot(get_task_status(label_run_id)))

        feature_run_id = build_features_task(feature_version=feature_version)
        steps.append(_task_snapshot(get_task_status(feature_run_id)))

        prediction_run_id = build_predictions_task(
            model_version=model_version,
            feature_version=feature_version,
        )
        steps.append(_task_snapshot(get_task_status(prediction_run_id)))

        failed_steps = [step for step in steps if step["status"] != "SUCCESS"]
        final_status = "FAILED" if failed_steps else "SUCCESS"
        payload = {
            "market_file_path": market_file_path,
            "index_file_path": index_file_path,
            "label_version": label_version,
            "feature_version": feature_version,
            "model_version": model_version,
            "steps": steps,
        }

        with SessionLocal() as session:
            _finish_task(
                session,
                run_id,
                final_status,
                payload,
                None if not failed_steps else "pipeline contains failed step",
            )
    except Exception as exc:
        with SessionLocal() as session:
            _finish_task(
                session,
                run_id,
                "FAILED",
                {
                    "market_file_path": market_file_path,
                    "index_file_path": index_file_path,
                    "label_version": label_version,
                    "feature_version": feature_version,
                    "model_version": model_version,
                    "steps": steps,
                },
                str(exc),
            )
    return run_id


def refresh_news_pipeline_task(
    news_limit: int = 80,
    evidence_limit: int = 200,
    backend_override: str | None = None,
    *,
    background: bool = False,
) -> str:
    payload = {
        "news_limit": news_limit,
        "evidence_limit": evidence_limit,
        "backend_override": backend_override,
    }

    def _work() -> dict:
        steps: list[dict] = []
        news_run_id = ingest_news_task(limit=news_limit)
        steps.append(_task_snapshot(get_task_status(news_run_id)))

        backfill_run_id = backfill_news_metadata_task(limit=max(200, news_limit * 4), only_missing=True)
        steps.append(_task_snapshot(get_task_status(backfill_run_id)))

        evidence_run_id = extract_evidence_task(limit=evidence_limit, backend_override=backend_override)
        steps.append(_task_snapshot(get_task_status(evidence_run_id)))

        failed_steps = [step for step in steps if step["status"] != "SUCCESS"]
        if failed_steps:
            raise RuntimeError("pipeline contains failed step")
        news_ingest_summary = _refresh_news_pipeline_summary(steps)
        return {
            "news_limit": news_limit,
            "evidence_limit": evidence_limit,
            "backend_override": backend_override,
            "steps": steps,
            "news_ingest_summary": news_ingest_summary,
        }

    return _run_managed_task(
        "refresh_news_pipeline",
        "pipeline",
        payload,
        _work,
        background=background,
    )
