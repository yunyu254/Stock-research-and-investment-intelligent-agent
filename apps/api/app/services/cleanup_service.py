from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import and_, delete, func, or_, select

from shared.config import settings
from shared.db.models import DocumentSecurityLink, EvidenceItem, RawDocument, TaskRunLog
from shared.db.session import SessionLocal


def _utc_now() -> datetime:
    return datetime.utcnow()


def _cutoff(days: int) -> datetime:
    return _utc_now() - timedelta(days=max(days, 0))


def _file_mtime(path: Path) -> datetime:
    return datetime.utcfromtimestamp(path.stat().st_mtime)


def _prune_empty_dirs(root: Path, dry_run: bool) -> int:
    if not root.exists():
        return 0

    removed = 0
    for path in sorted((item for item in root.rglob("*") if item.is_dir()), key=lambda item: len(item.parts), reverse=True):
        try:
            next(path.iterdir())
        except StopIteration:
            removed += 1
            if not dry_run:
                path.rmdir()
        except OSError:
            continue
    return removed


def _cleanup_files_by_age(root: Path, cutoff: datetime, dry_run: bool) -> dict:
    report = {
        "root": str(root),
        "deleted_files": 0,
        "deleted_dirs": 0,
        "reclaimed_bytes": 0,
    }
    if not root.exists():
        report["status"] = "missing"
        return report

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            if _file_mtime(path) >= cutoff:
                continue
            size = path.stat().st_size
        except OSError:
            continue

        report["deleted_files"] += 1
        report["reclaimed_bytes"] += size
        if not dry_run:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                report.setdefault("unlink_errors", []).append(str(path))

    report["deleted_dirs"] = _prune_empty_dirs(root, dry_run)
    report["status"] = "ok"
    return report


def _cleanup_logs(dry_run: bool) -> dict:
    report = {
        "root": str(settings.log_dir),
        "deleted_files": 0,
        "deleted_dirs": 0,
        "reclaimed_bytes": 0,
    }
    if not settings.log_dir.exists():
        report["status"] = "missing"
        return report

    log_cutoff = _cutoff(settings.log_retention_days)
    error_cutoff = _cutoff(settings.error_log_retention_days)
    for path in settings.log_dir.rglob("*"):
        if not path.is_file():
            continue
        try:
            modified_at = _file_mtime(path)
            size = path.stat().st_size
        except OSError:
            continue

        name_lower = path.name.lower()
        target_cutoff = error_cutoff if "error" in name_lower else log_cutoff
        if modified_at >= target_cutoff:
            continue

        report["deleted_files"] += 1
        report["reclaimed_bytes"] += size
        if not dry_run:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                report.setdefault("unlink_errors", []).append(str(path))

    report["deleted_dirs"] = _prune_empty_dirs(settings.log_dir, dry_run)
    report["status"] = "ok"
    return report


def _cleanup_artifacts(dry_run: bool) -> dict:
    report = {
        "root": str(settings.artifact_dir),
        "keep_versions": settings.artifact_keep_versions,
        "deleted_files": 0,
        "deleted_dirs": 0,
        "reclaimed_bytes": 0,
        "groups": {},
    }
    if not settings.artifact_dir.exists():
        report["status"] = "missing"
        return report

    grouped_files: dict[Path, list[Path]] = defaultdict(list)
    for path in settings.artifact_dir.rglob("*"):
        if path.is_file():
            grouped_files[path.parent].append(path)

    for group_dir, files in grouped_files.items():
        ordered = sorted(files, key=lambda item: (item.stat().st_mtime, item.name), reverse=True)
        stale_files = ordered[settings.artifact_keep_versions :]
        report["groups"][str(group_dir)] = {
            "total_files": len(ordered),
            "kept_files": min(len(ordered), settings.artifact_keep_versions),
            "deleted_files": len(stale_files),
        }
        for path in stale_files:
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            report["deleted_files"] += 1
            report["reclaimed_bytes"] += size
            if not dry_run:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    report.setdefault("unlink_errors", []).append(str(path))

    report["deleted_dirs"] = _prune_empty_dirs(settings.artifact_dir, dry_run)
    report["status"] = "ok"
    return report


def _cleanup_news_documents(dry_run: bool) -> dict:
    cutoff = _cutoff(settings.news_retention_days)
    report = {
        "cutoff": cutoff.isoformat(),
        "source_type": "NEWS",
        "deleted_documents": 0,
        "deleted_links": 0,
        "deleted_evidences": 0,
        "deleted_files": 0,
        "deleted_dirs": 0,
        "reclaimed_bytes": 0,
    }

    with SessionLocal() as session:
        stale_rows = session.execute(
            select(
                RawDocument.id,
                RawDocument.storage_path,
            ).where(
                RawDocument.source_type == "NEWS",
                or_(
                    RawDocument.publish_time < cutoff,
                    and_(RawDocument.publish_time.is_(None), RawDocument.crawl_time < cutoff),
                ),
            )
        ).all()
        doc_ids = [row.id for row in stale_rows]

        if not doc_ids:
            report["status"] = "ok"
            return report

        report["deleted_documents"] = len(doc_ids)
        report["deleted_links"] = session.scalar(
            select(func.count()).select_from(DocumentSecurityLink).where(DocumentSecurityLink.doc_id.in_(doc_ids))
        ) or 0
        report["deleted_evidences"] = session.scalar(
            select(func.count()).select_from(EvidenceItem).where(EvidenceItem.doc_id.in_(doc_ids))
        ) or 0

        for row in stale_rows:
            storage_path = row.storage_path
            if not storage_path:
                continue
            path = Path(storage_path)
            try:
                size = path.stat().st_size if path.exists() else 0
            except OSError:
                size = 0
            if path.exists():
                report["deleted_files"] += 1
                report["reclaimed_bytes"] += size
                if not dry_run:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        report.setdefault("unlink_errors", []).append(str(path))

        if not dry_run:
            session.execute(delete(EvidenceItem).where(EvidenceItem.doc_id.in_(doc_ids)))
            session.execute(delete(DocumentSecurityLink).where(DocumentSecurityLink.doc_id.in_(doc_ids)))
            session.execute(delete(RawDocument).where(RawDocument.id.in_(doc_ids)))
            session.commit()

    report["deleted_dirs"] = _prune_empty_dirs(settings.raw_data_dir / "news", dry_run)
    report["status"] = "ok"
    return report


def _cleanup_task_logs(dry_run: bool) -> dict:
    cutoff = _cutoff(settings.task_log_retention_days)
    report = {
        "cutoff": cutoff.isoformat(),
        "deleted_rows": 0,
    }

    with SessionLocal() as session:
        stale_ids = list(
            session.scalars(
                select(TaskRunLog.id).where(
                    TaskRunLog.status != "RUNNING",
                    or_(
                        TaskRunLog.ended_at < cutoff,
                        and_(TaskRunLog.ended_at.is_(None), TaskRunLog.created_at < cutoff),
                    ),
                )
            ).all()
        )
        report["deleted_rows"] = len(stale_ids)
        if stale_ids and not dry_run:
            session.execute(delete(TaskRunLog).where(TaskRunLog.id.in_(stale_ids)))
            session.commit()

    report["status"] = "ok"
    return report


def run_local_cleanup(dry_run: bool = True) -> dict:
    return {
        "dry_run": dry_run,
        "policy": {
            "temp_retention_days": settings.temp_retention_days,
            "cache_retention_days": settings.cache_retention_days,
            "news_retention_days": settings.news_retention_days,
            "log_retention_days": settings.log_retention_days,
            "error_log_retention_days": settings.error_log_retention_days,
            "task_log_retention_days": settings.task_log_retention_days,
            "artifact_keep_versions": settings.artifact_keep_versions,
        },
        "targets": {
            "temp_files": _cleanup_files_by_age(
                root=settings.temp_dir,
                cutoff=_cutoff(settings.temp_retention_days),
                dry_run=dry_run,
            ),
            "cache_files": _cleanup_files_by_age(
                root=settings.cache_dir,
                cutoff=_cutoff(settings.cache_retention_days),
                dry_run=dry_run,
            ),
            "news_documents": _cleanup_news_documents(dry_run=dry_run),
            "log_files": _cleanup_logs(dry_run=dry_run),
            "artifacts": _cleanup_artifacts(dry_run=dry_run),
            "task_logs": _cleanup_task_logs(dry_run=dry_run),
        },
        "executed_at": _utc_now().isoformat(),
    }
