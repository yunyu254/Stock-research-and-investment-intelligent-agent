from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shared.config import settings


ANALYSIS_MEMORY_DIR = settings.artifact_dir / "analysis_memory"
ANALYSIS_MEMORY_DIR.mkdir(parents=True, exist_ok=True)


def _artifact_path(security_code: str) -> Path:
    safe_code = str(security_code or "").strip().replace("/", "_").replace("\\", "_")
    return ANALYSIS_MEMORY_DIR / f"{safe_code}.jsonl"


def list_analysis_memory_artifacts(security_code: str, limit: int = 20) -> list[dict[str, Any]]:
    path = _artifact_path(security_code)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    except Exception:
        return []
    rows.sort(
        key=lambda item: (
            str(item.get("analysis_time") or ""),
            str(item.get("predict_date") or ""),
        ),
        reverse=True,
    )
    return rows[:limit]


def append_analysis_memory_record(record: dict[str, Any]) -> dict[str, Any]:
    security_code = str(record.get("security_code") or "").strip()
    if not security_code:
        return {"status": "SKIPPED", "reason": "missing_security_code"}

    path = _artifact_path(security_code)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = list_analysis_memory_artifacts(security_code, limit=1)
    latest = existing[0] if existing else None
    dedupe_keys = [
        "predict_date",
        "final_action_label",
        "selected_output_mode",
        "confidence_score",
        "summary",
    ]
    if latest and all((latest.get(key) == record.get(key)) for key in dedupe_keys):
        return {
            "status": "SKIPPED",
            "reason": "duplicate_latest_record",
            "path": str(path),
        }

    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {
        "status": "WRITTEN",
        "path": str(path),
    }


def get_analysis_memory_overview(security_code: str, limit: int = 10) -> dict[str, Any]:
    records = list_analysis_memory_artifacts(security_code, limit=limit)
    return {
        "status": "AVAILABLE" if records else "EMPTY",
        "security_code": security_code,
        "record_count": len(records),
        "latest_record": records[0] if records else None,
        "records": records,
        "storage_path": str(_artifact_path(security_code)),
    }
