from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shared.config import settings


MARKET_MEMORY_DIR = settings.artifact_dir / "market_memory"
MARKET_MEMORY_DIR.mkdir(parents=True, exist_ok=True)


def _artifact_path(name: str = "market_overview") -> Path:
    safe_name = str(name or "market_overview").strip().replace("/", "_").replace("\\", "_")
    return MARKET_MEMORY_DIR / f"{safe_name}.jsonl"


def list_market_memory_artifacts(name: str = "market_overview", limit: int = 20) -> list[dict[str, Any]]:
    path = _artifact_path(name)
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
            str(item.get("as_of_time") or ""),
        ),
        reverse=True,
    )
    return rows[:limit]


def append_market_memory_record(record: dict[str, Any], name: str = "market_overview") -> dict[str, Any]:
    if not isinstance(record, dict) or not record:
        return {"status": "SKIPPED", "reason": "missing_record"}

    path = _artifact_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = list_market_memory_artifacts(name=name, limit=1)
    latest = existing[0] if existing else None
    dedupe_keys = [
        "as_of_time",
        "stance_tag",
        "market_stance",
        "priority_ratio",
        "defensive_ratio",
        "top_focus_codes",
        "summary",
    ]
    if latest and all(latest.get(key) == record.get(key) for key in dedupe_keys):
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


def get_market_memory_overview(limit: int = 10, name: str = "market_overview") -> dict[str, Any]:
    records = list_market_memory_artifacts(name=name, limit=limit)
    return {
        "status": "AVAILABLE" if records else "EMPTY",
        "record_count": len(records),
        "latest_record": records[0] if records else None,
        "records": records,
        "storage_path": str(_artifact_path(name)),
    }
