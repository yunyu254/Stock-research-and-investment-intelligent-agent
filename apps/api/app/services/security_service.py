from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from apps.api.app.schemas.securities import SecurityDetail, SecuritySummary
from shared.config import settings


POOL_FILE = settings.project_root / "shared" / "stock_pool" / "core_pool.yaml"


@lru_cache(maxsize=1)
def load_pool() -> list[dict]:
    if not Path(POOL_FILE).exists():
        return []
    with open(POOL_FILE, "r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return payload.get("securities", [])


def list_securities(
    keyword: str | None = None,
    market_type: str | None = None,
    core_only: bool = False,
) -> list[SecuritySummary]:
    securities = load_pool()
    result: list[SecuritySummary] = []
    keyword_lower = keyword.lower() if keyword else None

    for item in securities:
        if market_type and item["market_type"] != market_type:
            continue
        if core_only and not item["is_core_pool"]:
            continue
        if keyword_lower:
            haystack = f'{item["security_code"]} {item["security_name"]}'.lower()
            if keyword_lower not in haystack:
                continue
        result.append(SecuritySummary(**item))
    return result


def get_security_detail(security_code: str) -> SecurityDetail | None:
    for item in load_pool():
        if item["security_code"] == security_code:
            return SecurityDetail(
                **item,
                status="ACTIVE",
                currency="HKD" if item["exchange"] == "HKEX" else "CNY",
            )
    return None
