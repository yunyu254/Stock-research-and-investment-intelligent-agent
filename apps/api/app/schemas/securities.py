from __future__ import annotations

from pydantic import BaseModel


class SecuritySummary(BaseModel):
    security_code: str
    security_name: str
    exchange: str
    market_type: str
    security_type: str
    is_core_pool: bool
    is_benchmark: bool
    is_observation_only: bool
    theme_tags: list[str]


class SecurityDetail(SecuritySummary):
    status: str
    currency: str
