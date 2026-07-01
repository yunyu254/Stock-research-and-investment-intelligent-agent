from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class MarketDailyItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    security_code: str
    trade_date: date
    open: Decimal | None
    high: Decimal | None
    low: Decimal | None
    close: Decimal | None
    pre_close: Decimal | None
    volume: Decimal | None
    amount: Decimal | None
    turnover_rate: Decimal | None
    amplitude: Decimal | None
    adj_factor: Decimal | None
    is_suspended: bool
    source_vendor: str


class IndexDailyItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    index_code: str
    trade_date: date
    open: Decimal | None
    high: Decimal | None
    low: Decimal | None
    close: Decimal | None
    volume: Decimal | None
    amount: Decimal | None
    source_vendor: str
