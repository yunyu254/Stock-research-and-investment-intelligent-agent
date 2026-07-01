from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict


class FeatureSnapshotOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    security_code: str
    trade_date: date
    feature_version: str
    price_volume_json: dict | None
    event_json: dict | None
    market_regime_json: dict | None
    created_at: datetime | None


class LabelSnapshotOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    security_code: str
    trade_date: date
    label_version: str
    y_up_5: int | None
    y_up_20: int | None
    y_up_60: int | None
    y_excess_20: int | None
    y_excess_60: int | None
    y_drawdown_20: int | None
    y_drawdown_60: int | None
    created_at: datetime | None
