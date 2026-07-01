from __future__ import annotations

import csv
import re
from datetime import date
from decimal import Decimal
from pathlib import Path

try:
    import akshare as ak
except ImportError:  # pragma: no cover - optional runtime dependency
    ak = None

from shared.config import settings


def _to_decimal(value: object) -> Decimal | None:
    if value is None:
        return None
    text = str(value).strip()
    if text in {"", "nan", "None", "null", "-"}:
        return None
    return Decimal(text)


def _normalize_text(value: object) -> str:
    return str(value or "").strip()


def _normalize_headers(row: dict[str, object]) -> dict[str, object]:
    return {_normalize_text(key).lstrip("\ufeff"): value for key, value in row.items()}


def _pick_value(row: dict[str, object], aliases: tuple[str, ...]) -> object:
    for alias in aliases:
        value = row.get(alias)
        if _normalize_text(value):
            return value
    return None


def _normalize_code(value: object) -> str:
    text = _normalize_text(value)
    if not text:
        return ""
    match = re.search(r"(\d{6})", text)
    if match:
        return match.group(1)
    return text.upper()


def _parse_trade_date(value: object) -> date:
    text = _normalize_text(value)
    if not text:
        raise ValueError("trade_date is required")
    text = text.split(" ")[0].replace("/", "-").replace(".", "-")
    if re.fullmatch(r"\d{8}", text):
        text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
    return date.fromisoformat(text)


def _iter_csv_files(file_path: str | Path) -> list[Path]:
    path = Path(file_path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(item for item in path.glob("*.csv") if item.is_file())
    return []


def _infer_code_from_filename(path: Path) -> str:
    return _normalize_code(path.stem)


def _to_bool(value: object) -> bool:
    return _normalize_text(value).lower() in {"1", "true", "yes", "y", "是"}


def _safe_fetch(fetcher):
    try:
        return fetcher()
    except Exception:
        return None


def load_market_csv(file_path: str | Path) -> list[dict]:
    records: list[dict] = []
    for path in _iter_csv_files(file_path):
        with open(path, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                normalized = _normalize_headers(row)
                security_code = _normalize_code(
                    _pick_value(normalized, ("security_code", "代码", "证券代码", "股票代码"))
                    or _infer_code_from_filename(path)
                )
                trade_date_raw = _pick_value(normalized, ("trade_date", "日期", "交易日期", "date"))
                if not security_code or not _normalize_text(trade_date_raw):
                    continue
                records.append(
                    {
                        "security_code": security_code,
                        "trade_date": _parse_trade_date(trade_date_raw),
                        "open": _to_decimal(_pick_value(normalized, ("open", "开盘", "开盘价"))),
                        "high": _to_decimal(_pick_value(normalized, ("high", "最高", "最高价"))),
                        "low": _to_decimal(_pick_value(normalized, ("low", "最低", "最低价"))),
                        "close": _to_decimal(_pick_value(normalized, ("close", "收盘", "收盘价", "最新价"))),
                        "pre_close": _to_decimal(_pick_value(normalized, ("pre_close", "昨收", "昨收价", "前收盘"))),
                        "volume": _to_decimal(_pick_value(normalized, ("volume", "成交量", "总手"))),
                        "amount": _to_decimal(_pick_value(normalized, ("amount", "成交额", "成交金额"))),
                        "turnover_rate": _to_decimal(_pick_value(normalized, ("turnover_rate", "换手率"))),
                        "amplitude": _to_decimal(_pick_value(normalized, ("amplitude", "振幅"))),
                        "adj_factor": _to_decimal(_pick_value(normalized, ("adj_factor", "复权因子"))),
                        "is_suspended": _to_bool(_pick_value(normalized, ("is_suspended", "停牌"))),
                        "source_vendor": _normalize_text(
                            _pick_value(normalized, ("source_vendor", "数据源", "来源"))
                        )
                        or "csv",
                    }
                )
    return records


def load_index_csv(file_path: str | Path) -> list[dict]:
    records: list[dict] = []
    for path in _iter_csv_files(file_path):
        with open(path, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                normalized = _normalize_headers(row)
                index_code = _normalize_code(
                    _pick_value(normalized, ("index_code", "代码", "指数代码"))
                    or _infer_code_from_filename(path)
                )
                trade_date_raw = _pick_value(normalized, ("trade_date", "日期", "交易日期", "date"))
                if not index_code or not _normalize_text(trade_date_raw):
                    continue
                records.append(
                    {
                        "index_code": index_code,
                        "trade_date": _parse_trade_date(trade_date_raw),
                        "open": _to_decimal(_pick_value(normalized, ("open", "开盘", "开盘价"))),
                        "high": _to_decimal(_pick_value(normalized, ("high", "最高", "最高价"))),
                        "low": _to_decimal(_pick_value(normalized, ("low", "最低", "最低价"))),
                        "close": _to_decimal(_pick_value(normalized, ("close", "收盘", "收盘价", "最新价"))),
                        "volume": _to_decimal(_pick_value(normalized, ("volume", "成交量", "总手"))),
                        "amount": _to_decimal(_pick_value(normalized, ("amount", "成交额", "成交金额"))),
                        "source_vendor": _normalize_text(
                            _pick_value(normalized, ("source_vendor", "数据源", "来源"))
                        )
                        or "csv",
                    }
                )
    return records


def fetch_a_share_daily_snapshot(limit: int = 200) -> list[dict]:
    market_csv_path = settings.raw_data_dir / "market" / "market_daily.csv"
    cached_records = load_market_csv(market_csv_path)
    if cached_records:
        return cached_records[:limit]

    if ak is None:
        return []
    df = _safe_fetch(ak.stock_zh_a_spot_em)
    if df is None:
        return []
    df = df.head(limit)
    records: list[dict] = []
    trade_date = date.today()
    for _, row in df.iterrows():
        records.append(
            {
                "security_code": str(row["代码"]),
                "trade_date": trade_date,
                "open": None,
                "high": None,
                "low": None,
                "close": _to_decimal(row.get("最新价")),
                "pre_close": None,
                "volume": _to_decimal(row.get("成交量")),
                "amount": _to_decimal(row.get("成交额")),
                "turnover_rate": _to_decimal(row.get("换手率")),
                "amplitude": _to_decimal(row.get("振幅")),
                "adj_factor": None,
                "is_suspended": False,
                "source_vendor": "akshare",
            }
        )
    return records


def fetch_index_snapshot() -> list[dict]:
    index_csv_path = settings.raw_data_dir / "market" / "index_daily.csv"
    cached_records = load_index_csv(index_csv_path)
    if cached_records:
        return cached_records

    if ak is None:
        return []
    df = _safe_fetch(ak.stock_zh_index_spot_em)
    if df is None:
        return []
    records: list[dict] = []
    trade_date = date.today()
    for _, row in df.iterrows():
        records.append(
            {
                "index_code": str(row["代码"]),
                "trade_date": trade_date,
                "open": None,
                "high": None,
                "low": None,
                "close": _to_decimal(row.get("最新价")),
                "volume": _to_decimal(row.get("成交量")),
                "amount": _to_decimal(row.get("成交额")),
                "source_vendor": "akshare",
            }
        )
    return records
