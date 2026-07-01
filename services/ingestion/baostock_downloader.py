from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from apps.api.app.services.security_service import load_pool
from shared.config import settings


STOCK_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg"
INDEX_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,pctChg"
DEFAULT_START_DATE = "2020-01-01"
DEFAULT_ADJUST_FLAG = "2"


@dataclass
class DownloadTarget:
    security_code: str
    security_name: str
    exchange: str
    market_type: str


def _load_baostock():
    try:
        import baostock as bs
    except ModuleNotFoundError as exc:
        raise RuntimeError("缺少 baostock 依赖，请先安装 requirements.txt") from exc
    return bs


def _to_bs_code(security_code: str, exchange: str) -> str:
    if exchange == "SSE":
        prefix = "sh"
    elif exchange == "SZSE":
        prefix = "sz"
    elif exchange == "BSE":
        prefix = "bj"
    else:
        raise ValueError(f"不支持的交易所: {exchange}")
    return f"{prefix}.{security_code}"


def _fetch_rows(
    bs: Any,
    code: str,
    fields: str,
    start_date: str,
    end_date: str,
    adjustflag: str,
) -> pd.DataFrame:
    rs = bs.query_history_k_data_plus(
        code,
        fields,
        start_date=start_date,
        end_date=end_date,
        frequency="d",
        adjustflag=adjustflag,
    )
    if rs.error_code != "0":
        raise RuntimeError(f"baostock query failed: code={code}, message={rs.error_msg}")

    rows: list[list[str]] = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields)


def _ensure_date_text(value: str | None, default_value: str) -> str:
    return value or default_value


def _build_stock_frame(df: pd.DataFrame, target: DownloadTarget) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "security_code",
                "trade_date",
                "open",
                "high",
                "low",
                "close",
                "pre_close",
                "volume",
                "amount",
                "turnover_rate",
                "amplitude",
                "adj_factor",
                "is_suspended",
                "source_vendor",
            ]
        )
    numeric_columns = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    amplitude = ((df["high"] - df["low"]) / df["preclose"].replace(0, pd.NA)) * 100
    output = pd.DataFrame(
        {
            "security_code": target.security_code,
            "trade_date": df["date"],
            "open": df["open"],
            "high": df["high"],
            "low": df["low"],
            "close": df["close"],
            "pre_close": df["preclose"],
            "volume": df["volume"],
            "amount": df["amount"],
            "turnover_rate": df["turn"],
            "amplitude": amplitude,
            "adj_factor": None,
            "is_suspended": df["tradestatus"].astype(str) != "1",
            "source_vendor": "baostock",
        }
    )
    return output.sort_values("trade_date").reset_index(drop=True)


def _build_index_frame(df: pd.DataFrame, target: DownloadTarget) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "index_code",
                "trade_date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
                "source_vendor",
            ]
        )
    numeric_columns = ["open", "high", "low", "close", "preclose", "volume", "amount", "pctChg"]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    output = pd.DataFrame(
        {
            "index_code": target.security_code,
            "trade_date": df["date"],
            "open": df["open"],
            "high": df["high"],
            "low": df["low"],
            "close": df["close"],
            "volume": df["volume"],
            "amount": df["amount"],
            "source_vendor": "baostock",
        }
    )
    return output.sort_values("trade_date").reset_index(drop=True)


def _write_csv(df: pd.DataFrame, file_path: Path) -> int:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(file_path, index=False, encoding="utf-8-sig")
    return len(df)


def _stock_targets(core_only: bool = True) -> list[DownloadTarget]:
    targets: list[DownloadTarget] = []
    for item in load_pool():
        if item["market_type"] != "A_SHARE":
            continue
        if core_only and not item["is_core_pool"]:
            continue
        targets.append(
            DownloadTarget(
                security_code=item["security_code"],
                security_name=item["security_name"],
                exchange=item["exchange"],
                market_type=item["market_type"],
            )
        )
    return targets


def _index_targets() -> list[DownloadTarget]:
    targets: list[DownloadTarget] = []
    for item in load_pool():
        if item["market_type"] != "INDEX":
            continue
        if not item.get("is_benchmark", False):
            continue
        targets.append(
            DownloadTarget(
                security_code=item["security_code"],
                security_name=item["security_name"],
                exchange=item["exchange"],
                market_type=item["market_type"],
            )
        )
    return targets


def download_baostock_market_data(
    start_date: str | None = None,
    end_date: str | None = None,
    core_only: bool = True,
) -> dict:
    bs = _load_baostock()
    final_start_date = _ensure_date_text(start_date, DEFAULT_START_DATE)
    final_end_date = _ensure_date_text(end_date, date.today().isoformat())

    login_result = bs.login()
    if login_result.error_code != "0":
        raise RuntimeError(f"baostock login failed: {login_result.error_msg}")

    securities_dir = settings.raw_data_dir / "market" / "securities"
    indexes_dir = settings.raw_data_dir / "market" / "indexes"
    manifest: dict[str, Any] = {
        "vendor": "baostock",
        "start_date": final_start_date,
        "end_date": final_end_date,
        "securities_dir": str(securities_dir),
        "indexes_dir": str(indexes_dir),
        "stock_files": 0,
        "index_files": 0,
        "stock_rows": 0,
        "index_rows": 0,
        "failed_targets": [],
    }

    try:
        for target in _stock_targets(core_only=core_only):
            try:
                raw_df = _fetch_rows(
                    bs,
                    _to_bs_code(target.security_code, target.exchange),
                    STOCK_FIELDS,
                    final_start_date,
                    final_end_date,
                    DEFAULT_ADJUST_FLAG,
                )
                output_df = _build_stock_frame(raw_df, target)
                if output_df.empty:
                    continue
                row_count = _write_csv(output_df, securities_dir / f"{target.security_code}.csv")
                manifest["stock_files"] += 1
                manifest["stock_rows"] += row_count
            except Exception as exc:
                manifest["failed_targets"].append(
                    {
                        "security_code": target.security_code,
                        "security_name": target.security_name,
                        "message": str(exc),
                    }
                )

        for target in _index_targets():
            try:
                raw_df = _fetch_rows(
                    bs,
                    _to_bs_code(target.security_code, target.exchange),
                    INDEX_FIELDS,
                    final_start_date,
                    final_end_date,
                    "3",
                )
                output_df = _build_index_frame(raw_df, target)
                if output_df.empty:
                    continue
                row_count = _write_csv(output_df, indexes_dir / f"{target.security_code}.csv")
                manifest["index_files"] += 1
                manifest["index_rows"] += row_count
            except Exception as exc:
                manifest["failed_targets"].append(
                    {
                        "security_code": target.security_code,
                        "security_name": target.security_name,
                        "message": str(exc),
                    }
                )
    finally:
        bs.logout()

    manifest["success_targets"] = manifest["stock_files"] + manifest["index_files"]
    return manifest
