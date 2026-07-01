from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from shared.config import settings

try:
    import akshare as ak
except ImportError:  # pragma: no cover - optional dependency
    ak = None


FUNDAMENTAL_CACHE_DIR = settings.cache_dir / "fundamentals"
FUNDAMENTAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_TTL = timedelta(hours=24)


def _now_utc() -> datetime:
    return datetime.utcnow()


def _cache_path(security_code: str) -> Path:
    return FUNDAMENTAL_CACHE_DIR / f"{security_code}.json"


def _load_cached_snapshot(security_code: str) -> dict | None:
    path = _cache_path(security_code)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    fetched_at = payload.get("fetched_at")
    if not fetched_at:
        return None
    try:
        fetched_time = datetime.fromisoformat(str(fetched_at))
    except ValueError:
        return None
    if _now_utc() - fetched_time > CACHE_TTL:
        return None
    payload["cache_status"] = "HIT"
    return payload


def _write_cache(security_code: str, payload: dict) -> None:
    path = _cache_path(security_code)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _safe_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "").replace("%", "")
    if not text or text.lower() == "nan" or text == "--":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _pick_value(row: dict[str, object], keyword_groups: list[list[str]]) -> float | None:
    for keywords in keyword_groups:
        for key, value in row.items():
            normalized_key = str(key).lower()
            if all(keyword.lower() in normalized_key for keyword in keywords):
                number = _safe_float(value)
                if number is not None:
                    return number
    return None


def _pick_report_date(row: dict[str, object]) -> str | None:
    for key, value in row.items():
        key_text = str(key)
        if any(token in key_text for token in ["报告期", "日期", "截止", "statDate", "date"]):
            text = str(value).strip()
            if text and text.lower() != "nan":
                return text
    return None


def _choose_latest_row(rows: list[dict[str, object]]) -> dict[str, object] | None:
    if not rows:
        return None

    def sort_key(item: dict[str, object]) -> str:
        return _pick_report_date(item) or ""

    return sorted(rows, key=sort_key, reverse=True)[0]


def _call_akshare(func_name: str, security_code: str):
    if ak is None:
        return None
    func = getattr(ak, func_name, None)
    if func is None:
        return None

    candidate_kwargs = [
        {"symbol": security_code},
        {"stock": security_code},
        {"code": security_code},
    ]
    for kwargs in candidate_kwargs:
        try:
            df = func(**kwargs)
            if df is not None and not getattr(df, "empty", True):
                return df
        except Exception:
            continue
    return None


def _find_latest_period_column(df: pd.DataFrame) -> str | None:
    period_columns = [str(col) for col in df.columns if str(col).isdigit()]
    if not period_columns:
        return None
    return sorted(period_columns, reverse=True)[0]


def _pick_metric_from_wide_df(
    df: pd.DataFrame,
    latest_period: str,
    indicator_keywords: list[str],
    option_keywords: list[str] | None = None,
) -> float | None:
    if "指标" not in df.columns or latest_period not in df.columns:
        return None
    indicator_series = df["指标"].astype(str)
    mask = indicator_series.apply(lambda text: all(keyword in text for keyword in indicator_keywords))
    if option_keywords and "选项" in df.columns:
        option_series = df["选项"].astype(str)
        option_mask = option_series.apply(lambda text: any(keyword in text for keyword in option_keywords))
        filtered = df[mask & option_mask]
        if filtered.empty:
            filtered = df[mask]
    else:
        filtered = df[mask]

    if filtered.empty:
        return None

    for _, row in filtered.iterrows():
        value = _safe_float(row.get(latest_period))
        if value is not None:
            return value
    return None


def _fetch_from_financial_abstract(security_code: str) -> dict | None:
    df = _call_akshare("stock_financial_abstract", security_code)
    if df is None or getattr(df, "empty", True):
        return None

    latest_period = _find_latest_period_column(df)
    if not latest_period:
        return None

    metrics = {
        "revenue_yoy": _pick_metric_from_wide_df(df, latest_period, ["营业总收入增长率"], option_keywords=["成长能力"]),
        "net_profit_yoy": _pick_metric_from_wide_df(df, latest_period, ["归母净利润增长率"], option_keywords=["成长能力"]),
        "gross_margin": _pick_metric_from_wide_df(df, latest_period, ["毛利率"], option_keywords=["常用指标", "盈利能力"]),
        "roe": _pick_metric_from_wide_df(df, latest_period, ["净资产收益率"], option_keywords=["常用指标", "盈利能力"]),
        "debt_to_asset": _pick_metric_from_wide_df(df, latest_period, ["资产负债率"], option_keywords=["常用指标", "财务风险"]),
        "operating_cashflow_per_share": _pick_metric_from_wide_df(df, latest_period, ["每股经营现金流"], option_keywords=["每股指标"]),
    }
    if not any(value is not None for value in metrics.values()):
        return None

    return {
        "security_code": security_code,
        "report_date": latest_period,
        "source_name": "stock_financial_abstract",
        "metrics": metrics,
        "fetched_at": _now_utc().isoformat(),
        "cache_status": "MISS",
    }


def _fetch_from_analysis_indicator(security_code: str) -> dict | None:
    df = _call_akshare("stock_financial_analysis_indicator", security_code)
    if df is None or getattr(df, "empty", True):
        return None
    rows = df.to_dict("records")
    latest_row = _choose_latest_row(rows)
    if not latest_row:
        return None

    metrics = {
        "revenue_yoy": _pick_value(latest_row, [["营业", "收入", "同比"], ["营收", "同比"]]),
        "net_profit_yoy": _pick_value(latest_row, [["净利润", "同比"], ["归母", "净利润", "同比"]]),
        "gross_margin": _pick_value(latest_row, [["毛利率"], ["销售", "毛利率"]]),
        "roe": _pick_value(latest_row, [["净资产收益率"], ["roe"]]),
        "debt_to_asset": _pick_value(latest_row, [["资产负债率"], ["负债率"]]),
        "operating_cashflow_per_share": _pick_value(latest_row, [["每股", "经营", "现金流"], ["经营", "现金流", "每股"]]),
    }
    if not any(value is not None for value in metrics.values()):
        return None

    return {
        "security_code": security_code,
        "report_date": _pick_report_date(latest_row),
        "source_name": "stock_financial_analysis_indicator",
        "metrics": metrics,
        "fetched_at": _now_utc().isoformat(),
        "cache_status": "MISS",
    }


def _fetch_from_akshare(security_code: str) -> dict | None:
    for fetcher in (_fetch_from_financial_abstract, _fetch_from_analysis_indicator):
        payload = fetcher(security_code)
        if payload is not None:
            return payload
    return None


def _growth_tag(value: float | None, positive: float = 10.0, weak: float = 0.0) -> str:
    if value is None:
        return "UNKNOWN"
    if value >= positive:
        return "STRONG"
    if value >= weak:
        return "STABLE"
    return "WEAK"


def _roe_tag(value: float | None) -> str:
    if value is None:
        return "UNKNOWN"
    if value >= 15:
        return "HIGH"
    if value >= 8:
        return "MID"
    return "LOW"


def _debt_tag(value: float | None) -> str:
    if value is None:
        return "UNKNOWN"
    if value >= 70:
        return "HIGH"
    if value >= 45:
        return "MID"
    return "LOW"


def _margin_tag(value: float | None) -> str:
    if value is None:
        return "UNKNOWN"
    if value >= 30:
        return "HIGH"
    if value >= 15:
        return "MID"
    return "LOW"


def _cashflow_tag(value: float | None) -> str:
    if value is None:
        return "UNKNOWN"
    if value > 0:
        return "POSITIVE"
    if value == 0:
        return "FLAT"
    return "NEGATIVE"


def build_numeric_fundamental_snapshot(security_code: str) -> dict:
    cached = _load_cached_snapshot(security_code)
    payload = cached
    if payload is None:
        payload = _fetch_from_akshare(security_code)
        if payload is not None:
            _write_cache(security_code, payload)

    if payload is None:
        return {
            "status": "UNAVAILABLE",
            "report_date": None,
            "source_name": None,
            "cache_status": "MISS",
            "metrics": {},
            "tags": {
                "revenue_growth_tag": "UNKNOWN",
                "profit_growth_tag": "UNKNOWN",
                "gross_margin_tag": "UNKNOWN",
                "roe_tag": "UNKNOWN",
                "debt_pressure_tag": "UNKNOWN",
                "cashflow_tag": "UNKNOWN",
            },
            "summary": "当前未获取到可用财务指标，暂时沿用行业经营画像和资金面解释。",
        }

    metrics = payload.get("metrics") or {}
    revenue_yoy = _safe_float(metrics.get("revenue_yoy"))
    net_profit_yoy = _safe_float(metrics.get("net_profit_yoy"))
    gross_margin = _safe_float(metrics.get("gross_margin"))
    roe = _safe_float(metrics.get("roe"))
    debt_to_asset = _safe_float(metrics.get("debt_to_asset"))
    operating_cashflow_per_share = _safe_float(metrics.get("operating_cashflow_per_share"))

    tags = {
        "revenue_growth_tag": _growth_tag(revenue_yoy),
        "profit_growth_tag": _growth_tag(net_profit_yoy),
        "gross_margin_tag": _margin_tag(gross_margin),
        "roe_tag": _roe_tag(roe),
        "debt_pressure_tag": _debt_tag(debt_to_asset),
        "cashflow_tag": _cashflow_tag(operating_cashflow_per_share),
    }

    summary_parts = []
    if revenue_yoy is not None:
        summary_parts.append(f"营收同比约 {revenue_yoy:.2f}%")
    if net_profit_yoy is not None:
        summary_parts.append(f"净利润同比约 {net_profit_yoy:.2f}%")
    if gross_margin is not None:
        summary_parts.append(f"毛利率约 {gross_margin:.2f}%")
    if roe is not None:
        summary_parts.append(f"ROE 约 {roe:.2f}%")
    if debt_to_asset is not None:
        summary_parts.append(f"资产负债率约 {debt_to_asset:.2f}%")
    if operating_cashflow_per_share is not None:
        summary_parts.append(f"每股经营现金流约 {operating_cashflow_per_share:.2f}")

    return {
        "status": "AVAILABLE",
        "report_date": payload.get("report_date"),
        "source_name": payload.get("source_name"),
        "cache_status": payload.get("cache_status"),
        "metrics": {
            "revenue_yoy": revenue_yoy,
            "net_profit_yoy": net_profit_yoy,
            "gross_margin": gross_margin,
            "roe": roe,
            "debt_to_asset": debt_to_asset,
            "operating_cashflow_per_share": operating_cashflow_per_share,
        },
        "tags": tags,
        "summary": "，".join(summary_parts) if summary_parts else "已获取财务数据，但关键指标仍待补齐。",
    }
