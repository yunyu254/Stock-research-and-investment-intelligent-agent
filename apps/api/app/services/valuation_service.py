from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

from shared.config import settings

try:
    import baostock as bs
except ImportError:  # pragma: no cover - optional dependency
    bs = None


VALUATION_CACHE_DIR = settings.cache_dir / "valuations"
VALUATION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_TTL = timedelta(hours=24)
HISTORY_LOOKBACK_DAYS = 365 * 3


def _now_utc() -> datetime:
    return datetime.utcnow()


def _cache_path(security_code: str) -> Path:
    return VALUATION_CACHE_DIR / f"{security_code}.json"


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
    _cache_path(security_code).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _safe_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text or text.lower() == "nan" or text in {"--", "None"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _to_baostock_code(security_code: str) -> str | None:
    code = str(security_code or "").strip()
    if not code or "." in code:
        return None
    if code.startswith(("600", "601", "603", "605", "688")):
        return f"sh.{code}"
    if code.startswith(("000", "001", "002", "003", "300", "301")):
        return f"sz.{code}"
    return None


def _collect_rows(rs) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    fields = list(getattr(rs, "fields", []) or [])
    while rs.error_code == "0" and rs.next():
        rows.append(dict(zip(fields, rs.get_row_data())))
    return rows


def _percentile_rank(current: float | None, values: list[float]) -> float | None:
    if current is None or not values:
        return None
    valid = sorted(value for value in values if value is not None)
    if not valid:
        return None
    count = sum(1 for value in valid if value <= current)
    return round(count / len(valid) * 100, 2)


def _quantile(values: list[float], q: float) -> float | None:
    valid = sorted(value for value in values if value is not None)
    if not valid:
        return None
    if len(valid) == 1:
        return round(valid[0], 4)
    idx = (len(valid) - 1) * q
    lower = int(idx)
    upper = min(lower + 1, len(valid) - 1)
    if lower == upper:
        return round(valid[lower], 4)
    weight = idx - lower
    return round(valid[lower] * (1 - weight) + valid[upper] * weight, 4)


def _fetch_from_baostock(security_code: str) -> dict | None:
    if bs is None:
        return None
    bs_code = _to_baostock_code(security_code)
    if bs_code is None:
        return None

    login_result = bs.login()
    if getattr(login_result, "error_code", "") != "0":
        try:
            bs.logout()
        except Exception:
            pass
        return None

    try:
        end_date = date.today()
        start_date = end_date - timedelta(days=HISTORY_LOOKBACK_DAYS)
        rs = bs.query_history_k_data_plus(
            bs_code,
            "date,code,close,peTTM,pbMRQ,psTTM,pcfNcfTTM",
            start_date=start_date.isoformat(),
            end_date=end_date.isoformat(),
            frequency="d",
            adjustflag="3",
        )
        if getattr(rs, "error_code", "") != "0":
            return None
        rows = _collect_rows(rs)
        if not rows:
            return None
    finally:
        try:
            bs.logout()
        except Exception:
            pass

    latest_row = rows[-1]
    pe_values = [_safe_float(item.get("peTTM")) for item in rows if (_safe_float(item.get("peTTM")) or 0) > 0]
    pb_values = [_safe_float(item.get("pbMRQ")) for item in rows if (_safe_float(item.get("pbMRQ")) or 0) > 0]
    ps_values = [_safe_float(item.get("psTTM")) for item in rows if (_safe_float(item.get("psTTM")) or 0) > 0]

    current_pe = _safe_float(latest_row.get("peTTM"))
    current_pb = _safe_float(latest_row.get("pbMRQ"))
    current_ps = _safe_float(latest_row.get("psTTM"))
    current_close = _safe_float(latest_row.get("close"))

    return {
        "security_code": security_code,
        "as_of_date": latest_row.get("date"),
        "source_name": "baostock.query_history_k_data_plus",
        "current_multiples": {
            "close": current_close,
            "pe_ttm": current_pe,
            "pb_mrq": current_pb,
            "ps_ttm": current_ps,
        },
        "historical_percentile": {
            "lookback_days": HISTORY_LOOKBACK_DAYS,
            "pe_percentile": _percentile_rank(current_pe, pe_values),
            "pb_percentile": _percentile_rank(current_pb, pb_values),
            "ps_percentile": _percentile_rank(current_ps, ps_values),
        },
        "historical_range": {
            "pe_p25": _quantile(pe_values, 0.25),
            "pe_p50": _quantile(pe_values, 0.50),
            "pe_p75": _quantile(pe_values, 0.75),
            "pb_p25": _quantile(pb_values, 0.25),
            "pb_p50": _quantile(pb_values, 0.50),
            "pb_p75": _quantile(pb_values, 0.75),
            "ps_p25": _quantile(ps_values, 0.25),
            "ps_p50": _quantile(ps_values, 0.50),
            "ps_p75": _quantile(ps_values, 0.75),
        },
        "fetched_at": _now_utc().isoformat(),
        "cache_status": "MISS",
    }


def build_numeric_valuation_snapshot(security_code: str, allow_fetch: bool = True) -> dict:
    cached = _load_cached_snapshot(security_code)
    payload = cached
    if payload is None and allow_fetch:
        payload = _fetch_from_baostock(security_code)
        if payload is not None:
            _write_cache(security_code, payload)

    if payload is None:
        return {
            "status": "UNAVAILABLE",
            "as_of_date": None,
            "source_name": None,
            "cache_status": "MISS",
            "current_multiples": {
                "close": None,
                "pe_ttm": None,
                "pb_mrq": None,
                "ps_ttm": None,
            },
            "historical_percentile": {
                "lookback_days": HISTORY_LOOKBACK_DAYS,
                "pe_percentile": None,
                "pb_percentile": None,
                "ps_percentile": None,
            },
            "historical_range": {},
            "summary": "当前未获取到可用估值倍数，暂时只能沿用行业估值锚点。",
        }

    current = payload.get("current_multiples") or {}
    percentiles = payload.get("historical_percentile") or {}
    summary_parts: list[str] = []
    if current.get("pe_ttm") is not None:
        summary_parts.append(f"PE(TTM) 约 {float(current['pe_ttm']):.2f}")
    if current.get("pb_mrq") is not None:
        summary_parts.append(f"PB(MRQ) 约 {float(current['pb_mrq']):.2f}")
    if current.get("ps_ttm") is not None:
        summary_parts.append(f"PS(TTM) 约 {float(current['ps_ttm']):.2f}")
    if percentiles.get("pe_percentile") is not None:
        summary_parts.append(f"PE 近3年分位约 {float(percentiles['pe_percentile']):.2f}")
    if percentiles.get("pb_percentile") is not None:
        summary_parts.append(f"PB 近3年分位约 {float(percentiles['pb_percentile']):.2f}")

    return {
        "status": "AVAILABLE",
        "as_of_date": payload.get("as_of_date"),
        "source_name": payload.get("source_name"),
        "cache_status": payload.get("cache_status"),
        "current_multiples": current,
        "historical_percentile": percentiles,
        "historical_range": payload.get("historical_range") or {},
        "summary": "，".join(summary_parts) if summary_parts else "已获取估值数据，但关键字段仍待补齐。",
    }
