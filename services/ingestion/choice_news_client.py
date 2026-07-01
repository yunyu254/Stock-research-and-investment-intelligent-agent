from __future__ import annotations

from contextlib import suppress
from datetime import datetime
import json
from pathlib import Path
import site
import sys
from typing import Any

from shared.config.settings import settings


def _safe_text(value: object, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    if text.lower() == "nan":
        return default
    return text


def _choice_enabled() -> bool:
    return settings.choice_api_enabled or settings.primary_news_vendor.lower() == "choice"


def _choice_sdk_path() -> Path | None:
    candidates: list[Path] = []
    configured_path = _safe_text(settings.choice_api_sdk_path)
    if configured_path:
        candidates.append(Path(configured_path))
    candidates.append(settings.project_root / "EMQuantAPI_Python" / "python3")
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def _choice_site_packages_path() -> Path | None:
    for item in site.getsitepackages():
        path = Path(item)
        if str(path).endswith("site-packages") and path.exists():
            return path
    return None


def _prepare_choice_runtime(sdk_path: Path) -> None:
    site_packages_path = _choice_site_packages_path()
    if site_packages_path is not None:
        # EmQuantAPI on Windows reads this file using the local ANSI code page.
        (site_packages_path / "EmQuantAPI.pth").write_text(str(sdk_path), encoding="gbk")
    sdk_path_text = str(sdk_path)
    if sdk_path_text not in sys.path:
        sys.path.insert(0, sdk_path_text)
    dll_dir = sdk_path / "libs" / "windows"
    if dll_dir.exists() and hasattr(sys, "getwindowsversion"):
        with suppress(OSError, AttributeError):
            import os

            os.add_dll_directory(str(dll_dir))


def _serialize_choice_row(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return row
    if hasattr(row, "__dict__"):
        return {
            str(key): value
            for key, value in vars(row).items()
            if not str(key).startswith("_")
        }
    return {}


def _extract_choice_value(payload: dict[str, Any], candidates: list[str]) -> str:
    lowered_map = {str(key).lower(): value for key, value in payload.items()}
    for candidate in candidates:
        value = lowered_map.get(candidate.lower())
        text = _safe_text(value)
        if text:
            return text
    return ""


def _to_choice_code(security_code: str) -> str:
    code = _safe_text(security_code)
    if not code:
        return ""
    if "." in code:
        return code.upper()
    if code.startswith(("600", "601", "603", "605", "688", "900")):
        return f"{code}.SH"
    if code.startswith(("000", "001", "002", "003", "300", "301", "200")):
        return f"{code}.SZ"
    if code.startswith(("430", "831", "832", "833", "834", "835", "836", "837", "838", "839", "870", "871", "872", "873", "874", "875", "876", "877", "878", "879")):
        return f"{code}.BJ"
    return code


def _coerce_choice_document(
    *,
    row: Any,
    security_code: str,
    security_name: str,
    doc_type: str,
) -> dict[str, Any] | None:
    payload = _serialize_choice_row(row)
    title = _extract_choice_value(
        payload,
        ["title", "headline", "news_title", "infotitle", "caption", "name"],
    )
    content = _extract_choice_value(
        payload,
        ["content", "summary", "digest", "description", "newscontent", "context"],
    )
    url = _extract_choice_value(payload, ["url", "link", "newsurl", "infourl"])
    publish_time = _extract_choice_value(
        payload,
        ["showtime", "pubtime", "publishtime", "datetime", "time", "date", "info_time"],
    )
    source_name = _extract_choice_value(
        payload,
        ["source", "sourcename", "medianame", "media", "sitename"],
    )
    if not title and not content:
        raw_text = _safe_text(row)
        if not raw_text:
            return None
        content = raw_text
        title = raw_text[:60]
    return {
        "source_type": "NEWS",
        "source_name": source_name or "Choice资讯",
        "doc_type": doc_type,
        "title": title or content[:60],
        "url": url or None,
        "publish_time": publish_time or datetime.now().isoformat(timespec="seconds"),
        "language": "zh-CN",
        "raw_content": content or title,
        "clean_content": content or title,
        "meta_json": {
            "collector": "choice_api",
            "source_name": source_name or "Choice资讯",
            "security_codes": [security_code] if security_code else [],
            "security_name": security_name,
            "vendor_tag": "choice_api",
            "choice_payload": payload if payload else {"raw_text": _safe_text(row)},
        },
    }


def fetch_choice_latest_news(*, pool_map: dict[str, Any], limit: int = 10) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    status = {
        "enabled": _choice_enabled(),
        "sdk_ready": False,
        "login_error_code": None,
        "login_error_message": "",
        "used": False,
    }
    if not status["enabled"]:
        return [], status

    sdk_path = _choice_sdk_path()
    if sdk_path is None:
        status["login_error_message"] = "choice_sdk_not_found"
        return [], status

    try:
        _prepare_choice_runtime(sdk_path)
        from EmQuantAPI import c, eCfnMode_EndCount  # type: ignore
    except Exception as exc:  # pragma: no cover - runtime dependency
        status["login_error_message"] = f"choice_import_error:{exc}"
        return [], status

    status["sdk_ready"] = True
    login_result = c.start(_safe_text(settings.choice_api_login_options, "ForceLogin=1"))
    status["login_error_code"] = getattr(login_result, "ErrorCode", None)
    status["login_error_message"] = _safe_text(getattr(login_result, "ErrorMsg", ""))
    if getattr(login_result, "ErrorCode", -1) != 0:
        with suppress(Exception):
            c.stop()
        return [], status

    documents: list[dict[str, Any]] = []
    target_codes = [
        code
        for code, item in pool_map.items()
        if str(item.get("market_type") or "") == "A_SHARE"
    ][: max(3, min(limit, 8))]
    if not target_codes:
        with suppress(Exception):
            c.stop()
        return [], status

    query_codes = ",".join(_to_choice_code(code) for code in target_codes if _to_choice_code(code))
    count = max(3, min(limit, settings.choice_api_news_count))
    end_time = datetime.now().strftime("%Y%m%d%H%M%S")
    options = f"endtime={end_time},count={count}"
    status["used"] = True

    try:
        response = c.cfn(query_codes, "companynews,industrynews", eCfnMode_EndCount, options)
        if getattr(response, "ErrorCode", -1) != 0:
            status["login_error_code"] = getattr(response, "ErrorCode", None)
            status["login_error_message"] = _safe_text(getattr(response, "ErrorMsg", ""))
            return [], status
        for code_key, rows in dict(getattr(response, "Data", {}) or {}).items():
            normalized_code = _safe_text(code_key).split(".")[0]
            pool_item = pool_map.get(normalized_code) or {}
            security_name = _safe_text(pool_item.get("security_name"))
            for row in rows or []:
                document = _coerce_choice_document(
                    row=row,
                    security_code=normalized_code,
                    security_name=security_name,
                    doc_type="STOCK_NEWS",
                )
                if document is not None:
                    documents.append(document)
                if len(documents) >= limit:
                    break
            if len(documents) >= limit:
                break
    except Exception as exc:  # pragma: no cover - runtime dependency
        status["login_error_message"] = f"choice_request_error:{exc}"
        return [], status
    finally:
        with suppress(Exception):
            c.stop()

    return documents[:limit], status


def choice_status_snapshot(status: dict[str, Any]) -> str:
    if not status.get("enabled"):
        return "disabled"
    if not status.get("sdk_ready"):
        return "sdk_unavailable"
    error_code = status.get("login_error_code")
    if error_code in (None, 0):
        return "ready"
    return f"error:{error_code}"


def choice_status_summary(status: dict[str, Any]) -> str:
    if not status.get("enabled"):
        return "Choice 资讯增强未启用，当前仍以免费新闻链路为主。"
    if not status.get("sdk_ready"):
        return "Choice SDK 尚未就绪，当前仍回退到免费新闻链路。"
    error_code = status.get("login_error_code")
    error_message = _safe_text(status.get("login_error_message"))
    if error_code in (None, 0):
        return "Choice 资讯增强已就绪，可作为免费新闻链路的补充。"
    if error_code == 10001003:
        return "Choice SDK 已安装，但当前账号尚未开通对应 API 权限，系统已自动回退到免费新闻链路。"
    return f"Choice 当前不可用：{error_message or error_code}，系统已自动回退到免费新闻链路。"


def choice_status_json(status: dict[str, Any]) -> str:
    return json.dumps(
        {
            "status": choice_status_snapshot(status),
            "summary": choice_status_summary(status),
            "login_error_code": status.get("login_error_code"),
            "login_error_message": status.get("login_error_message"),
            "used": status.get("used"),
        },
        ensure_ascii=False,
    )
