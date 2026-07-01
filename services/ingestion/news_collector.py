from __future__ import annotations

from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
import json
from functools import lru_cache
import re
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest
import xml.etree.ElementTree as ET

try:
    import akshare as ak
except ImportError:  # pragma: no cover - optional runtime dependency
    ak = None

from services.ingestion.choice_news_client import (
    choice_status_snapshot,
    choice_status_summary,
    fetch_choice_latest_news,
)
from shared.config.settings import settings
from services.ingestion.security_linking import extract_pool_relevance, pool_code_map

BASE_RSS_FEEDS = [
    {
        "name": "Reuters-Business",
        "url": "https://feeds.reuters.com/reuters/businessNews",
        "region_tag": "GLOBAL",
        "language": "en-US",
        "market_overview": True,
        "preserve_general": True,
    },
    {
        "name": "Investing-World",
        "url": "https://www.investing.com/rss/news_25.rss",
        "region_tag": "GLOBAL",
        "language": "en-US",
        "market_overview": True,
        "preserve_general": True,
    },
    {
        "name": "CNBC-TopNews",
        "url": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
        "region_tag": "GLOBAL",
        "language": "en-US",
        "market_overview": True,
        "preserve_general": True,
    },
    {
        "name": "CNBC-Finance",
        "url": "https://www.cnbc.com/id/100727362/device/rss/rss.html",
        "region_tag": "GLOBAL",
        "language": "en-US",
        "market_overview": True,
        "preserve_general": True,
    },
    {
        "name": "NPR-Business",
        "url": "https://feeds.npr.org/1006/rss.xml",
        "region_tag": "US",
        "language": "en-US",
        "market_overview": True,
        "preserve_general": True,
    },
    {
        "name": "FinanceAsia-Latest",
        "url": "https://www.financeasia.com/rss/latest",
        "region_tag": "GLOBAL",
        "language": "en-US",
        "market_overview": True,
        "preserve_general": True,
    },
    {
        "name": "MarketWatch-TopStories",
        "url": "https://feeds.marketwatch.com/marketwatch/topstories/",
        "region_tag": "GLOBAL",
        "language": "en-US",
        "market_overview": True,
        "preserve_general": True,
    },
]

RSS_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/137.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml,application/xml,text/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en-US;q=0.8,en;q=0.7",
}

LOCAL_CN_RSS_BRIDGE_BASE_URL = "http://127.0.0.1:8053"


def _safe_text(value: object, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    if text.lower() == "nan":
        return default
    return text


@lru_cache(maxsize=1)
def _detect_local_cn_bridge_base_url() -> str:
    health_url = f"{LOCAL_CN_RSS_BRIDGE_BASE_URL}/health"
    req = urlrequest.Request(health_url, headers=RSS_REQUEST_HEADERS)
    try:
        with urlrequest.urlopen(req, timeout=0.8) as response:
            if 200 <= getattr(response, "status", 200) < 400:
                return LOCAL_CN_RSS_BRIDGE_BASE_URL
    except Exception:
        return ""
    return ""


def _coerce_bool(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = _safe_text(value).lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _build_rss_feed(raw: dict) -> dict | None:
    name = _safe_text(raw.get("name"))
    url = _safe_text(raw.get("url"))
    if not name or not url:
        return None
    region_tag = _safe_text(raw.get("region_tag"), "GLOBAL").upper()
    language = _safe_text(raw.get("language")) or ("zh-CN" if region_tag == "CN" else "en-US")
    default_market_overview = region_tag != "CN"
    return {
        "name": name,
        "url": url,
        "region_tag": region_tag,
        "language": language,
        "market_overview": _coerce_bool(raw.get("market_overview"), default_market_overview),
        "preserve_general": _coerce_bool(raw.get("preserve_general"), default_market_overview),
    }


def _configured_cn_bridge_feeds() -> list[dict]:
    base_url = _safe_text(settings.news_cn_rss_bridge_base_url).rstrip("/")
    if not base_url:
        base_url = _detect_local_cn_bridge_base_url()
    if not base_url:
        return []
    routes = [
        route.strip().strip("/")
        for route in settings.news_cn_rss_bridge_routes.split(",")
        if route.strip()
    ]
    route_name_map = {
        "cls/telegraph": "CN-Bridge-CLS-Telegraph",
        "eastmoney/kuaixun": "CN-Bridge-Eastmoney-Kuaixun",
        "ths/kuaixun": "CN-Bridge-THS-Kuaixun",
    }
    feeds: list[dict] = []
    for route in routes:
        feed = _build_rss_feed(
            {
                "name": route_name_map.get(route, f"CN-Bridge-{route.replace('/', '-')}"),
                "url": f"{base_url}/{route}",
                "region_tag": "CN",
                "language": "zh-CN",
                "market_overview": True,
                "preserve_general": True,
            }
        )
        if feed is not None:
            feeds.append(feed)
    return feeds


def _configured_extra_rss_feeds() -> list[dict]:
    raw_payload = _safe_text(settings.news_extra_rss_feeds_json)
    if not raw_payload:
        return []
    try:
        payload = json.loads(raw_payload)
    except json.JSONDecodeError:
        return []
    if isinstance(payload, dict):
        payload = payload.get("feeds", [])
    if not isinstance(payload, list):
        return []
    feeds: list[dict] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        feed = _build_rss_feed(item)
        if feed is not None:
            feeds.append(feed)
    return feeds


def _configured_paid_json_sources() -> list[dict]:
    raw_payload = _safe_text(settings.news_paid_json_sources_json)
    if not raw_payload:
        return []
    try:
        payload = json.loads(raw_payload)
    except json.JSONDecodeError:
        return []
    if isinstance(payload, dict):
        payload = payload.get("sources", [])
    if not isinstance(payload, list):
        return []
    sources: list[dict] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        name = _safe_text(item.get("name"))
        url = _safe_text(item.get("url"))
        if not name or not url:
            continue
        source = {
            "name": name,
            "url": url,
            "method": _safe_text(item.get("method"), "GET").upper(),
            "headers": item.get("headers") if isinstance(item.get("headers"), dict) else {},
            "query_params": item.get("query_params") if isinstance(item.get("query_params"), dict) else {},
            "items_path": _safe_text(item.get("items_path"), "data"),
            "title_key": _safe_text(item.get("title_key"), "title"),
            "content_key": _safe_text(item.get("content_key"), "content"),
            "url_key": _safe_text(item.get("url_key"), "url"),
            "time_key": _safe_text(item.get("time_key"), "publish_time"),
            "source_name_key": _safe_text(item.get("source_name_key"), "source_name"),
            "source_type": _safe_text(item.get("source_type"), "NEWS"),
            "doc_type": _safe_text(item.get("doc_type"), "NEWS"),
            "language": _safe_text(item.get("language"), "zh-CN"),
            "region_tag": _safe_text(item.get("region_tag"), "CN").upper(),
            "market_overview": _coerce_bool(item.get("market_overview"), True),
            "preserve_general": _coerce_bool(item.get("preserve_general"), True),
            "collector": _safe_text(item.get("collector"), "paid_json"),
        }
        sources.append(source)
    return sources


def _rss_feeds() -> list[dict]:
    feeds: list[dict] = []
    seen_urls: set[str] = set()
    for raw_feed in BASE_RSS_FEEDS + _configured_cn_bridge_feeds() + _configured_extra_rss_feeds():
        feed = _build_rss_feed(raw_feed)
        if feed is None:
            continue
        canonical_url = _safe_text(feed.get("url")).lower()
        if canonical_url in seen_urls:
            continue
        seen_urls.add(canonical_url)
        feeds.append(feed)
    return feeds


def _walk_json_path(payload: object, path: str) -> list[dict]:
    current = payload
    for part in [item.strip() for item in _safe_text(path, "data").split(".") if item.strip()]:
        if isinstance(current, dict):
            current = current.get(part)
        else:
            return []
    if isinstance(current, list):
        return [item for item in current if isinstance(item, dict)]
    return []


def _normalize_publish_time(value: object) -> str:
    text = _safe_text(value)
    if text:
        try:
            dt = parsedate_to_datetime(text)
            return dt.isoformat(timespec="seconds")
        except (TypeError, ValueError, IndexError, OverflowError):
            pass
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return dt.isoformat(timespec="seconds")
        except ValueError:
            pass
    return text or datetime.now().isoformat(timespec="seconds")


def _safe_fetch_dataframe(fetcher, *args, **kwargs):
    try:
        return fetcher(*args, **kwargs)
    except Exception:
        return None


def _fetch_rss_items(feed_url: str, timeout: int = 6) -> list[dict]:
    req = urlrequest.Request(feed_url, headers=RSS_REQUEST_HEADERS)
    try:
        with urlrequest.urlopen(req, timeout=timeout) as response:
            payload = response.read()
    except Exception:
        return []

    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return []

    rows: list[dict] = []
    for item in root.findall(".//item"):
        title = _safe_text(item.findtext("title"))
        link = _safe_text(item.findtext("link"))
        description = _safe_text(item.findtext("description"))
        publish_time = _safe_text(item.findtext("pubDate"))
        rows.append(
            {
                "title": title,
                "url": link,
                "content": description or title,
                "publish_time": publish_time,
            }
        )
    return rows


def _fetch_json_items(source: dict, timeout: int = 8) -> list[dict]:
    url = _safe_text(source.get("url"))
    if not url:
        return []
    query_params = source.get("query_params") or {}
    if query_params:
        query = urlparse.urlencode({str(key): str(value) for key, value in query_params.items()}, doseq=True)
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}{query}"
    headers = {**RSS_REQUEST_HEADERS, **{str(key): str(value) for key, value in (source.get("headers") or {}).items()}}
    req = urlrequest.Request(url, headers=headers, method=_safe_text(source.get("method"), "GET").upper())
    try:
        with urlrequest.urlopen(req, timeout=timeout) as response:
            payload = response.read()
    except (urlerror.URLError, TimeoutError, ValueError):
        return []
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return []

    rows: list[dict] = []
    items = _walk_json_path(decoded, _safe_text(source.get("items_path"), "data"))
    title_key = _safe_text(source.get("title_key"), "title")
    content_key = _safe_text(source.get("content_key"), "content")
    url_key = _safe_text(source.get("url_key"), "url")
    time_key = _safe_text(source.get("time_key"), "publish_time")
    source_name_key = _safe_text(source.get("source_name_key"), "source_name")
    default_source_name = _safe_text(source.get("name"), "JSON-NEWS")
    for item in items:
        title = _safe_text(item.get(title_key))
        content = _safe_text(item.get(content_key), title)
        if not title and not content:
            continue
        rows.append(
            {
                "title": title or content[:60],
                "content": content or title,
                "url": _safe_text(item.get(url_key)) or None,
                "publish_time": _safe_text(item.get(time_key)),
                "source_name": _safe_text(item.get(source_name_key), default_source_name),
            }
        )
    return rows


def _normalize_signature_text(text: str) -> str:
    normalized = _safe_text(text).lower()
    normalized = re.sub(r"\s+", "", normalized)
    normalized = re.sub(r"[，。；：、！？,.!?/\\()（）\\[\\]【】《》“”\"'‘’-_]+", "", normalized)
    return normalized


def _extract_event_tags(*, title: str, content: str, doc_type: str, source_type: str) -> list[str]:
    full_text = f"{title}\n{content}"
    tags: list[str] = []
    rules = [
        ("earnings", r"业绩预增|业绩预告|预亏|扭亏|快报|财报|净利润|营收"),
        ("capital_action", r"回购|增持|减持|股权激励|员工持股|定增|再融资|分红|派息"),
        ("order_contract", r"中标|订单|签约|合同|框架协议"),
        ("regulatory_risk", r"立案|处罚|监管|问询|诉讼|仲裁|调查|违规"),
        ("merger_restructuring", r"重组|收购|并购|资产注入|控制权"),
        ("product_industry", r"新品|量产|产能|扩产|投产|停产|价格|涨价|降价"),
        ("macro_policy", r"政策|国常会|发改委|财政部|央行|降准|降息|关税|出口"),
    ]
    for tag, pattern in rules:
        if re.search(pattern, full_text):
            tags.append(tag)
    if doc_type.upper() == "NOTICE" or source_type.upper() == "NOTICE":
        tags.append("notice")
    if doc_type.upper() == "RESEARCH_REPORT":
        tags.append("research_report")
    return list(dict.fromkeys(tags))[:5]


def _infer_source_tier(source_name: str, doc_type: str, source_type: str) -> str:
    source_name = _safe_text(source_name)
    doc_type = _safe_text(doc_type).upper()
    source_type = _safe_text(source_type).upper()
    if source_type == "NOTICE" or doc_type == "NOTICE" or "公告" in source_name:
        return "AUTHORITATIVE"
    if doc_type == "RESEARCH_REPORT" or "研报" in source_name or "证券" in source_name:
        return "PROFESSIONAL"
    if any(
        name in source_name
        for name in ["东方财富", "新浪", "CNBC", "NPR", "FinanceAsia", "财联社", "同花顺", "CN-Bridge"]
    ):
        return "MAINSTREAM_FINANCE"
    return "GENERAL_MEDIA"


def _infer_region_tag(title: str, content: str, source_name: str) -> str:
    full_text = f"{title}\n{content}\n{source_name}"
    if re.search(r"美股|纳指|标普|道指|英伟达|苹果|特斯拉|微软|fomc|fed", full_text, re.IGNORECASE):
        return "US"
    if re.search(r"港股|恒生|离岸人民币|香港", full_text, re.IGNORECASE):
        return "HK"
    if re.search(r"欧盟|欧洲|德国|法国|英国|日经|日本|东南亚|中东|全球", full_text, re.IGNORECASE):
        return "GLOBAL"
    return "CN"


def _infer_market_target_tag(title: str, content: str, meta_json: dict) -> str:
    full_text = f"{title}\n{content}"
    if meta_json.get("security_codes"):
        return "SINGLE_STOCK"
    if re.search(r"半导体|算力|机器人|光伏|储能|新能源|军工|创新药|消费电子|银行|券商|地产|有色", full_text):
        return "SECTOR_THEME"
    if meta_json.get("market_overview"):
        return "MARKET"
    if re.search(r"指数|大盘|沪深|上证|创业板|北证|市场风格", full_text):
        return "MARKET"
    return "GENERAL"


def _infer_scope_tag(meta_json: dict) -> str:
    direct_codes = list(meta_json.get("security_codes") or [])
    theme_codes = list(meta_json.get("theme_security_codes") or [])
    if direct_codes:
        return "STOCK_DIRECT"
    if theme_codes:
        return "THEME_RELATED"
    if meta_json.get("market_overview"):
        return "MARKET_OVERVIEW"
    return "GENERAL"


def _build_dedupe_signature(item: dict) -> str:
    meta_json = dict(item.get("meta_json") or {})
    title = _safe_text(item.get("title"))
    content = _safe_text(item.get("raw_content"))
    source_name = _safe_text(item.get("source_name")).lower()
    raw_url = _safe_text(item.get("url"))
    direct_codes = ",".join(sorted(str(code) for code in (meta_json.get("security_codes") or [])))
    scope_tag = _infer_scope_tag(meta_json)
    title_key = _normalize_signature_text(title)[:60]
    content_key = _normalize_signature_text(content)[:80]
    canonical_url = ""
    if raw_url:
        parsed = urlparse.urlsplit(raw_url)
        canonical_url = f"{parsed.netloc.lower()}{parsed.path}".rstrip("/")
    if canonical_url:
        return "|".join(part for part in [scope_tag, direct_codes, canonical_url] if part)
    return "|".join(part for part in [scope_tag, direct_codes, source_name, title_key or content_key, content_key[:40]] if part)


def _prepare_document_item(item: dict) -> dict:
    prepared = dict(item)
    meta_json = dict(prepared.get("meta_json") or {})
    title = _safe_text(prepared.get("title"))
    content = _safe_text(prepared.get("raw_content"))
    event_tags = _extract_event_tags(
        title=title,
        content=content,
        doc_type=_safe_text(prepared.get("doc_type")),
        source_type=_safe_text(prepared.get("source_type")),
    )
    source_name = _safe_text(prepared.get("source_name"))
    doc_type = _safe_text(prepared.get("doc_type"))
    source_type = _safe_text(prepared.get("source_type"))
    scope_tag = _infer_scope_tag(meta_json)
    source_tier = _infer_source_tier(source_name, doc_type, source_type)
    region_tag = _safe_text(meta_json.get("seed_region_tag")) or _infer_region_tag(title, content, source_name)
    market_target_tag = _infer_market_target_tag(title, content, meta_json)
    dedupe_signature = _build_dedupe_signature({**prepared, "meta_json": meta_json})
    meta_json["event_tags"] = event_tags
    meta_json["scope_tag"] = scope_tag
    meta_json["source_tier"] = source_tier
    meta_json["region_tag"] = region_tag
    meta_json["market_target_tag"] = market_target_tag
    meta_json["dedupe_signature"] = dedupe_signature
    prepared["meta_json"] = meta_json
    return _annotate_document_priority(prepared)


def enrich_news_document_item(item: dict) -> dict:
    return _prepare_document_item(item)


def _append_unique_document(documents: list[dict], item: dict, limit: int, seen_signatures: set[str]) -> bool:
    prepared = _prepare_document_item(item)
    signature = str((prepared.get("meta_json") or {}).get("dedupe_signature") or "")
    if signature and signature in seen_signatures:
        return False
    if signature:
        seen_signatures.add(signature)
    documents.append(prepared)
    return len(documents) >= limit


def _recent_notice_dates(days: int = 3) -> list[str]:
    today = date.today()
    return [(today - timedelta(days=offset)).strftime("%Y%m%d") for offset in range(days)]


def _source_budgets(limit: int) -> tuple[int, int, int, int]:
    global_budget = max(10, int(limit * 0.4))
    notice_budget = max(10, int(limit * 0.30))
    targeted_budget = max(5, int(limit * 0.20))
    research_budget = max(5, limit - global_budget - notice_budget - targeted_budget)
    total = global_budget + notice_budget + targeted_budget + research_budget
    if total > limit:
        global_budget = max(5, global_budget - (total - limit))
    return global_budget, notice_budget, targeted_budget, research_budget


def _rss_budget(limit: int) -> int:
    return max(6, min(14, int(limit * 0.22)))


def _parse_publish_time(value: str) -> datetime | None:
    text = _safe_text(value)
    if not text:
        return None
    normalized = text.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        return None


def _score_recency(publish_time_text: str) -> float:
    publish_time = _parse_publish_time(publish_time_text)
    if publish_time is None:
        return 0.45
    age_hours = max(0.0, (datetime.now(publish_time.tzinfo) - publish_time).total_seconds() / 3600.0)
    if age_hours <= 6:
        return 1.0
    if age_hours <= 24:
        return 0.9
    if age_hours <= 72:
        return 0.76
    return 0.58


def _priority_tag(score: float) -> str:
    if score >= 0.82:
        return "HIGH"
    if score >= 0.62:
        return "MID"
    return "LOW"


def _annotate_document_priority(item: dict) -> dict:
    meta_json = dict(item.get("meta_json") or {})
    title = _safe_text(item.get("title"))
    raw_content = _safe_text(item.get("raw_content"))
    full_text = f"{title}\n{raw_content}"
    score = 0.0
    reasons: list[str] = []

    doc_type = _safe_text(item.get("doc_type")).upper()
    source_type = _safe_text(item.get("source_type")).upper()
    if doc_type == "NOTICE" or source_type == "NOTICE":
        score += 0.36
        reasons.append("公告优先")
    elif doc_type == "RESEARCH_REPORT":
        score += 0.2
        reasons.append("研报跟踪")
    elif doc_type == "STOCK_NEWS":
        score += 0.14
        reasons.append("个股直接新闻")
    else:
        score += 0.08
        reasons.append("市场泛新闻")

    direct_codes = list(meta_json.get("security_codes") or [])
    theme_codes = list(meta_json.get("theme_security_codes") or [])
    if direct_codes:
        score += 0.18
        reasons.append("直连股票池")
    elif theme_codes:
        score += 0.08
        reasons.append("主题相关")
    if meta_json.get("market_overview"):
        score += 0.06
        reasons.append("市场总览相关")

    title_rules = [
        (r"业绩预增|业绩预告|预亏|扭亏|快报|财报", 0.16, "业绩类关键信息"),
        (r"回购|增持|减持|股权激励|员工持股", 0.12, "股东与资本动作"),
        (r"中标|订单|签约|合同", 0.1, "订单合同催化"),
        (r"立案|处罚|监管|问询|诉讼|仲裁", 0.14, "监管法律风险"),
        (r"重组|收购|并购|资产注入", 0.12, "资产重组事件"),
        (r"分红|派息|定增|募投|再融资", 0.08, "资本运作事项"),
    ]
    for pattern, boost, reason in title_rules:
        if re.search(pattern, full_text):
            score += boost
            reasons.append(reason)

    recency_score = _score_recency(_safe_text(item.get("publish_time")))
    score = round(score + recency_score * 0.24, 6)

    meta_json["priority_score"] = score
    meta_json["priority_tag"] = _priority_tag(score)
    meta_json["priority_reasons"] = reasons[:4]
    item["meta_json"] = meta_json
    return item


def _sort_documents_by_priority(documents: list[dict]) -> list[dict]:
    annotated = [_prepare_document_item(dict(item)) for item in documents]
    annotated.sort(
        key=lambda item: (
            float((item.get("meta_json") or {}).get("priority_score") or 0.0),
            _parse_publish_time(_safe_text(item.get("publish_time"))) or datetime.min,
        ),
        reverse=True,
    )
    return annotated


def _collect_rss_documents(
    *,
    feeds: list[dict],
    budget: int,
    documents: list[dict],
    limit: int,
    seen_signatures: set[str],
    pool_map: dict,
) -> bool:
    if budget <= 0 or not feeds:
        return False
    rss_count = 0
    per_feed_limit = max(1, budget // max(1, len(feeds)))
    for feed in feeds:
        if rss_count >= budget:
            break
        items = _fetch_rss_items(str(feed["url"]))
        if not items:
            continue
        local_limit = max(1, min(len(items), per_feed_limit + 1))
        for row in items[:local_limit]:
            title = _safe_text(row.get("title"))
            content = _safe_text(row.get("content"), title)
            if not title and not content:
                continue
            full_text = f"{title}\n{content}"
            direct_codes, theme_codes, is_market_overview = extract_pool_relevance(pool_map, full_text)
            region_tag = _safe_text(feed.get("region_tag"), "GLOBAL")
            preserve_general = _coerce_bool(feed.get("preserve_general"))
            feed_market_overview = _coerce_bool(feed.get("market_overview"))
            if not direct_codes and not theme_codes and not is_market_overview and region_tag == "CN" and not preserve_general:
                continue
            before_count = len(documents)
            should_stop = _append_unique_document(
                documents,
                {
                    "source_type": "RSS",
                    "source_name": _safe_text(feed.get("name"), "RSS"),
                    "doc_type": "NEWS",
                    "title": title or content[:60],
                    "url": _safe_text(row.get("url")) or None,
                    "publish_time": _normalize_publish_time(row.get("publish_time")),
                    "language": _safe_text(feed.get("language")) or ("zh-CN" if region_tag == "CN" else "en-US"),
                    "raw_content": content,
                    "clean_content": content,
                    "meta_json": {
                        "collector": "rss",
                        "source_name": _safe_text(feed.get("name"), "RSS"),
                        "security_codes": direct_codes,
                        "theme_security_codes": theme_codes,
                        "market_overview": is_market_overview or feed_market_overview or region_tag != "CN",
                        "seed_region_tag": region_tag,
                    },
                },
                limit,
                seen_signatures,
            )
            if should_stop:
                return True
            if len(documents) == before_count:
                continue
            rss_count += 1
            if rss_count >= budget:
                break
    return False


def collect_latest_news(limit: int = 50) -> tuple[list[dict], dict]:
    documents: list[dict] = []
    seen_signatures: set[str] = set()
    pool_map = pool_code_map()
    global_budget, notice_budget, targeted_budget, research_budget = _source_budgets(limit)
    rss_budget = _rss_budget(limit)
    rss_feeds = _rss_feeds()
    paid_json_sources = _configured_paid_json_sources()
    choice_budget = max(4, min(12, int(limit * 0.22)))
    choice_documents, choice_status = fetch_choice_latest_news(pool_map=pool_map, limit=choice_budget)
    runtime_status = {
        "choice": {
            "status": choice_status_snapshot(choice_status),
            "summary": choice_status_summary(choice_status),
            "login_error_code": choice_status.get("login_error_code"),
            "login_error_message": choice_status.get("login_error_message"),
            "used": bool(choice_status.get("used")),
            "sdk_ready": bool(choice_status.get("sdk_ready")),
        },
        "free_chain": {
            "akshare_available": ak is not None,
            "rss_feed_count": len(rss_feeds),
            "cn_bridge_feed_count": len(
                [feed for feed in rss_feeds if _safe_text(feed.get("name")).startswith("CN-Bridge-")]
            ),
            "paid_json_source_count": len(paid_json_sources),
        },
    }

    for item in choice_documents:
        should_stop = _append_unique_document(
            documents,
            item,
            limit,
            seen_signatures,
        )
        if should_stop:
            return _sort_documents_by_priority(documents)[:limit], runtime_status

    sources = []
    if ak is not None:
        sources = [
            ("NEWS", "东方财富", "NEWS", ak.stock_info_global_em, "标题", "摘要", "文章链接", "发布时间"),
            ("NEWS", "新浪财经", "NEWS", ak.stock_info_global_sina, "title", "content", "url", "create_time"),
        ]

    paid_global_budget = max(4, min(12, int(limit * 0.18)))
    paid_global_count = 0
    for source in paid_json_sources:
        if paid_global_count >= paid_global_budget:
            break
        rows = _fetch_json_items(source)
        if not rows:
            continue
        local_limit = max(1, min(len(rows), max(2, paid_global_budget // max(1, len(paid_json_sources)))))
        for row in rows[:local_limit]:
            title = _safe_text(row.get("title"))
            content = _safe_text(row.get("content"), title)
            if not title and not content:
                continue
            full_text = f"{title}\n{content}"
            direct_codes, theme_codes, is_market_overview = extract_pool_relevance(pool_map, full_text)
            preserve_general = _coerce_bool(source.get("preserve_general"), True)
            if not direct_codes and not theme_codes and not is_market_overview and not preserve_general:
                continue
            before_count = len(documents)
            should_stop = _append_unique_document(
                documents,
                {
                    "source_type": _safe_text(source.get("source_type"), "NEWS"),
                    "source_name": _safe_text(row.get("source_name"), _safe_text(source.get("name"), "付费快讯")),
                    "doc_type": _safe_text(source.get("doc_type"), "NEWS"),
                    "title": title or content[:60],
                    "url": _safe_text(row.get("url")) or None,
                    "publish_time": _normalize_publish_time(row.get("publish_time")),
                    "language": _safe_text(source.get("language"), "zh-CN"),
                    "raw_content": content,
                    "clean_content": content,
                    "meta_json": {
                        "collector": _safe_text(source.get("collector"), "paid_json"),
                        "source_name": _safe_text(row.get("source_name"), _safe_text(source.get("name"), "付费快讯")),
                        "security_codes": direct_codes,
                        "theme_security_codes": theme_codes,
                        "market_overview": is_market_overview or _coerce_bool(source.get("market_overview"), True),
                        "seed_region_tag": _safe_text(source.get("region_tag"), "CN"),
                        "vendor_tag": _safe_text(source.get("name"), "paid_json"),
                    },
                },
                limit,
                seen_signatures,
            )
            if should_stop:
                return _sort_documents_by_priority(documents)[:limit], runtime_status
            if len(documents) == before_count:
                continue
            paid_global_count += 1
            if paid_global_count >= paid_global_budget:
                break

    if ak is not None:
        global_count = 0
        for source_type, source_name, doc_type, fetcher, title_key, content_key, url_key, time_key in sources:
            if global_count >= global_budget:
                break
            df = _safe_fetch_dataframe(fetcher)
            if df is None:
                continue

            for _, row in df.head(global_budget).iterrows():
                title = _safe_text(row.get(title_key))
                content = _safe_text(row.get(content_key), title)
                if not title and not content:
                    continue
                full_text = f"{title}\n{content}"
                direct_codes, theme_codes, is_market_overview = extract_pool_relevance(pool_map, full_text)
                if not direct_codes and not theme_codes and not is_market_overview:
                    continue
                before_count = len(documents)
                should_stop = _append_unique_document(
                    documents,
                    {
                        "source_type": source_type,
                        "source_name": source_name,
                        "doc_type": doc_type,
                        "title": title or content[:60],
                        "url": _safe_text(row.get(url_key)) or None,
                        "publish_time": _normalize_publish_time(row.get(time_key)),
                        "language": "zh-CN",
                        "raw_content": content,
                        "clean_content": content,
                        "meta_json": {
                            "collector": "akshare",
                            "source_name": source_name,
                            "security_codes": direct_codes,
                            "theme_security_codes": theme_codes,
                            "market_overview": is_market_overview,
                        },
                    },
                    limit,
                    seen_signatures,
                )
                if should_stop:
                    return _sort_documents_by_priority(documents)[:limit], runtime_status
                if len(documents) == before_count:
                    continue
                global_count += 1
                if global_count >= global_budget:
                    break

    cn_bridge_feeds = [feed for feed in rss_feeds if _safe_text(feed.get("name")).startswith("CN-Bridge-")]
    global_rss_feeds = [feed for feed in rss_feeds if not _safe_text(feed.get("name")).startswith("CN-Bridge-")]
    cn_rss_budget = 0
    if cn_bridge_feeds:
        cn_rss_budget = max(2, min(len(cn_bridge_feeds) * 2, int(rss_budget * 0.5) or 2))
    global_rss_budget = max(0, rss_budget - cn_rss_budget)
    if _collect_rss_documents(
        feeds=cn_bridge_feeds,
        budget=cn_rss_budget,
        documents=documents,
        limit=limit,
        seen_signatures=seen_signatures,
        pool_map=pool_map,
    ):
        return _sort_documents_by_priority(documents)[:limit], runtime_status
    if _collect_rss_documents(
        feeds=global_rss_feeds,
        budget=global_rss_budget,
        documents=documents,
        limit=limit,
        seen_signatures=seen_signatures,
        pool_map=pool_map,
    ):
        return _sort_documents_by_priority(documents)[:limit], runtime_status

    if ak is not None:
        notice_count = 0
        for notice_date in _recent_notice_dates(days=3):
            if notice_count >= notice_budget:
                break
            df = _safe_fetch_dataframe(ak.stock_notice_report, symbol="全部", date=notice_date)
            if df is None:
                continue
            filtered = df[df["代码"].astype(str).isin(pool_map.keys())]
            for _, row in filtered.head(notice_budget).iterrows():
                security_code = _safe_text(row.get("代码"))
                security_name = _safe_text(row.get("名称"))
                notice_title = _safe_text(row.get("公告标题"))
                notice_type = _safe_text(row.get("公告类型"))
                if not security_code or not notice_title:
                    continue
                content = f"{security_name}（{security_code}）公告：{notice_title}。公告类型：{notice_type}。"
                before_count = len(documents)
                should_stop = _append_unique_document(
                    documents,
                    {
                        "source_type": "NOTICE",
                        "source_name": "东方财富公告",
                        "doc_type": "NOTICE",
                        "title": notice_title,
                        "url": _safe_text(row.get("网址")) or None,
                        "publish_time": _normalize_publish_time(row.get("公告日期")),
                        "language": "zh-CN",
                        "raw_content": content,
                        "clean_content": content,
                        "meta_json": {
                            "collector": "akshare",
                            "source_name": "东方财富公告",
                            "notice_type": notice_type,
                            "security_codes": [security_code],
                        },
                    },
                    limit,
                    seen_signatures,
                )
                if should_stop:
                    return _sort_documents_by_priority(documents)[:limit], runtime_status
                if len(documents) == before_count:
                    continue
                notice_count += 1
                if notice_count >= notice_budget:
                    break

        target_codes = [code for code, item in pool_map.items() if item["market_type"] == "A_SHARE"][: min(12, limit)]
        per_symbol_limit = max(1, min(3, targeted_budget // max(1, len(target_codes))))
        targeted_count = 0
        for security_code in target_codes:
            if targeted_count >= targeted_budget:
                break
            df = _safe_fetch_dataframe(ak.stock_news_em, symbol=security_code)
            if df is None:
                continue
            security_name = pool_map[security_code]["security_name"]
            for _, row in df.head(per_symbol_limit).iterrows():
                title = _safe_text(row.get("新闻标题"))
                content = _safe_text(row.get("新闻内容"), title)
                if not title and not content:
                    continue
                source_name = _safe_text(row.get("文章来源"), "东方财富个股新闻")
                before_count = len(documents)
                should_stop = _append_unique_document(
                    documents,
                    {
                        "source_type": "NEWS",
                        "source_name": source_name,
                        "doc_type": "STOCK_NEWS",
                        "title": title or content[:60],
                        "url": _safe_text(row.get("新闻链接")) or None,
                        "publish_time": _normalize_publish_time(row.get("发布时间")),
                        "language": "zh-CN",
                        "raw_content": content,
                        "clean_content": content,
                        "meta_json": {
                            "collector": "akshare",
                            "source_name": source_name,
                            "security_codes": [security_code],
                            "security_name": security_name,
                        },
                    },
                    limit,
                    seen_signatures,
                )
                if should_stop:
                    return _sort_documents_by_priority(documents)[:limit], runtime_status
                if len(documents) == before_count:
                    continue
                targeted_count += 1
                if targeted_count >= targeted_budget:
                    break

        research_codes = [code for code, item in pool_map.items() if item["market_type"] == "A_SHARE"][: min(10, limit)]
        per_symbol_research_limit = max(1, min(2, research_budget // max(1, len(research_codes))))
        research_count = 0
        for security_code in research_codes:
            if research_count >= research_budget:
                break
            df = _safe_fetch_dataframe(ak.stock_research_report_em, symbol=security_code)
            if df is None:
                continue
            security_name = pool_map[security_code]["security_name"]
            for _, row in df.head(per_symbol_research_limit).iterrows():
                report_name = _safe_text(row.get("报告名称"))
                institution = _safe_text(row.get("机构"))
                rating = _safe_text(row.get("东财评级"))
                industry = _safe_text(row.get("行业"))
                if not report_name:
                    continue
                content = (
                    f"{security_name}（{security_code}）研报：{report_name}。"
                    f"机构：{institution}。评级：{rating}。行业：{industry}。"
                )
                before_count = len(documents)
                should_stop = _append_unique_document(
                    documents,
                    {
                        "source_type": "REPORT",
                        "source_name": institution or "东方财富研报",
                        "doc_type": "RESEARCH_REPORT",
                        "title": report_name,
                        "url": _safe_text(row.get("报告PDF链接")) or None,
                        "publish_time": _normalize_publish_time(row.get("日期")),
                        "language": "zh-CN",
                        "raw_content": content,
                        "clean_content": content,
                        "meta_json": {
                            "collector": "akshare",
                            "source_name": institution or "东方财富研报",
                            "security_codes": [security_code],
                            "security_name": security_name,
                            "rating": rating,
                            "industry": industry,
                        },
                    },
                    limit,
                    seen_signatures,
                )
                if should_stop:
                    return _sort_documents_by_priority(documents)[:limit], runtime_status
                if len(documents) == before_count:
                    continue
                research_count += 1
                if research_count >= research_budget:
                    break
    return _sort_documents_by_priority(documents)[:limit], runtime_status


def fetch_latest_news(limit: int = 50) -> list[dict]:
    documents, _ = collect_latest_news(limit=limit)
    return documents
