from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import yaml

from apps.api.app.schemas.documents import RawDocumentItem
from apps.api.app.schemas.evidence import EvidenceItemOut
from apps.api.app.services.security_service import load_pool
from shared.config import settings


PROFILE_FILE = settings.project_root / "shared" / "stock_pool" / "research_profiles.yaml"
LAYER_ORDER = ["company_direct", "sector_theme", "supply_chain", "opposing", "macro_style"]
GENERIC_LAYER_KEYWORDS = {
    "supply_chain": ["上游", "下游", "原料", "成本", "订单", "需求", "库存", "出货"],
    "opposing": ["替代", "分流", "挤压", "价格战", "竞争", "回落", "走弱", "承压"],
    "macro_style": ["美联储", "利率", "降息", "加息", "关税", "政策", "风格", "轮动", "风险偏好"],
}


@lru_cache(maxsize=1)
def load_research_profiles() -> dict[str, dict]:
    if not Path(PROFILE_FILE).exists():
        return {}
    with open(PROFILE_FILE, "r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return payload.get("profiles", {})


@lru_cache(maxsize=1)
def _pool_name_map() -> dict[str, str]:
    return {item["security_code"]: item["security_name"] for item in load_pool()}


def get_research_profile(security_code: str) -> dict:
    profile = load_research_profiles().get(security_code, {})
    peer_names = [
        {"security_code": code, "security_name": _pool_name_map().get(code, code)}
        for code in profile.get("peer_codes", [])
    ]
    return {
        "sector": profile.get("sector"),
        "themes": profile.get("themes", []),
        "upstream": profile.get("upstream", []),
        "downstream": profile.get("downstream", []),
        "peers": peer_names,
        "opposing_themes": profile.get("opposing_themes", []),
        "macro_drivers": profile.get("macro_drivers", []),
    }


def _keyword_hits(text: str, keywords: list[str]) -> list[str]:
    hits: list[str] = []
    for keyword in keywords:
        if keyword and keyword in text and keyword not in hits:
            hits.append(keyword)
    return hits


def _build_layer_entry(*, source_type: str, date_text: str | None, title: str, summary: str, matched_keywords: list[str]) -> dict:
    return {
        "source_type": source_type,
        "date": date_text,
        "title": title,
        "summary": summary,
        "matched_keywords": matched_keywords,
    }


def _classify_text(
    *,
    text: str,
    title: str,
    date_text: str | None,
    source_type: str,
    summary: str,
    security_code: str,
    security_name: str,
    profile: dict,
) -> dict[str, list[dict]]:
    layers: dict[str, list[dict]] = defaultdict(list)

    if security_code in text or (security_name and security_name in text):
        layers["company_direct"].append(
            _build_layer_entry(
                source_type=source_type,
                date_text=date_text,
                title=title,
                summary=summary,
                matched_keywords=[security_name or security_code],
            )
        )

    sector_keywords = [profile.get("sector")] if profile.get("sector") else []
    sector_keywords += profile.get("themes", [])
    sector_hits = _keyword_hits(text, [keyword for keyword in sector_keywords if keyword])
    if sector_hits:
        layers["sector_theme"].append(
            _build_layer_entry(
                source_type=source_type,
                date_text=date_text,
                title=title,
                summary=summary,
                matched_keywords=sector_hits,
            )
        )

    supply_chain_keywords = profile.get("upstream", []) + profile.get("downstream", []) + GENERIC_LAYER_KEYWORDS["supply_chain"]
    supply_chain_hits = _keyword_hits(text, supply_chain_keywords)
    if supply_chain_hits:
        layers["supply_chain"].append(
            _build_layer_entry(
                source_type=source_type,
                date_text=date_text,
                title=title,
                summary=summary,
                matched_keywords=supply_chain_hits,
            )
        )

    opposing_hits = _keyword_hits(text, profile.get("opposing_themes", []) + GENERIC_LAYER_KEYWORDS["opposing"])
    if opposing_hits:
        layers["opposing"].append(
            _build_layer_entry(
                source_type=source_type,
                date_text=date_text,
                title=title,
                summary=summary,
                matched_keywords=opposing_hits,
            )
        )

    macro_hits = _keyword_hits(text, profile.get("macro_drivers", []) + GENERIC_LAYER_KEYWORDS["macro_style"])
    if macro_hits:
        layers["macro_style"].append(
            _build_layer_entry(
                source_type=source_type,
                date_text=date_text,
                title=title,
                summary=summary,
                matched_keywords=macro_hits,
            )
        )

    return layers


def build_research_context(
    security_code: str,
    security_name: str,
    evidences: list[EvidenceItemOut],
    documents: list[RawDocumentItem],
) -> dict:
    profile = get_research_profile(security_code)
    layer_items: dict[str, list[dict]] = {layer: [] for layer in LAYER_ORDER}

    for evidence in evidences:
        text = f"{evidence.event_type} {evidence.event_subtype} {evidence.evidence_span}"
        classified = _classify_text(
            text=text,
            title=f"{evidence.event_type}/{evidence.event_subtype}",
            date_text=evidence.publish_time.date().isoformat() if evidence.publish_time else None,
            source_type="evidence",
            summary=evidence.evidence_span,
            security_code=security_code,
            security_name=security_name,
            profile=profile,
        )
        for layer, items in classified.items():
            layer_items[layer].extend(items)

    for document in documents:
        text = f"{document.title}\n{document.clean_content or ''}"
        classified = _classify_text(
            text=text,
            title=document.title,
            date_text=document.publish_time.date().isoformat() if document.publish_time else None,
            source_type="document",
            summary=(document.clean_content or document.title or "")[:160],
            security_code=security_code,
            security_name=security_name,
            profile=profile,
        )
        for layer, items in classified.items():
            layer_items[layer].extend(items)

    deduped_layers: dict[str, list[dict]] = {}
    layer_counts: dict[str, int] = {}
    for layer in LAYER_ORDER:
        seen: set[tuple[str | None, str, str]] = set()
        deduped_layers[layer] = []
        for item in layer_items[layer]:
            dedupe_key = (item["date"], item["title"], item["source_type"])
            if dedupe_key in seen:
                continue
            deduped_layers[layer].append(item)
            seen.add(dedupe_key)
        deduped_layers[layer] = deduped_layers[layer][:5]
        layer_counts[layer] = len(deduped_layers[layer])

    lens_summary = []
    if deduped_layers["company_direct"]:
        lens_summary.append("已有个股直接证据")
    if deduped_layers["sector_theme"]:
        lens_summary.append("板块/赛道共振存在")
    if deduped_layers["supply_chain"]:
        lens_summary.append("产业链传导线索已出现")
    if deduped_layers["opposing"]:
        lens_summary.append("存在对立或替代压力线索")
    if deduped_layers["macro_style"]:
        lens_summary.append("宏观/风格因素正在影响判断")

    return {
        "profile": profile,
        "layer_counts": layer_counts,
        "layered_evidence": deduped_layers,
        "lens_summary": lens_summary or ["当前仍以个股量价与有限证据为主，跨层信息不足"],
    }
