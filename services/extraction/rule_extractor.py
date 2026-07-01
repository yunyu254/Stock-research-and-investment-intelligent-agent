from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime


SOURCE_WEIGHTS = {
    "东方财富": 0.65,
    "新浪财经": 0.60,
    "交易所公告": 0.95,
    "公司公告": 0.90,
}

EVENT_RULES = [
    {
        "event_type": "earnings",
        "event_subtype": "performance",
        "keywords": ["业绩", "净利润", "营收", "增长", "预增", "预亏"],
        "positive": ["预增", "增长", "超预期", "改善", "盈利"],
        "negative": ["预亏", "下滑", "亏损", "减值", "不及预期"],
        "impact_horizon": "MID",
    },
    {
        "event_type": "policy",
        "event_subtype": "regulation",
        "keywords": ["政策", "监管", "批复", "条例", "规划", "支持"],
        "positive": ["支持", "鼓励", "批复", "落地"],
        "negative": ["限制", "处罚", "收紧", "叫停"],
        "impact_horizon": "MID",
    },
    {
        "event_type": "order",
        "event_subtype": "contract",
        "keywords": ["订单", "中标", "签约", "合同", "合作"],
        "positive": ["中标", "签约", "大单", "新增订单"],
        "negative": ["终止", "取消订单", "违约"],
        "impact_horizon": "SHORT",
    },
    {
        "event_type": "capacity",
        "event_subtype": "production",
        "keywords": ["产能", "扩产", "投产", "停产", "产线"],
        "positive": ["扩产", "投产", "新增产能"],
        "negative": ["停产", "减产", "延期"],
        "impact_horizon": "LONG",
    },
    {
        "event_type": "litigation",
        "event_subtype": "legal",
        "keywords": ["诉讼", "仲裁", "处罚", "立案"],
        "positive": ["胜诉", "和解"],
        "negative": ["诉讼", "仲裁", "处罚", "立案"],
        "impact_horizon": "MID",
    },
    {
        "event_type": "research",
        "event_subtype": "broker_view",
        "keywords": ["研报", "评级", "买入", "增持", "跑赢", "目标价", "业绩点评"],
        "positive": ["买入", "增持", "推荐", "跑赢", "上调", "盈利提升", "改善", "向好", "可期"],
        "negative": ["卖出", "减持", "下调", "承压", "风险", "预警", "弱于预期"],
        "impact_horizon": "MID",
    },
    {
        "event_type": "mna",
        "event_subtype": "acquisition",
        "keywords": ["收购", "并购", "重组", "资产注入", "增资", "整合"],
        "positive": ["收购", "并购", "资产注入", "增资", "整合", "拓展"],
        "negative": ["终止", "失败", "搁置", "剥离", "减值"],
        "impact_horizon": "LONG",
    },
    {
        "event_type": "trading",
        "event_subtype": "abnormal_volatility",
        "keywords": ["异常波动", "停牌核查", "波动公告"],
        "positive": ["涨停", "活跃"],
        "negative": ["异常波动", "停牌核查", "风险提示"],
        "impact_horizon": "SHORT",
    },
    {
        "event_type": "convertible_bond",
        "event_subtype": "redemption",
        "keywords": ["可转债", "转债", "赎回", "转股", "回售"],
        "positive": ["赎回", "转股", "强赎"],
        "negative": ["回售", "下修", "违约"],
        "impact_horizon": "MID",
    },
    {
        "event_type": "shareholder",
        "event_subtype": "holding_change",
        "keywords": ["回购", "增持", "减持", "员工持股", "股权激励"],
        "positive": ["回购", "增持", "员工持股", "股权激励", "注销"],
        "negative": ["减持", "清仓", "套现", "拟减持"],
        "impact_horizon": "MID",
    },
    {
        "event_type": "capital",
        "event_subtype": "financing",
        "keywords": ["增资", "定增", "募投", "再融资", "分红", "派息"],
        "positive": ["增资", "募投", "扩股", "分红", "派息", "现金分红"],
        "negative": ["终止", "搁置", "缩减", "失败"],
        "impact_horizon": "MID",
    },
]


@dataclass
class ExtractedEvidence:
    evidence_uuid: str
    event_type: str
    event_subtype: str
    polarity: str
    impact_strength: float
    impact_horizon: str
    confidence: float
    source_weight: float
    evidence_span: str
    fact_json: dict
    extract_model: str = "rule-baseline"
    extract_version: str = "rule_v1"


def _pick_sentence(content: str, keywords: list[str]) -> str:
    sentence_splitter = re.split(r"[。！？\n]", content)
    for sentence in sentence_splitter:
        trimmed = sentence.strip()
        if trimmed and any(keyword in trimmed for keyword in keywords):
            return trimmed[:300]
    return content[:300].strip()


def _resolve_polarity(content: str, positive_words: list[str], negative_words: list[str]) -> tuple[str, float]:
    positive_hits = sum(1 for word in positive_words if word in content)
    negative_hits = sum(1 for word in negative_words if word in content)
    if positive_hits > negative_hits:
        return "POS", min(1.0, 0.45 + positive_hits * 0.1)
    if negative_hits > positive_hits:
        return "NEG", min(1.0, 0.45 + negative_hits * 0.1)
    return "NEU", 0.35


def _extract_numeric_facts(content: str) -> dict:
    percentages = re.findall(r"(\d+(?:\.\d+)?)%", content)
    amounts = re.findall(r"(\d+(?:\.\d+)?)(?:亿|万|元)", content)
    return {
        "percentages": percentages[:5],
        "amounts": amounts[:5],
    }


def _resolve_source_weight(source_name: str) -> float:
    if source_name in SOURCE_WEIGHTS:
        return SOURCE_WEIGHTS[source_name]
    if "证券" in source_name or "研究" in source_name:
        return 0.75
    if "公告" in source_name:
        return 0.90
    return 0.5


def extract_evidence_from_document(
    *,
    source_name: str,
    publish_time: datetime | None,
    content: str,
) -> list[ExtractedEvidence]:
    if not content.strip():
        return []

    extracted: list[ExtractedEvidence] = []
    for rule in EVENT_RULES:
        if not any(keyword in content for keyword in rule["keywords"]):
            continue
        polarity, strength = _resolve_polarity(content, rule["positive"], rule["negative"])
        evidence_span = _pick_sentence(content, rule["keywords"])
        extracted.append(
            ExtractedEvidence(
                evidence_uuid=uuid.uuid4().hex,
                event_type=rule["event_type"],
                event_subtype=rule["event_subtype"],
                polarity=polarity,
                impact_strength=strength,
                impact_horizon=rule["impact_horizon"],
                confidence=0.7 if evidence_span else 0.2,
                source_weight=_resolve_source_weight(source_name),
                evidence_span=evidence_span or content[:200],
                fact_json={
                    "publish_time": publish_time.isoformat() if publish_time else None,
                    "facts": _extract_numeric_facts(content),
                    "rule": rule["event_type"],
                },
            )
        )
    return extracted


def audit_extracted_evidence(evidence: ExtractedEvidence, content: str) -> tuple[str, str]:
    if not evidence.evidence_span.strip():
        return "REJECTED", "missing_evidence_span"
    if evidence.evidence_span not in content and evidence.evidence_span[:20] not in content:
        return "REVIEW", "evidence_span_not_exact_match"
    if evidence.confidence < 0.3:
        return "REVIEW", "low_confidence"
    return "VALID", "ok"
