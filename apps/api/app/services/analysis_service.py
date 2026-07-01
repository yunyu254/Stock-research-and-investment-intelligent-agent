from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
from typing import Any
import re

from sqlalchemy import desc, func, select

from apps.api.app.schemas.documents import RawDocumentItem
from apps.api.app.schemas.evidence import EvidenceItemOut
from apps.api.app.schemas.features import FeatureSnapshotOut, LabelSnapshotOut
from apps.api.app.schemas.knowledge_base import KnowledgeSearchRequest, KnowledgeSearchResponse
from apps.api.app.schemas.predictions import PredictionRecordOut
from apps.api.app.services.analysis_memory_service import append_analysis_memory_record, list_analysis_memory_artifacts
from apps.api.app.services.market_memory_service import append_market_memory_record, list_market_memory_artifacts
from apps.api.app.services.evidence_service import list_evidence
from apps.api.app.services.feature_service import list_feature_snapshots, list_label_snapshots
from apps.api.app.services.investment_profile_service import (
    build_capital_flow_view,
    build_financial_profile_pack,
    build_lightweight_fundamental_view,
    build_valuation_pack,
)
from apps.api.app.services.knowledge_base_service import KnowledgeBaseSearchError, search_knowledge_base
from apps.api.app.services.prediction_service import (
    get_prediction_overview,
    list_focus_predictions,
    list_latest_predictions,
    list_prediction_leaderboard,
    list_predictions,
)
from apps.api.app.services.research_context_service import build_research_context
from apps.api.app.services.security_service import get_security_detail
from shared.db.models import DocumentSecurityLink, EvidenceItem, FeatureSnapshot, PredictionRecord, RawDocument, TaskRunLog
from shared.db.session import SessionLocal


def list_related_documents(security_code: str, limit: int = 10) -> list[RawDocumentItem]:
    with SessionLocal() as session:
        fetch_limit = max(limit * 4, 20)
        stmt = (
            select(RawDocument)
            .join(DocumentSecurityLink, DocumentSecurityLink.doc_id == RawDocument.id)
            .where(DocumentSecurityLink.security_code == security_code)
            .order_by(desc(RawDocument.publish_time), desc(RawDocument.id))
            .limit(fetch_limit)
        )
        rows = [RawDocumentItem.model_validate(row) for row in session.scalars(stmt).all()]
        rows.sort(
            key=lambda item: (
                _score_document_priority(item),
                _timestamp_or_none(item.publish_time or item.crawl_time) or 0.0,
            ),
            reverse=True,
        )
        return rows[:limit]


def list_market_documents(limit: int = 20) -> list[RawDocumentItem]:
    with SessionLocal() as session:
        fetch_limit = max(limit * 6, 60)
        stmt = select(RawDocument).order_by(desc(RawDocument.publish_time), desc(RawDocument.id)).limit(fetch_limit)
        rows = [RawDocumentItem.model_validate(row) for row in session.scalars(stmt).all()]

    market_rows = [
        item
        for item in rows
        if _document_scope_tag(item) in {"MARKET_OVERVIEW", "THEME_RELATED"}
        or _document_market_target_tag(item) in {"MARKET", "SECTOR_THEME"}
    ]
    market_rows.sort(
        key=lambda item: (
            _score_document_priority(item),
            _timestamp_or_none(item.publish_time or item.crawl_time) or 0.0,
        ),
        reverse=True,
    )
    return market_rows[:limit]


def get_stock_analysis_pack(
    security_code: str,
    feature_limit: int = 5,
    evidence_limit: int = 10,
    document_limit: int = 10,
) -> dict | None:
    security = get_security_detail(security_code)
    if security is None:
        return None

    predictions = list_predictions(security_code=security_code, limit=3)
    features = [FeatureSnapshotOut.model_validate(row) for row in list_feature_snapshots(security_code, limit=feature_limit)]
    evidences = [EvidenceItemOut.model_validate(row) for row in list_evidence(security_code, limit=evidence_limit)]
    documents = list_related_documents(security_code, limit=document_limit)

    latest_prediction = PredictionRecordOut.model_validate(predictions[0]) if predictions else None
    latest_feature = features[0] if features else None
    evidence_summary = dict(Counter(item.event_type for item in evidences))
    document_summary = dict(Counter(item.doc_type for item in documents))
    research_context = build_research_context(
        security_code=security_code,
        security_name=security.security_name,
        evidences=evidences,
        documents=documents,
    )
    fundamental_view = build_lightweight_fundamental_view(research_context["profile"], security_code=security_code)
    valuation_pack = build_valuation_pack(fundamental_view, research_context["profile"], security_code=security_code)
    financial_profile_pack = build_financial_profile_pack(fundamental_view, research_context["profile"])
    capital_flow_view = build_capital_flow_view(latest_feature)
    quant_signal_explain_pack = _build_quant_signal_explain_pack(latest_prediction, latest_feature, research_context["profile"])
    historical_validation_summary = _build_historical_validation_summary(security_code, research_context["profile"])

    return {
        "security": security,
        "latest_prediction": latest_prediction,
        "recent_predictions": [PredictionRecordOut.model_validate(row) for row in predictions],
        "latest_feature": latest_feature,
        "recent_features": features,
        "recent_evidence": evidences,
        "related_documents": documents,
        "analysis_context": {
            "evidence_count": len(evidences),
            "document_count": len(documents),
            "evidence_summary": evidence_summary,
            "document_summary": document_summary,
            "research_lens_summary": research_context["lens_summary"],
            "has_fundamental_view": True,
            "has_capital_flow_view": latest_feature is not None,
            "has_prediction": latest_prediction is not None,
            "has_recent_feature": latest_feature is not None,
            "is_llm_ready": latest_prediction is not None and latest_feature is not None,
        },
        "research_context": research_context,
        "lightweight_fundamental_view": fundamental_view,
        "valuation_pack": valuation_pack,
        "financial_profile_pack": financial_profile_pack,
        "quant_signal_explain_pack": quant_signal_explain_pack,
        "historical_validation_summary": historical_validation_summary,
        "capital_flow_view": capital_flow_view,
    }


def get_tool_readiness_overview() -> dict:
    with SessionLocal() as session:
        docs_total = session.scalar(select(func.count()).select_from(RawDocument)) or 0
        linked_docs_total = session.scalar(
            select(func.count(func.distinct(DocumentSecurityLink.doc_id))).select_from(DocumentSecurityLink)
        ) or 0
        evidence_total = session.scalar(select(func.count()).select_from(EvidenceItem)) or 0
        evidence_securities = session.scalar(
            select(func.count(func.distinct(EvidenceItem.security_code))).select_from(EvidenceItem)
        ) or 0
        feature_total = session.scalar(select(func.count()).select_from(FeatureSnapshot)) or 0
        feature_securities = session.scalar(
            select(func.count(func.distinct(FeatureSnapshot.security_code))).select_from(FeatureSnapshot)
        ) or 0
        prediction_total = session.scalar(select(func.count()).select_from(PredictionRecord)) or 0
        prediction_securities = session.scalar(
            select(func.count(func.distinct(PredictionRecord.security_code))).select_from(PredictionRecord)
        ) or 0

    news_observability_pack = _build_news_observability_pack()

    return {
        "custom_tool_status": "READY_FOR_V1",
        "dify_connection_status": "READY_TO_CONNECT",
        "prediction_engine_status": "READY",
        "text_evidence_status": "PARTIAL",
        "quant_data_status": "READY",
        "metrics": {
            "raw_documents": docs_total,
            "linked_documents": linked_docs_total,
            "evidence_items": evidence_total,
            "evidence_securities": evidence_securities,
            "feature_snapshots": feature_total,
            "feature_securities": feature_securities,
            "prediction_records": prediction_total,
            "prediction_securities": prediction_securities,
        },
        "news_observability_pack": news_observability_pack,
        "recommended_tool_calls": [
            "/api/securities/{security_code}",
            "/api/analysis/stock/{security_code}",
            "/api/predictions/overview",
            "/api/tasks/refresh-news-pipeline",
        ],
        "judgement": {
            "enough_for_dify_custom_tools_v1": True,
            "enough_for_llm_only_prediction": False,
            "main_gap": "文本证据密度仍偏低，不能只靠大模型读取少量新闻直接预测走势",
        },
    }


def _count_active_research_layers(layer_counts: dict[str, int] | None) -> int:
    if not layer_counts:
        return 0
    return sum(1 for count in layer_counts.values() if int(count or 0) > 0)


def _build_fundamental_guardrails(fundamental_view: dict) -> dict:
    numeric_status = str(fundamental_view.get("numeric_status") or "UNAVAILABLE").upper()
    tags = fundamental_view.get("numeric_tags") or {}
    metrics = fundamental_view.get("numeric_metrics") or {}

    revenue_growth_tag = str(tags.get("revenue_growth_tag") or "UNKNOWN").upper()
    profit_growth_tag = str(tags.get("profit_growth_tag") or "UNKNOWN").upper()
    gross_margin_tag = str(tags.get("gross_margin_tag") or "UNKNOWN").upper()
    roe_tag = str(tags.get("roe_tag") or "UNKNOWN").upper()
    debt_pressure_tag = str(tags.get("debt_pressure_tag") or "UNKNOWN").upper()
    cashflow_tag = str(tags.get("cashflow_tag") or "UNKNOWN").upper()

    revenue_yoy = metrics.get("revenue_yoy")
    roe = metrics.get("roe")

    critical_flags: list[str] = []
    caution_flags: list[str] = []
    supportive_flags: list[str] = []

    if numeric_status != "AVAILABLE":
        return {
            "numeric_status": numeric_status,
            "critical_flags": critical_flags,
            "caution_flags": caution_flags,
            "supportive_flags": supportive_flags,
            "has_critical": False,
            "summary": "当前未获取到数值化财务指标，不用它做强制降级。",
        }

    if revenue_growth_tag == "WEAK" and cashflow_tag == "NEGATIVE":
        critical_flags.append("营收转弱且经营现金流转负")
    if gross_margin_tag == "LOW" and roe_tag == "LOW" and debt_pressure_tag == "HIGH":
        critical_flags.append("毛利率和 ROE 偏低且负债压力高")
    if profit_growth_tag == "WEAK" and cashflow_tag == "NEGATIVE":
        caution_flags.append("利润增长偏弱且现金流承压")
    if debt_pressure_tag == "HIGH" and cashflow_tag == "NEGATIVE":
        caution_flags.append("负债压力高且现金流偏弱")
    if roe_tag == "LOW":
        caution_flags.append("ROE 偏低")
    if gross_margin_tag == "LOW":
        caution_flags.append("毛利率偏低")
    if revenue_growth_tag == "STRONG":
        supportive_flags.append("营收增长较强")
    if profit_growth_tag == "STRONG":
        supportive_flags.append("利润增长较强")
    if cashflow_tag == "POSITIVE":
        supportive_flags.append("经营现金流为正")
    if debt_pressure_tag == "LOW":
        supportive_flags.append("负债压力较低")
    if roe is not None and float(roe) >= 8:
        supportive_flags.append("ROE 进入可接受区间")
    if revenue_yoy is not None and float(revenue_yoy) >= 0:
        supportive_flags.append("营收同比未转负")

    if critical_flags:
        summary = "已触发财务红灯，需显著降级处理。"
    elif caution_flags:
        summary = "存在财务弱项，需要在结论中提示，但不单独构成一票否决。"
    elif supportive_flags:
        summary = "当前财务侧没有明显红灯，可作为辅助支撑。"
    else:
        summary = "财务指标可用，但暂未形成明显支撑或红灯。"

    return {
        "numeric_status": numeric_status,
        "critical_flags": critical_flags,
        "caution_flags": caution_flags,
        "supportive_flags": supportive_flags,
        "has_critical": len(critical_flags) > 0,
        "summary": summary,
    }


def _build_fundamental_guardrail_group(guardrails: dict) -> str:
    numeric_status = str(guardrails.get("numeric_status") or "UNAVAILABLE").upper()
    if numeric_status != "AVAILABLE":
        return "NUMERIC_UNAVAILABLE"
    if guardrails.get("critical_flags"):
        return "CRITICAL_RED_FLAG"
    if guardrails.get("caution_flags"):
        return "CAUTION_WEAKNESS"
    if guardrails.get("supportive_flags"):
        return "SUPPORTIVE"
    return "NEUTRAL"


def _build_same_bucket_priority(
    *,
    current_bucket: str,
    ranking_score: float | None,
    p_up_20: float | None,
    risk_score: float | None,
    layer_coverage: int,
    capital_flow_bias: str,
    guardrails: dict,
) -> dict:
    guardrail_group = _build_fundamental_guardrail_group(guardrails)
    notes: list[str] = []
    score = 0.0

    if guardrail_group == "SUPPORTIVE":
        score += 2.0
        notes.append("财务侧存在辅助支撑")
    elif guardrail_group == "NEUTRAL":
        score += 1.0
        notes.append("财务侧中性，无明显拖累")
    elif guardrail_group == "CAUTION_WEAKNESS":
        notes.append("财务侧存在弱项，同档内优先级应下调")
    elif guardrail_group == "NUMERIC_UNAVAILABLE":
        score -= 0.5
        notes.append("财务数值暂不可用，同档比较时保守处理")
    else:
        score -= 2.0
        notes.append("财务红灯明显，不应排在同档靠前位置")

    if ranking_score is not None:
        if ranking_score >= 70:
            score += 1.5
            notes.append("ranking_score 较高")
        elif ranking_score >= 55:
            score += 1.0
            notes.append("ranking_score 处于较强区间")
        elif ranking_score >= 40:
            score += 0.3
        else:
            score -= 0.8
            notes.append("ranking_score 偏弱")

    if p_up_20 is not None:
        if p_up_20 >= 0.7:
            score += 1.0
            notes.append("20日上涨概率较高")
        elif p_up_20 >= 0.6:
            score += 0.6
        elif p_up_20 < 0.52:
            score -= 0.5
            notes.append("20日上涨概率优势有限")

    if risk_score is not None:
        if risk_score <= 0.35:
            score += 1.0
            notes.append("风险分较低")
        elif risk_score <= 0.46:
            score += 0.5
        elif risk_score > 0.55:
            score -= 1.0
            notes.append("风险分偏高")

    if capital_flow_bias == "INFLOW":
        score += 0.5
        notes.append("资金偏向为 INFLOW")
    elif capital_flow_bias == "OUTFLOW":
        score -= 0.8
        notes.append("资金偏向为 OUTFLOW")

    if layer_coverage >= 4:
        score += 0.8
        notes.append("研究层覆盖较完整")
    elif layer_coverage >= 2:
        score += 0.4
        notes.append("研究层覆盖达到基础要求")

    tier, summary = _resolve_same_bucket_priority_tier(current_bucket=current_bucket, score=score)

    return {
        "bucket": current_bucket,
        "guardrail_group": guardrail_group,
        "priority_tier": tier,
        "priority_score": round(score, 3),
        "summary": summary,
        "drivers": notes,
    }


def _resolve_same_bucket_priority_tier(*, current_bucket: str, score: float) -> tuple[str, str]:
    if current_bucket == "A":
        if score >= 3.4:
            return "FRONT", "若与同属 A 档的股票比较，当前更接近靠前优先级。"
        if score >= 1.8:
            return "MIDDLE", "若与同属 A 档的股票比较，当前大致处于中间优先级。"
        return "BACK", "若与同属 A 档的股票比较，当前更接近靠后优先级。"
    if current_bucket == "B":
        if score >= 3.0:
            return "FRONT", "若与同属 B 档的股票比较，当前更值得优先跟踪。"
        if score >= 1.4:
            return "MIDDLE", "若与同属 B 档的股票比较，当前处于中间优先级。"
        return "BACK", "若与同属 B 档的股票比较，当前优先级偏后。"
    if score >= 2.5:
        return "MIDDLE", "虽然当前不在优先候选池，但若留在同属 C 档里，优先级不算最差。"
    return "BACK", "当前已属回避/剔除档，同档优先级也不高。"


def _build_knowledge_priority_adjustment(knowledge_overlay: dict) -> dict:
    status = str(knowledge_overlay.get("status") or "SKIPPED").upper()
    constraints = [str(item) for item in (knowledge_overlay.get("priority_constraints") or []) if str(item).strip()]
    if status != "READY" or not constraints:
        return {
            "status": status,
            "constraint_count": len(constraints),
            "penalty_score": 0.0,
            "severity": "NONE",
            "notes": [],
        }

    penalty = min(1.2, 0.35 * len(constraints))
    severe_hits = 0
    notes: list[str] = []
    for constraint in constraints:
        if any(
            keyword in constraint
            for keyword in [
                "不能直接上调",
                "只能保持观察",
                "景气成色待验证",
                "不能凭解释上调",
                "不能直接上调",
            ]
        ):
            severe_hits += 1

    if severe_hits:
        penalty += 0.25
        notes.append("知识约束层提示当前不宜仅凭解释上调")
    if len(constraints) >= 2:
        notes.append("知识约束层命中多条兑现边界")
    else:
        notes.append("知识约束层命中单条兑现边界")

    penalty = round(min(1.4, penalty), 3)
    if penalty >= 1.1:
        severity = "HIGH"
    elif penalty >= 0.7:
        severity = "MEDIUM"
    else:
        severity = "LOW"

    return {
        "status": status,
        "constraint_count": len(constraints),
        "penalty_score": penalty,
        "severity": severity,
        "notes": notes,
    }


def _apply_knowledge_overlay_to_same_bucket_priority(base_priority: dict, knowledge_overlay: dict) -> dict:
    updated = dict(base_priority)
    knowledge_adjustment = _build_knowledge_priority_adjustment(knowledge_overlay)
    updated["knowledge_overlay_status"] = knowledge_adjustment["status"]
    updated["knowledge_constraint_count"] = knowledge_adjustment["constraint_count"]
    updated["knowledge_priority_penalty"] = knowledge_adjustment["penalty_score"]
    updated["knowledge_priority_severity"] = knowledge_adjustment["severity"]

    if knowledge_adjustment["penalty_score"] <= 0:
        updated["knowledge_priority_notes"] = []
        return updated

    adjusted_score = round(float(updated.get("priority_score") or 0.0) - knowledge_adjustment["penalty_score"], 3)
    bucket = str(updated.get("bucket") or "C").upper()
    tier, summary = _resolve_same_bucket_priority_tier(current_bucket=bucket, score=adjusted_score)
    drivers = list(updated.get("drivers") or [])
    drivers.extend(knowledge_adjustment["notes"])

    updated["priority_score_before_knowledge_overlay"] = updated.get("priority_score")
    updated["priority_score"] = adjusted_score
    updated["priority_tier"] = tier
    updated["summary"] = summary
    updated["drivers"] = drivers
    updated["knowledge_priority_notes"] = knowledge_adjustment["notes"]
    return updated


def _append_knowledge_query(
    query_specs: list[dict],
    *,
    query: str,
    categories: list[str],
    rationale: str,
    decision_constraint: str,
    priority: int = 50,
) -> None:
    if any(item["query"] == query for item in query_specs):
        return
    query_specs.append(
        {
            "query": query,
            "categories": categories,
            "rationale": rationale,
            "decision_constraint": decision_constraint,
            "priority": priority,
        }
    )


def _contains_any_keyword(text: str, keywords: list[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def _profile_text(profile: dict) -> str:
    return " ".join(
        [
            str(profile.get("sector") or ""),
            *(str(item) for item in profile.get("themes", [])),
            *(str(item) for item in profile.get("upstream", [])),
            *(str(item) for item in profile.get("downstream", [])),
            *(str(item) for item in profile.get("opposing_themes", [])),
            *(str(item) for item in profile.get("macro_drivers", [])),
        ]
    )


def _is_semiconductor_related(profile: dict, source_text: str) -> bool:
    combined = f"{_profile_text(profile)} {source_text}"
    keywords = [
        "半导体",
        "晶圆",
        "晶圆代工",
        "封测",
        "先进封装",
        "芯片",
        "EDA",
        "设备",
        "晶圆厂",
        "产能利用率",
        "库存去化",
        "国产替代",
    ]
    return _contains_any_keyword(combined, keywords)


def _knowledge_query_bucket(spec: dict) -> str:
    categories = {str(item) for item in (spec.get("categories") or [])}
    if "sectors" in categories:
        return "sector"
    if "finance_quality" in categories:
        return "finance"
    if "market_rules" in categories or "macro_style" in categories:
        return "market"
    return "other"


def _select_knowledge_query_specs(query_specs: list[dict], max_queries: int = 2) -> list[dict]:
    if len(query_specs) <= max_queries:
        return [{key: value for key, value in spec.items() if key != "priority"} for spec in query_specs]

    ranked_specs = sorted(
        query_specs,
        key=lambda item: (int(item.get("priority") or 0), item.get("query") or ""),
        reverse=True,
    )
    selected: list[dict] = []
    used_buckets: set[str] = set()

    for spec in ranked_specs:
        bucket = _knowledge_query_bucket(spec)
        if bucket in used_buckets:
            continue
        selected.append(spec)
        used_buckets.add(bucket)
        if len(selected) >= max_queries:
            break

    if len(selected) < max_queries:
        for spec in ranked_specs:
            if spec in selected:
                continue
            selected.append(spec)
            if len(selected) >= max_queries:
                break

    return [{key: value for key, value in spec.items() if key != "priority"} for spec in selected]


def _build_knowledge_query_specs(
    *,
    analysis_context: dict,
    research_context: dict,
    fundamental_view: dict,
    capital_flow_view: dict,
    trigger_plan: dict,
    evidences: list[EvidenceItemOut],
    documents: list[RawDocumentItem],
) -> list[dict]:
    query_specs: list[dict] = []
    guardrails = trigger_plan.get("fundamental_guardrails") or {}
    tags = fundamental_view.get("numeric_tags") or {}
    layer_counts = research_context.get("layer_counts") or {}
    profile = research_context.get("profile") or {}
    source_text = " ".join(
        [
            *(f"{item.event_type} {item.event_subtype} {item.evidence_span}" for item in evidences[:8]),
            *(f"{item.title} {item.clean_content or ''}" for item in documents[:5]),
        ]
    )

    has_cashflow_pressure = str(tags.get("cashflow_tag") or "UNKNOWN").upper() == "NEGATIVE"
    has_profit_pressure = str(tags.get("profit_growth_tag") or "UNKNOWN").upper() == "WEAK"
    has_caution = bool(guardrails.get("critical_flags") or guardrails.get("caution_flags"))
    has_contract_liability_signal = _contains_any_keyword(source_text, ["合同负债", "预收", "预付款"])
    has_delivery_chain_signal = _contains_any_keyword(source_text, ["发货", "交付", "验收", "回款", "收现"])
    has_receivable_credit_signal = _contains_any_keyword(
        source_text,
        ["应收", "账期", "票据", "信用政策", "商业信用", "周转", "收现"],
    )
    has_return_rebate_signal = _contains_any_keyword(source_text, ["退货", "返利", "价保", "返点", "折价"])
    has_quarter_end_signal = _contains_any_keyword(source_text, ["季末", "冲量", "突击发货", "压货"])
    has_channel_signal = _contains_any_keyword(
        source_text,
        ["渠道", "库存", "经销", "终端", "动销", "价格", "价格体系"],
    )
    has_inventory_cycle_signal = _contains_any_keyword(
        source_text,
        ["库存", "去库", "去化", "稼动率", "产能利用率", "价格竞争", "降价", "ASP"],
    )
    has_capex_signal = _contains_any_keyword(
        source_text,
        ["资本开支", "capex", "扩产", "扩建", "投片", "晶圆厂", "设备采购", "产线"],
    )
    has_restriction_signal = _contains_any_keyword(source_text, ["出口限制", "出口管制", "制裁", "国产替代"])
    profile_text = _profile_text(profile)
    sector_text = str(profile.get("sector") or "")
    is_semiconductor_related = _is_semiconductor_related(profile, source_text)
    has_advanced_packaging_signal = _contains_any_keyword(
        f"{profile_text} {source_text}",
        ["先进封装", "封测", "chiplet", "TSV", "2.5D", "3D", "SiP", "CoWoS", "封装产线"],
    )
    has_equipment_localization_signal = _contains_any_keyword(
        f"{profile_text} {source_text}",
        ["半导体设备", "刻蚀", "薄膜沉积", "测试设备", "设备国产化", "国产替代", "设备验证", "导入验证"],
    )

    if is_semiconductor_related:
        rationale = "当前股票研究画像已落在半导体链条，需先补赛道级兑现约束，避免只靠国产替代或 AI 叙事上调。"
        if has_inventory_cycle_signal or has_capex_signal or has_restriction_signal:
            rationale = "当前半导体线索已出现库存、资本开支或出口限制相关信息，需要先判断周期位置和兑现边界。"
        _append_knowledge_query(
            query_specs,
            query="半导体周期、库存去化、价格竞争和资本开支同时存在时，为什么不能把国产替代和AI芯片需求直接写成盈利拐点坐实",
            categories=["sectors"],
            rationale=rationale,
            decision_constraint="如果半导体景气更多停留在主题、政策或国产替代叙事，但库存去化、价格竞争缓解和资本开支回报尚未验证，就只能写成景气修复待确认，不能直接上调。",
            priority=100,
        )

    if is_semiconductor_related and "晶圆代工" in sector_text:
        _append_knowledge_query(
            query_specs,
            query="晶圆代工订单改善、产能利用率回升和资本开支扩张同时出现时，为什么还要验证产品结构、ASP和现金流兑现",
            categories=["sectors"],
            rationale="当前股票属于晶圆代工环节，需要把订单改善、稼动率修复和最终盈利兑现区分开。",
            decision_constraint="如果晶圆代工只看到订单、稼动率或扩产线索，但产品结构、ASP、毛利率和现金流兑现没有同步改善，只能写成经营改善在路上，不能直接写成盈利拐点成立。",
            priority=96,
        )

    if is_semiconductor_related and has_advanced_packaging_signal:
        _append_knowledge_query(
            query_specs,
            query="先进封装、封测扩产和AI芯片需求升温同时出现时，为什么还要验证价值量提升、客户结构和估值溢价能否兑现",
            categories=["sectors"],
            rationale="当前半导体线索已出现先进封装或封测相关信息，需要区分技术升级、真实盈利提升和估值提前交易。",
            decision_constraint="如果先进封装逻辑更多停留在技术叙事或扩产预期，但价值量提升、客户导入和盈利兑现没有同步验证，就只能写成技术升级受益待确认，不能直接给高估值溢价。",
            priority=94,
        )

    if is_semiconductor_related and has_equipment_localization_signal:
        _append_knowledge_query(
            query_specs,
            query="半导体设备国产替代加速时，为什么还要验证设备性能、客户导入、验证周期和订单兑现，不能把政策支持直接写成业绩坐实",
            categories=["sectors"],
            rationale="当前半导体线索已出现设备或国产替代相关信息，需要把政策方向、验证周期和订单兑现分开处理。",
            decision_constraint="如果设备国产替代还停留在政策支持、样机验证或主题预期阶段，但稳定量产、客户导入和订单兑现没有形成闭环，就只能写成替代进程推进中，不能直接写成业绩高确定性释放。",
            priority=93,
        )

    if has_cashflow_pressure or has_profit_pressure or has_caution:
        rationale = "当前财务护栏已提示利润、现金流或周转层面的质量压力。"
        if has_cashflow_pressure and has_profit_pressure:
            rationale = "利润与现金流同时承压，优先用知识卡约束过热解释。"
        _append_knowledge_query(
            query_specs,
            query="利润改善但经营现金流、回款和周转没有同步改善时，应该如何判断盈利质量、返利口径变化与现金转换风险",
            categories=["finance_quality"],
            rationale=rationale,
            decision_constraint="如果利润改善缺少现金流和周转验证，只能写成质量存疑或待验证，不能把它上升为经营拐点。",
            priority=90,
        )

    if has_contract_liability_signal:
        _append_knowledge_query(
            query_specs,
            query="收入确认、合同负债、预收增加和现金回款不同步时，为什么不能把订单线索直接写成真实需求坐实",
            categories=["finance_quality"],
            rationale="当前文本证据里已出现合同负债、预收或订单类线索，需要区分订单线索和真实兑现。",
            decision_constraint="如果合同负债或预收上升缺少交付、收入转化和现金兑现验证，只能写成订单线索或待验证，不能直接上调。",
            priority=84,
        )

    if has_delivery_chain_signal or int(layer_counts.get("company_direct") or 0) > 0:
        _append_knowledge_query(
            query_specs,
            query="预收增加、发货确认和现金回款不能同步时，为什么需要做跨季度兑现链验证，不能直接把单季改善写成趋势坐实",
            categories=["finance_quality", "market_rules"],
            rationale="当前文本证据里已出现预收、发货、交付或回款相关线索，需要验证兑现闭环。",
            decision_constraint="如果预收、发货和回款没有在后续季度形成闭环，只能写成兑现链仍待验证，不能直接上调。",
            priority=82,
        )

    if has_receivable_credit_signal or has_cashflow_pressure:
        _append_knowledge_query(
            query_specs,
            query="应收周转变慢、账期拉长、票据占比上升和商业信用传导时，为什么收入增长需要做质量折价",
            categories=["finance_quality"],
            rationale="当前已出现应收、账期、票据或收现相关信号，需要验证是否在用更宽松信用换增长。",
            decision_constraint="如果收入增长依赖更宽松账期、票据结算或商业信用后移，只能写成质量折价项，不能直接写成高质量增长。",
            priority=80,
        )

    if has_return_rebate_signal or has_quarter_end_signal:
        _append_knowledge_query(
            query_specs,
            query="退货率、返利、价保和季末冲量出现时，为什么单季高增长可能在后续被重新打折",
            categories=["market_rules", "finance_quality"],
            rationale="当前文本证据里已出现退货返利、价保或季末冲量线索，需要防止把单季高增误写成趋势确认。",
            decision_constraint="如果高增长伴随退货返利、价保补偿或季末冲量痕迹，只能写成后续兑现仍需打折，不能直接写成趋势成立。",
            priority=76,
        )

    if has_channel_signal or int(layer_counts.get("supply_chain") or 0) > 0:
        _append_knowledge_query(
            query_specs,
            query="渠道补库、终端动销和价格体系不完全同步时，为什么不能把出货增长直接写成高质量景气确认",
            categories=["market_rules", "finance_quality"],
            rationale="当前产业链层已出现渠道、库存或价格相关线索，需要防止把渠道信号误写成终端景气。",
            decision_constraint="如果渠道拿货快于终端动销，或价格体系需要靠价保返利维持，只能写成景气成色待验证。",
            priority=74,
        )

    if not query_specs and analysis_context.get("document_count", 0) > 0:
        _append_knowledge_query(
            query_specs,
            query="当单季报表改善已经出现，但现金兑现、渠道消化和后续验证还不充分时，应该如何做保守判断",
            categories=["finance_quality", "market_rules"],
            rationale="当前已有文本材料，但尚未识别到特别明确的知识约束主题，先给一个总括性保守查询。",
            decision_constraint="若当前事实还缺跨季度兑现或终端验证，就只能保持观察或中性跟踪，不能凭解释上调结论。",
            priority=60,
        )

    if capital_flow_view.get("fund_bias") == "OUTFLOW" and len(query_specs) < 3:
        _append_knowledge_query(
            query_specs,
            query="当资金面偏弱且经营兑现仍需验证时，为什么不能只靠题材和预期维持乐观判断",
            categories=["market_rules", "macro_style"],
            rationale="当前资金偏向转弱，需要补一条防止题材解释盖过兑现质量的约束。",
            decision_constraint="若资金面转弱且兑现链不完整，知识卡只能用于提示风险，不能反向抬高动作建议。",
            priority=56,
        )

    return _select_knowledge_query_specs(query_specs, max_queries=2)


@lru_cache(maxsize=128)
def _search_knowledge_cards_cached(query: str, categories: tuple[str, ...]) -> KnowledgeSearchResponse:
    return search_knowledge_base(
        KnowledgeSearchRequest(
            query=query,
            target="cards",
            top_k=2,
            use_reranker=False,
            categories=list(categories),
            doc_types=["knowledge_card"],
        )
    )


def _build_knowledge_overlay(
    *,
    analysis_context: dict,
    research_context: dict,
    fundamental_view: dict,
    capital_flow_view: dict,
    trigger_plan: dict,
    evidences: list[EvidenceItemOut],
    documents: list[RawDocumentItem],
) -> dict:
    query_specs = _build_knowledge_query_specs(
        analysis_context=analysis_context,
        research_context=research_context,
        fundamental_view=fundamental_view,
        capital_flow_view=capital_flow_view,
        trigger_plan=trigger_plan,
        evidences=evidences,
        documents=documents,
    )
    if not query_specs:
        return {
            "status": "SKIPPED",
            "summary": "当前未生成知识约束查询，仍以结构化事实链为主。",
            "query_specs": [],
            "selected_cards": [],
            "priority_constraints": [],
            "usage_rules": [],
            "errors": [],
        }

    selected_cards: list[dict] = []
    query_results: list[dict] = []
    errors: list[str] = []
    seen_keys: set[tuple[str, str]] = set()

    def _execute_search(spec: dict) -> tuple[dict, KnowledgeSearchResponse]:
        result = _search_knowledge_cards_cached(
            query=spec["query"],
            categories=tuple(str(item) for item in (spec.get("categories") or [])),
        )
        return spec, result

    indexed_query_results: dict[int, dict] = {}
    max_workers = min(4, max(1, len(query_specs)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(_execute_search, spec): index
            for index, spec in enumerate(query_specs)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            spec = query_specs[index]
            try:
                _, result = future.result()
                indexed_query_results[index] = {
                    **spec,
                    "matched_count": result.count,
                    "reranker_status": result.reranker_status,
                    "matched_titles": [item.title for item in result.items],
                }
                for item in result.items:
                    metadata = item.metadata or {}
                    dedupe_key = (
                        str(metadata.get("source_path") or ""),
                        item.title,
                    )
                    if dedupe_key in seen_keys:
                        continue
                    seen_keys.add(dedupe_key)
                    selected_cards.append(
                        {
                            "title": item.title,
                            "category": metadata.get("category"),
                            "source_path": metadata.get("source_path"),
                            "score": item.score,
                            "why_selected": spec["rationale"],
                            "decision_constraint": spec["decision_constraint"],
                            "text_preview": item.text_preview,
                        }
                    )
            except KnowledgeBaseSearchError as exc:
                message = f"知识约束检索失败: {spec['query']} -> {exc}"
                errors.append(message)
                indexed_query_results[index] = {
                    **spec,
                    "matched_count": 0,
                    "reranker_status": "disabled",
                    "matched_titles": [],
                    "error": str(exc),
                }
            except Exception as exc:
                message = f"知识约束检索异常: {spec['query']} -> {exc}"
                errors.append(message)
                indexed_query_results[index] = {
                    **spec,
                    "matched_count": 0,
                    "reranker_status": "disabled",
                    "matched_titles": [],
                    "error": str(exc),
                }

    for index, spec in enumerate(query_specs):
        query_results.append(
            indexed_query_results.get(index)
            or {
                **spec,
                "matched_count": 0,
                "reranker_status": "disabled",
                "matched_titles": [],
            }
        )

    priority_constraints: list[str] = []
    for spec in query_specs:
        constraint = spec["decision_constraint"]
        if constraint not in priority_constraints:
            priority_constraints.append(constraint)

    status = "READY" if selected_cards else ("DEGRADED" if errors else "EMPTY")
    if status == "READY":
        summary = "已根据当前股票的结构化弱点自动补入知识约束，可直接用于限制过热解释。"
    elif status == "DEGRADED":
        summary = "已生成知识约束查询，但当前检索服务不可用，先回退为仅依赖结构化事实。"
    else:
        summary = "已生成知识约束查询，但未命中有效知识卡，本次仍以结构化事实为主。"

    return {
        "status": status,
        "summary": summary,
        "query_specs": query_results,
        "selected_cards": selected_cards,
        "priority_constraints": priority_constraints,
        "usage_rules": [
            "知识约束层只负责限制过热解释，不替代实时事实字段。",
            "若 knowledge_overlay 与实时结构化字段冲突，以实时结构化字段为准。",
            "selected_cards 只能作为中证据，除非已被当前股票的工具字段再次验证。",
        ],
        "errors": errors,
    }


def _timestamp_or_none(value: datetime | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value.timestamp())
    except (OSError, OverflowError, ValueError):
        return None


def _coerce_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _build_news_freshness_summary(
    documents: list[RawDocumentItem],
    evidences: list[EvidenceItemOut],
) -> dict:
    now_ts = datetime.now().timestamp()
    latest_ts: float | None = None
    latest_label: str | None = None
    recent_24h_documents = 0
    recent_72h_documents = 0
    recent_24h_evidence = 0
    recent_72h_evidence = 0

    for item in documents:
        item_ts = _timestamp_or_none(item.publish_time or item.crawl_time)
        if item_ts is None:
            continue
        if latest_ts is None or item_ts > latest_ts:
            latest_ts = item_ts
            latest_label = (item.publish_time or item.crawl_time).isoformat()
        age_seconds = max(0.0, now_ts - item_ts)
        if age_seconds <= 24 * 3600:
            recent_24h_documents += 1
        if age_seconds <= 72 * 3600:
            recent_72h_documents += 1

    for item in evidences:
        item_ts = _timestamp_or_none(item.publish_time or item.effective_time)
        if item_ts is None:
            continue
        age_seconds = max(0.0, now_ts - item_ts)
        if age_seconds <= 24 * 3600:
            recent_24h_evidence += 1
        if age_seconds <= 72 * 3600:
            recent_72h_evidence += 1

    if recent_24h_documents >= 3 or recent_24h_evidence >= 3:
        freshness_tag = "FRESH"
    elif recent_72h_documents >= 2 or recent_72h_evidence >= 2:
        freshness_tag = "RECENT"
    elif documents or evidences:
        freshness_tag = "STALE"
    else:
        freshness_tag = "EMPTY"

    return {
        "freshness_tag": freshness_tag,
        "freshness_label": _friendly_freshness_label(freshness_tag),
        "freshness_summary": _friendly_freshness_summary(freshness_tag),
        "latest_document_time": latest_label,
        "recent_24h_document_count": recent_24h_documents,
        "recent_72h_document_count": recent_72h_documents,
        "recent_24h_evidence_count": recent_24h_evidence,
        "recent_72h_evidence_count": recent_72h_evidence,
    }


def _build_evidence_scoreboard(
    evidences: list[EvidenceItemOut],
    documents: list[RawDocumentItem],
) -> dict:
    positive_count = sum(1 for item in evidences if item.polarity == "POS")
    negative_count = sum(1 for item in evidences if item.polarity == "NEG")
    neutral_count = sum(1 for item in evidences if item.polarity not in {"POS", "NEG"})
    event_counts = Counter(item.event_type for item in evidences)
    document_source_counts = Counter(item.source_name for item in documents)
    document_type_counts = Counter(item.doc_type for item in documents)

    return {
        "positive_count": positive_count,
        "negative_count": negative_count,
        "neutral_count": neutral_count,
        "top_event_types": [
            {"event_type": event_type, "count": count}
            for event_type, count in event_counts.most_common(5)
        ],
        "top_document_sources": [
            {"source_name": source_name, "count": count}
            for source_name, count in document_source_counts.most_common(5)
        ],
        "document_type_mix": dict(document_type_counts),
    }


def _build_publish_time_bucket(timestamp: datetime | None) -> str:
    item_ts = _timestamp_or_none(timestamp)
    if item_ts is None:
        return "UNKNOWN"
    age_hours = max(0.0, (datetime.now().timestamp() - item_ts) / 3600.0)
    if age_hours <= 24:
        return "WITHIN_24H"
    if age_hours <= 72:
        return "WITHIN_72H"
    if age_hours <= 7 * 24:
        return "WITHIN_7D"
    if age_hours <= 30 * 24:
        return "WITHIN_30D"
    return "OLDER_THAN_30D"


def _normalize_polarity_label(polarity: str | None) -> str:
    normalized = str(polarity or "").upper()
    if normalized == "POS":
        return "BULLISH"
    if normalized == "NEG":
        return "BEARISH"
    return "NEUTRAL"


def _resolve_impact_scope(document: RawDocumentItem | None) -> str:
    if document is None:
        return "GENERAL"
    scope_tag = _document_scope_tag(document)
    market_target_tag = _document_market_target_tag(document)
    if scope_tag == "STOCK_DIRECT" or market_target_tag == "SINGLE_STOCK":
        return "COMPANY_DIRECT"
    if scope_tag == "THEME_RELATED" or market_target_tag == "SECTOR_THEME":
        return "SECTOR_THEME"
    if scope_tag == "MARKET_OVERVIEW" or market_target_tag == "MARKET":
        return "MARKET_STYLE"
    return "GENERAL"


def _resolve_evidence_level(
    evidence: EvidenceItemOut,
    document: RawDocumentItem | None,
) -> str:
    event_tags = _document_event_tags(document) if document is not None else []
    event_type = str(evidence.event_type or "").lower()
    event_subtype = str(evidence.event_subtype or "").lower()
    event_text = f"{event_type} {event_subtype} {evidence.evidence_span or ''}"

    if document is not None:
        doc_type = str(document.doc_type or "").upper()
        source_type = str(document.source_type or "").upper()
        if doc_type == "NOTICE" or source_type == "NOTICE":
            return "L1_HARD_EVIDENCE"
        if any(tag in event_tags for tag in ["earnings", "capital_action", "order_contract", "regulatory_risk"]):
            return "L1_HARD_EVIDENCE"
        if "research_report" in event_tags:
            return "L2_INDUSTRY_EVIDENCE"

    if re.search(r"业绩|合同|订单|回购|增持|减持|分红|立案|处罚|监管|问询|诉讼|仲裁", event_text):
        return "L1_HARD_EVIDENCE"
    if re.search(r"行业|政策|景气|价格|产能|扩产|投产|技术|新品|量产|出口|关税", event_text):
        return "L2_INDUSTRY_EVIDENCE"
    return "L3_SENTIMENT_EVIDENCE"


def _build_impact_reason(
    evidence: EvidenceItemOut,
    document: RawDocumentItem | None,
) -> str:
    span = str(evidence.evidence_span or "").strip()
    if span:
        return span[:120]
    if document is not None and document.title:
        return document.title[:120]
    return f"{evidence.event_type}/{evidence.event_subtype}"


def _build_evidence_manifest(
    evidences: list[EvidenceItemOut],
    documents: list[RawDocumentItem],
    *,
    security_code: str,
    security_name: str,
    profile: dict,
    limit: int = 8,
) -> list[dict]:
    document_by_id = {item.id: item for item in documents}
    ranked_items: list[tuple[EvidenceItemOut, RawDocumentItem | None, dict[str, Any]]] = []
    for evidence in evidences:
        document = document_by_id.get(evidence.doc_id)
        entity_match = _resolve_entity_match(
            security_code=security_code,
            security_name=security_name,
            profile=profile,
            evidence=evidence,
            document=document,
        )
        evidence_role, evidence_role_label = _resolve_evidence_role(
            evidence,
            document,
            str(entity_match.get("status") or ""),
        )
        entity_match["evidence_role"] = evidence_role
        entity_match["evidence_role_label"] = evidence_role_label
        entity_match["is_primary_evidence"] = evidence_role in {"direct_fundamental", "direct_company_event"}
        entity_match["display_summary"] = f"{evidence_role_label}：{entity_match.get('reason')}"
        ranked_items.append((evidence, document, entity_match))
    ranked = sorted(
        ranked_items,
        key=lambda item: (
            _evidence_role_rank(str(item[2].get("evidence_role") or "")),
            _entity_match_rank(str(item[2].get("status") or "")),
            _score_evidence_item(item[0], item[1]),
            _timestamp_or_none(item[0].publish_time or item[0].effective_time) or 0.0,
        ),
        reverse=True,
    )
    manifest: list[dict] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for evidence, document, entity_match in ranked:
        if entity_match.get("status") == "mismatch":
            continue
        topic_signature = _build_topic_signature(document, evidence)
        dedupe_key = (evidence.event_type, evidence.polarity, topic_signature)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        timestamp = evidence.publish_time or evidence.effective_time or (document.publish_time if document is not None else None)
        manifest.append(
            {
                "evidence_uuid": evidence.evidence_uuid,
                "doc_id": evidence.doc_id,
                "publish_time": timestamp.isoformat() if timestamp else None,
                "publish_time_bucket": _build_publish_time_bucket(timestamp),
                "source_type": document.source_type if document is not None else "UNKNOWN",
                "source_name": document.source_name if document is not None else None,
                "source_tier": _document_source_tier(document) if document is not None else "UNKNOWN",
                "evidence_level": _resolve_evidence_level(evidence, document),
                "polarity": _normalize_polarity_label(evidence.polarity),
                "impact_scope": _resolve_impact_scope(document),
                "impact_horizon": evidence.impact_horizon,
                "impact_reason": _build_impact_reason(evidence, document),
                "event_type": evidence.event_type,
                "event_subtype": evidence.event_subtype,
                "document_title": document.title if document is not None else None,
                "url": document.url if document is not None else None,
                "confidence": evidence.confidence,
                "source_weight": evidence.source_weight,
                "impact_strength": evidence.impact_strength,
                "manifest_score": _score_evidence_item(evidence, document),
                "entity_match_status": entity_match.get("status"),
                "entity_match_reason": entity_match.get("reason"),
                "matched_security_codes": entity_match.get("matched_codes") or [],
                "matched_keywords": entity_match.get("matched_keywords") or [],
                "evidence_role": entity_match.get("evidence_role"),
                "evidence_role_label": entity_match.get("evidence_role_label"),
                "entity_display_summary": entity_match.get("display_summary"),
                "is_primary_evidence": bool(entity_match.get("is_primary_evidence")),
            }
        )
        if len(manifest) >= limit:
            break
    return manifest


def _build_evidence_gaps(
    manifest: list[dict],
    news_freshness: dict,
    documents: list[RawDocumentItem],
    evidences: list[EvidenceItemOut],
) -> dict:
    gap_tags: list[str] = []
    suggestions: list[str] = []
    if not documents:
        gap_tags.append("NO_RELATED_DOCUMENTS")
        suggestions.append("当前缺少可展示的相关新闻或公告，回答中必须承认新闻证据不足。")
    if not evidences:
        gap_tags.append("NO_STRUCTURED_EVIDENCE")
        suggestions.append("当前缺少结构化证据抽取结果，不能把零散新闻直接当成结论。")

    freshness_tag = str(news_freshness.get("freshness_tag") or "EMPTY").upper()
    if freshness_tag in {"STALE", "EMPTY"}:
        gap_tags.append("NEWS_NOT_FRESH")
        suggestions.append("当前新闻时效一般或缺失，应明确说明实时性有限。")

    level_counts = Counter(str(item.get("evidence_level") or "UNKNOWN") for item in manifest)
    entity_match_counts = Counter(str(item.get("entity_match_status") or "unknown") for item in manifest)
    evidence_role_counts = Counter(str(item.get("evidence_role") or "unknown") for item in manifest)
    if level_counts.get("L1_HARD_EVIDENCE", 0) == 0:
        gap_tags.append("NO_L1_HARD_EVIDENCE")
        suggestions.append("当前缺少财报、公告、正式合同等硬证据，结论应偏保守。")
    if level_counts.get("L2_INDUSTRY_EVIDENCE", 0) == 0:
        gap_tags.append("NO_L2_INDUSTRY_EVIDENCE")
        suggestions.append("当前缺少行业催化或景气层证据，赛道判断不宜写得过满。")
    if evidence_role_counts.get("direct_fundamental", 0) == 0:
        gap_tags.append("NO_DIRECT_MATCH_EVIDENCE")
        suggestions.append("当前核心证据里缺少直接命中目标股票基本面的条目，应把结论降为条件性判断。")
    if evidence_role_counts.get("sector_proxy", 0) > (
        evidence_role_counts.get("direct_fundamental", 0) + evidence_role_counts.get("direct_company_event", 0)
    ):
        gap_tags.append("SECTOR_PROXY_DOMINANT")
        suggestions.append("当前行业旁证占比偏高，回答中应明确区分‘行业映射’与‘个股兑现’。")
    if evidence_role_counts.get("direct_market_signal", 0) > evidence_role_counts.get("direct_fundamental", 0):
        gap_tags.append("MARKET_SIGNAL_HEAVIER_THAN_FUNDAMENTAL")
        suggestions.append("当前同主体市场信号多于基本面硬证据，不能把价格表现直接当成兑现证明。")

    polarity_counts = Counter(str(item.get("polarity") or "NEUTRAL") for item in manifest)
    if polarity_counts.get("BEARISH", 0) == 0:
        gap_tags.append("NO_EXPLICIT_RISK_EVIDENCE")
        suggestions.append("当前显式风险证据较少，回答中要区分‘未看到风险’与‘风险不存在’。")
    if len(manifest) < 3:
        gap_tags.append("MANIFEST_TOO_THIN")
        suggestions.append("当前可追溯证据条目偏少，不宜包装成高确信度判断。")

    summary = "证据链完整度基本可用。"
    if gap_tags:
        summary = "当前证据链仍有缺口，回答时需要主动披露边界条件和证据不足。"
    display_summary = summary
    if "NO_DIRECT_MATCH_EVIDENCE" in gap_tags:
        display_summary = "当前缺少直接命中目标股票基本面的硬证据，更适合先观察、再等待验证。"
    elif "SECTOR_PROXY_DOMINANT" in gap_tags:
        display_summary = "当前行业旁证多于个股直接证据，结论更适合写成赛道映射而非个股兑现。"
    elif "MARKET_SIGNAL_HEAVIER_THAN_FUNDAMENTAL" in gap_tags:
        display_summary = "当前更多是价格与交易层面的支持，基本面兑现证据仍偏弱。"

    return {
        "has_gaps": bool(gap_tags),
        "gap_tags": gap_tags,
        "summary": summary,
        "freshness_tag": freshness_tag,
        "freshness_label": news_freshness.get("freshness_label"),
        "freshness_summary": news_freshness.get("freshness_summary"),
        "manifest_count": len(manifest),
        "level_counts": dict(level_counts),
        "entity_match_counts": dict(entity_match_counts),
        "evidence_role_counts": dict(evidence_role_counts),
        "polarity_counts": dict(polarity_counts),
        "display_summary": display_summary,
        "disclosure_suggestions": suggestions[:5],
    }


def _score_document_authority(document: RawDocumentItem | None) -> float:
    if document is None:
        return 0.45
    source_name = (document.source_name or "").strip()
    source_type = (document.source_type or "").upper()
    doc_type = (document.doc_type or "").upper()
    if source_type == "NOTICE" or "公告" in source_name:
        return 0.95
    if doc_type == "RESEARCH_REPORT" or "研报" in source_name or "证券" in source_name:
        return 0.78
    if "东方财富" in source_name:
        return 0.64
    if "新浪" in source_name:
        return 0.60
    return 0.52


def _document_priority_tag(score: float) -> str:
    if score >= 0.82:
        return "HIGH"
    if score >= 0.62:
        return "MID"
    return "LOW"


def _document_event_tags(document: RawDocumentItem) -> list[str]:
    meta_json = document.meta_json or {}
    value = meta_json.get("event_tags")
    if isinstance(value, list):
        return [str(item) for item in value[:5]]
    full_text = f"{document.title}\n{document.clean_content or ''}"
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
    if str(document.doc_type or "").upper() == "NOTICE" or str(document.source_type or "").upper() == "NOTICE":
        tags.append("notice")
    if str(document.doc_type or "").upper() == "RESEARCH_REPORT":
        tags.append("research_report")
    return list(dict.fromkeys(tags))[:5]


def _document_scope_tag(document: RawDocumentItem) -> str:
    meta_json = document.meta_json or {}
    if meta_json.get("scope_tag"):
        return str(meta_json.get("scope_tag"))
    if meta_json.get("security_codes"):
        return "STOCK_DIRECT"
    if meta_json.get("theme_security_codes"):
        return "THEME_RELATED"
    if meta_json.get("market_overview"):
        return "MARKET_OVERVIEW"
    return "GENERAL"


def _document_source_tier(document: RawDocumentItem) -> str:
    meta_json = document.meta_json or {}
    value = str(meta_json.get("source_tier") or "").strip()
    if value:
        return value
    source_name = str(document.source_name or "")
    doc_type = str(document.doc_type or "").upper()
    source_type = str(document.source_type or "").upper()
    if source_type == "NOTICE" or doc_type == "NOTICE" or "公告" in source_name:
        return "AUTHORITATIVE"
    if doc_type == "RESEARCH_REPORT" or "研报" in source_name or "证券" in source_name:
        return "PROFESSIONAL"
    if "东方财富" in source_name or "新浪" in source_name:
        return "MAINSTREAM_FINANCE"
    return "GENERAL_MEDIA"


def _document_region_tag(document: RawDocumentItem) -> str:
    meta_json = document.meta_json or {}
    value = str(meta_json.get("region_tag") or "").strip()
    if value:
        return value
    full_text = f"{document.title}\n{document.clean_content or ''}\n{document.source_name or ''}"
    if re.search(r"美股|纳指|标普|道指|英伟达|苹果|特斯拉|微软|fomc|fed", full_text, re.IGNORECASE):
        return "US"
    if re.search(r"港股|恒生|离岸人民币|香港", full_text, re.IGNORECASE):
        return "HK"
    if re.search(r"欧盟|欧洲|德国|法国|英国|日经|日本|东南亚|中东|全球", full_text, re.IGNORECASE):
        return "GLOBAL"
    return "CN"


def _document_market_target_tag(document: RawDocumentItem) -> str:
    meta_json = document.meta_json or {}
    value = str(meta_json.get("market_target_tag") or "").strip()
    if value:
        return value
    if meta_json.get("security_codes"):
        return "SINGLE_STOCK"
    if meta_json.get("market_overview"):
        return "MARKET"
    full_text = f"{document.title}\n{document.clean_content or ''}"
    if re.search(r"半导体|算力|机器人|光伏|储能|新能源|军工|创新药|消费电子|银行|券商|地产|有色", full_text):
        return "SECTOR_THEME"
    if re.search(r"指数|大盘|沪深|上证|创业板|北证|市场风格", full_text):
        return "MARKET"
    return "GENERAL"


def _meta_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "").strip()
    return [text] if text else []


def _resolve_entity_match(
    *,
    security_code: str,
    security_name: str,
    profile: dict,
    evidence: EvidenceItemOut,
    document: RawDocumentItem | None,
) -> dict[str, Any]:
    if document is None:
        return {
            "status": "undetermined",
            "reason": "当前证据缺少关联文档，无法完成主体校验。",
            "matched_codes": [],
            "matched_keywords": [],
            "is_primary_evidence": False,
        }

    meta_json = document.meta_json or {}
    direct_codes = set(_meta_string_list(meta_json.get("security_codes")))
    theme_codes = set(_meta_string_list(meta_json.get("theme_security_codes")))
    text = "\n".join(
        [
            str(document.title or ""),
            str(document.clean_content or ""),
            str(evidence.evidence_span or ""),
            str(evidence.event_type or ""),
            str(evidence.event_subtype or ""),
        ]
    )
    peer_names = [
        str(item.get("security_name") or "").strip()
        for item in (profile.get("peers") or [])
        if str(item.get("security_name") or "").strip()
    ]
    sector_keywords = [
        str(keyword).strip()
        for keyword in [profile.get("sector"), *(profile.get("themes") or [])]
        if str(keyword or "").strip()
    ]

    if security_code in direct_codes:
        return {
            "status": "direct_match",
            "reason": "文档已通过 security_codes 直接绑定到目标股票。",
            "matched_codes": [security_code],
            "matched_keywords": [security_name or security_code],
            "is_primary_evidence": True,
        }
    if security_name and security_name in text:
        return {
            "status": "direct_match",
            "reason": "文档标题或正文直接提到了目标股票名称。",
            "matched_codes": list(direct_codes)[:3],
            "matched_keywords": [security_name],
            "is_primary_evidence": True,
        }
    if security_code and security_code in text:
        return {
            "status": "direct_match",
            "reason": "文档标题或正文直接提到了目标股票代码。",
            "matched_codes": [security_code],
            "matched_keywords": [security_code],
            "is_primary_evidence": True,
        }
    if security_code in theme_codes:
        return {
            "status": "sector_proxy",
            "reason": "文档未直接绑定目标股票，但通过 theme_security_codes 与目标股票所在题材相关。",
            "matched_codes": list(theme_codes)[:3],
            "matched_keywords": [],
            "is_primary_evidence": False,
        }

    peer_hits = [name for name in peer_names if name and name in text][:3]
    if peer_hits:
        return {
            "status": "sector_proxy",
            "reason": "文档主要提到同行或可比公司，只能作为行业旁证。",
            "matched_codes": list(direct_codes)[:3],
            "matched_keywords": peer_hits,
            "is_primary_evidence": False,
        }

    sector_hits = [keyword for keyword in sector_keywords if keyword and keyword in text][:3]
    if sector_hits:
        return {
            "status": "sector_proxy",
            "reason": "文档主要命中行业/赛道关键词，更适合作为行业旁证而非个股直接证据。",
            "matched_codes": list(theme_codes)[:3],
            "matched_keywords": sector_hits,
            "is_primary_evidence": False,
        }

    if direct_codes:
        return {
            "status": "mismatch",
            "reason": "文档已直接绑定到其他股票，不应作为当前标的核心证据。",
            "matched_codes": list(direct_codes)[:3],
            "matched_keywords": [],
            "is_primary_evidence": False,
        }

    scope_tag = _document_scope_tag(document)
    market_target_tag = _document_market_target_tag(document)
    if scope_tag in {"THEME_RELATED", "MARKET_OVERVIEW"} or market_target_tag in {"SECTOR_THEME", "MARKET"}:
        return {
            "status": "sector_proxy",
            "reason": "文档属于板块/市场层材料，可作为背景支持，但不是个股直接证据。",
            "matched_codes": [],
            "matched_keywords": [],
            "is_primary_evidence": False,
        }

    return {
        "status": "undetermined",
        "reason": "文档没有明确主体命中，当前只能保守地视为未完全确认的证据。",
        "matched_codes": [],
        "matched_keywords": [],
        "is_primary_evidence": False,
    }


def _entity_match_rank(status: str) -> int:
    return {
        "direct_match": 3,
        "sector_proxy": 2,
        "undetermined": 1,
        "mismatch": 0,
    }.get(str(status or "").lower(), 0)


def _evidence_role_rank(role: str) -> int:
    return {
        "direct_fundamental": 4,
        "direct_company_event": 3,
        "direct_market_signal": 2,
        "sector_proxy": 1,
        "undetermined": 0,
        "mismatch": -1,
    }.get(str(role or "").lower(), 0)


def _resolve_evidence_role(
    evidence: EvidenceItemOut,
    document: RawDocumentItem | None,
    entity_status: str,
) -> tuple[str, str]:
    if entity_status == "mismatch":
        return "mismatch", "主体不匹配"
    if entity_status == "sector_proxy":
        return "sector_proxy", "行业旁证"
    if entity_status == "undetermined":
        return "undetermined", "主体待确认"

    event_level = _resolve_evidence_level(evidence, document)
    event_text = f"{evidence.event_type} {evidence.event_subtype} {evidence.evidence_span or ''}"
    if event_level == "L1_HARD_EVIDENCE":
        return "direct_fundamental", "个股直接基本面证据"
    if re.search(r"涨幅|收盘|成交|换手|资金|异动|连板|突破|波动|强于同行|弱于同行", event_text):
        return "direct_market_signal", "个股直接市场信号"
    return "direct_company_event", "个股直接公司事件"


def _friendly_freshness_label(freshness_tag: str) -> str:
    return {
        "FRESH": "时效较新",
        "RECENT": "近72小时有增量更新",
        "STALE": "时效偏弱",
        "EMPTY": "暂无有效新闻证据",
    }.get(str(freshness_tag or "").upper(), "时效待确认")


def _friendly_freshness_summary(freshness_tag: str) -> str:
    return {
        "FRESH": "近期新闻与结构化证据更新较充分，可用于辅助当前判断。",
        "RECENT": "近72小时内仍有增量信息，但短线催化判断仍需交叉验证。",
        "STALE": "最新可用证据偏旧，短期催化判断存在滞后，结论应偏保守。",
        "EMPTY": "当前缺少可用新闻证据，本次更依赖量化、财务和历史验证框架。",
    }.get(str(freshness_tag or "").upper(), "新闻时效暂不明确，需要谨慎使用。")


def _now_utc() -> datetime:
    return datetime.utcnow()


def _hours_since(moment: datetime | None) -> float | None:
    if moment is None:
        return None
    try:
        return max(0.0, (_now_utc() - moment.replace(tzinfo=None)).total_seconds() / 3600.0)
    except Exception:
        return None


def _document_matches_security(document: RawDocumentItem, security_code: str) -> bool:
    meta_json = document.meta_json or {}
    security_codes = {str(code).strip() for code in (meta_json.get("security_codes") or []) if str(code).strip()}
    if security_code in security_codes:
        return True
    if document.title and security_code and security_code in document.title:
        return True
    if document.clean_content and security_code and security_code in document.clean_content:
        return True
    return False


def _classify_document_freshness_bucket(document: RawDocumentItem, security_code: str) -> str:
    source_type = str(document.source_type or "").upper()
    doc_type = str(document.doc_type or "").upper()
    if source_type == "NOTICE" or doc_type == "NOTICE":
        return "company_notice"
    if doc_type == "STOCK_NEWS" or _document_matches_security(document, security_code):
        return "direct_stock_news"
    if doc_type == "RESEARCH_REPORT":
        return "research_report"
    return "market_news"


def _summarize_freshness_bucket(
    *,
    name: str,
    documents: list[RawDocumentItem],
    freshness_sla_hours: int,
    require_recent_hits: int = 1,
) -> dict[str, Any]:
    latest_publish_time = max(
        (_coerce_datetime(item.publish_time) for item in documents if _coerce_datetime(item.publish_time) is not None),
        default=None,
    )
    recent_24h_count = 0
    recent_72h_count = 0
    for item in documents:
        publish_time = _coerce_datetime(item.publish_time)
        age_hours = _hours_since(publish_time)
        if age_hours is None:
            continue
        if age_hours <= 24:
            recent_24h_count += 1
        if age_hours <= 72:
            recent_72h_count += 1
    latest_age_hours = _hours_since(latest_publish_time)
    if not documents:
        freshness_status = "missing"
    elif latest_age_hours is not None and latest_age_hours <= freshness_sla_hours and recent_24h_count >= require_recent_hits:
        freshness_status = "fresh"
    elif latest_age_hours is not None and latest_age_hours <= freshness_sla_hours * 3 and recent_72h_count >= require_recent_hits:
        freshness_status = "warning"
    else:
        freshness_status = "stale"
    coverage_status = "ok" if len(documents) >= require_recent_hits else "thin"
    return {
        "name": name,
        "document_count": len(documents),
        "recent_24h_count": recent_24h_count,
        "recent_72h_count": recent_72h_count,
        "latest_publish_time": latest_publish_time.isoformat() if latest_publish_time else None,
        "latest_age_hours": round(latest_age_hours, 2) if latest_age_hours is not None else None,
        "freshness_sla_hours": freshness_sla_hours,
        "freshness_status": freshness_status,
        "coverage_status": coverage_status,
    }


def _latest_task_log_snapshot(task_name: str) -> dict[str, Any] | None:
    with SessionLocal() as session:
        latest = session.scalar(
            select(TaskRunLog)
            .where(TaskRunLog.task_name == task_name)
            .order_by(desc(TaskRunLog.created_at), desc(TaskRunLog.id))
            .limit(1)
        )
        latest_success = session.scalar(
            select(TaskRunLog)
            .where(TaskRunLog.task_name == task_name, TaskRunLog.status == "SUCCESS")
            .order_by(desc(TaskRunLog.created_at), desc(TaskRunLog.id))
            .limit(1)
        )
    if latest is None and latest_success is None:
        return None
    selected = latest_success or latest
    ended_at = _coerce_datetime(selected.ended_at or selected.created_at)
    age_hours = _hours_since(ended_at)
    return {
        "task_name": task_name,
        "latest_run_id": latest.run_id if latest is not None else None,
        "latest_status": latest.status if latest is not None else None,
        "latest_started_at": latest.started_at.isoformat() if latest and latest.started_at else None,
        "latest_ended_at": latest.ended_at.isoformat() if latest and latest.ended_at else None,
        "latest_error_message": latest.error_message if latest is not None else None,
        "latest_success_run_id": latest_success.run_id if latest_success is not None else None,
        "latest_success_at": ended_at.isoformat() if ended_at else None,
        "latest_success_age_hours": round(age_hours, 2) if age_hours is not None else None,
    }


def _latest_task_payload(task_name: str, *, success_only: bool = True) -> dict[str, Any] | None:
    with SessionLocal() as session:
        stmt = select(TaskRunLog).where(TaskRunLog.task_name == task_name)
        if success_only:
            stmt = stmt.where(TaskRunLog.status == "SUCCESS")
        task = session.scalar(stmt.order_by(desc(TaskRunLog.created_at), desc(TaskRunLog.id)).limit(1))
    if task is None or not isinstance(task.payload_json, dict):
        return None
    return dict(task.payload_json)


def _recent_task_payload_snapshots(
    task_name: str,
    *,
    success_only: bool = True,
    limit: int = 4,
) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        stmt = select(TaskRunLog).where(TaskRunLog.task_name == task_name)
        if success_only:
            stmt = stmt.where(TaskRunLog.status == "SUCCESS")
        tasks = session.scalars(stmt.order_by(desc(TaskRunLog.created_at), desc(TaskRunLog.id)).limit(limit)).all()

    snapshots: list[dict[str, Any]] = []
    for task in tasks:
        ended_at = _coerce_datetime(task.ended_at or task.created_at)
        age_hours = _hours_since(ended_at)
        snapshots.append(
            {
                "run_id": task.run_id,
                "status": task.status,
                "started_at": task.started_at.isoformat() if task.started_at else None,
                "ended_at": task.ended_at.isoformat() if task.ended_at else None,
                "created_at": task.created_at.isoformat() if task.created_at else None,
                "age_hours": round(age_hours, 2) if age_hours is not None else None,
                "payload_json": dict(task.payload_json) if isinstance(task.payload_json, dict) else {},
            }
        )
    return snapshots


def _extract_news_ingest_summary(payload: dict[str, Any] | None) -> dict[str, Any]:
    summary = {}
    if isinstance(payload, dict):
        nested_summary = payload.get("news_ingest_summary")
        if isinstance(nested_summary, dict):
            summary = nested_summary
        else:
            summary = payload

    return {
        "inserted": int(summary.get("inserted") or 0),
        "linked": int(summary.get("linked") or 0),
        "doc_type_counts": dict(summary.get("doc_type_counts") or {}),
        "collector_counts": dict(summary.get("collector_counts") or {}),
        "source_tier_counts": dict(summary.get("source_tier_counts") or {}),
        "vendor_runtime_status": dict(summary.get("vendor_runtime_status") or {}),
    }


def _summarize_news_ingest_coverage(news_ingest_summary: dict[str, Any]) -> dict[str, Any]:
    inserted = int(news_ingest_summary.get("inserted") or 0)
    linked = int(news_ingest_summary.get("linked") or 0)
    doc_type_counts = dict(news_ingest_summary.get("doc_type_counts") or {})
    collector_counts = dict(news_ingest_summary.get("collector_counts") or {})
    source_tier_counts = dict(news_ingest_summary.get("source_tier_counts") or {})
    vendor_runtime_status = dict(news_ingest_summary.get("vendor_runtime_status") or {})
    choice_status = dict(vendor_runtime_status.get("choice") or {})
    free_chain_status = dict(vendor_runtime_status.get("free_chain") or {})

    coverage_gaps: list[str] = []
    if int(doc_type_counts.get("STOCK_NEWS") or 0) == 0:
        coverage_gaps.append("缺少个股直接新闻")
    if int(doc_type_counts.get("NOTICE") or 0) == 0:
        coverage_gaps.append("缺少公告层")
    if int(doc_type_counts.get("RESEARCH_REPORT") or 0) == 0:
        coverage_gaps.append("缺少研报层")
    if int(source_tier_counts.get("AUTHORITATIVE") or 0) == 0:
        coverage_gaps.append("缺少高权威来源")
    if not collector_counts:
        coverage_gaps.append("暂无采集器贡献记录")
    if choice_status.get("status") == "sdk_unavailable":
        coverage_gaps.append("Choice SDK 未就绪")
    elif str(choice_status.get("status") or "").startswith("error:"):
        coverage_gaps.append("Choice 资讯权限暂不可用")
    if int(free_chain_status.get("cn_bridge_feed_count") or 0) == 0:
        coverage_gaps.append("国内快讯 bridge 未配置")

    coverage_status = "ok"
    if inserted < 8 or len(doc_type_counts) < 2:
        coverage_status = "thin"
    if inserted == 0 or not collector_counts:
        coverage_status = "missing"

    return {
        "inserted": inserted,
        "linked": linked,
        "doc_type_counts": doc_type_counts,
        "collector_counts": collector_counts,
        "source_tier_counts": source_tier_counts,
        "vendor_runtime_status": vendor_runtime_status,
        "choice_status": choice_status,
        "free_chain_status": free_chain_status,
        "coverage_status": coverage_status,
        "coverage_gaps": coverage_gaps,
        "dominant_collectors": [name for name, _ in Counter(collector_counts).most_common(3)],
        "dominant_doc_types": [name for name, _ in Counter(doc_type_counts).most_common(3)],
        "collector_count": len([name for name, count in collector_counts.items() if int(count or 0) > 0]),
        "doc_type_count": len([name for name, count in doc_type_counts.items() if int(count or 0) > 0]),
    }


def _build_news_coverage_trend_pack(*, lookback_runs: int = 4) -> dict[str, Any]:
    recent_tasks = _recent_task_payload_snapshots("refresh_news_pipeline", success_only=True, limit=lookback_runs)
    if not recent_tasks:
        return {
            "status": "UNAVAILABLE",
            "summary": "当前还没有可用于趋势判断的新闻刷新历史。",
            "lookback_runs": 0,
            "recent_runs": [],
            "layer_trends": {},
            "layer_trend_summary": "当前还没有可用于判断各层覆盖趋势的刷新历史。",
            "paid_escalation_tag": "HOLD",
        }

    recent_runs: list[dict[str, Any]] = []
    gap_counter: Counter[str] = Counter()
    coverage_counter: Counter[str] = Counter()
    choice_status_counter: Counter[str] = Counter()
    inserted_values: list[int] = []
    collector_counts: list[int] = []
    doc_type_counts: list[int] = []
    authoritative_run_count = 0
    stock_news_run_count = 0
    notice_run_count = 0
    research_run_count = 0
    choice_permission_blocked_runs = 0

    for task in recent_tasks:
        run_summary = _extract_news_ingest_summary(task.get("payload_json"))
        coverage_snapshot = _summarize_news_ingest_coverage(run_summary)
        coverage_counter[str(coverage_snapshot["coverage_status"])] += 1
        gap_counter.update(str(item) for item in coverage_snapshot["coverage_gaps"] if str(item).strip())

        choice_status = str((coverage_snapshot.get("choice_status") or {}).get("status") or "disabled")
        choice_status_counter[choice_status] += 1
        if choice_status.startswith("error:"):
            choice_permission_blocked_runs += 1

        inserted_values.append(int(coverage_snapshot["inserted"]))
        collector_counts.append(int(coverage_snapshot["collector_count"]))
        doc_type_counts.append(int(coverage_snapshot["doc_type_count"]))
        if int((coverage_snapshot.get("source_tier_counts") or {}).get("AUTHORITATIVE") or 0) > 0:
            authoritative_run_count += 1
        if int((coverage_snapshot.get("doc_type_counts") or {}).get("STOCK_NEWS") or 0) > 0:
            stock_news_run_count += 1
        if int((coverage_snapshot.get("doc_type_counts") or {}).get("NOTICE") or 0) > 0:
            notice_run_count += 1
        if int((coverage_snapshot.get("doc_type_counts") or {}).get("RESEARCH_REPORT") or 0) > 0:
            research_run_count += 1

        recent_runs.append(
            {
                "run_id": task.get("run_id"),
                "ended_at": task.get("ended_at") or task.get("created_at"),
                "age_hours": task.get("age_hours"),
                "inserted": coverage_snapshot["inserted"],
                "linked": coverage_snapshot["linked"],
                "coverage_status": coverage_snapshot["coverage_status"],
                "doc_type_counts": coverage_snapshot["doc_type_counts"],
                "collector_counts": coverage_snapshot["collector_counts"],
                "source_tier_counts": coverage_snapshot["source_tier_counts"],
                "coverage_gaps": coverage_snapshot["coverage_gaps"],
                "choice_status": choice_status,
            }
        )

    consecutive_thin_runs = 0
    for run in recent_runs:
        if str(run.get("coverage_status") or "").lower() in {"thin", "missing"}:
            consecutive_thin_runs += 1
        else:
            break

    latest_run = recent_runs[0]
    latest_inserted = int(latest_run.get("inserted") or 0)
    previous_avg_inserted = (
        round(sum(inserted_values[1:]) / len(inserted_values[1:]), 2) if len(inserted_values) > 1 else None
    )
    inserted_direction = _metric_change_direction(latest_inserted, previous_avg_inserted)
    run_count = len(recent_runs)
    thin_run_count = int(coverage_counter.get("thin", 0) + coverage_counter.get("missing", 0))
    thin_run_ratio = round(thin_run_count / run_count, 4) if run_count else 0.0
    authoritative_run_ratio = round(authoritative_run_count / run_count, 4) if run_count else 0.0
    stock_news_run_ratio = round(stock_news_run_count / run_count, 4) if run_count else 0.0
    notice_run_ratio = round(notice_run_count / run_count, 4) if run_count else 0.0
    research_run_ratio = round(research_run_count / run_count, 4) if run_count else 0.0
    recurring_gap_threshold = max(2, (run_count + 1) // 2)
    recurring_gaps = [
        name for name, count in gap_counter.most_common() if count >= recurring_gap_threshold
    ][:5]

    layer_specs = {
        "direct_stock_news": {
            "label": "个股直接新闻",
            "count_key": "STOCK_NEWS",
            "missing_gap": "缺少个股直接新闻",
            "strong_threshold": 1,
        },
        "company_notice": {
            "label": "公告层",
            "count_key": "NOTICE",
            "missing_gap": "缺少公告层",
            "strong_threshold": 1,
        },
        "research_report": {
            "label": "研报层",
            "count_key": "RESEARCH_REPORT",
            "missing_gap": "缺少研报层",
            "strong_threshold": 1,
        },
        "market_news": {
            "label": "市场快讯层",
            "count_key": "MARKET_NEWS_PROXY",
            "missing_gap": "市场快讯层覆盖偏薄",
            "strong_threshold": 4,
        },
    }
    layer_trends: dict[str, Any] = {}
    layer_summary_parts: list[str] = []
    for layer_key, spec in layer_specs.items():
        counts: list[int] = []
        missing_runs = 0
        thin_runs = 0
        consecutive_weak_runs = 0
        for run in recent_runs:
            doc_type_counts = dict(run.get("doc_type_counts") or {})
            if spec["count_key"] == "MARKET_NEWS_PROXY":
                count_value = int(
                    sum(
                        int(value or 0)
                        for key, value in doc_type_counts.items()
                        if str(key).upper() not in {"STOCK_NEWS", "NOTICE", "RESEARCH_REPORT"}
                    )
                )
            else:
                count_value = int(doc_type_counts.get(spec["count_key"]) or 0)
            counts.append(count_value)
            if count_value == 0:
                missing_runs += 1
            if count_value < int(spec["strong_threshold"]):
                thin_runs += 1

        for count_value in counts:
            if count_value < int(spec["strong_threshold"]):
                consecutive_weak_runs += 1
            else:
                break

        latest_count = counts[0] if counts else 0
        previous_average = round(sum(counts[1:]) / len(counts[1:]), 2) if len(counts) > 1 else None
        direction = _metric_change_direction(latest_count, previous_average)
        weak_ratio = round(thin_runs / run_count, 4) if run_count else 0.0

        if run_count == 1:
            layer_tag = "BASELINE"
        elif consecutive_weak_runs >= 2:
            layer_tag = "PERSISTENT_THIN"
        elif latest_count >= int(spec["strong_threshold"]) and direction == "UP":
            layer_tag = "IMPROVING"
        elif weak_ratio <= 0.25 and latest_count >= int(spec["strong_threshold"]):
            layer_tag = "STABLE"
        else:
            layer_tag = "MIXED"

        if layer_tag == "PERSISTENT_THIN":
            layer_summary_parts.append(f"{spec['label']}连续偏薄")
        elif layer_tag == "IMPROVING":
            layer_summary_parts.append(f"{spec['label']}在修复")

        layer_trends[layer_key] = {
            "label": spec["label"],
            "trend_tag": layer_tag,
            "latest_count": latest_count,
            "previous_average_count": previous_average,
            "count_direction": direction,
            "missing_run_count": missing_runs,
            "thin_run_count": thin_runs,
            "weak_run_ratio": weak_ratio,
            "consecutive_weak_runs": consecutive_weak_runs,
            "strong_threshold": int(spec["strong_threshold"]),
            "summary": (
                f"{spec['label']}最近 {consecutive_weak_runs} 次连续偏薄。"
                if layer_tag == "PERSISTENT_THIN"
                else (
                    f"{spec['label']}最新一次较前几次修复。"
                    if layer_tag == "IMPROVING"
                    else (
                        f"{spec['label']}最近整体稳定。"
                        if layer_tag == "STABLE"
                        else (
                            f"{spec['label']}当前只有基线样本。"
                            if layer_tag == "BASELINE"
                            else f"{spec['label']}最近波动较大。"
                        )
                    )
                )
            ),
        }

    if run_count == 1:
        trend_tag = "BASELINE"
    elif str(latest_run.get("coverage_status") or "") == "ok" and inserted_direction == "UP" and thin_run_count >= 1:
        trend_tag = "IMPROVING"
    elif consecutive_thin_runs >= 2 or (
        str(latest_run.get("coverage_status") or "") in {"thin", "missing"} and inserted_direction == "DOWN"
    ):
        trend_tag = "DETERIORATING"
    elif thin_run_ratio <= 0.25 and str(latest_run.get("coverage_status") or "") == "ok":
        trend_tag = "STABLE_STRONG"
    else:
        trend_tag = "STABLE_MIXED"

    if consecutive_thin_runs >= 3 or (thin_run_ratio >= 0.75 and authoritative_run_ratio == 0.0):
        paid_escalation_tag = "TRIGGER"
    elif consecutive_thin_runs >= 2 or thin_run_ratio >= 0.5:
        paid_escalation_tag = "PREPARE"
    else:
        paid_escalation_tag = "HOLD"

    if trend_tag == "BASELINE":
        summary = f"当前只有 1 次成功新闻刷新记录，最新一次插入 {latest_inserted} 条，暂不足以判断覆盖趋势。"
    elif trend_tag == "IMPROVING":
        summary = (
            f"最新一次新闻刷新较前几次改善，插入 {latest_inserted} 条，覆盖从波动状态转向修复。"
        )
    elif trend_tag == "DETERIORATING":
        summary = (
            f"最近 {consecutive_thin_runs} 次新闻刷新连续偏薄，问题已不只是单次波动，更像结构性覆盖不足。"
        )
    elif trend_tag == "STABLE_STRONG":
        summary = (
            f"最近 {run_count} 次新闻刷新整体稳定，最新一次插入 {latest_inserted} 条，覆盖层基本完整。"
        )
    else:
        summary = (
            f"最近 {run_count} 次新闻刷新波动较大，最新一次覆盖状态为 {latest_run.get('coverage_status')}，仍需继续观察。"
        )
    if recurring_gaps:
        summary = f"{summary} 重复缺口集中在：{'、'.join(recurring_gaps[:3])}。"
    if layer_summary_parts:
        summary = f"{summary} 分层看：{'；'.join(layer_summary_parts[:3])}。"

    recommended_action = "最近几次刷新整体可用，继续沿免费链路补强即可。"
    if paid_escalation_tag == "PREPARE":
        recommended_action = "最近多次刷新开始反复偏薄，建议继续补免费桥接源/RSS，并提前准备低成本付费快讯源。"
    elif paid_escalation_tag == "TRIGGER":
        recommended_action = (
            "最近多次刷新持续偏薄，建议立即补免费桥接源/RSS；若下一个交易时段仍无改善，就触发低成本付费快讯源采购。"
        )
    if choice_permission_blocked_runs >= max(1, run_count - 1):
        recommended_action = (
            "Choice SDK 链路已多次显示权限未开通，当前仍应继续依赖免费链路；一旦供应商开通权限，再优先验证其是否能补足盘中资讯。"
        )

    layer_trend_summary = "当前各层覆盖整体稳定。"
    persistent_layers = [
        item["label"] for item in layer_trends.values() if str(item.get("trend_tag") or "") == "PERSISTENT_THIN"
    ]
    improving_layers = [item["label"] for item in layer_trends.values() if str(item.get("trend_tag") or "") == "IMPROVING"]
    if persistent_layers:
        layer_trend_summary = f"持续偏薄的层级集中在：{'、'.join(persistent_layers[:3])}。"
    elif improving_layers:
        layer_trend_summary = f"近期出现修复的层级包括：{'、'.join(improving_layers[:3])}。"

    return {
        "status": "AVAILABLE",
        "summary": summary,
        "trend_tag": trend_tag,
        "lookback_runs": run_count,
        "recent_runs": recent_runs,
        "latest_run": latest_run,
        "latest_inserted": latest_inserted,
        "average_inserted": round(sum(inserted_values) / run_count, 2),
        "previous_average_inserted": previous_avg_inserted,
        "inserted_direction": inserted_direction,
        "average_collector_count": round(sum(collector_counts) / run_count, 2) if collector_counts else 0.0,
        "average_doc_type_count": round(sum(doc_type_counts) / run_count, 2) if doc_type_counts else 0.0,
        "thin_run_count": thin_run_count,
        "thin_run_ratio": thin_run_ratio,
        "consecutive_thin_runs": consecutive_thin_runs,
        "authoritative_run_ratio": authoritative_run_ratio,
        "stock_news_run_ratio": stock_news_run_ratio,
        "notice_run_ratio": notice_run_ratio,
        "research_report_run_ratio": research_run_ratio,
        "recurring_gaps": recurring_gaps,
        "layer_trends": layer_trends,
        "layer_trend_summary": layer_trend_summary,
        "choice_status_counts": dict(choice_status_counter),
        "choice_permission_blocked_runs": choice_permission_blocked_runs,
        "paid_escalation_tag": paid_escalation_tag,
        "recommended_action": recommended_action,
    }


def _build_news_observability_pack() -> dict[str, Any]:
    refresh_task = _latest_task_log_snapshot("refresh_news_pipeline")
    refresh_payload = _latest_task_payload("refresh_news_pipeline", success_only=True)
    news_ingest_summary = _extract_news_ingest_summary(refresh_payload)
    coverage_snapshot = _summarize_news_ingest_coverage(news_ingest_summary)
    news_coverage_trend_pack = _build_news_coverage_trend_pack()

    inserted = int(coverage_snapshot["inserted"])
    linked = int(coverage_snapshot["linked"])
    doc_type_counts = dict(coverage_snapshot["doc_type_counts"])
    collector_counts = dict(coverage_snapshot["collector_counts"])
    source_tier_counts = dict(coverage_snapshot["source_tier_counts"])
    vendor_runtime_status = dict(coverage_snapshot["vendor_runtime_status"])
    latest_refresh_age_hours = refresh_task.get("latest_success_age_hours") if refresh_task else None
    choice_status = dict(coverage_snapshot["choice_status"])
    free_chain_status = dict(coverage_snapshot["free_chain_status"])

    if latest_refresh_age_hours is None:
        freshness_status = "missing"
    elif latest_refresh_age_hours <= 12:
        freshness_status = "fresh"
    elif latest_refresh_age_hours <= 24:
        freshness_status = "warning"
    else:
        freshness_status = "stale"

    coverage_gaps = list(coverage_snapshot["coverage_gaps"])
    if news_coverage_trend_pack.get("status") == "AVAILABLE":
        for gap in news_coverage_trend_pack.get("recurring_gaps") or []:
            if gap not in coverage_gaps:
                coverage_gaps.append(gap)

    dominant_collectors = list(coverage_snapshot["dominant_collectors"])
    dominant_doc_types = list(coverage_snapshot["dominant_doc_types"])
    coverage_status = str(coverage_snapshot["coverage_status"])

    if freshness_status == "missing":
        summary = "当前还没有成功的新闻刷新记录，无法判断免费新闻链路是否稳定。"
    elif freshness_status == "stale":
        summary = "最近一次新闻刷新已经偏旧，当前观测面板更适合先提示刷新，再判断覆盖质量。"
    elif coverage_status == "missing":
        summary = "最近一次刷新几乎没有产出可用新闻，免费链路当前不可视为稳定可用。"
    elif coverage_status == "thin":
        summary = "最近一次刷新有产出，但类型或来源偏薄，免费链路暂时只够做保守辅助。"
    else:
        summary = "最近一次新闻刷新产出结构基本完整，可用于判断当前免费链路是否够支撑分析。"

    choice_summary = str(choice_status.get("summary") or "").strip()
    if choice_summary:
        summary = f"{summary} {choice_summary}"
    if news_coverage_trend_pack.get("status") == "AVAILABLE":
        summary = f"{summary} {news_coverage_trend_pack.get('summary') or ''}".strip()

    recommended_action = "当前可继续沿免费链路观察。"
    if freshness_status in {"missing", "stale"}:
        recommended_action = "建议先执行 /api/tasks/refresh-news-pipeline，再根据最新摘要判断覆盖是否达标。"
    elif coverage_status in {"missing", "thin"}:
        recommended_action = "建议继续补免费桥接源/RSS；若连续多个交易日仍偏薄，再考虑低成本付费快讯源。"
    if news_coverage_trend_pack.get("paid_escalation_tag") in {"PREPARE", "TRIGGER"}:
        recommended_action = str(news_coverage_trend_pack.get("recommended_action") or recommended_action)
    if choice_status.get("login_error_code") == 10001003:
        recommended_action = (
            "Choice SDK 已安装，但账号未开通资讯 API 权限；建议等待供应商开通试用权限，同时继续沿免费链路刷新与观察。"
        )

    return {
        "status": "AVAILABLE",
        "summary": summary,
        "freshness_status": freshness_status,
        "coverage_status": coverage_status,
        "latest_refresh_task": refresh_task,
        "latest_refresh_age_hours": latest_refresh_age_hours,
        "news_ingest_summary": {
            "inserted": inserted,
            "linked": linked,
            "doc_type_counts": doc_type_counts,
            "collector_counts": collector_counts,
            "source_tier_counts": source_tier_counts,
            "vendor_runtime_status": vendor_runtime_status,
        },
        "dominant_collectors": dominant_collectors,
        "dominant_doc_types": dominant_doc_types,
        "vendor_runtime_status": vendor_runtime_status,
        "coverage_gaps": coverage_gaps,
        "news_coverage_trend_pack": news_coverage_trend_pack,
        "recommended_action": recommended_action,
    }


def _build_data_freshness_pack(
    *,
    security_code: str,
    documents: list[RawDocumentItem],
    evidences: list[EvidenceItemOut],
    news_freshness: dict[str, Any],
    news_coverage_trend_pack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bucket_docs: dict[str, list[RawDocumentItem]] = {
        "company_notice": [],
        "direct_stock_news": [],
        "market_news": [],
        "research_report": [],
    }
    for document in documents:
        bucket_docs[_classify_document_freshness_bucket(document, security_code)].append(document)

    source_statuses = {
        "company_notice": _summarize_freshness_bucket(
            name="公司公告",
            documents=bucket_docs["company_notice"],
            freshness_sla_hours=48,
            require_recent_hits=1,
        ),
        "direct_stock_news": _summarize_freshness_bucket(
            name="个股新闻",
            documents=bucket_docs["direct_stock_news"],
            freshness_sla_hours=24,
            require_recent_hits=1,
        ),
        "market_news": _summarize_freshness_bucket(
            name="市场新闻",
            documents=bucket_docs["market_news"],
            freshness_sla_hours=12,
            require_recent_hits=2,
        ),
        "research_report": _summarize_freshness_bucket(
            name="卖方/研报",
            documents=bucket_docs["research_report"],
            freshness_sla_hours=120,
            require_recent_hits=1,
        ),
    }

    missing_layers = [key for key, item in source_statuses.items() if item["freshness_status"] == "missing"]
    stale_layers = [key for key, item in source_statuses.items() if item["freshness_status"] == "stale"]
    warning_layers = [key for key, item in source_statuses.items() if item["freshness_status"] == "warning"]
    refresh_task = _latest_task_log_snapshot("refresh_news_pipeline")
    latest_refresh_age_hours = refresh_task.get("latest_success_age_hours") if refresh_task else None
    refresh_recommended = bool(
        stale_layers
        or "direct_stock_news" in missing_layers
        or "company_notice" in missing_layers
        or news_freshness.get("freshness_tag") in {"STALE", "EMPTY"}
        or latest_refresh_age_hours is None
        or latest_refresh_age_hours > 24
    )
    recommendation_reasons: list[str] = []
    if "direct_stock_news" in missing_layers:
        recommendation_reasons.append("缺少近24小时个股新闻")
    if "company_notice" in missing_layers:
        recommendation_reasons.append("缺少近48小时公司公告")
    if stale_layers:
        recommendation_reasons.append(f"以下层级已过时：{', '.join(stale_layers)}")
    if latest_refresh_age_hours is None:
        recommendation_reasons.append("尚无成功的新闻刷新记录")
    elif latest_refresh_age_hours > 24:
        recommendation_reasons.append("最近一次新闻刷新距今超过24小时")
    if news_freshness.get("freshness_tag") in {"STALE", "EMPTY"}:
        recommendation_reasons.append("当前总体新闻时效偏弱")

    if not refresh_recommended:
        overall_status = "fresh"
    elif stale_layers or news_freshness.get("freshness_tag") == "EMPTY":
        overall_status = "stale"
    else:
        overall_status = "warning"

    summary = "新闻与公告层整体可用。"
    if overall_status == "warning":
        summary = "当前新闻层存在轻度时效/覆盖短板，正式分析前建议先刷新。"
    elif overall_status == "stale":
        summary = "当前新闻与公司实时信息覆盖不足，先刷新再分析更稳妥。"

    layer_gap_diagnosis = _build_layer_gap_diagnosis(
        source_statuses=source_statuses,
        trend_pack=news_coverage_trend_pack,
        layer_specs=[
            {"layer_key": "direct_stock_news", "trend_key": "direct_stock_news", "label": "个股直接新闻"},
            {"layer_key": "company_notice", "trend_key": "company_notice", "label": "公告层"},
            {"layer_key": "research_report", "trend_key": "research_report", "label": "研报层"},
            {"layer_key": "market_news", "trend_key": "market_news", "label": "市场快讯层"},
        ],
        context_label="单股信息层",
    )

    return {
        "status": "AVAILABLE",
        "overall_status": overall_status,
        "summary": summary,
        "source_statuses": source_statuses,
        "missing_layers": missing_layers,
        "warning_layers": warning_layers,
        "stale_layers": stale_layers,
        "document_count": len(documents),
        "evidence_count": len(evidences),
        "direct_stock_news_count": len(bucket_docs["direct_stock_news"]),
        "company_notice_count": len(bucket_docs["company_notice"]),
        "market_news_count": len(bucket_docs["market_news"]),
        "research_report_count": len(bucket_docs["research_report"]),
        "latest_refresh_task": refresh_task,
        "refresh_recommended": refresh_recommended,
        "layer_gap_diagnosis": layer_gap_diagnosis,
        "refresh_recommended_reason": "；".join(recommendation_reasons) if recommendation_reasons else "当前无需强制刷新。",
        "recommended_action": (
            "建议先执行 /api/tasks/refresh-news-pipeline，再重新生成决策包。"
            if refresh_recommended
            else "当前可直接分析，若问的是盘中/盘后即时判断仍建议先刷新。"
        ),
    }


def _classify_market_document_freshness_bucket(document: RawDocumentItem) -> str:
    source_type = str(document.source_type or "").upper()
    doc_type = str(document.doc_type or "").upper()
    if source_type == "NOTICE" or doc_type == "NOTICE":
        return "company_notice"
    if doc_type == "RESEARCH_REPORT":
        return "research_report"
    if _document_scope_tag(document) == "THEME_RELATED" or _document_market_target_tag(document) == "SECTOR_THEME":
        return "sector_theme_news"
    return "market_news"


def _build_market_data_freshness_pack(
    *,
    documents: list[RawDocumentItem],
    news_coverage_trend_pack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bucket_docs: dict[str, list[RawDocumentItem]] = {
        "market_news": [],
        "sector_theme_news": [],
        "company_notice": [],
        "research_report": [],
    }
    for document in documents:
        bucket_docs[_classify_market_document_freshness_bucket(document)].append(document)

    source_statuses = {
        "market_news": _summarize_freshness_bucket(
            name="市场快讯",
            documents=bucket_docs["market_news"],
            freshness_sla_hours=12,
            require_recent_hits=2,
        ),
        "sector_theme_news": _summarize_freshness_bucket(
            name="赛道主题新闻",
            documents=bucket_docs["sector_theme_news"],
            freshness_sla_hours=18,
            require_recent_hits=2,
        ),
        "company_notice": _summarize_freshness_bucket(
            name="重要公告",
            documents=bucket_docs["company_notice"],
            freshness_sla_hours=24,
            require_recent_hits=1,
        ),
        "research_report": _summarize_freshness_bucket(
            name="卖方/研报",
            documents=bucket_docs["research_report"],
            freshness_sla_hours=120,
            require_recent_hits=1,
        ),
    }

    missing_layers = [key for key, item in source_statuses.items() if item["freshness_status"] == "missing"]
    stale_layers = [key for key, item in source_statuses.items() if item["freshness_status"] == "stale"]
    warning_layers = [key for key, item in source_statuses.items() if item["freshness_status"] == "warning"]
    refresh_task = _latest_task_log_snapshot("refresh_news_pipeline")
    latest_refresh_age_hours = refresh_task.get("latest_success_age_hours") if refresh_task else None

    market_news_status = source_statuses["market_news"]["freshness_status"]
    sector_news_status = source_statuses["sector_theme_news"]["freshness_status"]
    refresh_recommended = bool(
        market_news_status in {"missing", "stale"}
        or sector_news_status == "stale"
        or latest_refresh_age_hours is None
        or latest_refresh_age_hours > 12
    )

    recommendation_reasons: list[str] = []
    if market_news_status == "missing":
        recommendation_reasons.append("缺少近12小时市场快讯")
    elif market_news_status == "stale":
        recommendation_reasons.append("市场快讯已偏旧")
    if sector_news_status == "stale":
        recommendation_reasons.append("赛道主题新闻更新滞后")
    if latest_refresh_age_hours is None:
        recommendation_reasons.append("尚无成功的新闻刷新记录")
    elif latest_refresh_age_hours > 12:
        recommendation_reasons.append("最近一次新闻刷新距今超过12小时")

    if not refresh_recommended:
        overall_status = "fresh"
    elif market_news_status in {"missing", "stale"}:
        overall_status = "stale"
    else:
        overall_status = "warning"

    summary = "市场级新闻覆盖可支撑当前总览。"
    if overall_status == "warning":
        summary = "市场快讯基本可用，但赛道主题层更新不够充分，正式总览前建议先刷新。"
    elif overall_status == "stale":
        summary = "市场快讯覆盖不足或已偏旧，先刷新新闻管道再看市场总览更稳妥。"

    layer_gap_diagnosis = _build_layer_gap_diagnosis(
        source_statuses=source_statuses,
        trend_pack=news_coverage_trend_pack,
        layer_specs=[
            {"layer_key": "market_news", "trend_key": "market_news", "label": "市场快讯层"},
            {"layer_key": "sector_theme_news", "trend_key": "market_news", "label": "赛道主题层"},
            {"layer_key": "company_notice", "trend_key": "company_notice", "label": "公告层"},
            {"layer_key": "research_report", "trend_key": "research_report", "label": "研报层"},
        ],
        context_label="市场信息层",
    )

    return {
        "status": "AVAILABLE",
        "overall_status": overall_status,
        "summary": summary,
        "source_statuses": source_statuses,
        "missing_layers": missing_layers,
        "warning_layers": warning_layers,
        "stale_layers": stale_layers,
        "document_count": len(documents),
        "market_news_count": len(bucket_docs["market_news"]),
        "sector_theme_news_count": len(bucket_docs["sector_theme_news"]),
        "company_notice_count": len(bucket_docs["company_notice"]),
        "research_report_count": len(bucket_docs["research_report"]),
        "latest_refresh_task": refresh_task,
        "refresh_recommended": refresh_recommended,
        "layer_gap_diagnosis": layer_gap_diagnosis,
        "refresh_recommended_reason": "；".join(recommendation_reasons) if recommendation_reasons else "当前无需强制刷新。",
        "recommended_action": (
            "建议先执行 /api/tasks/refresh-news-pipeline，再重新生成市场总览。"
            if refresh_recommended
            else "当前可直接做市场扫描；若需要盘中快讯判断，仍建议先刷新。"
        ),
    }


def _build_layer_gap_diagnosis(
    *,
    source_statuses: dict[str, Any],
    trend_pack: dict[str, Any] | None,
    layer_specs: list[dict[str, str]],
    context_label: str,
) -> dict[str, Any]:
    if not source_statuses:
        return {
            "status": "UNAVAILABLE",
            "summary": f"当前还缺少 {context_label} 的层级覆盖诊断。",
            "dominant_gap_layers": [],
            "layers": [],
        }

    trend_layers = dict((trend_pack or {}).get("layer_trends") or {})
    diagnosed_layers: list[dict[str, Any]] = []
    dominant_gap_layers: list[str] = []

    for spec in layer_specs:
        layer_key = str(spec.get("layer_key") or "").strip()
        if not layer_key:
            continue
        status_item = dict(source_statuses.get(layer_key) or {})
        trend_item = dict(trend_layers.get(str(spec.get("trend_key") or layer_key)) or {})
        freshness_status = str(status_item.get("freshness_status") or "missing").lower()
        coverage_status = str(status_item.get("coverage_status") or "thin").lower()
        trend_tag = str(trend_item.get("trend_tag") or "UNKNOWN").upper()

        if freshness_status in {"missing", "stale"} or trend_tag == "PERSISTENT_THIN":
            diagnosis_tag = "CRITICAL_GAP"
        elif freshness_status == "warning" or trend_tag in {"MIXED", "BASELINE"}:
            diagnosis_tag = "WATCH_GAP"
        else:
            diagnosis_tag = "HEALTHY"

        if diagnosis_tag != "HEALTHY":
            dominant_gap_layers.append(str(spec.get("label") or layer_key))

        summary = f"{spec.get('label') or layer_key}当前可用。"
        if diagnosis_tag == "CRITICAL_GAP":
            if trend_tag == "PERSISTENT_THIN":
                summary = f"{spec.get('label') or layer_key}不只偏旧/缺失，最近还在持续偏薄。"
            else:
                summary = f"{spec.get('label') or layer_key}当前偏旧或缺失。"
        elif diagnosis_tag == "WATCH_GAP":
            if freshness_status == "warning":
                summary = f"{spec.get('label') or layer_key}时效一般，需要继续观察。"
            elif trend_tag == "MIXED":
                summary = f"{spec.get('label') or layer_key}最近波动较大，覆盖稳定性一般。"
            else:
                summary = f"{spec.get('label') or layer_key}当前样本仍少，暂时只能保守使用。"

        diagnosed_layers.append(
            {
                "layer_key": layer_key,
                "label": str(spec.get("label") or layer_key),
                "freshness_status": freshness_status,
                "coverage_status": coverage_status,
                "trend_tag": trend_tag,
                "diagnosis_tag": diagnosis_tag,
                "latest_age_hours": status_item.get("latest_age_hours"),
                "recent_24h_count": status_item.get("recent_24h_count"),
                "recent_72h_count": status_item.get("recent_72h_count"),
                "latest_count": trend_item.get("latest_count"),
                "consecutive_weak_runs": trend_item.get("consecutive_weak_runs"),
                "summary": summary,
            }
        )

    critical_layers = [item["label"] for item in diagnosed_layers if item["diagnosis_tag"] == "CRITICAL_GAP"]
    watch_layers = [item["label"] for item in diagnosed_layers if item["diagnosis_tag"] == "WATCH_GAP"]

    overall_tag = "HEALTHY"
    if critical_layers:
        overall_tag = "CRITICAL_GAP"
    elif watch_layers:
        overall_tag = "WATCH_GAP"

    summary = f"{context_label}各层覆盖整体可用。"
    if critical_layers:
        summary = f"{context_label}的主要缺口集中在：{'、'.join(critical_layers[:3])}。"
    elif watch_layers:
        summary = f"{context_label}当前需重点观察的层级包括：{'、'.join(watch_layers[:3])}。"

    return {
        "status": "AVAILABLE",
        "overall_tag": overall_tag,
        "summary": summary,
        "dominant_gap_layers": dominant_gap_layers[:4],
        "layers": diagnosed_layers,
    }


def _document_dedupe_signature(document: RawDocumentItem) -> str | None:
    meta_json = document.meta_json or {}
    value = str(meta_json.get("dedupe_signature") or "").strip()
    if value:
        return value
    title_key = re.sub(r"[\s，。；：、！？,.!?/\\()（）\\[\\]【】《》“”\"'‘’-_]+", "", (document.title or "").lower())
    content_key = re.sub(
        r"[\s，。；：、！？,.!?/\\()（）\\[\\]【】《》“”\"'‘’-_]+",
        "",
        (document.clean_content or "").lower(),
    )
    direct_codes = ",".join(sorted(str(code) for code in (meta_json.get("security_codes") or [])))
    signature = "|".join(
        part
        for part in [_document_scope_tag(document), direct_codes, (document.source_name or "").lower(), title_key[:60], content_key[:40]]
        if part
    )
    return signature or None


def _score_document_priority(document: RawDocumentItem) -> float:
    meta_json = document.meta_json or {}
    cached_score = meta_json.get("priority_score")
    if isinstance(cached_score, (int, float)):
        return float(cached_score)

    full_text = f"{document.title}\n{document.clean_content or ''}"
    score = _score_document_authority(document) * 0.42
    score += _score_recency_multiplier(document.publish_time or document.crawl_time) * 0.28

    doc_type = str(document.doc_type or "").upper()
    source_type = str(document.source_type or "").upper()
    if doc_type == "NOTICE" or source_type == "NOTICE":
        score += 0.18
    elif doc_type == "RESEARCH_REPORT":
        score += 0.11
    elif doc_type == "STOCK_NEWS":
        score += 0.08

    if meta_json.get("security_codes"):
        score += 0.08
    elif meta_json.get("theme_security_codes"):
        score += 0.04

    keyword_rules = [
        (r"业绩预增|业绩预告|预亏|快报|财报", 0.11),
        (r"回购|增持|减持|股权激励|员工持股", 0.08),
        (r"中标|订单|签约|合同", 0.07),
        (r"立案|处罚|监管|问询|诉讼|仲裁", 0.1),
        (r"重组|收购|并购|资产注入", 0.08),
    ]
    for pattern, boost in keyword_rules:
        if re.search(pattern, full_text):
            score += boost

    return round(score, 6)


def _build_document_priority_reasons(document: RawDocumentItem) -> list[str]:
    meta_json = document.meta_json or {}
    cached_reasons = meta_json.get("priority_reasons")
    if isinstance(cached_reasons, list):
        return [str(item) for item in cached_reasons[:4]]

    reasons: list[str] = []
    doc_type = str(document.doc_type or "").upper()
    source_type = str(document.source_type or "").upper()
    if doc_type == "NOTICE" or source_type == "NOTICE":
        reasons.append("公告优先")
    elif doc_type == "RESEARCH_REPORT":
        reasons.append("研报跟踪")
    elif doc_type == "STOCK_NEWS":
        reasons.append("个股直接新闻")
    else:
        reasons.append("市场泛新闻")

    if _score_document_authority(document) >= 0.9:
        reasons.append("高权威来源")
    elif _score_document_authority(document) >= 0.75:
        reasons.append("中高权威来源")

    if _score_recency_multiplier(document.publish_time or document.crawl_time) >= 0.9:
        reasons.append("时效较新")

    if meta_json.get("security_codes"):
        reasons.append("直连股票池")
    return reasons[:4]


def _build_news_priority_digest(documents: list[RawDocumentItem], limit: int = 5) -> list[dict]:
    ranked = sorted(
        documents,
        key=lambda item: (
            _score_document_priority(item),
            _timestamp_or_none(item.publish_time or item.crawl_time) or 0.0,
        ),
        reverse=True,
    )
    return [
        {
            "title": item.title,
            "doc_type": item.doc_type,
            "source_name": item.source_name,
            "publish_time": (item.publish_time or item.crawl_time).isoformat() if (item.publish_time or item.crawl_time) else None,
            "priority_score": _score_document_priority(item),
            "priority_tag": _document_priority_tag(_score_document_priority(item)),
            "priority_reasons": _build_document_priority_reasons(item),
            "event_tags": _document_event_tags(item),
            "scope_tag": _document_scope_tag(item),
            "source_tier": _document_source_tier(item),
            "region_tag": _document_region_tag(item),
            "market_target_tag": _document_market_target_tag(item),
            "dedupe_signature": _document_dedupe_signature(item),
            "url": item.url,
        }
        for item in ranked[:limit]
    ]


def _build_news_intake_digest(documents: list[RawDocumentItem]) -> dict:
    event_counter: Counter[str] = Counter()
    scope_counter: Counter[str] = Counter()
    source_tier_counter: Counter[str] = Counter()
    region_counter: Counter[str] = Counter()
    market_target_counter: Counter[str] = Counter()
    seen_signatures: set[str] = set()
    for item in documents:
        signature = _document_dedupe_signature(item)
        if signature:
            seen_signatures.add(signature)
        scope_counter[_document_scope_tag(item)] += 1
        source_tier_counter[_document_source_tier(item)] += 1
        region_counter[_document_region_tag(item)] += 1
        market_target_counter[_document_market_target_tag(item)] += 1
        for tag in _document_event_tags(item):
            event_counter[tag] += 1
    return {
        "document_count": len(documents),
        "unique_signature_count": len(seen_signatures) or len(documents),
        "scope_counts": dict(scope_counter.most_common(4)),
        "source_tier_counts": dict(source_tier_counter.most_common(4)),
        "region_counts": dict(region_counter.most_common(4)),
        "market_target_counts": dict(market_target_counter.most_common(4)),
        "event_tag_counts": dict(event_counter.most_common(6)),
        "top_event_tags": [tag for tag, _ in event_counter.most_common(4)],
    }


def _score_recency_multiplier(timestamp: datetime | None) -> float:
    item_ts = _timestamp_or_none(timestamp)
    if item_ts is None:
        return 0.55
    age_hours = max(0.0, (datetime.now().timestamp() - item_ts) / 3600.0)
    if age_hours <= 6:
        return 1.0
    if age_hours <= 24:
        return 0.92
    if age_hours <= 72:
        return 0.78
    if age_hours <= 168:
        return 0.62
    return 0.48


def _score_evidence_item(
    evidence: EvidenceItemOut,
    document: RawDocumentItem | None,
) -> float:
    authority = _score_document_authority(document)
    recency = _score_recency_multiplier(evidence.publish_time or evidence.effective_time)
    impact = float(evidence.impact_strength or 0.0)
    confidence = float(evidence.confidence or 0.0)
    source_weight = float(evidence.source_weight or 0.0)
    horizon_bonus = {"SHORT": 0.06, "MID": 0.04, "LONG": 0.02}.get(str(evidence.impact_horizon or "").upper(), 0.0)
    return round((impact * 0.35 + confidence * 0.25 + source_weight * 0.2 + authority * 0.2 + horizon_bonus) * recency, 6)


def _normalize_digest_text(text: str) -> str:
    lowered = (text or "").strip().lower()
    lowered = re.sub(r"\s+", "", lowered)
    lowered = re.sub(r"[^\w\u4e00-\u9fff]", "", lowered)
    return lowered


def _build_topic_signature(document: RawDocumentItem | None, evidence: EvidenceItemOut) -> str:
    title = _normalize_digest_text(document.title if document is not None else "")
    span = _normalize_digest_text(evidence.evidence_span)
    base = title or span
    if not base:
        return "generic"
    if re.search(r"[\u4e00-\u9fff]", base):
        return base[:18]
    return base[:24]


def _dedupe_preserve_order(items: list[str], limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        normalized = _normalize_digest_text(item)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(item)
        if len(result) >= limit:
            break
    return result


KNOWLEDGE_RISK_RULES: dict[str, dict[str, Any]] = {
    "contract_liability_order_quality": {
        "overlay_keywords": ["合同负债", "预收", "订单", "在手订单", "预付款"],
        "event_keywords": ["合同负债", "预收", "订单", "签约", "中标", "预付款"],
        "summary": "订单和合同负债更像需求线索，不应直接等同于需求已经高质量兑现。",
    },
    "channel_stuffing_inventory_receivable": {
        "overlay_keywords": ["渠道", "压货", "库存", "经销", "终端动销", "发货", "应收"],
        "event_keywords": ["渠道", "库存", "压货", "发货", "补库", "经销", "动销", "应收"],
        "summary": "发货和收入增长要区分是否只是渠道压货或库存前移，不能直接视为终端景气确认。",
    },
    "return_rebate_profit_quality": {
        "overlay_keywords": ["退货", "返利", "价保", "返点", "折价"],
        "event_keywords": ["退货", "返利", "价保", "返点", "折价", "让利"],
        "summary": "高增长若伴随退货返利和价保压力，后续利润与收入质量都需要打折。",
    },
    "receivable_credit_looseness": {
        "overlay_keywords": ["应收", "账期", "票据", "信用政策", "商业信用", "回款"],
        "event_keywords": ["应收", "账期", "票据", "信用", "回款", "现金流"],
        "summary": "收入增长若建立在更宽松信用和更慢回款上，质量不能按表面增速理解。",
    },
    "quarter_end_rush_sales": {
        "overlay_keywords": ["季末", "冲量", "突击发货", "节点完成", "验收集中"],
        "event_keywords": ["季末", "冲量", "突击发货", "验收", "单季", "节点完成"],
        "summary": "单季高增长可能只是季末冲量，需跨季度验证，不能直接写成趋势确认。",
    },
    "revenue_recognition_cashflow": {
        "overlay_keywords": ["收入确认", "交付", "验收", "回款", "现金回笼"],
        "event_keywords": ["收入确认", "交付", "验收", "回款", "现金回笼"],
        "summary": "收入确认需要和交付、验收、回款闭环一起验证，不能只看报表顶部改善。",
    },
}


def _infer_active_knowledge_rules(knowledge_overlay: dict) -> list[dict]:
    if str(knowledge_overlay.get("status") or "").upper() != "READY":
        return []
    overlay_texts: list[str] = []
    overlay_texts.extend(str(item) for item in knowledge_overlay.get("priority_constraints") or [])
    for item in knowledge_overlay.get("selected_cards") or []:
        overlay_texts.append(str(item.get("title") or ""))
        overlay_texts.append(str(item.get("source_path") or ""))
        overlay_texts.append(str(item.get("text_preview") or ""))
        overlay_texts.append(str(item.get("decision_constraint") or ""))
    combined = "\n".join(overlay_texts)
    active_rules: list[dict] = []
    for rule_key, rule in KNOWLEDGE_RISK_RULES.items():
        if any(keyword in combined for keyword in rule["overlay_keywords"]):
            active_rules.append({"rule_key": rule_key, **rule})
    return active_rules


def _match_knowledge_risk_rules(text_parts: list[str], active_rules: list[dict]) -> list[dict]:
    combined = "\n".join(part for part in text_parts if part).lower()
    matched: list[dict] = []
    for rule in active_rules:
        matched_keywords = [keyword for keyword in rule["event_keywords"] if keyword.lower() in combined]
        if matched_keywords:
            matched.append(
                {
                    "rule_key": rule["rule_key"],
                    "matched_keywords": matched_keywords[:4],
                    "summary": rule["summary"],
                }
            )
    return matched


def _knowledge_score_adjustment(polarity: str, matched_rule_count: int) -> float:
    if matched_rule_count <= 0:
        return 0.0
    if polarity == "POS":
        return -min(0.18, 0.08 * matched_rule_count)
    if polarity == "NEG":
        return min(0.12, 0.05 * matched_rule_count)
    return 0.0


def _build_news_event_digest(
    evidences: list[EvidenceItemOut],
    documents: list[RawDocumentItem],
    knowledge_overlay: dict,
    limit: int = 5,
) -> list[dict]:
    document_by_id = {item.id: item for item in documents}
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    active_knowledge_rules = _infer_active_knowledge_rules(knowledge_overlay)

    for evidence in evidences:
        document = document_by_id.get(evidence.doc_id)
        topic_signature = _build_topic_signature(document, evidence)
        group_key = (evidence.event_type, evidence.polarity, topic_signature)
        item_score = _score_evidence_item(evidence, document)
        bucket = grouped.setdefault(
            group_key,
            {
                "event_type": evidence.event_type,
                "polarity": evidence.polarity,
                "topic_signature": topic_signature,
                "event_subtypes": set(),
                "source_names": set(),
                "document_titles": [],
                "evidence_spans": [],
                "support_count": 0,
                "score_total": 0.0,
                "latest_time_ts": 0.0,
                "latest_time_label": None,
                "doc_ids": set(),
            },
        )
        bucket["event_subtypes"].add(evidence.event_subtype)
        if document is not None:
            bucket["source_names"].add(document.source_name)
            bucket["doc_ids"].add(document.id)
            if document.title:
                bucket["document_titles"].append(document.title)
        if evidence.evidence_span:
            bucket["evidence_spans"].append(evidence.evidence_span)
        bucket["support_count"] += 1
        bucket["score_total"] += item_score
        item_ts = _timestamp_or_none(evidence.publish_time or evidence.effective_time) or 0.0
        if item_ts >= bucket["latest_time_ts"]:
            bucket["latest_time_ts"] = item_ts
            bucket["latest_time_label"] = (evidence.publish_time or evidence.effective_time).isoformat() if (evidence.publish_time or evidence.effective_time) else None

    digests: list[dict] = []
    for bucket in grouped.values():
        source_diversity = len(bucket["source_names"])
        raw_digest_score = round(float(bucket["score_total"]) + source_diversity * 0.12 + min(bucket["support_count"], 4) * 0.08, 6)
        knowledge_matches = _match_knowledge_risk_rules(
            list(bucket["document_titles"]) + list(bucket["evidence_spans"]) + [bucket["event_type"]],
            active_knowledge_rules,
        )
        knowledge_adjustment = _knowledge_score_adjustment(bucket["polarity"], len(knowledge_matches))
        adjusted_digest_score = round(raw_digest_score + knowledge_adjustment, 6)
        digests.append(
            {
                "event_type": bucket["event_type"],
                "polarity": bucket["polarity"],
                "event_subtypes": sorted(bucket["event_subtypes"]),
                "support_count": bucket["support_count"],
                "source_diversity": source_diversity,
                "latest_time": bucket["latest_time_label"],
                "raw_digest_score": raw_digest_score,
                "knowledge_score_adjustment": knowledge_adjustment,
                "digest_score": adjusted_digest_score,
                "source_names": sorted(bucket["source_names"])[:4],
                "document_titles": _dedupe_preserve_order(bucket["document_titles"], 3),
                "evidence_spans": _dedupe_preserve_order(bucket["evidence_spans"], 3),
                "merged_document_count": len(bucket["doc_ids"]),
                "knowledge_risk_flags": knowledge_matches,
                "knowledge_constraint_summary": [item["summary"] for item in knowledge_matches[:2]],
            }
        )

    digests.sort(
        key=lambda item: (
            float(item["digest_score"]),
            _timestamp_or_none(datetime.fromisoformat(item["latest_time"])) if item.get("latest_time") else 0.0,
        ),
        reverse=True,
    )
    return digests[:limit]


def _build_news_conflict_digest(
    evidences: list[EvidenceItemOut],
    documents: list[RawDocumentItem],
    knowledge_overlay: dict,
    limit: int = 3,
) -> list[dict]:
    document_by_id = {item.id: item for item in documents}
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    active_knowledge_rules = _infer_active_knowledge_rules(knowledge_overlay)

    for evidence in evidences:
        document = document_by_id.get(evidence.doc_id)
        topic_signature = _build_topic_signature(document, evidence)
        group_key = (evidence.event_type, topic_signature)
        bucket = grouped.setdefault(
            group_key,
            {
                "event_type": evidence.event_type,
                "topic_signature": topic_signature,
                "pos_score": 0.0,
                "neg_score": 0.0,
                "pos_authority_max": 0.0,
                "neg_authority_max": 0.0,
                "pos_titles": [],
                "neg_titles": [],
                "pos_sources": set(),
                "neg_sources": set(),
                "latest_time_ts": 0.0,
                "latest_time": None,
            },
        )
        item_score = _score_evidence_item(evidence, document)
        authority = _score_document_authority(document)
        item_ts = _timestamp_or_none(evidence.publish_time or evidence.effective_time) or 0.0
        if item_ts >= bucket["latest_time_ts"]:
            bucket["latest_time_ts"] = item_ts
            bucket["latest_time"] = (evidence.publish_time or evidence.effective_time).isoformat() if (evidence.publish_time or evidence.effective_time) else None
        title = document.title if document is not None else evidence.evidence_span
        source_name = document.source_name if document is not None else ""

        if evidence.polarity == "POS":
            bucket["pos_score"] += item_score
            bucket["pos_authority_max"] = max(float(bucket["pos_authority_max"]), authority)
            if title:
                bucket["pos_titles"].append(title)
            if source_name:
                bucket["pos_sources"].add(source_name)
        elif evidence.polarity == "NEG":
            bucket["neg_score"] += item_score
            bucket["neg_authority_max"] = max(float(bucket["neg_authority_max"]), authority)
            if title:
                bucket["neg_titles"].append(title)
            if source_name:
                bucket["neg_sources"].add(source_name)

    conflicts: list[dict] = []
    for bucket in grouped.values():
        pos_score = float(bucket["pos_score"])
        neg_score = float(bucket["neg_score"])
        if pos_score <= 0 or neg_score <= 0:
            continue

        positive_knowledge_matches = _match_knowledge_risk_rules(
            bucket["pos_titles"] + [bucket["event_type"]],
            active_knowledge_rules,
        )
        negative_knowledge_matches = _match_knowledge_risk_rules(
            bucket["neg_titles"] + [bucket["event_type"]],
            active_knowledge_rules,
        )
        pos_score += _knowledge_score_adjustment("POS", len(positive_knowledge_matches))
        neg_score += _knowledge_score_adjustment("NEG", len(negative_knowledge_matches))

        pos_authority_max = float(bucket["pos_authority_max"])
        neg_authority_max = float(bucket["neg_authority_max"])
        score_gap = abs(pos_score - neg_score)
        authority_gap = abs(pos_authority_max - neg_authority_max)

        if authority_gap >= 0.16 and pos_authority_max > neg_authority_max:
            dominant_polarity = "POS"
            resolution = "authority_override"
            resolution_summary = "正面证据来自更高权威来源，优先压过普通资讯。"
        elif authority_gap >= 0.16 and neg_authority_max > pos_authority_max:
            dominant_polarity = "NEG"
            resolution = "authority_override"
            resolution_summary = "负面证据来自更高权威来源，优先压过普通资讯。"
        elif score_gap >= 0.22:
            dominant_polarity = "POS" if pos_score > neg_score else "NEG"
            resolution = "score_advantage"
            resolution_summary = "多来源和时效加权后，一侧证据更强。"
        else:
            dominant_polarity = "MIXED"
            resolution = "balanced_conflict"
            resolution_summary = "当前正负证据仍在拉扯，只适合保守解释。"

        conflicts.append(
            {
                "event_type": bucket["event_type"],
                "topic_signature": bucket["topic_signature"],
                "dominant_polarity": dominant_polarity,
                "resolution": resolution,
                "resolution_summary": resolution_summary,
                "latest_time": bucket["latest_time"],
                "positive_score": round(pos_score, 6),
                "negative_score": round(neg_score, 6),
                "positive_sources": sorted(bucket["pos_sources"])[:3],
                "negative_sources": sorted(bucket["neg_sources"])[:3],
                "positive_titles": _dedupe_preserve_order(bucket["pos_titles"], 2),
                "negative_titles": _dedupe_preserve_order(bucket["neg_titles"], 2),
                "positive_knowledge_flags": positive_knowledge_matches[:2],
                "negative_knowledge_flags": negative_knowledge_matches[:2],
            }
        )

    conflicts.sort(
        key=lambda item: (
            1 if item["resolution"] == "authority_override" else 0,
            abs(float(item["positive_score"]) - float(item["negative_score"])),
            _timestamp_or_none(datetime.fromisoformat(item["latest_time"])) if item.get("latest_time") else 0.0,
        ),
        reverse=True,
    )
    return conflicts[:limit]


def _pick_top_evidence_items(
    evidences: list[EvidenceItemOut],
    documents: list[RawDocumentItem],
    knowledge_overlay: dict,
    *,
    security_code: str,
    security_name: str,
    profile: dict,
    polarity: str | None,
    limit: int = 3,
) -> list[dict]:
    document_by_id = {item.id: item for item in documents}
    active_knowledge_rules = _infer_active_knowledge_rules(knowledge_overlay)
    ranked_candidates: list[tuple[EvidenceItemOut, RawDocumentItem | None, dict[str, Any]]] = []
    for item in evidences:
        if polarity is not None and item.polarity != polarity:
            continue
        document = document_by_id.get(item.doc_id)
        entity_match = _resolve_entity_match(
            security_code=security_code,
            security_name=security_name,
            profile=profile,
            evidence=item,
            document=document,
        )
        evidence_role, evidence_role_label = _resolve_evidence_role(
            item,
            document,
            str(entity_match.get("status") or ""),
        )
        entity_match["evidence_role"] = evidence_role
        entity_match["evidence_role_label"] = evidence_role_label
        entity_match["is_primary_evidence"] = evidence_role in {"direct_fundamental", "direct_company_event"}
        if entity_match.get("status") == "mismatch":
            continue
        ranked_candidates.append((item, document, entity_match))
    ranked = sorted(
        ranked_candidates,
        key=lambda item: (
            _evidence_role_rank(str(item[2].get("evidence_role") or "")),
            _entity_match_rank(str(item[2].get("status") or "")),
            _score_evidence_item(item[0], item[1]),
            _timestamp_or_none(item[0].publish_time or item[0].effective_time) or 0.0,
        ),
        reverse=True,
    )
    picked: list[dict] = []
    seen_signatures: set[tuple[str, str, str]] = set()
    for item, document, entity_match in ranked:
        signature = (item.event_type, item.polarity, _build_topic_signature(document, item))
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        knowledge_matches = _match_knowledge_risk_rules(
            [document.title if document is not None else "", item.evidence_span, item.event_type],
            active_knowledge_rules,
        )
        picked.append(
            {
                "event_type": item.event_type,
                "event_subtype": item.event_subtype,
                "polarity": item.polarity,
                "impact_horizon": item.impact_horizon,
                "confidence": item.confidence,
                "source_weight": item.source_weight,
                "publish_time": (item.publish_time or item.effective_time).isoformat() if (item.publish_time or item.effective_time) else None,
                "source_name": document.source_name if document is not None else None,
                "document_title": document.title if document is not None else None,
                "evidence_span": item.evidence_span,
                "entity_match_status": entity_match.get("status"),
                "entity_match_reason": entity_match.get("reason"),
                "evidence_role": entity_match.get("evidence_role"),
                "evidence_role_label": entity_match.get("evidence_role_label"),
                "is_primary_evidence": bool(entity_match.get("is_primary_evidence")),
                "knowledge_risk_flags": knowledge_matches[:2],
                "knowledge_constraint_summary": [match["summary"] for match in knowledge_matches[:1]],
            }
        )
        if len(picked) >= limit:
            break
    return picked


def _pick_top_document_items(documents: list[RawDocumentItem], limit: int = 3) -> list[dict]:
    ranked = sorted(
        documents,
        key=lambda item: (
            _score_document_priority(item),
            _timestamp_or_none(item.publish_time or item.crawl_time) or 0.0,
        ),
        reverse=True,
    )
    picked: list[dict] = []
    seen_titles: set[str] = set()
    for item in ranked:
        title_key = _normalize_digest_text(item.title)
        if title_key and title_key in seen_titles:
            continue
        if title_key:
            seen_titles.add(title_key)
        picked.append(
            {
                "title": item.title,
                "doc_type": item.doc_type,
                "source_name": item.source_name,
                "publish_time": (item.publish_time or item.crawl_time).isoformat() if (item.publish_time or item.crawl_time) else None,
                "priority_score": _score_document_priority(item),
                "priority_tag": _document_priority_tag(_score_document_priority(item)),
                "priority_reasons": _build_document_priority_reasons(item),
                "event_tags": _document_event_tags(item),
                "scope_tag": _document_scope_tag(item),
                "source_tier": _document_source_tier(item),
                "region_tag": _document_region_tag(item),
                "market_target_tag": _document_market_target_tag(item),
                "dedupe_signature": _document_dedupe_signature(item),
                "url": item.url,
            }
        )
        if len(picked) >= limit:
            break
    return picked


def _build_knowledge_action_pressure(
    *,
    knowledge_overlay: dict,
    news_event_digest: list[dict],
    news_conflict_digest: list[dict],
    action_label: str,
    downgrade_conditions: list[str],
) -> dict:
    active_rule_count = len(_infer_active_knowledge_rules(knowledge_overlay))
    positive_discounted_events = [
        item
        for item in news_event_digest
        if item.get("polarity") == "POS"
        and (
            float(item.get("knowledge_score_adjustment") or 0.0) < 0
            or bool(item.get("knowledge_risk_flags"))
        )
    ]
    dominant_negative_conflicts = [
        item
        for item in news_conflict_digest
        if item.get("dominant_polarity") == "NEG" and item.get("resolution") in {"authority_override", "score_advantage"}
    ]
    balanced_conflicts = [item for item in news_conflict_digest if item.get("resolution") == "balanced_conflict"]

    if str(knowledge_overlay.get("status") or "").upper() != "READY" or active_rule_count == 0:
        pressure_tag = "LOW"
        action_posture = "沿用量化主结论，但保留常规风险提示。"
        summary = "当前知识层未形成显著经验折价，动作层主要沿用量化与财务主结论。"
    elif (
        active_rule_count >= 3
        or len(positive_discounted_events) >= 2
        or dominant_negative_conflicts
        or (action_label in {"BUY", "ADD"} and balanced_conflicts)
    ):
        pressure_tag = "HIGH"
        action_posture = "偏确认改为偏验证，优先等待兑现和回款，而不是直接强化动作建议。"
        summary = "当前新闻虽可能偏热，但知识层提示其更像需求线索或质量待证，动作层应明显收敛。"
    else:
        pressure_tag = "MID"
        action_posture = "继续跟踪，但需要把利多按经验折价后理解，不宜写成强确认。"
        summary = "当前存在一定经验折价，适合保留观察姿态，不宜只按表面利多推进。"

    if downgrade_conditions and pressure_tag != "LOW":
        summary = "当前同时存在显性降级条件和知识折价信号，动作层应优先防守和验证风险。"
        action_posture = "优先防守和等待验证，不把局部利多写成升级理由。"

    return {
        "pressure_tag": pressure_tag,
        "summary": summary,
        "action_posture": action_posture,
        "discounted_positive_event_count": len(positive_discounted_events),
        "dominant_negative_conflict_count": len(dominant_negative_conflicts),
        "balanced_conflict_count": len(balanced_conflicts),
        "top_discount_reasons": [item["summary"] for item in _infer_active_knowledge_rules(knowledge_overlay)[:3]],
    }


def _build_knowledge_constraint_brief(knowledge_overlay: dict) -> dict:
    status = str(knowledge_overlay.get("status") or "SKIPPED").upper()
    constraints = [str(item) for item in (knowledge_overlay.get("priority_constraints") or []) if str(item).strip()]
    selected_cards = [item for item in (knowledge_overlay.get("selected_cards") or []) if isinstance(item, dict)]

    if status != "READY" or (not constraints and not selected_cards):
        return {
            "status": status,
            "summary": "当前未形成可直接引用的知识约束摘要，仍以实时结构化事实为主。",
            "sector_focus_tags": [],
            "top_constraints": [],
            "required_validation_points": [],
            "quote_lines": [],
            "top_cards": [],
        }

    overlay_texts: list[str] = []
    overlay_texts.extend(constraints)
    for item in selected_cards:
        overlay_texts.append(str(item.get("title") or ""))
        overlay_texts.append(str(item.get("decision_constraint") or ""))
        overlay_texts.append(str(item.get("text_preview") or ""))
    combined = "\n".join(overlay_texts)

    sector_focus_tags: list[str] = []
    focus_tag_rules = [
        ("半导体", ["半导体"]),
        ("晶圆代工", ["晶圆代工"]),
        ("先进封装", ["先进封装", "chiplet", "tsv", "2.5d", "3d", "cowoS"]),
        ("设备国产替代", ["设备国产", "半导体设备", "刻蚀", "薄膜沉积", "设备验证", "导入验证"]),
        ("库存与价格竞争", ["库存", "去化", "asp", "价格竞争", "降价"]),
        ("财务兑现质量", ["现金流", "回款", "盈利质量", "毛利率"]),
    ]
    for label, keywords in focus_tag_rules:
        if any(keyword.lower() in combined.lower() for keyword in keywords):
            sector_focus_tags.append(label)

    validation_rules = [
        ("库存去化", ["库存", "去库", "去化"]),
        ("ASP/价格竞争", ["asp", "价格竞争", "降价", "价格体系"]),
        ("产能利用率", ["稼动率", "产能利用率"]),
        ("客户导入", ["客户导入", "导入", "客户验证"]),
        ("资本开支回报", ["资本开支", "capex", "扩产", "产线"]),
        ("现金流兑现", ["现金流", "回款", "收现"]),
        ("订单兑现", ["订单", "投片", "发货", "交付"]),
        ("设备验证周期", ["验证周期", "样机", "认证", "量产"]),
        ("毛利率/盈利质量", ["毛利率", "盈利质量", "利润率"]),
    ]
    required_validation_points: list[str] = []
    combined_lower = combined.lower()
    for label, keywords in validation_rules:
        if any(keyword.lower() in combined_lower for keyword in keywords):
            required_validation_points.append(label)

    top_constraints = constraints[:3]
    quote_lines = [f"当前不能直接上调，因为{item}" for item in top_constraints]
    top_cards = [
        {
            "title": str(item.get("title") or ""),
            "why_selected": str(item.get("why_selected") or ""),
            "decision_constraint": str(item.get("decision_constraint") or ""),
        }
        for item in selected_cards[:3]
    ]
    summary = "当前知识约束重点落在"
    if sector_focus_tags:
        summary += f"{'、'.join(sector_focus_tags[:3])}"
    else:
        summary += "兑现链与经验折价"
    if required_validation_points:
        summary += f"，后续必须继续验证{'、'.join(required_validation_points[:4])}。"
    else:
        summary += "，当前更适合按验证型结论表达。"

    return {
        "status": status,
        "summary": summary,
        "sector_focus_tags": sector_focus_tags[:4],
        "top_constraints": top_constraints,
        "required_validation_points": required_validation_points[:6],
        "quote_lines": quote_lines,
        "top_cards": top_cards,
    }


def _build_sector_constraint_snapshot(
    *,
    profile: dict,
    knowledge_constraint_brief: dict,
    valuation_pack: dict,
    financial_profile_pack: dict,
    evidences: list[EvidenceItemOut],
    documents: list[RawDocumentItem],
) -> dict:
    sector = str(profile.get("sector") or "未识别赛道")
    themes = [str(item) for item in (profile.get("themes") or []) if str(item).strip()]
    sector_focus_tags = [str(item) for item in (knowledge_constraint_brief.get("sector_focus_tags") or []) if str(item).strip()]
    required_validation_points = [
        str(item) for item in (knowledge_constraint_brief.get("required_validation_points") or []) if str(item).strip()
    ]
    valuation_percentile = valuation_pack.get("historical_percentile") or {}
    valuation_verdict = valuation_pack.get("valuation_verdict") or {}
    financial_weaknesses = [str(item) for item in (financial_profile_pack.get("key_weaknesses") or []) if str(item).strip()]

    sector_position = {
        "sector": sector,
        "theme_tags": themes[:4],
        "focus_tags": sector_focus_tags[:4],
        "summary": f"当前赛道定位为{sector}" + (f"，重点主题包括{'、'.join(themes[:3])}" if themes else "") + "。",
    }

    current_gap_focus = {
        "required_validation_points": required_validation_points[:4],
        "financial_weaknesses": financial_weaknesses[:3],
        "summary": "当前更缺的验证变量是" + (
            "、".join(required_validation_points[:4]) if required_validation_points else "兑现链闭环"
        ) + "。",
    }

    percentile_pairs = [
        ("PE", valuation_percentile.get("pe_percentile")),
        ("PB", valuation_percentile.get("pb_percentile")),
        ("PS", valuation_percentile.get("ps_percentile")),
    ]
    usable_percentiles = [(label, value) for label, value in percentile_pairs if isinstance(value, (int, float))]
    high_valuation = any(float(value) >= 0.7 for _, value in usable_percentiles)
    low_valuation = any(float(value) <= 0.3 for _, value in usable_percentiles)
    if high_valuation:
        valuation_tone = "估值预期已不低"
    elif low_valuation:
        valuation_tone = "估值位置相对克制"
    else:
        valuation_tone = "估值大致处于中性区间"
    valuation_status = {
        "valuation_tone": valuation_tone,
        "valuation_summary": str(valuation_verdict.get("summary") or valuation_pack.get("summary") or ""),
        "high_percentile_metrics": [label for label, value in usable_percentiles if float(value) >= 0.7],
        "summary": valuation_tone + ("，当前更适合结合兑现变量判断是否能支撑估值。" if usable_percentiles else "，但当前估值分位信息仍有限。"),
    }

    evidence_source_text = " ".join(
        [
            *(f"{item.event_type} {item.event_subtype} {item.evidence_span}" for item in evidences[:10]),
            *(f"{item.title} {item.clean_content or ''}" for item in documents[:6]),
        ]
    )

    is_semiconductor = any(keyword in sector for keyword in ["半导体", "晶圆", "封测"]) or any(
        keyword in " ".join(themes) for keyword in ["半导体", "先进封装", "国产替代", "AI芯片"]
    )
    if is_semiconductor:
        if "库存去化" in required_validation_points and "ASP/价格竞争" in required_validation_points:
            cycle_stage_guess = {
                "tag": "EARLY_REPAIR",
                "summary": "当前更像半导体周期早期修复阶段，库存与价格两条线都还在验证。",
            }
        elif "产能利用率" in required_validation_points or "订单兑现" in required_validation_points:
            cycle_stage_guess = {
                "tag": "UTILIZATION_RECOVERY",
                "summary": "当前更像稼动率与订单恢复阶段，但距离盈利全面兑现仍有距离。",
            }
        elif high_valuation and not required_validation_points:
            cycle_stage_guess = {
                "tag": "EXPECTATION_AHEAD",
                "summary": "当前更像预期先行阶段，市场定价可能已快于基本面验证。",
            }
        else:
            cycle_stage_guess = {
                "tag": "VERIFYING",
                "summary": "当前仍处在景气验证阶段，赛道方向与兑现节奏还需继续交叉确认。",
            }

        if "ASP/价格竞争" in required_validation_points or "库存与价格竞争" in sector_focus_tags:
            pricing_pressure_tag = {
                "tag": "PRESSURED",
                "summary": "当前仍需把 ASP 和价格竞争当作核心压力项处理，不能把放量直接写成高质量修复。",
            }
        elif high_valuation:
            pricing_pressure_tag = {
                "tag": "SENSITIVE",
                "summary": "当前价格压力未必已完全显性化，但高预期会放大后续价格与盈利验证的敏感度。",
            }
        else:
            pricing_pressure_tag = {
                "tag": "NEUTRAL",
                "summary": "当前未看到特别强的价格压力标签，但仍需持续跟踪 ASP 与竞争格局。",
            }

        blocking_points = required_validation_points[:4]
        checklist_specs = [
            ("订单兑现", "订单/客户需求"),
            ("产能利用率", "稼动率/产能利用率"),
            ("ASP/价格竞争", "ASP/价格竞争"),
            ("现金流兑现", "现金流/回款"),
            ("资本开支回报", "资本开支回报"),
        ]
        checkpoint_evidence_rules = {
            "订单兑现": {
                "positive": ["订单增长", "订单改善", "订单饱满", "客户导入", "交付加快", "需求回暖", "放量"],
                "risk": ["订单下滑", "订单放缓", "交付延迟", "需求不足", "砍单"],
                "base": ["订单", "交付", "发货", "客户导入", "投片"],
            },
            "产能利用率": {
                "positive": ["稼动率提升", "产能利用率提升", "满产", "开工率提升", "产线爬坡"],
                "risk": ["稼动率不足", "产能利用率偏低", "闲置产能", "扩产过快"],
                "base": ["稼动率", "产能利用率", "产线", "开工率", "满产"],
            },
            "ASP/价格竞争": {
                "positive": ["ASP提升", "价格企稳", "涨价", "议价改善"],
                "risk": ["降价", "价格竞争", "价保", "报价下调", "毛利率承压"],
                "base": ["ASP", "价格", "报价", "降价", "涨价", "价格竞争"],
            },
            "现金流兑现": {
                "positive": ["现金流改善", "回款改善", "收现改善", "经营现金流转正"],
                "risk": ["现金流承压", "回款放缓", "收现不足", "经营现金流转负"],
                "base": ["现金流", "回款", "收现", "经营现金流"],
            },
            "资本开支回报": {
                "positive": ["资本开支回报", "扩产兑现", "设备投产", "产线投产"],
                "risk": ["资本开支高企", "扩产压力", "回报周期长", "capex压力"],
                "base": ["资本开支", "capex", "扩产", "设备采购", "投产", "产线"],
            },
        }

        def checkpoint_evidence_signal(checkpoint: str) -> dict[str, Any]:
            rules = checkpoint_evidence_rules.get(checkpoint) or {"positive": [], "risk": [], "base": []}
            positive_hits = [keyword for keyword in rules["positive"] if keyword and keyword in evidence_source_text]
            risk_hits = [keyword for keyword in rules["risk"] if keyword and keyword in evidence_source_text]
            base_hits = [keyword for keyword in rules["base"] if keyword and keyword in evidence_source_text]
            if positive_hits and risk_hits:
                return {
                    "status": "MIXED_MENTIONED",
                    "polarity_tag": "MIXED",
                    "hits": (risk_hits + positive_hits)[:4],
                    "summary": f"当前证据里对{checkpoint}同时出现正反两类线索，只适合写成待确认。",
                }
            if risk_hits:
                return {
                    "status": "NEGATIVE_MENTIONED",
                    "polarity_tag": "NEG",
                    "hits": risk_hits[:3],
                    "summary": f"当前证据里已出现{checkpoint}的偏负面线索，需要继续谨慎验证。",
                }
            if positive_hits:
                return {
                    "status": "POSITIVE_MENTIONED",
                    "polarity_tag": "POS",
                    "hits": positive_hits[:3],
                    "summary": f"当前证据里已出现{checkpoint}的偏正面线索，但仍需判断是否真正闭环。",
                }
            if base_hits:
                return {
                    "status": "BASE_MENTIONED",
                    "polarity_tag": "UNCERTAIN",
                    "hits": base_hits[:3],
                    "summary": f"当前证据里已出现{checkpoint}相关提法，但方向性仍待确认。",
                }
            return {
                "status": "NO_SIGNAL",
                "polarity_tag": "NONE",
                "hits": [],
                "summary": f"当前证据里还缺少{checkpoint}的直接线索。",
            }

        validation_checklist: list[dict[str, str]] = []
        for point_key, label in checklist_specs:
            evidence_signal = checkpoint_evidence_signal(point_key)
            if point_key in required_validation_points:
                item_status = "PENDING"
                note = f"{label} 仍待进一步验证，当前不能视为已闭环。"
            elif point_key == "现金流兑现" and financial_weaknesses:
                item_status = "WEAK_SIGNAL"
                note = f"{label} 未被知识约束直接点名，但财务弱项仍提示这里不能掉以轻心。"
            elif point_key == "ASP/价格竞争" and pricing_pressure_tag["tag"] in {"PRESSURED", "SENSITIVE"}:
                item_status = "WATCH"
                note = f"{label} 当前仍偏敏感，需要持续跟踪价格压力是否缓解。"
            elif point_key == "资本开支回报" and high_valuation:
                item_status = "WATCH"
                note = f"{label} 在高预期阶段更需要跟踪，避免市场定价快于回报兑现。"
            else:
                item_status = "NOT_BLOCKING"
                note = f"{label} 当前不是最突出的阻塞项，可继续跟踪。"
            validation_checklist.append(
                {
                    "checkpoint": point_key,
                    "label": label,
                    "status": item_status,
                    "note": note,
                    "evidence_status": evidence_signal["status"],
                    "evidence_polarity_tag": evidence_signal["polarity_tag"],
                    "evidence_hits": evidence_signal["hits"],
                    "evidence_summary": evidence_signal["summary"],
                }
            )

        key_blockers = [item["checkpoint"] for item in validation_checklist if item["status"] in {"PENDING", "WEAK_SIGNAL"}]
        evidence_supported_points = [
            item["checkpoint"]
            for item in validation_checklist
            if item["evidence_status"] in {"POSITIVE_MENTIONED", "NEGATIVE_MENTIONED", "MIXED_MENTIONED", "BASE_MENTIONED"}
        ]
        evidence_missing_points = [
            item["checkpoint"] for item in validation_checklist if item["evidence_status"] == "NO_SIGNAL"
        ]
        evidence_positive_points = [
            item["checkpoint"] for item in validation_checklist if item["evidence_status"] == "POSITIVE_MENTIONED"
        ]
        evidence_negative_points = [
            item["checkpoint"] for item in validation_checklist if item["evidence_status"] == "NEGATIVE_MENTIONED"
        ]
        evidence_mixed_points = [
            item["checkpoint"] for item in validation_checklist if item["evidence_status"] == "MIXED_MENTIONED"
        ]
        if len(blocking_points) >= 3 or len(financial_weaknesses) >= 2:
            validation_chain_status = {
                "tag": "INCOMPLETE",
                "missing_links": blocking_points,
                "key_blockers": key_blockers[:4],
                "evidence_supported_points": evidence_supported_points[:4],
                "evidence_missing_points": evidence_missing_points[:4],
                "evidence_positive_points": evidence_positive_points[:4],
                "evidence_negative_points": evidence_negative_points[:4],
                "evidence_mixed_points": evidence_mixed_points[:4],
                "checklist": validation_checklist,
                "summary": "当前验证链仍不完整，库存、价格、订单或现金流中至少有多环未闭合。",
            }
        elif len(blocking_points) >= 1:
            validation_chain_status = {
                "tag": "PARTIAL",
                "missing_links": blocking_points,
                "key_blockers": key_blockers[:4],
                "evidence_supported_points": evidence_supported_points[:4],
                "evidence_missing_points": evidence_missing_points[:4],
                "evidence_positive_points": evidence_positive_points[:4],
                "evidence_negative_points": evidence_negative_points[:4],
                "evidence_mixed_points": evidence_mixed_points[:4],
                "checklist": validation_checklist,
                "summary": "当前验证链已出现部分改善，但仍有关键环节待补齐。",
            }
        else:
            validation_chain_status = {
                "tag": "ADVANCING",
                "missing_links": [],
                "key_blockers": key_blockers[:4],
                "evidence_supported_points": evidence_supported_points[:4],
                "evidence_missing_points": evidence_missing_points[:4],
                "evidence_positive_points": evidence_positive_points[:4],
                "evidence_negative_points": evidence_negative_points[:4],
                "evidence_mixed_points": evidence_mixed_points[:4],
                "checklist": validation_checklist,
                "summary": "当前验证链缺口相对有限，可继续观察是否进入更强确认阶段。",
            }

        recommended_expression = (
            f"当前更适合把{sector}逻辑写成“赛道方向仍在，但短期还需继续验证"
            f"{'、'.join(required_validation_points[:3]) if required_validation_points else '库存、ASP与现金流兑现'}”，"
            "而不是直接写成高景气已经全面坐实。"
        )
    else:
        cycle_stage_guess = None
        pricing_pressure_tag = None
        validation_chain_status = None
        recommended_expression = (
            "当前更适合把赛道逻辑写成“方向存在，但仍需继续验证兑现变量”，"
            "而不是把解释层结论直接写成确认性利多。"
        )

    return {
        "status": knowledge_constraint_brief.get("status") or "SKIPPED",
        "sector_position": sector_position,
        "current_gap_focus": current_gap_focus,
        "valuation_status": valuation_status,
        "cycle_stage_guess": cycle_stage_guess,
        "pricing_pressure_tag": pricing_pressure_tag,
        "validation_chain_status": validation_chain_status,
        "recommended_expression": recommended_expression,
    }


def _prediction_reason_detail(prediction: PredictionRecordOut | None) -> dict[str, Any]:
    if prediction is None:
        return {}
    detail = prediction.action_reason_json or {}
    feature_payload = detail.get("feature_payload") if isinstance(detail.get("feature_payload"), dict) else {}
    return {**feature_payload, **detail}


def _factor_driver(
    *,
    factor_key: str,
    label: str,
    score: float,
    inputs: dict[str, float | None],
    positive_summary: str,
    negative_summary: str,
) -> dict:
    if score >= 0.15:
        polarity = "POSITIVE"
        summary = positive_summary
    elif score <= -0.15:
        polarity = "NEGATIVE"
        summary = negative_summary
    else:
        polarity = "NEUTRAL"
        summary = "当前影响中性，更多作为辅助参考。"
    return {
        "factor_key": factor_key,
        "factor_label": label,
        "driver_score": round(score, 4),
        "polarity": polarity,
        "summary": summary,
        "inputs": inputs,
    }


def _infer_sector_calibration_tag(profile: dict, sample_count: int) -> str:
    sector = str(profile.get("sector") or "")
    if "半导体" in sector or "晶圆" in sector or "封测" in sector:
        prefix = "SEMICONDUCTOR"
    elif any(keyword in sector for keyword in ["消费电子", "光模块", "光通信", "电子"]):
        prefix = "CONSUMER_ELECTRONICS"
    else:
        prefix = "GENERIC"
    if sample_count >= 20:
        suffix = "VALIDATED"
    elif sample_count >= 8:
        suffix = "PARTIAL"
    else:
        suffix = "LOW_SAMPLE"
    return f"{prefix}_{suffix}_V1"


def _build_quant_signal_explain_pack(
    latest_prediction: PredictionRecordOut | None,
    latest_feature: FeatureSnapshotOut | None,
    profile: dict,
) -> dict:
    detail = _prediction_reason_detail(latest_prediction)
    price = latest_feature.price_volume_json if latest_feature is not None else {}
    event = latest_feature.event_json if latest_feature is not None else {}
    regime = latest_feature.market_regime_json if latest_feature is not None else {}

    def pick(name: str, default: float = 0.0) -> float:
        for source in (detail, price or {}, event or {}, regime or {}):
            value = source.get(name) if isinstance(source, dict) else None
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
        return default

    momentum_5 = pick("momentum_5")
    momentum_10 = pick("momentum_10")
    momentum_20 = pick("momentum_20")
    relative_strength_20 = pick("relative_strength_20")
    peer_momentum_20_avg = pick("peer_momentum_20_avg")
    peer_relative_strength_20_avg = pick("peer_relative_strength_20_avg")
    volume_ratio_5_20 = pick("volume_ratio_5_20")
    amount_ratio_5_20 = pick("amount_ratio_5_20")
    liquidity_score = pick("liquidity_score", 0.5)
    net_sentiment_30d = pick("net_sentiment_30d")
    evidence_count_30d = pick("evidence_count_30d")
    peer_positive_ratio_20 = pick("peer_positive_ratio_20")
    cross_layer_support_score_30d = pick("cross_layer_support_score_30d")
    weighted_macro_score_30d = pick("weighted_macro_score_30d")
    weighted_opposing_score_30d = pick("weighted_opposing_score_30d")
    relative_volatility_5 = pick("relative_volatility_5")
    return_volatility_5 = pick("return_volatility_5")
    market_risk = pick("market_risk", 0.5)

    drivers = [
        _factor_driver(
            factor_key="momentum_trend",
            label="动量趋势",
            score=4.0 * momentum_20 + 1.4 * momentum_5 + 0.8 * momentum_10,
            inputs={
                "momentum_5": round(momentum_5, 4),
                "momentum_10": round(momentum_10, 4),
                "momentum_20": round(momentum_20, 4),
            },
            positive_summary="中短期动量仍偏强，是当前偏多判断的核心来源之一。",
            negative_summary="中短期动量走弱，说明量化趋势支撑不足。",
        ),
        _factor_driver(
            factor_key="relative_strength",
            label="相对强弱",
            score=2.0 * relative_strength_20 + 2.2 * peer_momentum_20_avg + 0.6 * peer_relative_strength_20_avg,
            inputs={
                "relative_strength_20": round(relative_strength_20, 4),
                "peer_momentum_20_avg": round(peer_momentum_20_avg, 4),
                "peer_relative_strength_20_avg": round(peer_relative_strength_20_avg, 4),
            },
            positive_summary="相对强弱与同行对比偏强，说明不是单纯个股孤立反弹。",
            negative_summary="相对强弱不占优，容易出现跑输基准或同行的情况。",
        ),
        _factor_driver(
            factor_key="liquidity_volume",
            label="量价与流动性",
            score=1.0 * amount_ratio_5_20 + 0.8 * volume_ratio_5_20 + 0.8 * (liquidity_score - 0.5),
            inputs={
                "amount_ratio_5_20": round(amount_ratio_5_20, 4),
                "volume_ratio_5_20": round(volume_ratio_5_20, 4),
                "liquidity_score": round(liquidity_score, 4),
            },
            positive_summary="量能和流动性较配合，说明当前信号不只是缩量抬估值。",
            negative_summary="量能或流动性不足，量化信号的持续性会打折。",
        ),
        _factor_driver(
            factor_key="event_sentiment",
            label="事件与情绪",
            score=0.05 * net_sentiment_30d + 0.12 * evidence_count_30d + 0.25 * peer_positive_ratio_20 + 0.03 * cross_layer_support_score_30d + 0.03 * weighted_macro_score_30d - 0.04 * weighted_opposing_score_30d,
            inputs={
                "net_sentiment_30d": round(net_sentiment_30d, 4),
                "evidence_count_30d": round(evidence_count_30d, 4),
                "peer_positive_ratio_20": round(peer_positive_ratio_20, 4),
                "cross_layer_support_score_30d": round(cross_layer_support_score_30d, 4),
                "weighted_macro_score_30d": round(weighted_macro_score_30d, 4),
                "weighted_opposing_score_30d": round(weighted_opposing_score_30d, 4),
            },
            positive_summary="事件催化和跨层支持在加分，说明文本与产业链层面对量化信号有辅助支撑。",
            negative_summary="事件催化不足或对立因子偏强，说明量化信号缺少外部确认。",
        ),
        _factor_driver(
            factor_key="volatility_risk",
            label="波动与市场风险",
            score=-(1.8 * relative_volatility_5 + 0.6 * return_volatility_5 + 0.42 * market_risk),
            inputs={
                "relative_volatility_5": round(relative_volatility_5, 4),
                "return_volatility_5": round(return_volatility_5, 4),
                "market_risk": round(market_risk, 4),
            },
            positive_summary="波动和市场风险可控，对当前判断拖累有限。",
            negative_summary="波动率或市场风险偏高，是当前信号被压制的重要来源。",
        ),
    ]

    sorted_drivers = sorted(drivers, key=lambda item: abs(float(item["driver_score"])), reverse=True)
    positive_drivers = [item for item in sorted_drivers if item["polarity"] == "POSITIVE"][:3]
    negative_drivers = [item for item in sorted_drivers if item["polarity"] == "NEGATIVE"][:3]

    if positive_drivers:
        summary = f"当前量化偏多/偏空的首要来源是：{'、'.join(item['factor_label'] for item in positive_drivers[:2])}"
    elif negative_drivers:
        summary = f"当前量化信号偏弱的主要压力来自：{'、'.join(item['factor_label'] for item in negative_drivers[:2])}"
    else:
        summary = "当前量化因子没有形成特别集中的单边驱动，更多是多空因素拉扯。"

    failure_scenarios = [
        "如果短期动量和相对强弱同时转弱，当前偏多信号容易失效。",
        "如果波动率快速上升且市场风险抬升，risk_score 会明显恶化。",
        "如果事件催化无法继续提供新增证据，当前信号更容易回落到中性。",
    ]

    return {
        "status": "AVAILABLE" if latest_prediction is not None else "UNAVAILABLE",
        "summary": summary,
        "factor_groups": sorted_drivers,
        "top_positive_factors": positive_drivers,
        "top_negative_factors": negative_drivers,
        "model_outputs": {
            "ranking_score": latest_prediction.ranking_score if latest_prediction else None,
            "p_up_20": latest_prediction.p_up_20 if latest_prediction else None,
            "risk_score": latest_prediction.risk_score if latest_prediction else None,
            "uncertainty_score": latest_prediction.uncertainty_score if latest_prediction else None,
        },
        "sector_calibration_tag": _infer_sector_calibration_tag(profile, sample_count=0),
        "failure_scenarios": failure_scenarios,
    }


def _build_historical_validation_summary(
    security_code: str,
    profile: dict,
    *,
    prediction_limit: int = 24,
    label_limit: int = 36,
) -> dict:
    matched_rows, _ = _build_prediction_validation_rows(
        security_code=security_code,
        prediction_limit=prediction_limit,
        label_limit=label_limit,
    )
    sample_count = len(matched_rows)
    if sample_count == 0:
        return {
            "status": "UNAVAILABLE",
            "sample_count": 0,
            "summary": "当前缺少可对齐的历史标签样本，暂时无法给出基础历史验证摘要。",
            "sector_calibration_tag": _infer_sector_calibration_tag(profile, sample_count=0),
            "failure_scenarios": [
                "当前历史验证样本不足，不能把概率值理解成已经过充分校准。",
            ],
        }

    hit_count = sum(1 for item in matched_rows if item["predicted_up_20"] == item["realized_y_up_20"])
    bullish_rows = [item for item in matched_rows if item["bullish_action"] == 1]
    bullish_hit_count = sum(1 for item in bullish_rows if item["realized_y_up_20"] == 1)
    avg_predicted = sum(float(item["p_up_20"]) for item in matched_rows) / sample_count
    realized_up_rate = sum(int(item["realized_y_up_20"]) for item in matched_rows) / sample_count
    avg_risk_score = sum(float(item["risk_score"]) for item in matched_rows) / sample_count
    hit_rate = hit_count / sample_count
    bullish_hit_rate = bullish_hit_count / len(bullish_rows) if bullish_rows else None
    calibration_gap = avg_predicted - realized_up_rate

    if sample_count >= 12 and hit_rate >= 0.58:
        validation_tag = "BASIC_VALIDATED"
    elif sample_count >= 8:
        validation_tag = "PARTIAL_VALIDATED"
    else:
        validation_tag = "LOW_SAMPLE"

    failure_scenarios = [
        "当市场风险快速抬升时，历史命中率通常会明显打折。",
        "当事件证据稀薄、只剩量价驱动时，20日概率更容易失真。",
        "样本量仍有限，当前验证摘要只能视为基础参考，不能替代完整回测。",
    ]

    summary = (
        f"近 {sample_count} 个可对齐样本里，20日方向命中率约 {hit_rate:.2%}，"
        f"平均预测概率约 {avg_predicted:.2%}，实际上涨比例约 {realized_up_rate:.2%}。"
    )

    return {
        "status": "AVAILABLE",
        "validation_tag": validation_tag,
        "sample_count": sample_count,
        "window": {
            "latest_predict_date": matched_rows[0]["predict_date"],
            "earliest_predict_date": matched_rows[-1]["predict_date"],
        },
        "metrics": {
            "hit_rate_at_50": round(hit_rate, 4),
            "bullish_action_win_rate": round(bullish_hit_rate, 4) if bullish_hit_rate is not None else None,
            "avg_predicted_p_up_20": round(avg_predicted, 4),
            "realized_up20_rate": round(realized_up_rate, 4),
            "calibration_gap": round(calibration_gap, 4),
            "avg_risk_score": round(avg_risk_score, 4),
        },
        "summary": summary,
        "sector_calibration_tag": _infer_sector_calibration_tag(profile, sample_count=sample_count),
        "failure_scenarios": failure_scenarios,
    }


def _build_prediction_validation_rows(
    *,
    security_code: str,
    prediction_limit: int,
    label_limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    predictions = list_predictions(security_code=security_code, limit=prediction_limit)
    labels = [LabelSnapshotOut.model_validate(row) for row in list_label_snapshots(security_code, limit=label_limit)]
    label_by_date = {item.trade_date: item for item in labels}
    matched_rows: list[dict[str, Any]] = []
    pending_rows: list[dict[str, Any]] = []

    for prediction in predictions:
        label = label_by_date.get(prediction["predict_date"])
        p_up_20 = float(prediction.get("p_up_20") or 0.0)
        p_up_60 = float(prediction.get("p_up_60") or 0.0)
        row = {
            "predict_date": prediction["predict_date"],
            "action_label": str(prediction.get("action_label") or ""),
            "reason_summary": str(prediction.get("reason_summary") or ""),
            "positive_signals": list(prediction.get("positive_signals") or []),
            "negative_signals": list(prediction.get("negative_signals") or []),
            "ranking_score": float(prediction.get("ranking_score") or 0.0),
            "p_up_20": p_up_20,
            "p_up_60": p_up_60,
            "risk_score": float(prediction.get("risk_score") or 0.0),
            "uncertainty_score": float(prediction.get("uncertainty_score") or 0.0),
            "predicted_up_20": 1 if p_up_20 >= 0.5 else 0,
            "bullish_action": 1 if prediction.get("action_label") in {"BUY", "ADD"} else 0,
        }
        if label is None or label.y_up_20 is None:
            pending_rows.append(
                {
                    **row,
                    "status": "PENDING",
                }
            )
            continue

        matched_rows.append(
            {
                **row,
                "realized_y_up_20": int(label.y_up_20),
                "realized_y_up_60": int(label.y_up_60) if label.y_up_60 is not None else None,
                "realized_drawdown_20": int(label.y_drawdown_20) if label.y_drawdown_20 is not None else None,
                "predicted_up_60": 1 if p_up_60 >= 0.5 else 0,
            }
        )
    return matched_rows, pending_rows


def _memory_confidence_proxy(prediction: dict[str, Any]) -> float:
    ranking_score = float(prediction.get("ranking_score") or 0.0)
    risk_score = float(prediction.get("risk_score") or 0.0)
    uncertainty_score = float(prediction.get("uncertainty_score") or 0.0)
    proxy = ranking_score * 0.65 + (1 - risk_score) * 20 + (1 - uncertainty_score) * 15
    return round(max(0.0, min(100.0, proxy)), 1)


def _build_analysis_memory_pack(
    *,
    security_code: str,
    selected_output_mode: str | None,
    latest_prediction: PredictionRecordOut | None,
    confidence_pack: dict[str, Any],
    bull_bear_debate_pack: dict[str, Any],
    industry_logic_pack: dict[str, Any],
    trigger_dashboard_pack: dict[str, Any],
    scenario_analysis_pack: dict[str, Any],
) -> dict[str, Any]:
    recent_prediction_payloads = list_predictions(security_code=security_code, limit=4)
    current_record = {
        "security_code": security_code,
        "predict_date": str(latest_prediction.predict_date) if latest_prediction and latest_prediction.predict_date else None,
        "model_version": latest_prediction.model_version if latest_prediction else None,
        "analysis_time": datetime.now().isoformat(),
        "selected_output_mode": selected_output_mode or "standard",
        "final_action_label": latest_prediction.action_label if latest_prediction else "UNKNOWN",
        "confidence_score": float(confidence_pack.get("conclusion_confidence_score") or 0.0),
        "key_bull_points": list(bull_bear_debate_pack.get("bull_points") or [])[:4],
        "key_bear_points": list(bull_bear_debate_pack.get("bear_points") or [])[:4],
        "required_validation_points": list(industry_logic_pack.get("required_validation_points") or [])[:5],
        "predicted_triggers": list((scenario_analysis_pack.get("bull_case") or {}).get("trigger_conditions") or [])[:4],
        "key_blockers": list(trigger_dashboard_pack.get("key_blockers") or [])[:4],
        "summary": (
            f"当前结论为 {latest_prediction.action_label if latest_prediction else 'UNKNOWN'}，"
            f"核心关注 {'、'.join((industry_logic_pack.get('required_validation_points') or [])[:3]) or '验证链闭环'}。"
        ),
    }
    recent_analysis_memories = [
        {
            "security_code": security_code,
            "predict_date": str(item.get("predict_date")) if item.get("predict_date") is not None else None,
            "model_version": str(item.get("model_version") or ""),
            "analysis_time": str(item.get("predict_date")),
            "selected_output_mode": "standard",
            "final_action_label": str(item.get("action_label") or "UNKNOWN"),
            "confidence_score": _memory_confidence_proxy(item),
            "key_bull_points": list(item.get("positive_signals") or [])[:3],
            "key_bear_points": list(item.get("negative_signals") or [])[:3],
            "required_validation_points": [],
            "predicted_triggers": list(item.get("positive_signals") or [])[:3],
            "summary": str(item.get("explanation_summary") or item.get("reason_summary") or ""),
        }
        for item in recent_prediction_payloads[1:4]
    ]
    memory_summary = "当前可回看最近几次模型判断及其主要多空理由。"
    if recent_analysis_memories:
        memory_summary = (
            f"最近 {len(recent_analysis_memories)} 次历史判断已可回看，可用于比较当前结论与前次判断是否发生变化。"
        )
    return {
        "status": "AVAILABLE" if latest_prediction else "UNAVAILABLE",
        "summary": memory_summary,
        "analysis_memory_record": current_record,
        "recent_analysis_memories": recent_analysis_memories,
        "artifact_records": [],
        "artifact_status": "PENDING",
    }


def _build_prediction_validation_record(
    *,
    security_code: str,
    prediction_limit: int = 12,
    label_limit: int = 24,
) -> dict[str, Any]:
    matched_rows, pending_rows = _build_prediction_validation_rows(
        security_code=security_code,
        prediction_limit=prediction_limit,
        label_limit=label_limit,
    )
    if not matched_rows:
        return {
            "status": "PENDING",
            "summary": "当前还缺少成熟标签样本，预测验证闭环暂时只能显示待验证状态。",
            "validation_history": [],
            "pending_predictions": [
                {
                    "predict_date": str(item.get("predict_date")),
                    "action_label": item.get("action_label"),
                    "p_up_20": round(float(item.get("p_up_20") or 0.0), 4),
                    "status": "PENDING",
                }
                for item in pending_rows[:4]
            ],
            "recent_bias_tag": "UNKNOWN",
        }

    validation_history: list[dict[str, Any]] = []
    bullish_recent_hits = 0
    bullish_recent_total = 0
    for row in matched_rows[:6]:
        hit_points: list[str] = []
        missed_points: list[str] = []
        action_label = str(row.get("action_label") or "")
        realized_y_up_20 = int(row.get("realized_y_up_20") or 0)
        realized_drawdown_20 = row.get("realized_drawdown_20")
        if action_label in {"BUY", "ADD"}:
            if realized_y_up_20 == 1:
                hit_points.append("方向判断命中")
            else:
                missed_points.append("上涨判断落空")
            bullish_recent_total += 1
            bullish_recent_hits += 1 if realized_y_up_20 == 1 else 0
        elif action_label in {"REDUCE", "SELL"}:
            if realized_y_up_20 == 0:
                hit_points.append("防守判断命中")
            else:
                missed_points.append("防守判断落空")
        else:
            if int(row.get("predicted_up_20") or 0) == realized_y_up_20:
                hit_points.append("方向阈值判断命中")
            else:
                missed_points.append("方向阈值判断偏差")

        if float(row.get("risk_score") or 0.0) >= 0.55 and realized_drawdown_20 == 1:
            hit_points.append("风险提示命中")
        elif float(row.get("risk_score") or 0.0) >= 0.55 and realized_drawdown_20 == 0:
            missed_points.append("风险提示偏保守")

        judgement_quality = "GOOD" if len(hit_points) > len(missed_points) else ("MIXED" if hit_points else "WEAK")
        validation_history.append(
            {
                "predict_date": str(row.get("predict_date")),
                "action_label": action_label,
                "horizon_1m": {
                    "predicted_up": int(row.get("predicted_up_20") or 0),
                    "realized_up": realized_y_up_20,
                    "status": "HIT" if int(row.get("predicted_up_20") or 0) == realized_y_up_20 else "MISS",
                },
                "horizon_3m": {
                    "predicted_up": int(row.get("predicted_up_60") or 0),
                    "realized_up": row.get("realized_y_up_60"),
                    "status": (
                        "HIT"
                        if row.get("realized_y_up_60") is not None and int(row.get("predicted_up_60") or 0) == int(row.get("realized_y_up_60") or 0)
                        else ("PENDING" if row.get("realized_y_up_60") is None else "MISS")
                    ),
                },
                "validation_points_hit": hit_points[:4],
                "validation_points_missed": missed_points[:4],
                "judgement_quality": judgement_quality,
                "why_right": "；".join(hit_points[:2]) if hit_points else "",
                "why_wrong": "；".join(missed_points[:2]) if missed_points else "",
            }
        )

    if bullish_recent_total >= 3 and bullish_recent_hits / bullish_recent_total < 0.4:
        recent_bias_tag = "OVER_OPTIMISTIC"
        bias_summary = "最近成熟样本里，偏多判断命中率偏低，当前应自动收敛结论强度。"
    elif bullish_recent_total >= 3 and bullish_recent_hits / bullish_recent_total >= 0.65:
        recent_bias_tag = "BULLISH_CALIBRATED"
        bias_summary = "最近成熟样本里，偏多判断基本匹配后续结果，可作为有限正向参考。"
    else:
        recent_bias_tag = "BALANCED"
        bias_summary = "最近成熟样本显示当前判断并无明显单边偏差，但样本仍有限。"

    latest_validation = validation_history[0]
    summary = (
        f"最近 {len(validation_history)} 个成熟样本已纳入验证闭环，最新一期 1M 验证结果为"
        f" {latest_validation['horizon_1m']['status']}。{bias_summary}"
    )
    return {
        "status": "AVAILABLE",
        "summary": summary,
        "recent_bias_tag": recent_bias_tag,
        "bias_summary": bias_summary,
        "latest_validation": latest_validation,
        "validation_history": validation_history,
        "pending_predictions": [
            {
                "predict_date": str(item.get("predict_date")),
                "action_label": item.get("action_label"),
                "p_up_20": round(float(item.get("p_up_20") or 0.0), 4),
                "status": "PENDING",
            }
            for item in pending_rows[:4]
        ],
    }


def _score_band_from_100(score: float) -> str:
    if score >= 75:
        return "HIGH"
    if score >= 55:
        return "MID"
    return "LOW"


def _metric_change_direction(current: float | int | None, previous: float | int | None) -> str:
    if current is None or previous is None:
        return "UNKNOWN"
    if float(current) > float(previous):
        return "UP"
    if float(current) < float(previous):
        return "DOWN"
    return "FLAT"


def _normalize_text_list(values: list[Any] | None, *, limit: int = 6) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
        if len(normalized) >= limit:
            break
    return normalized


def _action_strength(action_label: str | None) -> int | None:
    normalized = str(action_label or "").upper()
    return {
        "SELL": 0,
        "REDUCE": 1,
        "WATCH": 2,
        "HOLD": 3,
        "ADD": 4,
        "BUY": 5,
    }.get(normalized)


def _action_change_tag(current_action: str | None, previous_action: str | None) -> str:
    current_strength = _action_strength(current_action)
    previous_strength = _action_strength(previous_action)
    if current_strength is None or previous_strength is None:
        return "UNKNOWN"
    if current_strength > previous_strength:
        return "UPGRADED"
    if current_strength < previous_strength:
        return "DOWNGRADED"
    return "UNCHANGED"


def _pick_previous_analysis_record(
    *,
    current_record: dict[str, Any],
    artifact_records: list[dict[str, Any]],
    recent_analysis_memories: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    dedupe_keys = [
        "predict_date",
        "final_action_label",
        "selected_output_mode",
        "confidence_score",
        "summary",
    ]
    for record in artifact_records:
        if not isinstance(record, dict):
            continue
        if all(record.get(key) == current_record.get(key) for key in dedupe_keys):
            continue
        return record, "artifact"
    for record in recent_analysis_memories:
        if not isinstance(record, dict):
            continue
        if all(record.get(key) == current_record.get(key) for key in dedupe_keys):
            continue
        return record, "prediction_fallback"
    return None, "none"


def _build_analysis_delta_pack(
    *,
    current_record: dict[str, Any],
    artifact_records: list[dict[str, Any]],
    recent_analysis_memories: list[dict[str, Any]],
) -> dict[str, Any]:
    if not current_record:
        return {
            "status": "UNAVAILABLE",
            "summary": "当前还缺少可对比的分析记忆。",
            "comparison_mode": "none",
        }

    previous_record, comparison_mode = _pick_previous_analysis_record(
        current_record=current_record,
        artifact_records=artifact_records,
        recent_analysis_memories=recent_analysis_memories,
    )
    if previous_record is None:
        return {
            "status": "BASELINE",
            "summary": "当前还没有可用的上次分析基线，本次结果将作为后续对比起点。",
            "comparison_mode": comparison_mode,
            "current_action_label": current_record.get("final_action_label"),
            "previous_record": None,
        }

    current_action = str(current_record.get("final_action_label") or "UNKNOWN")
    previous_action = str(previous_record.get("final_action_label") or "UNKNOWN")
    current_confidence = float(current_record.get("confidence_score") or 0.0)
    previous_confidence = float(previous_record.get("confidence_score") or 0.0)
    confidence_delta = round(current_confidence - previous_confidence, 1)
    confidence_direction = _metric_change_direction(current_confidence, previous_confidence)
    action_change_tag = _action_change_tag(current_action, previous_action)

    current_bull = _normalize_text_list(current_record.get("key_bull_points"))
    previous_bull = _normalize_text_list(previous_record.get("key_bull_points"))
    current_bear = _normalize_text_list(current_record.get("key_bear_points"))
    previous_bear = _normalize_text_list(previous_record.get("key_bear_points"))
    current_blockers = _normalize_text_list(current_record.get("key_blockers"))
    previous_blockers = _normalize_text_list(previous_record.get("key_blockers"))

    new_bull_points = [item for item in current_bull if item not in previous_bull][:4]
    new_bear_points = [item for item in current_bear if item not in previous_bear][:4]
    cleared_bear_points = [item for item in previous_bear if item not in current_bear][:4]
    added_blockers = [item for item in current_blockers if item not in previous_blockers][:4]
    cleared_blockers = [item for item in previous_blockers if item not in current_blockers][:4]
    sustained_bull_points = [item for item in current_bull if item in previous_bull][:3]
    sustained_bear_points = [item for item in current_bear if item in previous_bear][:3]

    summary_parts = [
        f"相较上次 {previous_action} 判断，本次结论{('上调' if action_change_tag == 'UPGRADED' else '下调' if action_change_tag == 'DOWNGRADED' else '维持')}为 {current_action}。"
    ]
    if confidence_direction == "UP":
        summary_parts.append(f"结论置信度提升 {abs(confidence_delta):.1f} 分。")
    elif confidence_direction == "DOWN":
        summary_parts.append(f"结论置信度回落 {abs(confidence_delta):.1f} 分。")
    else:
        summary_parts.append("结论置信度整体持平。")
    if new_bull_points:
        summary_parts.append(f"新增多头点：{'、'.join(new_bull_points[:2])}。")
    if new_bear_points or added_blockers:
        risk_points = (new_bear_points + added_blockers)[:2]
        summary_parts.append(f"新增风险点：{'、'.join(risk_points)}。")
    elif cleared_bear_points or cleared_blockers:
        eased_points = (cleared_bear_points + cleared_blockers)[:2]
        summary_parts.append(f"缓和项：{'、'.join(eased_points)}。")

    return {
        "status": "AVAILABLE",
        "summary": "".join(summary_parts),
        "comparison_mode": comparison_mode,
        "action_change_tag": action_change_tag,
        "current_action_label": current_action,
        "previous_action_label": previous_action,
        "confidence_delta": confidence_delta,
        "confidence_direction": confidence_direction,
        "new_bull_points": new_bull_points,
        "new_bear_points": new_bear_points,
        "cleared_bear_points": cleared_bear_points,
        "added_blockers": added_blockers,
        "cleared_blockers": cleared_blockers,
        "sustained_bull_points": sustained_bull_points,
        "sustained_bear_points": sustained_bear_points,
        "previous_record": {
            "predict_date": previous_record.get("predict_date"),
            "analysis_time": previous_record.get("analysis_time"),
            "final_action_label": previous_action,
            "confidence_score": previous_confidence,
            "summary": previous_record.get("summary"),
        },
    }


def _build_trigger_metric(
    *,
    metric_name: str,
    current_value: float | int | None,
    previous_value: float | int | None,
    target_threshold: float,
    higher_is_better: bool,
    near_buffer: float,
) -> dict[str, Any]:
    change_direction = _metric_change_direction(current_value, previous_value)
    if current_value is None:
        return {
            "metric_name": metric_name,
            "current_value": None,
            "previous_value": previous_value,
            "change_direction": change_direction,
            "distance_to_trigger": None,
            "trigger_status": "UNKNOWN",
            "target_threshold": target_threshold,
        }

    current_float = float(current_value)
    if higher_is_better:
        distance = max(0.0, target_threshold - current_float)
        if current_float >= target_threshold:
            trigger_status = "READY"
        elif distance <= near_buffer:
            trigger_status = "NEAR"
        else:
            trigger_status = "PENDING"
    else:
        distance = max(0.0, current_float - target_threshold)
        if current_float <= target_threshold:
            trigger_status = "READY"
        elif distance <= near_buffer:
            trigger_status = "NEAR"
        else:
            trigger_status = "PENDING"

    return {
        "metric_name": metric_name,
        "current_value": round(current_float, 4),
        "previous_value": round(float(previous_value), 4) if previous_value is not None else None,
        "change_direction": change_direction,
        "distance_to_trigger": round(distance, 4),
        "trigger_status": trigger_status,
        "target_threshold": target_threshold,
    }


def _build_trigger_dashboard_pack(
    *,
    latest_prediction: PredictionRecordOut | None,
    recent_predictions: list[PredictionRecordOut],
    evidence_manifest: list[dict[str, Any]],
    sector_constraint_snapshot: dict[str, Any],
) -> dict[str, Any]:
    previous_prediction = recent_predictions[1] if len(recent_predictions) >= 2 else None
    validation_chain_status = sector_constraint_snapshot.get("validation_chain_status") or {}
    key_blockers = [str(item) for item in (validation_chain_status.get("key_blockers") or []) if str(item).strip()]
    direct_fundamental_count = sum(
        1 for item in evidence_manifest if str(item.get("evidence_role") or "").strip().lower() == "direct_fundamental"
    )

    metrics = [
        _build_trigger_metric(
            metric_name="ranking_score",
            current_value=latest_prediction.ranking_score if latest_prediction else None,
            previous_value=previous_prediction.ranking_score if previous_prediction else None,
            target_threshold=50.0,
            higher_is_better=True,
            near_buffer=6.0,
        ),
        _build_trigger_metric(
            metric_name="p_up_20",
            current_value=latest_prediction.p_up_20 if latest_prediction else None,
            previous_value=previous_prediction.p_up_20 if previous_prediction else None,
            target_threshold=0.55,
            higher_is_better=True,
            near_buffer=0.04,
        ),
        _build_trigger_metric(
            metric_name="risk_score",
            current_value=latest_prediction.risk_score if latest_prediction else None,
            previous_value=previous_prediction.risk_score if previous_prediction else None,
            target_threshold=0.46,
            higher_is_better=False,
            near_buffer=0.05,
        ),
        _build_trigger_metric(
            metric_name="uncertainty_score",
            current_value=latest_prediction.uncertainty_score if latest_prediction else None,
            previous_value=previous_prediction.uncertainty_score if previous_prediction else None,
            target_threshold=0.40,
            higher_is_better=False,
            near_buffer=0.05,
        ),
        _build_trigger_metric(
            metric_name="direct_fundamental_count",
            current_value=direct_fundamental_count,
            previous_value=None,
            target_threshold=1.0,
            higher_is_better=True,
            near_buffer=1.0,
        ),
        _build_trigger_metric(
            metric_name="validation_blockers",
            current_value=len(key_blockers),
            previous_value=None,
            target_threshold=1.0,
            higher_is_better=False,
            near_buffer=1.0,
        ),
    ]

    ready_count = sum(1 for item in metrics if item["trigger_status"] == "READY")
    near_count = sum(1 for item in metrics if item["trigger_status"] == "NEAR")
    pending_count = sum(1 for item in metrics if item["trigger_status"] == "PENDING")
    if ready_count >= 4 and pending_count <= 1:
        status = "READY_TO_UPGRADE"
        summary = "当前多数关键触发指标已接近或达到升级条件，可重点观察最后少数待补项。"
    elif ready_count + near_count >= 4:
        status = "NEAR_TRIGGER"
        summary = "当前离升级条件不远，但仍有关键指标未完全到位，适合继续跟踪验证。"
    else:
        status = "WAITING"
        summary = "当前距离更强动作触发仍有明显缺口，先把缺失指标补齐更稳妥。"

    return {
        "status": status,
        "summary": summary,
        "metrics": metrics,
        "ready_metric_count": ready_count,
        "near_metric_count": near_count,
        "pending_metric_count": pending_count,
        "key_blockers": key_blockers[:4],
    }


def _build_confidence_pack(
    *,
    data_freshness_pack: dict[str, Any],
    evidence_manifest: list[dict[str, Any]],
    evidence_gaps: dict[str, Any],
    historical_validation_summary: dict[str, Any],
    valuation_pack: dict[str, Any],
    sector_constraint_snapshot: dict[str, Any],
    trigger_dashboard_pack: dict[str, Any],
) -> dict[str, Any]:
    info_score = 35.0
    confidence_score = 40.0
    uncertainty_sources: list[str] = []
    penalty_reasons: list[str] = []

    freshness_status = str(data_freshness_pack.get("overall_status") or "stale").lower()
    if freshness_status == "fresh":
        info_score += 18
        confidence_score += 12
    elif freshness_status == "warning":
        info_score += 8
        confidence_score += 3
        penalty_reasons.append("新闻与公告层存在轻度时效短板")
    else:
        info_score -= 10
        confidence_score -= 12
        penalty_reasons.append("新闻与公告层偏旧或缺失")
        uncertainty_sources.append("实时新闻与公告覆盖不足")

    direct_fundamental_count = sum(
        1 for item in evidence_manifest if str(item.get("evidence_role") or "").strip().lower() == "direct_fundamental"
    )
    direct_company_event_count = sum(
        1 for item in evidence_manifest if str(item.get("evidence_role") or "").strip().lower() == "direct_company_event"
    )
    direct_market_signal_count = sum(
        1 for item in evidence_manifest if str(item.get("evidence_role") or "").strip().lower() == "direct_market_signal"
    )
    if direct_fundamental_count >= 1:
        info_score += 18
        confidence_score += 16
    elif direct_company_event_count >= 1:
        info_score += 10
        confidence_score += 7
        penalty_reasons.append("直接基本面硬证据仍偏少")
        uncertainty_sources.append("基本面兑现证据不足")
    elif direct_market_signal_count >= 1:
        info_score += 4
        confidence_score -= 2
        penalty_reasons.append("当前更多依赖市场交易信号而非基本面兑现")
        uncertainty_sources.append("市场信号强于基本面验证")
    else:
        info_score -= 8
        confidence_score -= 14
        penalty_reasons.append("缺少直接命中目标股票的核心证据")
        uncertainty_sources.append("直接证据不足")

    validation_tag = str(historical_validation_summary.get("validation_tag") or "").upper()
    sample_count = int(historical_validation_summary.get("sample_count") or 0)
    if validation_tag == "BASIC_VALIDATED":
        info_score += 10
        confidence_score += 12
    elif validation_tag == "PARTIAL_VALIDATED":
        info_score += 6
        confidence_score += 6
        uncertainty_sources.append("历史验证样本仍属部分验证")
    else:
        confidence_score -= 6
        penalty_reasons.append("历史验证样本有限")
        uncertainty_sources.append("历史验证样本不足")

    validation_chain_status = sector_constraint_snapshot.get("validation_chain_status") or {}
    chain_tag = str(validation_chain_status.get("tag") or "").upper()
    key_blockers = [str(item) for item in (validation_chain_status.get("key_blockers") or []) if str(item).strip()]
    if chain_tag == "ADVANCING":
        confidence_score += 10
    elif chain_tag == "PARTIAL":
        confidence_score += 3
        uncertainty_sources.append("验证链仍有关键环节待补齐")
    elif chain_tag == "INCOMPLETE":
        confidence_score -= 10
        penalty_reasons.append("赛道验证链仍不完整")
        uncertainty_sources.append("验证链关键卡点未闭合")

    gap_tags = [str(item) for item in (evidence_gaps.get("gap_tags") or []) if str(item).strip()]
    if "NO_DIRECT_MATCH_EVIDENCE" in gap_tags:
        confidence_score -= 10
        penalty_reasons.append("缺少直接命中目标股票的兑现证据")
    if "SECTOR_PROXY_DOMINANT" in gap_tags:
        confidence_score -= 6
        uncertainty_sources.append("当前行业旁证多于个股直接证据")
    if "MARKET_SIGNAL_HEAVIER_THAN_FUNDAMENTAL" in gap_tags:
        confidence_score -= 5
        uncertainty_sources.append("交易层信号强于基本面验证")

    valuation_percentile = valuation_pack.get("historical_percentile") or {}
    high_percentile_count = sum(
        1
        for value in valuation_percentile.values()
        if isinstance(value, (int, float)) and float(value) >= 0.7
    )
    if high_percentile_count >= 2 and direct_fundamental_count == 0:
        confidence_score -= 5
        penalty_reasons.append("高预期估值下仍缺少足够硬证据支撑")
        uncertainty_sources.append("估值已不低但兑现验证不足")

    if int(trigger_dashboard_pack.get("pending_metric_count") or 0) >= 3:
        confidence_score -= 5
        penalty_reasons.append("关键触发指标仍有多项未达标")

    info_score = max(0.0, min(100.0, info_score))
    confidence_score = max(0.0, min(100.0, confidence_score))
    confidence_band = _score_band_from_100(confidence_score)
    uncertainty_sources = _dedupe_preserve_order(uncertainty_sources + key_blockers, 5)
    penalty_reasons = _dedupe_preserve_order(penalty_reasons, 5)

    summary = (
        f"当前信息完整度约 {info_score:.0f}/100，结论置信度约 {confidence_score:.0f}/100，"
        f"主要不确定性来自{'、'.join(uncertainty_sources[:3]) if uncertainty_sources else '短线兑现节奏'}。"
    )
    return {
        "information_completeness_score": round(info_score, 1),
        "conclusion_confidence_score": round(confidence_score, 1),
        "confidence_band": confidence_band,
        "uncertainty_sources": uncertainty_sources,
        "confidence_penalty_reasons": penalty_reasons,
        "summary": summary,
        "direct_fundamental_count": direct_fundamental_count,
        "historical_validation_sample_count": sample_count,
    }


def _build_scenario_analysis_pack(
    *,
    action_label: str,
    latest_prediction: PredictionRecordOut | None,
    trigger_plan: dict,
    valuation_pack: dict,
    sector_constraint_snapshot: dict,
    confidence_pack: dict,
    trigger_dashboard_pack: dict,
) -> dict[str, Any]:
    p_up_20 = float(latest_prediction.p_up_20) if latest_prediction and latest_prediction.p_up_20 is not None else 0.5
    risk_score = float(latest_prediction.risk_score) if latest_prediction and latest_prediction.risk_score is not None else 0.5
    confidence_score = float(confidence_pack.get("conclusion_confidence_score") or 50.0)
    key_blockers = [str(item) for item in (trigger_dashboard_pack.get("key_blockers") or []) if str(item).strip()]
    valuation_anchor = _summary_or_text(valuation_pack.get("valuation_anchor"), "")
    valuation_verdict = _summary_or_text(valuation_pack.get("valuation_verdict"), "")
    validation_chain_status = sector_constraint_snapshot.get("validation_chain_status") or {}
    evidence_supported_points = [
        str(item) for item in (validation_chain_status.get("evidence_supported_points") or []) if str(item).strip()
    ]

    bull_raw = max(0.15, min(0.55, 0.18 + max(0.0, p_up_20 - 0.5) * 0.9 + confidence_score / 400.0))
    bear_raw = max(0.15, min(0.55, 0.18 + max(0.0, risk_score - 0.42) * 1.2 + len(key_blockers) * 0.03))
    base_raw = max(0.2, 1.0 - bull_raw - bear_raw)
    total = bull_raw + base_raw + bear_raw
    bull_prob = round(bull_raw / total, 3)
    base_prob = round(base_raw / total, 3)
    bear_prob = round(1.0 - bull_prob - base_prob, 3)

    risk_reward_ratio = round(max(0.3, p_up_20 / max(risk_score, 0.08)), 2)
    monitor_metrics = [
        item["metric_name"]
        for item in trigger_dashboard_pack.get("metrics") or []
        if str(item.get("trigger_status") or "") in {"NEAR", "PENDING"}
    ][:4]

    bull_triggers = _dedupe_preserve_order(
        list(trigger_plan.get("satisfied_upgrade_conditions") or []) + evidence_supported_points,
        4,
    )
    base_triggers = _dedupe_preserve_order(
        list(trigger_plan.get("satisfied_watch_conditions") or []) + list(trigger_plan.get("missing_upgrade_conditions") or []),
        4,
    )
    bear_triggers = _dedupe_preserve_order(
        list(trigger_plan.get("active_downgrade_conditions") or []) + key_blockers,
        4,
    )

    if action_label in {"BUY", "ADD"}:
        base_summary = "基准情景下，当前仍可维持积极跟踪，但需要继续观察触发条件能否进一步兑现。"
    elif action_label in {"HOLD", "WATCH"}:
        base_summary = "基准情景下，更适合继续观察，等待更多兑现证据再决定是否升级动作。"
    else:
        base_summary = "基准情景下，更适合偏防守处理，先规避明显风险再谈后续修复。"

    return {
        "status": "AVAILABLE",
        "summary": f"基准情景概率约 {base_prob:.1%}，当前默认叙事应围绕“{base_summary}”展开。",
        "bull_case": {
            "probability": bull_prob,
            "summary": "若订单、稼动率、价格或现金流验证继续增强，乐观情景才有条件成为主叙事。",
            "trigger_conditions": bull_triggers or ["升级条件进一步兑现"],
            "valuation_range": valuation_anchor or valuation_verdict or "结合估值锚点上沿判断弹性空间",
        },
        "base_case": {
            "probability": base_prob,
            "summary": base_summary,
            "trigger_conditions": base_triggers or ["当前已满足观察性结论，但升级条件仍未完全补齐"],
            "valuation_range": valuation_verdict or valuation_anchor or "沿当前估值中枢做保守判断",
        },
        "bear_case": {
            "probability": bear_prob,
            "summary": "若关键验证点继续落空或风险分抬升，悲观情景会更快兑现。",
            "trigger_conditions": bear_triggers or ["降级条件被触发"],
            "valuation_range": "若风险兑现，应按估值下沿和保守假设重新评估。",
        },
        "key_monitor_metrics": monitor_metrics,
        "risk_reward_ratio": risk_reward_ratio,
    }


def _build_fundamental_analyst_pack(
    *,
    fundamental_view: dict,
    valuation_pack: dict,
    financial_profile_pack: dict,
    capital_flow_view: dict,
    trigger_plan: dict,
) -> dict[str, Any]:
    strengths = [str(item) for item in (financial_profile_pack.get("key_strengths") or []) if str(item).strip()]
    weaknesses = [str(item) for item in (financial_profile_pack.get("key_weaknesses") or []) if str(item).strip()]
    next_checks = [str(item) for item in (financial_profile_pack.get("next_checks") or []) if str(item).strip()]
    guardrails = trigger_plan.get("fundamental_guardrails") or {}
    critical_flags = [str(item) for item in (guardrails.get("critical_flags") or []) if str(item).strip()]
    caution_flags = [str(item) for item in (guardrails.get("caution_flags") or []) if str(item).strip()]
    valuation_verdict = valuation_pack.get("valuation_verdict") or {}
    valuation_anchor = valuation_pack.get("valuation_anchor") or {}
    fund_bias = str(capital_flow_view.get("fund_bias") or "UNKNOWN").upper()

    bullish_points = _dedupe_preserve_order(
        strengths[:3]
        + ([str(valuation_anchor.get("summary") or "")] if str(valuation_anchor.get("summary") or "").strip() else [])
        + ([str(capital_flow_view.get("summary") or "")] if fund_bias in {"INFLOW", "BALANCED"} else []),
        4,
    )
    bearish_points = _dedupe_preserve_order(critical_flags + weaknesses[:3] + caution_flags[:2], 4)
    required_validation_points = _dedupe_preserve_order(next_checks + caution_flags + critical_flags, 5)

    if critical_flags:
        stance_tag = "CONSTRAINED"
        summary = "财务与估值层存在明显约束，当前不能把结论写成高确定性乐观。"
    elif len(strengths) >= 2 and fund_bias != "OUTFLOW":
        stance_tag = "SUPPORTIVE"
        summary = "财务质量、估值锚点与资金面大体能形成支撑，但仍需结合兑现节奏。"
    else:
        stance_tag = "MIXED"
        summary = "财务与估值层并非纯负面，但支持强度还不足以单独支撑更激进结论。"

    return {
        "status": "AVAILABLE",
        "stance_tag": stance_tag,
        "summary": summary,
        "bullish_points": bullish_points,
        "bearish_points": bearish_points,
        "required_validation_points": required_validation_points,
        "valuation_summary": str(valuation_verdict.get("summary") or valuation_anchor.get("summary") or ""),
        "numeric_summary": str(fundamental_view.get("numeric_summary") or ""),
        "capital_flow_summary": str(capital_flow_view.get("summary") or ""),
    }


def _build_news_sentiment_pack(
    *,
    news_event_digest: list[dict[str, Any]],
    news_conflict_digest: list[dict[str, Any]],
    latest_catalysts: list[dict[str, Any]],
    latest_risks: list[dict[str, Any]],
    news_freshness: dict[str, Any],
    data_freshness_pack: dict[str, Any],
    evidence_gaps: dict[str, Any],
) -> dict[str, Any]:
    top_events = list(news_event_digest[:3])
    bullish_points = _dedupe_preserve_order(
        [
            str(item.get("event_type") or "")
            for item in top_events
            if str(item.get("polarity") or "").upper() == "POS"
        ]
        + [str(item.get("impact_reason") or "") for item in latest_catalysts[:2]],
        4,
    )
    bearish_points = _dedupe_preserve_order(
        [
            str(item.get("event_type") or "")
            for item in top_events
            if str(item.get("polarity") or "").upper() == "NEG"
        ]
        + [str(item.get("impact_reason") or "") for item in latest_risks[:2]],
        4,
    )
    dominant_narratives = _dedupe_preserve_order(
        [str(item.get("event_type") or "") for item in top_events] + [str(item.get("topic_signature") or "") for item in news_conflict_digest[:1]],
        4,
    )
    gap_tags = [str(item) for item in (evidence_gaps.get("gap_tags") or []) if str(item).strip()]
    overall_status = str(data_freshness_pack.get("overall_status") or "stale").lower()
    conflict_count = len(news_conflict_digest)

    if overall_status in {"stale", "missing"}:
        sentiment_tag = "STALE_NEWS"
        summary = "新闻层当前更多提供背景辅助，不能承担强实时确认功能。"
    elif conflict_count >= 2:
        sentiment_tag = "CONFLICTED"
        summary = "新闻层存在明显正反冲突，当前更适合把事件判断写成待确认而不是单边利多。"
    elif bullish_points and not bearish_points:
        sentiment_tag = "SUPPORTIVE"
        summary = "新闻与事件层整体偏支持，但仍需和基本面与量化信号交叉验证。"
    elif bearish_points and not bullish_points:
        sentiment_tag = "RISK_HEAVY"
        summary = "新闻与事件层偏风险导向，需要优先处理负面变量和验证缺口。"
    else:
        sentiment_tag = "MIXED"
        summary = "新闻与事件层存在一定支持，但强度和方向都还不够单边。"

    if "NO_DIRECT_MATCH_EVIDENCE" in gap_tags:
        bearish_points = _dedupe_preserve_order(bearish_points + ["缺少直接命中目标股票的新闻兑现证据"], 4)
    if "SECTOR_PROXY_DOMINANT" in gap_tags:
        bearish_points = _dedupe_preserve_order(bearish_points + ["行业旁证多于个股直接证据"], 4)

    return {
        "status": "AVAILABLE",
        "sentiment_tag": sentiment_tag,
        "summary": summary,
        "freshness_summary": str(news_freshness.get("freshness_summary") or ""),
        "dominant_narratives": dominant_narratives,
        "bullish_points": bullish_points,
        "bearish_points": bearish_points,
        "conflict_count": conflict_count,
        "top_conflicts": [
            {
                "event_type": str(item.get("event_type") or ""),
                "resolution": str(item.get("resolution") or ""),
                "resolution_summary": str(item.get("resolution_summary") or ""),
            }
            for item in news_conflict_digest[:2]
        ],
    }


def _build_technical_signal_pack(
    *,
    quant_signal_explain_pack: dict,
    quant_snapshot: dict,
    trigger_dashboard_pack: dict,
) -> dict[str, Any]:
    top_positive_factors = [
        str(item.get("factor_label") or "") for item in (quant_signal_explain_pack.get("top_positive_factors") or []) if str(item.get("factor_label") or "").strip()
    ]
    top_negative_factors = [
        str(item.get("factor_label") or "") for item in (quant_signal_explain_pack.get("top_negative_factors") or []) if str(item.get("factor_label") or "").strip()
    ]
    ranking_score = quant_snapshot.get("ranking_score")
    p_up_20 = quant_snapshot.get("p_up_20")
    risk_score = quant_snapshot.get("risk_score")
    uncertainty_score = quant_snapshot.get("uncertainty_score")
    pending_metrics = [
        str(item.get("metric_name") or "")
        for item in (trigger_dashboard_pack.get("metrics") or [])
        if str(item.get("trigger_status") or "") in {"PENDING", "NEAR"}
    ]

    if isinstance(ranking_score, (int, float)) and isinstance(p_up_20, (int, float)) and float(ranking_score) >= 50 and float(p_up_20) >= 0.55:
        signal_tag = "BULLISH"
        summary = "量价和相对强弱层整体偏多，是当前结论的重要支持来源。"
    elif isinstance(risk_score, (int, float)) and float(risk_score) > 0.55:
        signal_tag = "RISKY"
        summary = "量化层风险分偏高，当前更适合谨慎处理短线交易信号。"
    else:
        signal_tag = "MIXED"
        summary = "量化层并非纯弱，但要升级动作仍需更多条件共同成立。"

    if isinstance(uncertainty_score, (int, float)) and float(uncertainty_score) > 0.5:
        top_negative_factors = _dedupe_preserve_order(top_negative_factors + ["不确定性分偏高"], 4)

    return {
        "status": "AVAILABLE",
        "signal_tag": signal_tag,
        "summary": summary,
        "bullish_points": _dedupe_preserve_order(top_positive_factors, 4),
        "bearish_points": _dedupe_preserve_order(top_negative_factors + pending_metrics[:2], 4),
        "ranking_score": ranking_score,
        "p_up_20": p_up_20,
        "risk_score": risk_score,
        "uncertainty_score": uncertainty_score,
    }


def _build_industry_logic_pack(
    *,
    knowledge_constraint_brief: dict,
    sector_constraint_snapshot: dict,
    trigger_dashboard_pack: dict,
) -> dict[str, Any]:
    cycle_stage_guess = sector_constraint_snapshot.get("cycle_stage_guess") or {}
    pricing_pressure_tag = sector_constraint_snapshot.get("pricing_pressure_tag") or {}
    validation_chain_status = sector_constraint_snapshot.get("validation_chain_status") or {}
    focus_tags = [str(item) for item in ((sector_constraint_snapshot.get("sector_position") or {}).get("focus_tags") or []) if str(item).strip()]
    required_validation_points = [
        str(item) for item in (knowledge_constraint_brief.get("required_validation_points") or []) if str(item).strip()
    ]
    key_blockers = [str(item) for item in (validation_chain_status.get("key_blockers") or []) if str(item).strip()]

    if str(validation_chain_status.get("tag") or "").upper() == "INCOMPLETE":
        stance_tag = "VERIFY_FIRST"
        summary = "赛道逻辑仍成立，但验证链未闭环，当前更适合先验证再强化结论。"
    elif str(pricing_pressure_tag.get("tag") or "").upper() in {"PRESSURED", "SENSITIVE"}:
        stance_tag = "PRESSURED"
        summary = "赛道层的主要问题不在方向，而在价格压力和兑现节奏。"
    else:
        stance_tag = "STRUCTURALLY_OK"
        summary = "赛道层没有出现决定性破坏，但当前仍需沿验证链继续推进。"

    return {
        "status": "AVAILABLE",
        "stance_tag": stance_tag,
        "summary": summary,
        "cycle_stage_summary": str(cycle_stage_guess.get("summary") or ""),
        "pricing_pressure_summary": str(pricing_pressure_tag.get("summary") or ""),
        "focus_tags": focus_tags[:4],
        "required_validation_points": required_validation_points[:5],
        "key_blockers": _dedupe_preserve_order(key_blockers + [str(item) for item in (trigger_dashboard_pack.get("key_blockers") or [])], 5),
    }


def _build_bull_bear_debate_pack(
    *,
    action_label: str,
    fundamental_analyst_pack: dict,
    news_sentiment_pack: dict,
    technical_signal_pack: dict,
    industry_logic_pack: dict,
    confidence_pack: dict,
    scenario_analysis_pack: dict,
) -> dict[str, Any]:
    bull_points = _dedupe_preserve_order(
        list(fundamental_analyst_pack.get("bullish_points") or [])
        + list(news_sentiment_pack.get("bullish_points") or [])
        + list(technical_signal_pack.get("bullish_points") or []),
        6,
    )
    bear_points = _dedupe_preserve_order(
        list(fundamental_analyst_pack.get("bearish_points") or [])
        + list(news_sentiment_pack.get("bearish_points") or [])
        + list(technical_signal_pack.get("bearish_points") or [])
        + list(industry_logic_pack.get("key_blockers") or []),
        6,
    )
    confidence_score = float(confidence_pack.get("conclusion_confidence_score") or 50.0)
    base_prob = float((scenario_analysis_pack.get("base_case") or {}).get("probability") or 0.0)
    bull_prob = float((scenario_analysis_pack.get("bull_case") or {}).get("probability") or 0.0)
    bear_prob = float((scenario_analysis_pack.get("bear_case") or {}).get("probability") or 0.0)

    if action_label in {"BUY", "ADD"} and confidence_score >= 70 and bull_prob >= bear_prob:
        winning_side = "bull"
        calibration = "still_disciplined"
        summary = "多头理由当前占优，但仍需要保持纪律，不应把乐观情景当作无条件主叙事。"
    elif action_label in {"REDUCE", "SELL"} or bear_prob > bull_prob + 0.08:
        winning_side = "bear"
        calibration = "risk_first"
        summary = "空头理由当前更强，结论应以风险防守和证据缺口为核心。"
    else:
        winning_side = "balanced"
        calibration = "observe_first"
        summary = "多空双方都存在有效论据，当前更适合观察和等待关键验证点落地。"

    if base_prob >= max(bull_prob, bear_prob):
        summary = f"{summary} 当前应以基准情景作为默认叙事中心。"

    return {
        "status": "AVAILABLE",
        "winning_side": winning_side,
        "calibration_tag": calibration,
        "summary": summary,
        "bull_points": bull_points,
        "bear_points": bear_points,
        "main_disputes": _dedupe_preserve_order(
            list(industry_logic_pack.get("required_validation_points") or []) + list(confidence_pack.get("uncertainty_sources") or []),
            5,
        ),
    }


def _build_report_synthesis_pack(
    *,
    action_label: str,
    data_freshness_pack: dict,
    fundamental_analyst_pack: dict,
    news_sentiment_pack: dict,
    technical_signal_pack: dict,
    industry_logic_pack: dict,
    bull_bear_debate_pack: dict,
    confidence_pack: dict,
    prediction_validation_record: dict[str, Any],
) -> dict[str, Any]:
    refresh_recommended = bool(data_freshness_pack.get("refresh_recommended"))
    if refresh_recommended:
        posture = "refresh_first"
        summary = "当前应先处理新闻与公告时效，再考虑是否强化投资结论。"
    elif action_label in {"BUY", "ADD"} and str(bull_bear_debate_pack.get("winning_side") or "") == "bull":
        posture = "constructive_but_verified"
        summary = "当前可以偏积极，但必须把赛道验证链和财务约束一起写清楚。"
    elif action_label in {"REDUCE", "SELL"}:
        posture = "defensive"
        summary = "当前更适合防守表达，优先强调风险、证据缺口和降级条件。"
    else:
        posture = "observe_first"
        summary = "当前应以观察型表达为主，等待更多验证点和更新数据支持。"

    recent_bias_tag = str(prediction_validation_record.get("recent_bias_tag") or "").upper()
    if recent_bias_tag == "OVER_OPTIMISTIC" and posture != "refresh_first":
        posture = "observe_first"
        summary = f"{summary} 同时，最近成熟样本显示系统对偏多判断略偏乐观，本次应自动收敛动作强度。"

    primary_supports = _dedupe_preserve_order(
        list(fundamental_analyst_pack.get("bullish_points") or [])
        + list(news_sentiment_pack.get("bullish_points") or [])
        + list(technical_signal_pack.get("bullish_points") or []),
        4,
    )
    primary_risks = _dedupe_preserve_order(
        list(bull_bear_debate_pack.get("bear_points") or [])
        + list(confidence_pack.get("uncertainty_sources") or []),
        4,
    )
    return {
        "status": "AVAILABLE",
        "posture_tag": posture,
        "summary": summary,
        "primary_supports": primary_supports,
        "primary_risks": primary_risks,
        "must_include_packs": [
            "fundamental_analyst_pack",
            "industry_logic_pack",
            "bull_bear_debate_pack",
            "data_freshness_pack",
        ],
    }


def _build_investment_thesis(
    *,
    security_code: str,
    security_name: str,
    profile: dict,
    action_label: str,
    confidence_band: str,
    latest_prediction: PredictionRecordOut | None,
    trigger_plan: dict,
    knowledge_overlay: dict,
    fundamental_view: dict,
    valuation_pack: dict,
    financial_profile_pack: dict,
    quant_signal_explain_pack: dict,
    historical_validation_summary: dict,
    capital_flow_view: dict,
    recent_predictions: list[PredictionRecordOut],
    prediction_validation_record: dict[str, Any],
    evidences: list[EvidenceItemOut],
    documents: list[RawDocumentItem],
    news_coverage_trend_pack: dict[str, Any] | None = None,
) -> dict:
    freshness = _build_news_freshness_summary(documents, evidences)
    data_freshness_pack = _build_data_freshness_pack(
        security_code=security_code,
        documents=documents,
        evidences=evidences,
        news_freshness=freshness,
        news_coverage_trend_pack=news_coverage_trend_pack,
    )
    scoreboard = _build_evidence_scoreboard(evidences, documents)
    evidence_manifest = _build_evidence_manifest(
        evidences,
        documents,
        security_code=security_code,
        security_name=security_name,
        profile=profile,
        limit=8,
    )
    evidence_gaps = _build_evidence_gaps(evidence_manifest, freshness, documents, evidences)
    fundamental_guardrails = trigger_plan["fundamental_guardrails"]
    same_bucket_priority = trigger_plan["same_bucket_priority"]
    upgrade_conditions = list(trigger_plan.get("satisfied_upgrade_conditions") or [])
    downgrade_conditions = list(trigger_plan.get("active_downgrade_conditions") or [])
    knowledge_constraints = list(knowledge_overlay.get("priority_constraints") or [])
    active_knowledge_rules = _infer_active_knowledge_rules(knowledge_overlay)
    news_event_digest = _build_news_event_digest(evidences, documents, knowledge_overlay, limit=5)
    news_conflict_digest = _build_news_conflict_digest(evidences, documents, knowledge_overlay, limit=3)
    knowledge_action_pressure = _build_knowledge_action_pressure(
        knowledge_overlay=knowledge_overlay,
        news_event_digest=news_event_digest,
        news_conflict_digest=news_conflict_digest,
        action_label=action_label,
        downgrade_conditions=downgrade_conditions,
    )
    knowledge_constraint_brief = _build_knowledge_constraint_brief(knowledge_overlay)
    sector_constraint_snapshot = _build_sector_constraint_snapshot(
        profile=profile,
        knowledge_constraint_brief=knowledge_constraint_brief,
        valuation_pack=valuation_pack,
        financial_profile_pack=financial_profile_pack,
        evidences=evidences,
        documents=documents,
    )
    trigger_dashboard_pack = _build_trigger_dashboard_pack(
        latest_prediction=latest_prediction,
        recent_predictions=recent_predictions,
        evidence_manifest=evidence_manifest,
        sector_constraint_snapshot=sector_constraint_snapshot,
    )
    confidence_pack = _build_confidence_pack(
        data_freshness_pack=data_freshness_pack,
        evidence_manifest=evidence_manifest,
        evidence_gaps=evidence_gaps,
        historical_validation_summary=historical_validation_summary,
        valuation_pack=valuation_pack,
        sector_constraint_snapshot=sector_constraint_snapshot,
        trigger_dashboard_pack=trigger_dashboard_pack,
    )
    scenario_analysis_pack = _build_scenario_analysis_pack(
        action_label=action_label,
        latest_prediction=latest_prediction,
        trigger_plan=trigger_plan,
        valuation_pack=valuation_pack,
        sector_constraint_snapshot=sector_constraint_snapshot,
        confidence_pack=confidence_pack,
        trigger_dashboard_pack=trigger_dashboard_pack,
    )
    fundamental_analyst_pack = _build_fundamental_analyst_pack(
        fundamental_view=fundamental_view,
        valuation_pack=valuation_pack,
        financial_profile_pack=financial_profile_pack,
        capital_flow_view=capital_flow_view,
        trigger_plan=trigger_plan,
    )
    news_sentiment_pack = _build_news_sentiment_pack(
        news_event_digest=news_event_digest,
        news_conflict_digest=news_conflict_digest,
        latest_catalysts=_pick_top_evidence_items(
            evidences,
            documents,
            knowledge_overlay,
            security_code=security_code,
            security_name=security_name,
            profile=profile,
            polarity="POS",
            limit=3,
        ),
        latest_risks=_pick_top_evidence_items(
            evidences,
            documents,
            knowledge_overlay,
            security_code=security_code,
            security_name=security_name,
            profile=profile,
            polarity="NEG",
            limit=3,
        ),
        news_freshness=freshness,
        data_freshness_pack=data_freshness_pack,
        evidence_gaps=evidence_gaps,
    )
    technical_signal_pack = _build_technical_signal_pack(
        quant_signal_explain_pack=quant_signal_explain_pack,
        quant_snapshot={
            "action_label": action_label,
            "ranking_score": latest_prediction.ranking_score if latest_prediction else None,
            "p_up_20": latest_prediction.p_up_20 if latest_prediction else None,
            "risk_score": latest_prediction.risk_score if latest_prediction else None,
            "uncertainty_score": latest_prediction.uncertainty_score if latest_prediction else None,
        },
        trigger_dashboard_pack=trigger_dashboard_pack,
    )
    industry_logic_pack = _build_industry_logic_pack(
        knowledge_constraint_brief=knowledge_constraint_brief,
        sector_constraint_snapshot=sector_constraint_snapshot,
        trigger_dashboard_pack=trigger_dashboard_pack,
    )
    bull_bear_debate_pack = _build_bull_bear_debate_pack(
        action_label=action_label,
        fundamental_analyst_pack=fundamental_analyst_pack,
        news_sentiment_pack=news_sentiment_pack,
        technical_signal_pack=technical_signal_pack,
        industry_logic_pack=industry_logic_pack,
        confidence_pack=confidence_pack,
        scenario_analysis_pack=scenario_analysis_pack,
    )
    report_synthesis_pack = _build_report_synthesis_pack(
        action_label=action_label,
        data_freshness_pack=data_freshness_pack,
        fundamental_analyst_pack=fundamental_analyst_pack,
        news_sentiment_pack=news_sentiment_pack,
        technical_signal_pack=technical_signal_pack,
        industry_logic_pack=industry_logic_pack,
        bull_bear_debate_pack=bull_bear_debate_pack,
        confidence_pack=confidence_pack,
        prediction_validation_record=prediction_validation_record,
    )

    if knowledge_action_pressure["pressure_tag"] == "HIGH":
        stance = "偏验证和防守，先确认兑现质量，再决定是否提高动作强度"
    elif action_label in {"BUY", "ADD"} and not downgrade_conditions:
        stance = "积极跟踪，可进入优先研究或候选池"
    elif action_label in {"HOLD", "WATCH"}:
        stance = "继续观察，等待更多兑现证据"
    else:
        stance = "暂不激进，优先防守和验证风险"

    if data_freshness_pack["refresh_recommended"]:
        timing_verdict = "当前新闻/公告覆盖仍偏弱，正式判断前更适合先刷新新闻管道，再确认最新催化是否已经进入证据池。"
    elif freshness["freshness_tag"] == "EMPTY":
        timing_verdict = "当前缺少足够新鲜的新闻和证据，不能把结论包装成强实时判断。"
    elif freshness["freshness_tag"] == "STALE":
        timing_verdict = "当前可用新闻偏旧，结论更多依赖量化特征、财务护栏和历史证据。"
    else:
        timing_verdict = "当前已有较新的新闻/证据输入，但仍需和量化与财务信号交叉验证。"

    return {
        "security_name": security_name,
        "stance": stance,
        "confidence_band": confidence_band,
        "timing_verdict": timing_verdict,
        "evidence_manifest": evidence_manifest,
        "news_freshness": freshness,
        "data_freshness_pack": data_freshness_pack,
        "evidence_gaps": evidence_gaps,
        "evidence_scoreboard": scoreboard,
        "news_intake_digest": _build_news_intake_digest(documents),
        "news_priority_digest": _build_news_priority_digest(documents, limit=5),
        "news_event_digest": news_event_digest,
        "news_conflict_digest": news_conflict_digest,
        "latest_catalysts": _pick_top_evidence_items(
            evidences,
            documents,
            knowledge_overlay,
            security_code=security_code,
            security_name=security_name,
            profile=profile,
            polarity="POS",
            limit=3,
        ),
        "latest_risks": _pick_top_evidence_items(
            evidences,
            documents,
            knowledge_overlay,
            security_code=security_code,
            security_name=security_name,
            profile=profile,
            polarity="NEG",
            limit=3,
        ),
        "latest_documents": _pick_top_document_items(documents, limit=3),
        "quant_snapshot": {
            "action_label": action_label,
            "ranking_score": latest_prediction.ranking_score if latest_prediction else None,
            "p_up_20": latest_prediction.p_up_20 if latest_prediction else None,
            "risk_score": latest_prediction.risk_score if latest_prediction else None,
            "uncertainty_score": latest_prediction.uncertainty_score if latest_prediction else None,
        },
        "fundamental_verdict": {
            "quality_tag": fundamental_view.get("quality_tag"),
            "numeric_status": fundamental_view.get("numeric_status"),
            "numeric_summary": fundamental_view.get("numeric_summary"),
            "guardrail_summary": fundamental_guardrails.get("summary"),
            "critical_flags": list(fundamental_guardrails.get("critical_flags") or []),
            "caution_flags": list(fundamental_guardrails.get("caution_flags") or []),
        },
        "valuation_verdict": {
            "status": valuation_pack.get("status"),
            "method_tag": valuation_pack.get("valuation_method_tag"),
            "valuation_anchor": valuation_pack.get("valuation_anchor"),
            "summary": (valuation_pack.get("valuation_verdict") or {}).get("summary"),
            "margin_of_safety": (valuation_pack.get("margin_of_safety") or {}).get("summary"),
        },
        "quant_verdict": {
            "status": quant_signal_explain_pack.get("status"),
            "summary": quant_signal_explain_pack.get("summary"),
            "top_positive_factors": [item.get("factor_label") for item in quant_signal_explain_pack.get("top_positive_factors", [])],
            "top_negative_factors": [item.get("factor_label") for item in quant_signal_explain_pack.get("top_negative_factors", [])],
            "sector_calibration_tag": quant_signal_explain_pack.get("sector_calibration_tag"),
        },
        "historical_validation_verdict": {
            "status": historical_validation_summary.get("status"),
            "summary": historical_validation_summary.get("summary"),
            "validation_tag": historical_validation_summary.get("validation_tag"),
            "sample_count": historical_validation_summary.get("sample_count"),
            "sector_calibration_tag": historical_validation_summary.get("sector_calibration_tag"),
        },
        "financial_profile_verdict": {
            "status": financial_profile_pack.get("status"),
            "summary": financial_profile_pack.get("summary"),
            "key_strengths": list(financial_profile_pack.get("key_strengths") or []),
            "key_weaknesses": list(financial_profile_pack.get("key_weaknesses") or []),
            "next_checks": list(financial_profile_pack.get("next_checks") or []),
        },
        "capital_flow_verdict": {
            "fund_bias": capital_flow_view.get("fund_bias"),
            "summary": capital_flow_view.get("summary"),
        },
        "knowledge_verdict": {
            "status": knowledge_overlay.get("status"),
            "summary": knowledge_overlay.get("summary"),
            "selected_card_count": len(knowledge_overlay.get("selected_cards") or []),
            "priority_constraints": knowledge_constraints[:4],
            "active_risk_rule_count": len(active_knowledge_rules),
            "active_risk_summaries": [rule["summary"] for rule in active_knowledge_rules[:4]],
        },
        "knowledge_constraint_brief": knowledge_constraint_brief,
        "sector_constraint_snapshot": sector_constraint_snapshot,
        "trigger_dashboard_pack": trigger_dashboard_pack,
        "confidence_pack": confidence_pack,
        "scenario_analysis_pack": scenario_analysis_pack,
        "fundamental_analyst_pack": fundamental_analyst_pack,
        "news_sentiment_pack": news_sentiment_pack,
        "technical_signal_pack": technical_signal_pack,
        "industry_logic_pack": industry_logic_pack,
        "bull_bear_debate_pack": bull_bear_debate_pack,
        "report_synthesis_pack": report_synthesis_pack,
        "prediction_validation_record": prediction_validation_record,
        "knowledge_action_pressure": knowledge_action_pressure,
        "action_framework": {
            "current_bucket": trigger_plan.get("current_bucket"),
            "trigger_state": trigger_plan.get("trigger_state"),
            "same_bucket_priority_tier": same_bucket_priority.get("priority_tier"),
            "same_bucket_priority_summary": same_bucket_priority.get("summary"),
            "already_supporting_points": upgrade_conditions[:4],
            "active_downgrade_points": downgrade_conditions[:4],
            "post_knowledge_action_posture": knowledge_action_pressure.get("action_posture"),
        },
        "llm_usage_contract": [
            "先引用 quant_snapshot 和 action_framework 给出结论，再引用 news_event_digest、latest_catalysts、latest_risks 做解释。",
            "若 news_priority_digest 中 HIGH 优先级文档较多，应优先解释这些高优先级实时输入，而不是平均复述所有新闻。",
            "若 news_intake_digest 显示事件标签集中，回答里要明确当前驱动是业绩、监管、订单还是资本动作，不要把不同事件混成一句话。",
            "若 news_freshness.freshness_tag 不是 FRESH/RECENT，必须说明实时性有限。",
            "若 data_freshness_pack.refresh_recommended=True，必须明确建议先刷新新闻/公告管道，再做更强结论。",
            "若 data_freshness_pack.source_statuses.direct_stock_news 或 company_notice 显示 missing/stale，要解释当前缺的是哪一层实时信息，而不是笼统说新闻不足。",
            "若 data_freshness_pack.layer_gap_diagnosis.status=AVAILABLE，优先引用其中的 dominant_gap_layers 和 layers.summary，明确到底是哪一层又少又旧。",
            "若 confidence_pack 可用，必须解释当前置信度为什么是这个水平，至少点出 1 到 2 个主要不确定性来源。",
            "若 scenario_analysis_pack 可用，默认以 base_case 为叙述中心，不要把 bull_case 写成主叙事。",
            "若 trigger_dashboard_pack 中存在 PENDING/NEAR 指标，必须明确说明当前还差哪些条件才能升级动作。",
            "若 fundamental_analyst_pack、news_sentiment_pack、technical_signal_pack、industry_logic_pack 可用，优先按多角色分析流组织证据，不要只输出一段混合结论。",
            "若 bull_bear_debate_pack 可用，必须交代多头理由、空头理由和当前争议点，说明为什么最终没有完全站到某一边。",
            "若 report_synthesis_pack.posture_tag=refresh_first，应先提示刷新新闻，再输出其他分析。",
            "若 prediction_validation_record.recent_bias_tag=OVER_OPTIMISTIC，必须主动说明最近成熟样本显示偏多判断略偏乐观，本次需要自动收敛。",
            "若 knowledge_verdict.status=READY，必须把 priority_constraints 当作投资结论的约束句。",
            "若 knowledge_constraint_brief.status=READY，优先引用 summary、top_constraints、required_validation_points 和 quote_lines，避免模型自己从 selected_cards 里重新拼句子。",
            "若 sector_constraint_snapshot.status=READY，优先按 sector_position、current_gap_focus、valuation_status 三段式输出赛道约束，并可直接复用 recommended_expression。",
            "若 validation_chain_status.checklist 可用，优先点名其中 status=PENDING/WEAK_SIGNAL 的检查项，并结合 evidence_status、evidence_hits 说明当前证据有没有支撑这些卡点。",
            "若 news_conflict_digest 显示 authority_override，优先采用高权威来源一侧，不要和普通资讯平权处理。",
            "若新闻条目带有 knowledge_risk_flags，必须解释这条新闻为什么需要经验折价，不能直接写成确认性利多。",
            "若 knowledge_action_pressure.pressure_tag=HIGH，必须把表述降为验证型而不是确认型。",
            "若存在 critical_flags，禁止把回答写成高确定性乐观结论。",
            "必须结合 quant_verdict 与 historical_validation_verdict，说明当前量化结论的主要驱动和基础验证边界。",
        ],
    }


def _build_trigger_plan(
    latest_prediction: PredictionRecordOut | None,
    analysis_context: dict,
    research_context: dict,
    capital_flow_view: dict,
    fundamental_view: dict,
) -> dict:
    ranking_score = latest_prediction.ranking_score if latest_prediction else None
    p_up_20 = latest_prediction.p_up_20 if latest_prediction else None
    risk_score = latest_prediction.risk_score if latest_prediction else None
    uncertainty_score = latest_prediction.uncertainty_score if latest_prediction else None
    action_label = latest_prediction.action_label if latest_prediction else "UNKNOWN"

    evidence_count = int(analysis_context.get("evidence_count") or 0)
    document_count = int(analysis_context.get("document_count") or 0)
    has_text_evidence = evidence_count > 0 or document_count > 0
    layer_coverage = _count_active_research_layers(research_context.get("layer_counts"))
    capital_flow_bias = str(capital_flow_view.get("fund_bias") or "UNKNOWN").upper()
    fundamental_guardrails = _build_fundamental_guardrails(fundamental_view)

    support_conditions = [
        ("存在有效文本证据", has_text_evidence),
        ("研究层覆盖达到 2 层以上", layer_coverage >= 2),
        ("资金偏向未明显转负", capital_flow_bias != "OUTFLOW"),
        ("未触发财务红灯", not fundamental_guardrails["has_critical"]),
    ]
    core_upgrade_conditions = [
        ("ranking_score >= 50", ranking_score is not None and ranking_score >= 50),
        ("p_up_20 >= 0.55", p_up_20 is not None and p_up_20 >= 0.55),
        ("risk_score <= 0.46", risk_score is not None and risk_score <= 0.46),
        ("uncertainty_score <= 0.40", uncertainty_score is not None and uncertainty_score <= 0.40),
        ("未出现财务红灯", not fundamental_guardrails["has_critical"]),
        ("至少满足一项支撑条件", any(flag for _, flag in support_conditions)),
    ]
    watch_conditions = [
        ("ranking_score >= 35", ranking_score is not None and ranking_score >= 35),
        ("p_up_20 >= 0.50", p_up_20 is not None and p_up_20 >= 0.50),
        ("risk_score <= 0.55", risk_score is not None and risk_score <= 0.55),
        ("action_label 不为 REDUCE/SELL", action_label not in {"REDUCE", "SELL"}),
        ("未触发财务红灯", not fundamental_guardrails["has_critical"]),
    ]
    downgrade_conditions = [
        ("action_label 变为 REDUCE/SELL", action_label in {"REDUCE", "SELL"}),
        ("ranking_score < 35", ranking_score is not None and ranking_score < 35),
        ("p_up_20 < 0.50", p_up_20 is not None and p_up_20 < 0.50),
        ("risk_score > 0.55", risk_score is not None and risk_score > 0.55),
        ("uncertainty_score > 0.50", uncertainty_score is not None and uncertainty_score > 0.50),
        ("文本证据缺失且研究层覆盖不足", (not has_text_evidence) and layer_coverage < 2),
        ("资金偏向转为 OUTFLOW", capital_flow_bias == "OUTFLOW"),
        ("已触发财务红灯", fundamental_guardrails["has_critical"]),
    ]

    satisfied_upgrade = [label for label, flag in core_upgrade_conditions if flag]
    missing_upgrade = [label for label, flag in core_upgrade_conditions if not flag]
    satisfied_watch = [label for label, flag in watch_conditions if flag]
    missing_watch = [label for label, flag in watch_conditions if not flag]
    active_downgrade = [label for label, flag in downgrade_conditions if flag]

    if latest_prediction is None:
        current_bucket = "C"
        trigger_state = "NO_PREDICTION"
        state_summary = "当前缺少最新预测结果，只能做观察性跟踪，不能进入模拟盘候选池。"
    elif not active_downgrade and not missing_upgrade:
        current_bucket = "A"
        trigger_state = "READY_BUY"
        state_summary = "当前满足 A 档量化条件，可进入模拟买入候选池。"
    elif not active_downgrade and len(missing_watch) == 0:
        current_bucket = "B"
        trigger_state = "WATCHLIST"
        state_summary = "当前满足观察池条件，但距离 A 档仍有缺口，适合继续跟踪。"
    else:
        current_bucket = "C"
        trigger_state = "AVOID"
        state_summary = "当前已触发明显降级条件，暂不进入模拟候选池。"

    same_bucket_priority = _build_same_bucket_priority(
        current_bucket=current_bucket,
        ranking_score=ranking_score,
        p_up_20=p_up_20,
        risk_score=risk_score,
        layer_coverage=layer_coverage,
        capital_flow_bias=capital_flow_bias,
        guardrails=fundamental_guardrails,
    )

    return {
        "current_bucket": current_bucket,
        "trigger_state": trigger_state,
        "state_summary": state_summary,
        "support_snapshot": {
            "has_text_evidence": has_text_evidence,
            "layer_coverage": layer_coverage,
            "capital_flow_bias": capital_flow_bias,
            "fundamental_guardrails": fundamental_guardrails,
        },
        "upgrade_to_a_conditions": [label for label, _ in core_upgrade_conditions],
        "satisfied_upgrade_conditions": satisfied_upgrade,
        "missing_upgrade_conditions": missing_upgrade,
        "watchlist_conditions": [label for label, _ in watch_conditions],
        "satisfied_watch_conditions": satisfied_watch,
        "missing_watch_conditions": missing_watch,
        "downgrade_conditions": [label for label, _ in downgrade_conditions],
        "active_downgrade_conditions": active_downgrade,
        "fundamental_guardrails": fundamental_guardrails,
        "same_bucket_priority": same_bucket_priority,
    }


def _select_template_mode(template: dict, requested_mode: str | None) -> tuple[str, dict]:
    modes = template.get("modes") or {}
    preferred_mode = str(template.get("preferred_mode") or "").strip() or "standard"
    normalized_requested = str(requested_mode or "").strip().lower()
    if normalized_requested and normalized_requested in modes:
        return normalized_requested, modes[normalized_requested]
    fallback_mode = preferred_mode if preferred_mode in modes else (next(iter(modes.keys())) if modes else preferred_mode)
    return fallback_mode, modes.get(fallback_mode) or {}


def _summary_or_text(value: Any, fallback: str) -> str:
    if isinstance(value, dict):
        summary = str(value.get("summary") or "").strip()
        if summary:
            return summary
    text = str(value or "").strip()
    return text or fallback


def _build_stock_brief_template(
    *,
    security_code: str,
    security_name: str,
    decision_summary: dict,
    investment_thesis: dict,
    knowledge_overlay: dict,
    knowledge_constraint_brief: dict,
    sector_constraint_snapshot: dict,
    valuation_pack: dict,
    financial_profile_pack: dict,
    quant_signal_explain_pack: dict,
    historical_validation_summary: dict,
    lightweight_fundamental_view: dict,
    capital_flow_view: dict,
) -> dict:
    evidence_manifest = list(investment_thesis.get("evidence_manifest") or [])
    top_constraints = [str(item) for item in (knowledge_constraint_brief.get("top_constraints") or []) if str(item).strip()]
    required_validation_points = [
        str(item) for item in (knowledge_constraint_brief.get("required_validation_points") or []) if str(item).strip()
    ]
    latest_risks = list(investment_thesis.get("latest_risks") or [])
    latest_catalysts = list(investment_thesis.get("latest_catalysts") or [])
    validation_chain_status = sector_constraint_snapshot.get("validation_chain_status") or {}
    quant_snapshot = investment_thesis.get("quant_snapshot") or {}
    news_freshness = investment_thesis.get("news_freshness") or {}
    data_freshness_pack = investment_thesis.get("data_freshness_pack") or {}
    evidence_gaps = investment_thesis.get("evidence_gaps") or {}
    confidence_pack = investment_thesis.get("confidence_pack") or {}
    trigger_dashboard_pack = investment_thesis.get("trigger_dashboard_pack") or {}
    scenario_analysis_pack = investment_thesis.get("scenario_analysis_pack") or {}
    fundamental_analyst_pack = investment_thesis.get("fundamental_analyst_pack") or {}
    news_sentiment_pack = investment_thesis.get("news_sentiment_pack") or {}
    technical_signal_pack = investment_thesis.get("technical_signal_pack") or {}
    industry_logic_pack = investment_thesis.get("industry_logic_pack") or {}
    bull_bear_debate_pack = investment_thesis.get("bull_bear_debate_pack") or {}
    report_synthesis_pack = investment_thesis.get("report_synthesis_pack") or {}
    analysis_memory_pack = investment_thesis.get("analysis_memory_pack") or {}
    analysis_delta_pack = analysis_memory_pack.get("analysis_delta_pack") or decision_summary.get("analysis_delta_pack") or {}
    prediction_validation_record = investment_thesis.get("prediction_validation_record") or {}
    news_coverage_trend_pack = investment_thesis.get("news_coverage_trend_pack") or {}
    layer_gap_diagnosis = data_freshness_pack.get("layer_gap_diagnosis") or {}

    def _evidence_line(item: dict) -> str:
        publish_bucket = str(item.get("publish_time_bucket") or "UNKNOWN").strip()
        role_label = str(item.get("evidence_role_label") or "证据").strip()
        polarity = str(item.get("polarity") or "UNKNOWN").strip()
        impact_reason = str(item.get("impact_reason") or item.get("event_type") or "补充影响原因").strip()
        return f"- {publish_bucket} | {role_label} | {polarity} | {impact_reason}"

    evidence_lines = [_evidence_line(item) for item in evidence_manifest[:3]]
    key_blockers = [str(item) for item in (validation_chain_status.get("key_blockers") or []) if str(item).strip()]
    top_positive_factors = [
        str(item.get("factor_label") or "") for item in (quant_signal_explain_pack.get("top_positive_factors") or []) if str(item.get("factor_label") or "").strip()
    ]
    top_negative_factors = [
        str(item.get("factor_label") or "") for item in (quant_signal_explain_pack.get("top_negative_factors") or []) if str(item.get("factor_label") or "").strip()
    ]
    financial_strengths = [str(item) for item in (financial_profile_pack.get("key_strengths") or []) if str(item).strip()]
    financial_weaknesses = [str(item) for item in (financial_profile_pack.get("key_weaknesses") or []) if str(item).strip()]
    next_checks = [str(item) for item in (financial_profile_pack.get("next_checks") or []) if str(item).strip()]

    brief_plain_text_template = "\n".join(
        [
            "单股快报：",
            f"- {security_code} {security_name} 当前更适合：{decision_summary.get('action_label') or '引用 action_label'}",
            f"- 核心理由：{decision_summary.get('reason_summary') or '引用 reason_summary'}",
            f"- 赛道约束：{knowledge_constraint_brief.get('summary') or sector_constraint_snapshot.get('recommended_expression') or '引用赛道约束摘要'}",
            f"- 风险提示：{'; '.join(key_blockers[:2]) if key_blockers else '说明当前主要风险与验证短板'}",
        ]
    )
    standard_plain_text_template = "\n".join(
        [
            "结论：",
            f"- 动作建议：{decision_summary.get('action_label') or '引用 action_label'}",
            f"- 置信带：{decision_summary.get('confidence_band') or '引用 confidence_band'}",
            f"- 结论置信度：{confidence_pack.get('summary') or '引用 confidence_pack.summary'}",
            f"- 核心理由：{decision_summary.get('reason_summary') or '引用 reason_summary'}",
            f"- 综合裁决：{report_synthesis_pack.get('summary') or '引用 report_synthesis_pack.summary'}",
            f"- 历史记忆：{analysis_memory_pack.get('summary') or '引用 analysis_memory_pack.summary'}",
            f"- 与上次相比：{analysis_delta_pack.get('summary') or '引用 analysis_memory_pack.analysis_delta_pack.summary'}",
            "",
            "证据清单：",
            *(evidence_lines or ["- 暂无可直接引用的关键证据，请明确说明证据不足"]),
            "",
            "量化、估值与财务约束：",
            f"- 赛道约束摘要：{knowledge_constraint_brief.get('summary') or '引用 knowledge_constraint_brief.summary'}",
            f"- 当前关键卡点：{'、'.join(key_blockers[:3]) if key_blockers else '引用 validation_chain_status.key_blockers 或说明暂无'}",
            f"- 量化主判断：{quant_signal_explain_pack.get('summary') or '引用 quant_signal_explain_pack.summary'}",
            f"- 估值锚点：{_summary_or_text(valuation_pack.get('valuation_anchor'), '') or _summary_or_text(valuation_pack.get('valuation_verdict'), '引用 valuation_pack')}",
            f"- 财务与资金：{lightweight_fundamental_view.get('summary') or '引用 lightweight_fundamental_view.summary'}；{capital_flow_view.get('summary') or '引用 capital_flow_view.summary'}",
            f"- 触发仪表盘：{trigger_dashboard_pack.get('summary') or '引用 trigger_dashboard_pack.summary'}",
            f"- 情景分析：{scenario_analysis_pack.get('summary') or '引用 scenario_analysis_pack.summary'}",
            f"- 角色分歧：{bull_bear_debate_pack.get('summary') or '引用 bull_bear_debate_pack.summary'}",
            f"- 验证闭环：{prediction_validation_record.get('summary') or '引用 prediction_validation_record.summary'}",
            "",
            "风险与证据缺口：",
            f"- 风险证据：{len(latest_risks)} 条，需结合 latest_risks 明确展开",
            f"- 新闻时效：{news_freshness.get('freshness_summary') or '引用 news_freshness.freshness_summary'}",
            f"- 覆盖趋势：{news_coverage_trend_pack.get('summary') or '引用 news_coverage_trend_pack.summary'}",
            f"- 分层趋势：{news_coverage_trend_pack.get('layer_trend_summary') or '引用 news_coverage_trend_pack.layer_trend_summary'}",
            f"- 层级缺口：{layer_gap_diagnosis.get('summary') or '引用 data_freshness_pack.layer_gap_diagnosis.summary'}",
            f"- 刷新建议：{data_freshness_pack.get('recommended_action') or '引用 data_freshness_pack.recommended_action'}",
            f"- 证据缺口：{evidence_gaps.get('display_summary') or evidence_gaps.get('summary') or '引用 evidence_gaps.summary'}",
        ]
    )
    deep_plain_text_template = "\n".join(
        [
            "结论：",
            f"- 当前更适合：{decision_summary.get('action_label') or '引用 action_label'} / 置信带 {decision_summary.get('confidence_band') or '引用 confidence_band'}",
            f"- 排名分 / 20日上涨概率 / 风险分：{quant_snapshot.get('ranking_score') if quant_snapshot.get('ranking_score') is not None else '引用 ranking_score'} / {quant_snapshot.get('p_up_20') if quant_snapshot.get('p_up_20') is not None else '引用 p_up_20'} / {quant_snapshot.get('risk_score') if quant_snapshot.get('risk_score') is not None else '引用 risk_score'}",
            f"- 核心理由：{decision_summary.get('reason_summary') or '引用 reason_summary'}",
            "",
            "证据清单：",
            *(evidence_lines or ["- 暂无可直接引用的关键证据，请明确说明证据不足"]),
            "",
            "赛道与知识约束：",
            f"- 赛道位置：{_summary_or_text(sector_constraint_snapshot.get('sector_position'), '引用 sector_position')}",
            f"- 当前缺口：{_summary_or_text(sector_constraint_snapshot.get('current_gap_focus'), '引用 current_gap_focus')}",
            f"- 估值状态：{_summary_or_text(sector_constraint_snapshot.get('valuation_status'), '引用 valuation_status')}",
            f"- 周期阶段：{_summary_or_text(sector_constraint_snapshot.get('cycle_stage_guess'), '如适用引用 cycle_stage_guess.summary')}",
            f"- 价格压力：{_summary_or_text(sector_constraint_snapshot.get('pricing_pressure_tag'), '如适用引用 pricing_pressure_tag.summary')}",
            f"- 验证链状态：{validation_chain_status.get('summary') or '如适用引用 validation_chain_status.summary'}",
            f"- 关键 blockers：{'、'.join(key_blockers[:3]) if key_blockers else '引用 validation_chain_status.key_blockers'}",
            f"- 知识约束摘要：{knowledge_constraint_brief.get('summary') or '引用 knowledge_constraint_brief.summary'}",
            f"- 顶层约束：{'；'.join(top_constraints[:2]) if top_constraints else '引用 top_constraints 或 priority_constraints'}",
            f"- 必验项：{'、'.join(required_validation_points[:3]) if required_validation_points else '引用 required_validation_points'}",
            "",
            "量化、估值与财务：",
            f"- 量化摘要：{quant_signal_explain_pack.get('summary') or '引用 quant_signal_explain_pack.summary'}",
            f"- 正向因子：{'、'.join(top_positive_factors[:3]) if top_positive_factors else '引用 top_positive_factors'}",
            f"- 负向因子：{'、'.join(top_negative_factors[:3]) if top_negative_factors else '引用 top_negative_factors'}",
            f"- 历史验证：{historical_validation_summary.get('validation_tag') or '引用 validation_tag'} / 样本量 {historical_validation_summary.get('sample_count') if historical_validation_summary.get('sample_count') is not None else '引用 sample_count'}",
            f"- 估值判断：{_summary_or_text(valuation_pack.get('valuation_verdict'), '引用 valuation_verdict.summary')}",
            f"- 财务强项：{'、'.join(financial_strengths[:2]) if financial_strengths else '引用 financial_profile_pack.key_strengths'}",
            f"- 财务弱项：{'、'.join(financial_weaknesses[:2]) if financial_weaknesses else '引用 financial_profile_pack.key_weaknesses'}",
            f"- 后续验证：{'、'.join(next_checks[:2]) if next_checks else '引用 financial_profile_pack.next_checks'}",
            f"- 结论置信度：{confidence_pack.get('summary') or '引用 confidence_pack.summary'}",
            f"- 触发仪表盘：{trigger_dashboard_pack.get('summary') or '引用 trigger_dashboard_pack.summary'}",
            f"- 情景分析：{scenario_analysis_pack.get('summary') or '引用 scenario_analysis_pack.summary'}",
            f"- 财务角色：{fundamental_analyst_pack.get('summary') or '引用 fundamental_analyst_pack.summary'}",
            f"- 新闻角色：{news_sentiment_pack.get('summary') or '引用 news_sentiment_pack.summary'}",
            f"- 技术角色：{technical_signal_pack.get('summary') or '引用 technical_signal_pack.summary'}",
            f"- 产业角色：{industry_logic_pack.get('summary') or '引用 industry_logic_pack.summary'}",
            f"- 多空辩论：{bull_bear_debate_pack.get('summary') or '引用 bull_bear_debate_pack.summary'}",
            f"- 历史记忆：{analysis_memory_pack.get('summary') or '引用 analysis_memory_pack.summary'}",
            f"- 对比上次：{analysis_delta_pack.get('summary') or '引用 analysis_memory_pack.analysis_delta_pack.summary'}",
            f"- 验证闭环：{prediction_validation_record.get('summary') or '引用 prediction_validation_record.summary'}",
            "",
            "风险与证据缺口：",
            f"- 风险证据条数：{len(latest_risks)}",
            f"- 催化证据条数：{len(latest_catalysts)}",
            f"- 新闻时效：{news_freshness.get('freshness_summary') or '引用 news_freshness.freshness_summary'}",
            f"- 数据刷新：{data_freshness_pack.get('summary') or '引用 data_freshness_pack.summary'}",
            f"- 覆盖趋势：{news_coverage_trend_pack.get('summary') or '引用 news_coverage_trend_pack.summary'}",
            f"- 分层趋势：{news_coverage_trend_pack.get('layer_trend_summary') or '引用 news_coverage_trend_pack.layer_trend_summary'}",
            f"- 层级缺口：{layer_gap_diagnosis.get('summary') or '引用 data_freshness_pack.layer_gap_diagnosis.summary'}",
            f"- 刷新建议：{data_freshness_pack.get('recommended_action') or '引用 data_freshness_pack.recommended_action'}",
            f"- 证据缺口：{evidence_gaps.get('display_summary') or evidence_gaps.get('summary') or '引用 evidence_gaps.summary'}",
            "- 明确哪些逻辑仍不能写成确认性利多或已兑现事实",
        ]
    )

    modes = {
        "brief": {
            "mode": "brief",
            "scene": "即时回复/一句话快报",
            "writing_order": ["单股快报"],
            "section_blueprint": [
                {
                    "section": "单股快报",
                    "instruction": "用最短篇幅给出动作建议、核心理由、赛道约束和风险提示。",
                    "required_fields": [
                        "decision_summary.action_label",
                        "decision_summary.reason_summary",
                        "knowledge_constraint_brief.summary",
                        "sector_constraint_snapshot.validation_chain_status.key_blockers",
                    ],
                }
            ],
            "plain_text_template": brief_plain_text_template,
        },
        "standard": {
            "mode": "standard",
            "scene": "Dify 单股标准分析",
            "writing_order": ["结论", "证据清单", "量化、估值与财务约束", "风险与证据缺口"],
            "section_blueprint": [
                {
                    "section": "结论",
                    "instruction": "先给动作、置信带和核心理由。",
                    "required_fields": [
                        "decision_summary.action_label",
                        "decision_summary.confidence_band",
                        "decision_summary.reason_summary",
                    ],
                },
                {
                    "section": "证据清单",
                    "instruction": "至少引用 2 到 3 条 evidence_manifest 里的直接证据。",
                    "required_fields": [
                        "evidence_manifest",
                        "latest_documents",
                        "latest_catalysts",
                        "latest_risks",
                    ],
                },
                {
                    "section": "量化、估值与财务约束",
                    "instruction": "整合赛道约束、量化主判断、估值锚点和财务资金摘要。",
                    "required_fields": [
                        "knowledge_constraint_brief",
                        "sector_constraint_snapshot",
                        "quant_signal_explain_pack",
                        "valuation_pack",
                        "financial_profile_pack",
                        "lightweight_fundamental_view",
                        "capital_flow_view",
                        "investment_thesis.trigger_dashboard_pack",
                        "investment_thesis.scenario_analysis_pack",
                        "investment_thesis.confidence_pack",
                        "investment_thesis.fundamental_analyst_pack",
                        "investment_thesis.news_sentiment_pack",
                        "investment_thesis.technical_signal_pack",
                        "investment_thesis.industry_logic_pack",
                        "investment_thesis.bull_bear_debate_pack",
                        "investment_thesis.report_synthesis_pack",
                        "investment_thesis.analysis_memory_pack",
                        "investment_thesis.prediction_validation_record",
                    ],
                },
                {
                    "section": "风险与证据缺口",
                    "instruction": "明确说明新闻时效、证据缺口和当前不能直接写成确认性利多的地方。",
                    "required_fields": [
                        "news_freshness",
                        "data_freshness_pack",
                        "evidence_gaps",
                        "latest_risks",
                    ],
                },
            ],
            "plain_text_template": standard_plain_text_template,
        },
        "deep": {
            "mode": "deep",
            "scene": "深度投研版/长文回答",
            "writing_order": ["结论", "证据清单", "赛道与知识约束", "量化、估值与财务", "风险与证据缺口"],
            "section_blueprint": [
                {
                    "section": "结论",
                    "instruction": "先给动作、分数与核心理由，明确当前档位和判断边界。",
                    "required_fields": [
                        "decision_summary",
                        "investment_thesis.quant_snapshot",
                    ],
                },
                {
                    "section": "证据清单",
                    "instruction": "展开 evidence_manifest 的关键条目，说明来源类型、时间桶、证据等级和多空属性。",
                    "required_fields": [
                        "evidence_manifest",
                        "latest_documents",
                        "latest_catalysts",
                        "latest_risks",
                    ],
                },
                {
                    "section": "赛道与知识约束",
                    "instruction": "优先展开 sector_constraint_snapshot、knowledge_constraint_brief 与 knowledge_overlay.priority_constraints。",
                    "required_fields": [
                        "sector_constraint_snapshot",
                        "knowledge_constraint_brief",
                        "knowledge_overlay",
                    ],
                },
                {
                    "section": "量化、估值与财务",
                    "instruction": "展开 quant_signal_explain_pack、historical_validation_summary、valuation_pack 和 financial_profile_pack。",
                    "required_fields": [
                        "quant_signal_explain_pack",
                        "historical_validation_summary",
                        "valuation_pack",
                        "financial_profile_pack",
                        "lightweight_fundamental_view",
                        "capital_flow_view",
                    ],
                },
                {
                    "section": "风险与证据缺口",
                    "instruction": "汇总风险证据、新闻时效、证据缺口和未闭环验证项。",
                    "required_fields": [
                        "news_freshness",
                        "data_freshness_pack",
                        "evidence_gaps",
                        "sector_constraint_snapshot.validation_chain_status",
                    ],
                },
            ],
            "plain_text_template": deep_plain_text_template,
        },
    }

    return {
        "status": "READY",
        "template_name": "STOCK_DECISION_BRIEF_V1",
        "scene": "单股分析",
        "preferred_mode": "standard",
        "available_modes": ["brief", "standard", "deep"],
        "writing_order": list(modes["standard"]["writing_order"]),
        "section_blueprint": list(modes["standard"]["section_blueprint"]),
        "filled_outline": {
            "security_code": security_code,
            "security_name": security_name,
            "action_label": decision_summary.get("action_label"),
            "confidence_band": decision_summary.get("confidence_band"),
            "reason_summary": decision_summary.get("reason_summary"),
            "key_blockers": key_blockers[:4],
            "top_constraints": top_constraints[:3],
            "top_positive_factors": top_positive_factors[:3],
            "top_negative_factors": top_negative_factors[:3],
        },
        "modes": modes,
        "plain_text_template": standard_plain_text_template,
    }


def get_stock_decision_pack(
    security_code: str,
    feature_limit: int = 5,
    evidence_limit: int = 10,
    document_limit: int = 10,
    include_knowledge_overlay: bool = True,
    output_mode: str | None = None,
    include_output_artifacts: bool = True,
) -> dict | None:
    pack = get_stock_analysis_pack(
        security_code=security_code,
        feature_limit=feature_limit,
        evidence_limit=evidence_limit,
        document_limit=document_limit,
    )
    if pack is None:
        return None

    news_observability_pack = _build_news_observability_pack()
    news_coverage_trend_pack = dict(news_observability_pack.get("news_coverage_trend_pack") or {})
    latest_prediction = pack["latest_prediction"]
    latest_feature = pack["latest_feature"]
    evidences = pack["recent_evidence"]
    documents = pack["related_documents"]
    action_label = latest_prediction.action_label if latest_prediction else "UNKNOWN"

    positive_events = [item for item in evidences if item.polarity == "POS"]
    negative_events = [item for item in evidences if item.polarity == "NEG"]
    top_positive_spans = [item.evidence_span for item in positive_events[:3]]
    top_negative_spans = [item.evidence_span for item in negative_events[:3]]

    if latest_prediction is None:
        confidence_band = "LOW"
    elif latest_prediction.ranking_score is not None and latest_prediction.ranking_score >= 70:
        confidence_band = "HIGH"
    elif latest_prediction.ranking_score is not None and latest_prediction.ranking_score >= 40:
        confidence_band = "MID"
    else:
        confidence_band = "LOW"

    recommended_workflow = [
        "先读取 latest_prediction 判断当前动作和概率分布",
        "再读取 latest_feature 确认动量、波动和市场状态",
        "再阅读 research_context，区分个股、板块、产业链、对立板块与宏观风格影响",
        "最后结合 recent_evidence 与 related_documents 做解释，不要脱离结构化数据臆断",
    ]
    trigger_plan = _build_trigger_plan(
        latest_prediction=latest_prediction,
        analysis_context=pack["analysis_context"],
        research_context=pack["research_context"],
        capital_flow_view=pack["capital_flow_view"],
        fundamental_view=pack["lightweight_fundamental_view"],
    )
    if include_knowledge_overlay:
        knowledge_overlay = _build_knowledge_overlay(
            analysis_context=pack["analysis_context"],
            research_context=pack["research_context"],
            fundamental_view=pack["lightweight_fundamental_view"],
            capital_flow_view=pack["capital_flow_view"],
            trigger_plan=trigger_plan,
            evidences=evidences,
            documents=documents,
        )
    else:
        knowledge_overlay = {
            "status": "SKIPPED",
            "summary": "当前调用未启用知识约束层，避免批量分析时增加额外检索开销。",
            "query_specs": [],
            "selected_cards": [],
            "priority_constraints": [],
            "usage_rules": [],
            "errors": [],
        }
    trigger_plan["same_bucket_priority"] = _apply_knowledge_overlay_to_same_bucket_priority(
        trigger_plan["same_bucket_priority"],
        knowledge_overlay,
    )
    output_sections = [
        "结论: action_label、confidence_band、ranking_score、核心理由",
        "预测拆解: p_up_20、risk_score、reason_summary、explanation_summary",
        "证据分层: 强证据(工具事实)、中证据(知识卡解释)、弱证据(未验证题材/情绪)；不得把弱证据写成主结论",
        "知识约束: knowledge_overlay.summary、priority_constraints、selected_cards；用于解释为什么当前不能过热或为什么暂不能上调",
                "投资结论器: investment_thesis.stance、timing_verdict、latest_catalysts、latest_risks、knowledge_verdict",
                "量化解释: quant_signal_explain_pack.factor_groups、top_positive_factors、top_negative_factors、failure_scenarios",
                "历史验证: historical_validation_summary.metrics、validation_tag、sample_count、failure_scenarios",
        "五层研究视角: company_direct、sector_theme、supply_chain、opposing、macro_style",
                "估值判断: valuation_pack.valuation_method_tag、valuation_anchor、valuation_verdict、margin_of_safety",
                "五维财务画像: financial_profile_pack.dimensions、key_strengths、key_weaknesses、next_checks",
        "经营与资金: fundamental_quality_tag、lightweight_fundamental_view.summary、capital_flow_bias、capital_flow_view.summary",
        "轻量财务数值: numeric_summary、营收/利润同比、毛利率、ROE、资产负债率、每股经营现金流",
        "财务与分桶影响: fundamental_guardrails.summary、critical_flags、caution_flags、supportive_flags、财务侧是否拖后腿、对 A/B/C 分桶的影响",
        "赛道约束快照: sector_constraint_snapshot.sector_position、current_gap_focus、valuation_status、cycle_stage_guess、pricing_pressure_tag、validation_chain_status、validation_chain_status.key_blockers、validation_chain_status.evidence_supported_points、validation_chain_status.evidence_missing_points、validation_chain_status.checklist、recommended_expression",
        "量化触发: 当前候选档位、升级到 A 档条件、仍缺失的条件、降级触发项",
        "同档优先级建议: same_bucket_priority.priority_tier、summary、drivers，说明在同档中更适合优先、正常跟踪还是靠后处理",
        "风险与限制: 负面证据、证据稀缺、缺失层级、不可确认因素",
    ]
    fallback_rules = [
        "若 evidence_count=0，则明确说明当前主要依据量价、特征和历史预测，不得伪造新闻催化",
        "若某个研究层没有证据，只能写明该层暂缺有效证据，不能强行补齐",
        "若 latest_prediction 为空，则降级为观察性总结，不输出确定性动作建议",
        "若 fundamental_guardrails.numeric_status!=AVAILABLE，则明确说明数值化财务暂不可用，本次不把它作为强制降级依据",
        "若某条逻辑仅来自知识卡或行业常识，但缺少当前工具字段验证，则只能作为中证据或弱证据，不得单独上调结论",
        "若 knowledge_overlay.status=READY，则优先引用其中的 priority_constraints，避免回答只讲题材和预期，不讲兑现边界",
    ]
    prediction_validation_record = _build_prediction_validation_record(security_code=security_code)
    investment_thesis = _build_investment_thesis(
        security_code=security_code,
        security_name=pack["security"].security_name or security_code,
        profile=pack["research_context"]["profile"],
        action_label=action_label,
        confidence_band=confidence_band,
        latest_prediction=latest_prediction,
        trigger_plan=trigger_plan,
        knowledge_overlay=knowledge_overlay,
        fundamental_view=pack["lightweight_fundamental_view"],
        valuation_pack=pack["valuation_pack"],
        financial_profile_pack=pack["financial_profile_pack"],
        quant_signal_explain_pack=pack["quant_signal_explain_pack"],
        historical_validation_summary=pack["historical_validation_summary"],
        capital_flow_view=pack["capital_flow_view"],
        recent_predictions=pack["recent_predictions"],
        prediction_validation_record=prediction_validation_record,
        evidences=evidences,
        documents=documents,
        news_coverage_trend_pack=news_coverage_trend_pack,
    )
    evidence_manifest = investment_thesis["evidence_manifest"]
    news_freshness = investment_thesis["news_freshness"]
    evidence_gaps = investment_thesis["evidence_gaps"]
    latest_documents = investment_thesis["latest_documents"]
    latest_catalysts = investment_thesis["latest_catalysts"]
    latest_risks = investment_thesis["latest_risks"]
    news_event_digest = investment_thesis["news_event_digest"]
    knowledge_constraint_brief = investment_thesis["knowledge_constraint_brief"]
    sector_constraint_snapshot = investment_thesis["sector_constraint_snapshot"]
    trigger_dashboard_pack = investment_thesis["trigger_dashboard_pack"]
    confidence_pack = investment_thesis["confidence_pack"]
    scenario_analysis_pack = investment_thesis["scenario_analysis_pack"]
    fundamental_analyst_pack = investment_thesis["fundamental_analyst_pack"]
    news_sentiment_pack = investment_thesis["news_sentiment_pack"]
    technical_signal_pack = investment_thesis["technical_signal_pack"]
    industry_logic_pack = investment_thesis["industry_logic_pack"]
    bull_bear_debate_pack = investment_thesis["bull_bear_debate_pack"]
    report_synthesis_pack = investment_thesis["report_synthesis_pack"]
    analysis_memory_pack = _build_analysis_memory_pack(
        security_code=security_code,
        selected_output_mode=output_mode,
        latest_prediction=latest_prediction,
        confidence_pack=confidence_pack,
        bull_bear_debate_pack=bull_bear_debate_pack,
        industry_logic_pack=industry_logic_pack,
        trigger_dashboard_pack=trigger_dashboard_pack,
        scenario_analysis_pack=scenario_analysis_pack,
    )
    if latest_prediction is not None:
        artifact_write = append_analysis_memory_record(analysis_memory_pack["analysis_memory_record"])
    else:
        artifact_write = {"status": "SKIPPED", "reason": "missing_latest_prediction"}
    analysis_memory_pack["artifact_write"] = artifact_write
    analysis_memory_pack["artifact_status"] = str(artifact_write.get("status") or "UNKNOWN")
    analysis_memory_pack["artifact_records"] = list_analysis_memory_artifacts(security_code=security_code, limit=5)
    analysis_delta_pack = _build_analysis_delta_pack(
        current_record=analysis_memory_pack.get("analysis_memory_record") or {},
        artifact_records=list(analysis_memory_pack.get("artifact_records") or []),
        recent_analysis_memories=list(analysis_memory_pack.get("recent_analysis_memories") or []),
    )
    analysis_memory_pack["analysis_delta_pack"] = analysis_delta_pack
    if analysis_memory_pack["artifact_records"]:
        analysis_memory_pack["summary"] = (
            f"最近 {len(analysis_memory_pack['artifact_records'])} 条分析记忆已落盘，可直接回看历史判断与当前结论的异同。"
        )
        if analysis_delta_pack.get("status") == "AVAILABLE":
            analysis_memory_pack["summary"] = (
                f"{analysis_memory_pack['summary']} {analysis_delta_pack.get('summary') or ''}".strip()
            )
    investment_thesis["analysis_memory_pack"] = analysis_memory_pack
    investment_thesis["prediction_validation_record"] = prediction_validation_record
    investment_thesis["news_coverage_trend_pack"] = news_coverage_trend_pack
    decision_summary = {
        "action_label": action_label,
        "confidence_band": confidence_band,
        "ranking_score": latest_prediction.ranking_score if latest_prediction else None,
        "reason_summary": latest_prediction.reason_summary if latest_prediction else None,
        "explanation_summary": latest_prediction.explanation_summary if latest_prediction else None,
        "positive_signal_count": len(positive_events),
        "negative_signal_count": len(negative_events),
        "top_positive_spans": top_positive_spans,
        "top_negative_spans": top_negative_spans,
        "document_count": len(documents),
        "research_lens_summary": pack["research_context"]["lens_summary"],
        "layer_counts": pack["research_context"]["layer_counts"],
        "fundamental_quality_tag": pack["lightweight_fundamental_view"]["quality_tag"],
        "capital_flow_bias": pack["capital_flow_view"]["fund_bias"],
        "fundamental_numeric_status": pack["lightweight_fundamental_view"]["numeric_status"],
        "fundamental_numeric_summary": pack["lightweight_fundamental_view"]["numeric_summary"],
        "fundamental_guardrails": trigger_plan["fundamental_guardrails"],
        "same_bucket_priority": trigger_plan["same_bucket_priority"],
        "trigger_plan": trigger_plan,
        "knowledge_overlay": knowledge_overlay,
        "investment_thesis": investment_thesis,
        "evidence_manifest_count": len(evidence_manifest),
        "evidence_gap_tags": evidence_gaps["gap_tags"],
        "news_freshness_tag": news_freshness["freshness_tag"],
        "knowledge_constraint_brief": knowledge_constraint_brief,
        "sector_constraint_snapshot": sector_constraint_snapshot,
        "trigger_dashboard_pack": trigger_dashboard_pack,
        "confidence_pack": confidence_pack,
        "scenario_analysis_pack": scenario_analysis_pack,
        "fundamental_analyst_pack": fundamental_analyst_pack,
        "news_sentiment_pack": news_sentiment_pack,
        "technical_signal_pack": technical_signal_pack,
        "industry_logic_pack": industry_logic_pack,
        "bull_bear_debate_pack": bull_bear_debate_pack,
        "report_synthesis_pack": report_synthesis_pack,
        "analysis_memory_pack": analysis_memory_pack,
        "analysis_delta_pack": analysis_delta_pack,
        "prediction_validation_record": prediction_validation_record,
        "news_coverage_trend_pack": news_coverage_trend_pack,
        "quant_signal_explain_pack": pack["quant_signal_explain_pack"],
        "historical_validation_summary": pack["historical_validation_summary"],
    }
    stock_brief_template = None
    selected_output_mode = None
    selected_output_template: dict[str, Any] | None = None
    if include_output_artifacts:
        stock_brief_template = _build_stock_brief_template(
            security_code=security_code,
            security_name=pack["security"].security_name or security_code,
            decision_summary=decision_summary,
            investment_thesis=investment_thesis,
            knowledge_overlay=knowledge_overlay,
            knowledge_constraint_brief=knowledge_constraint_brief,
            sector_constraint_snapshot=sector_constraint_snapshot,
            valuation_pack=pack["valuation_pack"],
            financial_profile_pack=pack["financial_profile_pack"],
            quant_signal_explain_pack=pack["quant_signal_explain_pack"],
            historical_validation_summary=pack["historical_validation_summary"],
            lightweight_fundamental_view=pack["lightweight_fundamental_view"],
            capital_flow_view=pack["capital_flow_view"],
        )
        selected_output_mode, selected_output_template = _select_template_mode(stock_brief_template, output_mode)

    if isinstance(investment_thesis.get("analysis_memory_pack"), dict):
        investment_thesis["analysis_memory_pack"]["analysis_memory_record"]["selected_output_mode"] = (
            selected_output_mode or output_mode or "standard"
        )

    return {
        **pack,
        "tool_readiness": get_tool_readiness_overview(),
        "news_observability_pack": news_observability_pack,
        "news_coverage_trend_pack": news_coverage_trend_pack,
        "decision_summary": decision_summary,
        "knowledge_overlay": knowledge_overlay,
        "knowledge_constraint_brief": knowledge_constraint_brief,
        "sector_constraint_snapshot": sector_constraint_snapshot,
        "trigger_dashboard_pack": trigger_dashboard_pack,
        "confidence_pack": confidence_pack,
        "scenario_analysis_pack": scenario_analysis_pack,
        "fundamental_analyst_pack": fundamental_analyst_pack,
        "news_sentiment_pack": news_sentiment_pack,
        "technical_signal_pack": technical_signal_pack,
        "industry_logic_pack": industry_logic_pack,
        "bull_bear_debate_pack": bull_bear_debate_pack,
        "report_synthesis_pack": report_synthesis_pack,
        "analysis_memory_pack": analysis_memory_pack,
        "analysis_delta_pack": analysis_delta_pack,
        "prediction_validation_record": prediction_validation_record,
        "investment_thesis": investment_thesis,
        "valuation_pack": pack["valuation_pack"],
        "financial_profile_pack": pack["financial_profile_pack"],
        "quant_signal_explain_pack": pack["quant_signal_explain_pack"],
        "historical_validation_summary": pack["historical_validation_summary"],
        "evidence_manifest": evidence_manifest,
        "latest_documents": latest_documents,
        "latest_catalysts": latest_catalysts,
        "latest_risks": latest_risks,
        "news_event_digest": news_event_digest,
        "news_freshness": news_freshness,
        "evidence_gaps": evidence_gaps,
        "stock_brief_template": stock_brief_template,
        "requested_output_mode": output_mode,
        "selected_output_mode": selected_output_mode,
        "selected_output_template": selected_output_template,
        "llm_instructions": (
            {
                "goal": "基于结构化预测、特征、证据和相关文档生成单股分析结论",
                "must_call_tools": [
                    "先读取 stock_decision_pack",
                    "需要更细文档与证据时再补充 stock_analysis_pack",
                ],
                "do": [
                    "遵循先事实、后解释、再给约束的顺序，先写当前结论，再补文献型解释",
                    "若 stock_brief_template 可用，优先使用 selected_output_mode 对应模板；未显式指定时再按 preferred_mode 回退，默认使用 modes.standard，用户明确要求短版时切到 modes.brief，要求深度版时切到 modes.deep",
                    "优先使用 investment_thesis 给出更像投研结论的结构化回答，避免把结果写成零散拼贴",
                    "优先读取 report_synthesis_pack、bull_bear_debate_pack 和四个角色子包，再收束成最终结论，不要只引用单一子包。",
                    "若 analysis_memory_pack.recent_analysis_memories 可用，说明当前判断与最近一次历史判断相比有哪些延续或变化。",
                    "若 analysis_memory_pack.analysis_delta_pack.status=AVAILABLE，优先直接使用其中的 action_change_tag、confidence_delta、新增多头点和新增风险点解释这次变化。",
                    "若 prediction_validation_record.recent_bias_tag=OVER_OPTIMISTIC，必须说明最近成熟样本显示偏多判断偏乐观，本次需要更克制。",
                    "若 news_observability_pack.coverage_status 为 thin/missing，可补充说明当前免费新闻链路整体偏薄，避免把少量新闻包装成高覆盖判断",
                    "若 news_coverage_trend_pack.status=AVAILABLE，优先说明最近几次新闻刷新是偶发偏薄还是持续偏薄；若 paid_escalation_tag=TRIGGER，要点出免费链路已接近上限。",
                    "若 news_coverage_trend_pack.layer_trends 可用，要进一步点名是个股直接新闻、公告、研报还是市场快讯层在持续偏薄。",
                    "优先引用 action_label、ranking_score、p_up_20、risk_score",
                    "优先读取 evidence_manifest、latest_documents、latest_catalysts、latest_risks，显式说明这次判断实际用了哪些新闻和证据",
                    "若 evidence_gaps.has_gaps=True，必须主动披露证据缺口，而不是把缺口隐藏在模糊结论里",
                    "若 evidence_manifest 中存在 evidence_role_label，优先使用这些中文标签组织证据，不要把 entity_match_status、is_primary_evidence 或 evidence_role 原样抄给用户",
                    "仅将 evidence_role=direct_fundamental 的条目作为最核心的个股兑现依据；evidence_role=direct_market_signal 只能写成同主体市场信号，不能替代订单、产能、现金流等基本面验证",
                    "若 evidence_role=sector_proxy，只能写成行业旁证、背景支持或产业链映射，禁止写成目标股票已经兑现的直接利好",
                    "明确区分强证据(工具字段直接支持)、中证据(知识卡可解释)、弱证据(未验证题材/情绪)",
                    "若 knowledge_overlay.status=READY，优先引用 knowledge_overlay.summary、priority_constraints 和 selected_cards，把知识卡当作决策约束层而不是零散补充",
                    "若 knowledge_constraint_brief.status=READY，优先引用 knowledge_constraint_brief.summary、top_constraints、required_validation_points 和 quote_lines，把赛道约束直接写成可执行的验证句",
                    "若 sector_constraint_snapshot.status=READY，优先按赛道位置、当前缺口、估值状态三段式写出赛道约束，并可直接使用 recommended_expression 收束语气",
                    "若 sector_constraint_snapshot.cycle_stage_guess、pricing_pressure_tag、validation_chain_status 可用，必须说明当前更像周期早修复、预期先行还是持续验证阶段，以及价格压力和验证链是否完整",
                    "若 validation_chain_status.evidence_supported_points 或 evidence_missing_points 可用，必须说明哪些验证项已在当前证据里出现、哪些仍缺直接证据，避免只复述知识卡。",
                    "若 investment_thesis.news_freshness.freshness_tag 不是 FRESH 或 RECENT，要使用 news_freshness.freshness_summary 的自然语言表述新闻时效不足，不要直接输出 STALE 或 EMPTY",
                    "将证据拆成个股直接、板块/赛道、产业链、对立因素、宏观风格五层视角",
                    "补充 lightweight_fundamental_view 与 capital_flow_view，避免只靠技术面和新闻解释",
                    "补充 valuation_pack 与 financial_profile_pack，明确当前估值锚点、财务脆弱点和后续必须验证的指标",
                    "补充 quant_signal_explain_pack 与 historical_validation_summary，明确量化偏多/偏空主要来自哪些因子，以及当前历史验证样本量与边界",
                    "若 numeric_status=AVAILABLE，则优先引用 numeric_summary 和 numeric_metrics 中的关键值，避免基本面只停留在纯定性描述",
                    "明确写出 trigger_plan 中的当前档位、升级条件和降级条件，避免只给模糊建议",
                    "若 fundamental_analyst_pack 与 technical_signal_pack 方向不一致，必须显式解释为什么量化偏多但仍不建议激进加仓，或为什么财务一般却仍可继续观察。",
                    "必须单列说明 fundamental_guardrails.summary，并点明财务侧是否在拖后腿",
                    "若存在 critical_flags，必须明确写出这些财务红灯如何导致降级、为何不能进入更高档位",
                    "若存在 caution_flags，必须明确写出这些财务弱项目前只是提示项，还是已经影响 A/B/C 分桶",
                    "若存在 supportive_flags，必须明确写出它们是否对当前档位形成辅助支撑，但不得把支撑项夸大成单独买入理由",
                    "必须说明 same_bucket_priority 中的同档优先级建议，明确当前更适合排在同档靠前、居中还是靠后",
                    "结合 evidence_span 和文档标题解释驱动因素",
                    "当证据不足时明确说明证据稀缺",
                    "当赛道空间、机构抱团、补助、题材热度等只停留在解释层时，必须说明它们不足以单独构成上调依据",
                ],
                "dont": [
                    "不要把单条新闻直接等同于确定性趋势",
                    "不要忽略风险分和不确定性分",
                    "不要脱离已有工具输出自行编造财务或政策信息",
                    "不要跳过财务红灯/弱项对 A/B/C 分桶的影响说明",
                    "不要忽略 knowledge_overlay 已经给出的约束后再自由发挥乐观叙事",
                    "不要把单股的同档优先级建议误写成全市场真实排名",
                    "不要把知识卡里的行业规律、案例经验或泛化文献结论直接当成当前股票的已验证事实",
                    "不要把 STALE、EMPTY、is_primary_evidence=true、entity_match_status 等内部状态字段直接展示给用户",
                ],
                "recommended_workflow": recommended_workflow,
                "output_sections": output_sections,
                "fallback_rules": fallback_rules,
                "preferred_template": "stock_brief_template.modes.standard.plain_text_template",
                "alternative_templates": [
                    "stock_brief_template.modes.brief.plain_text_template",
                    "stock_brief_template.modes.deep.plain_text_template",
                ],
                "selected_output_mode": selected_output_mode,
                "selected_template_path": f"stock_brief_template.modes.{selected_output_mode}.plain_text_template",
                "answer_style": {
                    "tone": "像投研助理，不像喊单机器人",
                    "length": "默认中等篇幅，优先结构化输出",
                    "quote_priority": [
                        "decision_summary",
                        "latest_prediction",
                        "latest_feature",
                        "research_context",
                        "lightweight_fundamental_view",
                        "capital_flow_view",
                    ],
                },
            }
            if include_output_artifacts
            else None
        ),
    }


def _build_market_candidate_sector_brief(decision: dict) -> dict:
    knowledge_constraint_brief = decision.get("knowledge_constraint_brief") or {}
    sector_constraint_snapshot = decision.get("sector_constraint_snapshot") or {}
    validation_chain_status = sector_constraint_snapshot.get("validation_chain_status") or {}
    cycle_stage_guess = sector_constraint_snapshot.get("cycle_stage_guess") or {}
    pricing_pressure_tag = sector_constraint_snapshot.get("pricing_pressure_tag") or {}
    key_blockers = [str(item) for item in (validation_chain_status.get("key_blockers") or []) if str(item).strip()]
    evidence_positive_points = [
        str(item) for item in (validation_chain_status.get("evidence_positive_points") or []) if str(item).strip()
    ]
    evidence_negative_points = [
        str(item) for item in (validation_chain_status.get("evidence_negative_points") or []) if str(item).strip()
    ]
    evidence_mixed_points = [
        str(item) for item in (validation_chain_status.get("evidence_mixed_points") or []) if str(item).strip()
    ]
    required_validation_points = [
        str(item) for item in (knowledge_constraint_brief.get("required_validation_points") or []) if str(item).strip()
    ]
    top_constraints = [str(item) for item in (knowledge_constraint_brief.get("top_constraints") or []) if str(item).strip()]

    evidence_polarity_parts: list[str] = []
    if evidence_positive_points:
        evidence_polarity_parts.append(f"偏正向线索集中在{','.join(evidence_positive_points[:3])}")
    if evidence_negative_points:
        evidence_polarity_parts.append(f"偏负向线索集中在{','.join(evidence_negative_points[:3])}")
    if evidence_mixed_points:
        evidence_polarity_parts.append(f"正反交织的验证项包括{','.join(evidence_mixed_points[:3])}")
    evidence_polarity_summary = (
        "；".join(evidence_polarity_parts)
        if evidence_polarity_parts
        else "当前赛道验证链还没有抽取出明确的证据极性摘要。"
    )

    stage_summary_parts = [
        _summary_or_text(sector_constraint_snapshot.get("sector_position"), ""),
        _summary_or_text(sector_constraint_snapshot.get("current_gap_focus"), ""),
        _summary_or_text(sector_constraint_snapshot.get("valuation_status"), ""),
        _summary_or_text(cycle_stage_guess, ""),
        _summary_or_text(pricing_pressure_tag, ""),
        _summary_or_text(validation_chain_status, ""),
    ]
    stage_summary = "；".join([part for part in stage_summary_parts if part])
    if key_blockers:
        stage_summary = f"{stage_summary}；当前关键卡点: {','.join(key_blockers[:3])}" if stage_summary else f"当前关键卡点: {','.join(key_blockers[:3])}"
    if not stage_summary:
        stage_summary = str(knowledge_constraint_brief.get("summary") or "当前缺少可直接复用的赛道约束摘要。")

    return {
        "status": str(sector_constraint_snapshot.get("status") or knowledge_constraint_brief.get("status") or "SKIPPED").upper(),
        "sector_position": sector_constraint_snapshot.get("sector_position"),
        "current_gap_focus": sector_constraint_snapshot.get("current_gap_focus"),
        "valuation_status": sector_constraint_snapshot.get("valuation_status"),
        "cycle_stage_guess": cycle_stage_guess,
        "pricing_pressure_tag": pricing_pressure_tag,
        "validation_tag": validation_chain_status.get("tag"),
        "key_blockers": key_blockers[:4],
        "evidence_positive_points": evidence_positive_points[:4],
        "evidence_negative_points": evidence_negative_points[:4],
        "evidence_mixed_points": evidence_mixed_points[:4],
        "required_validation_points": required_validation_points[:4],
        "top_constraints": top_constraints[:3],
        "recommended_expression": sector_constraint_snapshot.get("recommended_expression"),
        "summary": stage_summary,
        "evidence_polarity_summary": evidence_polarity_summary,
    }


def _build_market_priority_lists(candidate_limit: int = 3, scan_limit: int = 80) -> dict:
    latest_items = list_latest_predictions(limit=scan_limit)
    groups: dict[str, list[dict]] = {"A": [], "B": []}
    selected_candidates: list[tuple[str, dict]] = []
    fallback_candidates: list[tuple[str, dict]] = []
    seen_codes: set[str] = set()

    def _preferred_bucket(action_label: str) -> str | None:
        normalized = str(action_label or "").upper()
        if normalized in {"BUY", "ADD"}:
            return "A"
        if normalized in {"HOLD", "WATCH"}:
            return "B"
        return None

    for item in latest_items:
        security_code = str(item.get("security_code") or "").strip()
        if not security_code or security_code in seen_codes:
            continue
        seen_codes.add(security_code)

        preferred_bucket = _preferred_bucket(str(item.get("action_label") or ""))
        if preferred_bucket and len(groups[preferred_bucket]) + sum(
            1 for bucket, candidate in selected_candidates if bucket == preferred_bucket
        ) < candidate_limit:
            selected_candidates.append((preferred_bucket, item))
            continue
        fallback_candidates.append((preferred_bucket or "", item))

        if (
            sum(1 for bucket, _ in selected_candidates if bucket == "A") >= candidate_limit
            and sum(1 for bucket, _ in selected_candidates if bucket == "B") >= candidate_limit
        ):
            break

    for target_bucket in ("A", "B"):
        missing_count = candidate_limit - sum(1 for bucket, _ in selected_candidates if bucket == target_bucket)
        if missing_count <= 0:
            continue
        for fallback_bucket, item in fallback_candidates:
            if missing_count <= 0:
                break
            if any(str(existing.get("security_code") or "") == str(item.get("security_code") or "") for _, existing in selected_candidates):
                continue
            if target_bucket == "B" and fallback_bucket == "A":
                continue
            selected_candidates.append((target_bucket, item))
            missing_count -= 1

    for bucket, item in selected_candidates:
        security_code = str(item.get("security_code") or "").strip()
        if not security_code:
            continue

        pack = get_stock_decision_pack(
            security_code=security_code,
            feature_limit=3,
            evidence_limit=5,
            document_limit=5,
            include_knowledge_overlay=False,
            include_output_artifacts=False,
        )
        if pack is None:
            continue

        decision = pack.get("decision_summary") or {}
        trigger_plan = decision.get("trigger_plan") or {}
        same_bucket_priority = decision.get("same_bucket_priority") or {}
        guardrails = decision.get("fundamental_guardrails") or {}
        investment_thesis = decision.get("investment_thesis") or {}
        sector_constraint_snapshot = decision.get("sector_constraint_snapshot") or {}
        candidate_sector_brief = _build_market_candidate_sector_brief(decision)
        knowledge_action_pressure = investment_thesis.get("knowledge_action_pressure") or {}
        knowledge_verdict = investment_thesis.get("knowledge_verdict") or {}
        groups[bucket].append(
            {
                "security_code": security_code,
                "security_name": item.get("security_name"),
                "action_label": item.get("action_label"),
                "confidence_band": decision.get("confidence_band"),
                "ranking_score": item.get("ranking_score"),
                "p_up_20": item.get("p_up_20"),
                "risk_score": item.get("risk_score"),
                "trigger_state": trigger_plan.get("trigger_state"),
                "trigger_summary": trigger_plan.get("state_summary"),
                "current_bucket": trigger_plan.get("current_bucket"),
                "same_bucket_priority": same_bucket_priority,
                "fundamental_guardrail_group": same_bucket_priority.get("guardrail_group"),
                "fundamental_guardrail_summary": guardrails.get("summary"),
                "reason_summary": decision.get("reason_summary"),
                "knowledge_action_pressure_tag": knowledge_action_pressure.get("pressure_tag"),
                "knowledge_action_pressure_summary": knowledge_action_pressure.get("summary"),
                "knowledge_action_posture": knowledge_action_pressure.get("action_posture"),
                "knowledge_active_risk_rule_count": knowledge_verdict.get("active_risk_rule_count"),
                "sector_constraint_snapshot": sector_constraint_snapshot,
                "sector_candidate_brief": candidate_sector_brief,
                "sector_key_blockers": candidate_sector_brief.get("key_blockers"),
                "sector_evidence_positive_points": candidate_sector_brief.get("evidence_positive_points"),
                "sector_evidence_negative_points": candidate_sector_brief.get("evidence_negative_points"),
                "sector_evidence_mixed_points": candidate_sector_brief.get("evidence_mixed_points"),
                "sector_evidence_polarity_summary": candidate_sector_brief.get("evidence_polarity_summary"),
                "sector_summary": candidate_sector_brief.get("summary"),
            }
        )

    return {
        "a_bucket_priority_list": groups["A"],
        "b_bucket_priority_list": groups["B"],
    }


def _build_market_memory_record(
    *,
    market_investment_thesis: dict[str, Any],
    market_priority_lists: dict[str, Any],
) -> dict[str, Any]:
    breadth_snapshot = dict(market_investment_thesis.get("breadth_snapshot") or {})
    market_sector_validation = dict(market_investment_thesis.get("market_sector_validation") or {})
    a_bucket_list = list(market_priority_lists.get("a_bucket_priority_list") or [])
    b_bucket_list = list(market_priority_lists.get("b_bucket_priority_list") or [])
    return {
        "analysis_time": datetime.now().isoformat(),
        "as_of_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stance_tag": str(market_investment_thesis.get("stance_tag") or ""),
        "market_stance": str(market_investment_thesis.get("market_stance") or ""),
        "priority_ratio": float(breadth_snapshot.get("priority_ratio") or 0.0),
        "defensive_ratio": float(breadth_snapshot.get("defensive_ratio") or 0.0),
        "avg_ranking_score": float(breadth_snapshot.get("avg_ranking_score") or 0.0),
        "avg_risk_score": float(breadth_snapshot.get("avg_risk_score") or 0.0),
        "top_focus_codes": [
            str(item.get("security_code") or "").strip()
            for item in list(market_investment_thesis.get("top_focus") or [])[:5]
            if str(item.get("security_code") or "").strip()
        ],
        "a_bucket_codes": [
            str(item.get("security_code") or "").strip()
            for item in a_bucket_list[:5]
            if str(item.get("security_code") or "").strip()
        ],
        "b_bucket_codes": [
            str(item.get("security_code") or "").strip()
            for item in b_bucket_list[:5]
            if str(item.get("security_code") or "").strip()
        ],
        "common_blockers": _normalize_text_list(market_sector_validation.get("common_blockers"), limit=5),
        "common_negative_points": _normalize_text_list(market_sector_validation.get("common_negative_points"), limit=5),
        "dominant_cycle_tags": _normalize_text_list(market_sector_validation.get("dominant_cycle_tags"), limit=5),
        "summary": str(market_investment_thesis.get("market_stance") or ""),
    }


def _pick_previous_market_record(current_record: dict[str, Any], artifact_records: list[dict[str, Any]]) -> dict[str, Any] | None:
    dedupe_keys = [
        "stance_tag",
        "market_stance",
        "priority_ratio",
        "defensive_ratio",
        "avg_ranking_score",
        "avg_risk_score",
        "top_focus_codes",
        "summary",
    ]
    for record in artifact_records:
        if not isinstance(record, dict):
            continue
        if all(record.get(key) == current_record.get(key) for key in dedupe_keys):
            continue
        return record
    return None


def _build_market_delta_pack(
    *,
    current_record: dict[str, Any],
    artifact_records: list[dict[str, Any]],
) -> dict[str, Any]:
    if not current_record:
        return {
            "status": "UNAVAILABLE",
            "summary": "当前还缺少可对比的市场记忆。",
        }

    previous_record = _pick_previous_market_record(current_record, artifact_records)
    if previous_record is None:
        return {
            "status": "BASELINE",
            "summary": "当前还没有可用的上次市场基线，本次市场总览将作为后续对比起点。",
            "current_stance_tag": current_record.get("stance_tag"),
            "previous_record": None,
        }

    current_stance = str(current_record.get("stance_tag") or "UNKNOWN")
    previous_stance = str(previous_record.get("stance_tag") or "UNKNOWN")
    priority_ratio_delta = round(
        float(current_record.get("priority_ratio") or 0.0) - float(previous_record.get("priority_ratio") or 0.0),
        4,
    )
    defensive_ratio_delta = round(
        float(current_record.get("defensive_ratio") or 0.0) - float(previous_record.get("defensive_ratio") or 0.0),
        4,
    )
    ranking_delta = round(
        float(current_record.get("avg_ranking_score") or 0.0) - float(previous_record.get("avg_ranking_score") or 0.0),
        2,
    )
    risk_delta = round(
        float(current_record.get("avg_risk_score") or 0.0) - float(previous_record.get("avg_risk_score") or 0.0),
        2,
    )
    current_focus_codes = _normalize_text_list(current_record.get("top_focus_codes"), limit=5)
    previous_focus_codes = _normalize_text_list(previous_record.get("top_focus_codes"), limit=5)
    current_blockers = _normalize_text_list(current_record.get("common_blockers"), limit=5)
    previous_blockers = _normalize_text_list(previous_record.get("common_blockers"), limit=5)
    new_focus_codes = [code for code in current_focus_codes if code not in previous_focus_codes][:4]
    new_blockers = [item for item in current_blockers if item not in previous_blockers][:4]
    eased_blockers = [item for item in previous_blockers if item not in current_blockers][:4]
    stance_change_tag = "SHIFTED" if current_stance != previous_stance else "UNCHANGED"

    summary_parts = [
        f"相较上次 {previous_stance}，当前市场风格{('发生切换' if stance_change_tag == 'SHIFTED' else '整体延续')}为 {current_stance}。"
    ]
    if priority_ratio_delta > 0:
        summary_parts.append(f"优先关注比例上升 {abs(priority_ratio_delta):.2%}。")
    elif priority_ratio_delta < 0:
        summary_parts.append(f"优先关注比例回落 {abs(priority_ratio_delta):.2%}。")
    if defensive_ratio_delta > 0:
        summary_parts.append(f"防守占比提升 {abs(defensive_ratio_delta):.2%}。")
    elif defensive_ratio_delta < 0:
        summary_parts.append(f"防守占比下降 {abs(defensive_ratio_delta):.2%}。")
    if new_focus_codes:
        summary_parts.append(f"新增重点跟踪代码：{'、'.join(new_focus_codes[:3])}。")
    if new_blockers:
        summary_parts.append(f"新增市场卡点：{'、'.join(new_blockers[:2])}。")
    elif eased_blockers:
        summary_parts.append(f"缓和卡点：{'、'.join(eased_blockers[:2])}。")

    return {
        "status": "AVAILABLE",
        "summary": "".join(summary_parts),
        "stance_change_tag": stance_change_tag,
        "current_stance_tag": current_stance,
        "previous_stance_tag": previous_stance,
        "priority_ratio_delta": priority_ratio_delta,
        "defensive_ratio_delta": defensive_ratio_delta,
        "avg_ranking_score_delta": ranking_delta,
        "avg_risk_score_delta": risk_delta,
        "new_focus_codes": new_focus_codes,
        "new_blockers": new_blockers,
        "eased_blockers": eased_blockers,
        "previous_record": {
            "analysis_time": previous_record.get("analysis_time"),
            "as_of_time": previous_record.get("as_of_time"),
            "stance_tag": previous_stance,
            "market_stance": previous_record.get("market_stance"),
            "summary": previous_record.get("summary"),
        },
    }


def _build_market_investment_thesis(
    *,
    overview: dict,
    latest_pool: list[dict],
    focus_list: list[dict],
    market_priority_lists: dict,
    market_documents: list[RawDocumentItem],
    news_coverage_trend_pack: dict[str, Any] | None = None,
) -> dict:
    total_count = len(latest_pool)
    buy_add_count = sum(1 for item in latest_pool if item.get("action_label") in {"BUY", "ADD"})
    reduce_sell_count = sum(1 for item in latest_pool if item.get("action_label") in {"REDUCE", "SELL"})
    hold_watch_count = sum(1 for item in latest_pool if item.get("action_label") in {"HOLD", "WATCH"})
    avg_ranking_score = float(overview.get("avg_ranking_score") or 0.0)
    avg_risk_score = float(overview.get("avg_risk_score") or 0.0)
    priority_ratio = (buy_add_count / total_count) if total_count else 0.0
    defensive_ratio = (reduce_sell_count / total_count) if total_count else 0.0
    data_freshness_pack = _build_market_data_freshness_pack(
        documents=market_documents,
        news_coverage_trend_pack=news_coverage_trend_pack,
    )

    if priority_ratio >= 0.28 and avg_ranking_score >= 48 and avg_risk_score <= 0.48:
        market_stance = "偏进攻，可从 A 档优先关注名单里挑更强标的继续跟踪。"
        stance_tag = "RISK_ON"
    elif defensive_ratio >= 0.28 or avg_risk_score >= 0.58:
        market_stance = "偏防守，先控制风险暴露，不宜把榜单直接理解为全面进攻信号。"
        stance_tag = "DEFENSIVE"
    else:
        market_stance = "分化为主，适合精选少数高优先级标的，不适合大面积扩散。"
        stance_tag = "SELECTIVE"

    a_bucket_list = list(market_priority_lists.get("a_bucket_priority_list") or [])
    b_bucket_list = list(market_priority_lists.get("b_bucket_priority_list") or [])
    all_priority_items = a_bucket_list + b_bucket_list
    knowledge_pressure_counter = Counter(str(item.get("knowledge_action_pressure_tag") or "UNKNOWN") for item in all_priority_items)
    repeated_knowledge_pressures = [
        str(item.get("knowledge_action_pressure_summary") or "").strip()
        for item in all_priority_items
        if str(item.get("knowledge_action_pressure_summary") or "").strip()
    ]
    repeated_sector_summaries = [
        str(item.get("sector_summary") or "").strip()
        for item in all_priority_items
        if str(item.get("sector_summary") or "").strip()
    ]
    sector_blocker_counter: Counter[str] = Counter()
    sector_negative_counter: Counter[str] = Counter()
    sector_mixed_counter: Counter[str] = Counter()
    sector_positive_counter: Counter[str] = Counter()
    sector_validation_counter: Counter[str] = Counter()
    sector_cycle_counter: Counter[str] = Counter()
    sector_pricing_counter: Counter[str] = Counter()
    for item in all_priority_items:
        for blocker in item.get("sector_key_blockers") or []:
            normalized = str(blocker).strip()
            if normalized:
                sector_blocker_counter[normalized] += 1
        for point in item.get("sector_evidence_negative_points") or []:
            normalized = str(point).strip()
            if normalized:
                sector_negative_counter[normalized] += 1
        for point in item.get("sector_evidence_mixed_points") or []:
            normalized = str(point).strip()
            if normalized:
                sector_mixed_counter[normalized] += 1
        for point in item.get("sector_evidence_positive_points") or []:
            normalized = str(point).strip()
            if normalized:
                sector_positive_counter[normalized] += 1
        sector_candidate_brief = item.get("sector_candidate_brief") or {}
        validation_tag = str(sector_candidate_brief.get("validation_tag") or "").strip().upper()
        if validation_tag:
            sector_validation_counter[validation_tag] += 1
        cycle_tag = str((sector_candidate_brief.get("cycle_stage_guess") or {}).get("tag") or "").strip().upper()
        if cycle_tag:
            sector_cycle_counter[cycle_tag] += 1
        pricing_tag = str((sector_candidate_brief.get("pricing_pressure_tag") or {}).get("tag") or "").strip().upper()
        if pricing_tag:
            sector_pricing_counter[pricing_tag] += 1

    common_blockers = [name for name, _ in sector_blocker_counter.most_common(4)]
    common_negative_points = [name for name, _ in sector_negative_counter.most_common(4)]
    common_mixed_points = [name for name, _ in sector_mixed_counter.most_common(4)]
    common_positive_points = [name for name, _ in sector_positive_counter.most_common(4)]
    dominant_cycle_tags = [name for name, _ in sector_cycle_counter.most_common(3)]
    dominant_pricing_tags = [name for name, _ in sector_pricing_counter.most_common(3)]
    dominant_validation_tags = [name for name, _ in sector_validation_counter.most_common(3)]
    if knowledge_pressure_counter.get("HIGH", 0) >= 2 and stance_tag == "RISK_ON":
        stance_tag = "SELECTIVE"
        market_stance = "虽有进攻机会，但多只优先股票同时出现经验折价，整体更适合精选而不是扩散进攻。"
    market_knowledge_pressure = {
        "high_pressure_count": knowledge_pressure_counter.get("HIGH", 0),
        "mid_pressure_count": knowledge_pressure_counter.get("MID", 0),
        "low_pressure_count": knowledge_pressure_counter.get("LOW", 0),
        "dominant_view": (
            "优先候选里反复出现经验折价信号，市场机会更适合精选验证。"
            if knowledge_pressure_counter.get("HIGH", 0) >= 2
            else "优先候选的知识折价总体可控，但仍需逐只核兑现质量。"
        ),
        "sample_summaries": _dedupe_preserve_order(repeated_knowledge_pressures, 3),
    }
    market_sector_validation = {
        "common_blockers": common_blockers,
        "common_negative_points": common_negative_points,
        "common_mixed_points": common_mixed_points,
        "common_positive_points": common_positive_points,
        "dominant_cycle_tags": dominant_cycle_tags,
        "dominant_pricing_tags": dominant_pricing_tags,
        "dominant_validation_tags": dominant_validation_tags,
        "sample_sector_summaries": _dedupe_preserve_order(repeated_sector_summaries, 3),
        "dominant_view": (
            f"优先候选里重复出现的验证卡点集中在{','.join(common_blockers[:3])}，当前更适合围绕这些环节做精选验证。"
            if common_blockers
            else (
                f"优先候选里的偏负向验证项主要集中在{','.join(common_negative_points[:3])}，当前不宜把局部强势直接外推成全面兑现。"
                if common_negative_points
                else "优先候选的赛道卡点较分散，当前更像个股分化而不是单一行业逻辑全面共振。"
            )
        ),
    }
    top_focus = [
        {
            "security_code": item.get("security_code"),
            "security_name": item.get("security_name"),
            "action_label": item.get("action_label"),
            "ranking_score": item.get("ranking_score"),
            "focus_bucket": item.get("focus_bucket"),
        }
        for item in focus_list[:5]
    ]
    top_laggards = [
        {
            "security_code": item.get("security_code"),
            "security_name": item.get("security_name"),
            "action_label": item.get("action_label"),
            "ranking_score": item.get("ranking_score"),
            "risk_score": item.get("risk_score"),
        }
        for item in list(overview.get("bottom_ranked") or [])[:5]
    ]

    return {
        "stance_tag": stance_tag,
        "market_stance": market_stance,
        "breadth_snapshot": {
            "total_count": total_count,
            "buy_add_count": buy_add_count,
            "hold_watch_count": hold_watch_count,
            "reduce_sell_count": reduce_sell_count,
            "priority_ratio": round(priority_ratio, 4),
            "defensive_ratio": round(defensive_ratio, 4),
            "avg_ranking_score": avg_ranking_score,
            "avg_risk_score": avg_risk_score,
        },
        "priority_lane": {
            "a_bucket_count": len(a_bucket_list),
            "b_bucket_count": len(b_bucket_list),
            "a_bucket_focus": a_bucket_list[:3],
            "b_bucket_focus": b_bucket_list[:3],
        },
        "data_freshness_pack": data_freshness_pack,
        "market_knowledge_pressure": market_knowledge_pressure,
        "market_sector_validation": market_sector_validation,
        "top_focus": top_focus,
        "top_laggards": top_laggards,
        "llm_usage_contract": [
            "先用 stance_tag 和 breadth_snapshot 解释市场偏进攻、偏防守还是分化。",
            "若 data_freshness_pack.refresh_recommended=True，要先说明市场快讯/主题新闻的刷新建议，再给市场结论。",
            "若 data_freshness_pack.source_statuses.market_news 或 sector_theme_news 显示 missing/stale，要明确点出哪一层市场信息偏弱，不要笼统说新闻不足。",
            "若 data_freshness_pack.layer_gap_diagnosis.status=AVAILABLE，要优先点名当前哪一层又少又旧，哪些层只是轻度观察项。",
            "若 news_coverage_trend_pack.status=AVAILABLE，要补一句最近几次新闻刷新是持续偏薄还是阶段性修复。",
            "再用 priority_lane 和 top_focus 给出优先跟踪方向，不要只复述排行榜。",
            "若 market_knowledge_pressure.high_pressure_count 较高，要说明热点机会仍需经验折价，不能把局部强势扩写成全面乐观。",
            "若 market_sector_validation.common_blockers 或 common_negative_points 有重复项，要把它们当作市场级共性卡点写出来。",
            "解释 A/B 档个股时，优先引用 sector_candidate_brief.summary、sector_key_blockers 和 sector_evidence_polarity_summary，而不是只报分数。",
            "若 stance_tag=DEFENSIVE，要优先提示风险，不要把少数强股误写成全面市场机会。",
            "A/B 档优先名单只表示当前模型与规则下更值得跟踪，不等于实盘下单清单。",
        ],
    }


def _build_market_brief_template(*, market_investment_thesis: dict, market_priority_lists: dict) -> dict:
    sector_validation = market_investment_thesis.get("market_sector_validation") or {}
    data_freshness_pack = market_investment_thesis.get("data_freshness_pack") or {}
    news_coverage_trend_pack = market_investment_thesis.get("news_coverage_trend_pack") or {}
    layer_gap_diagnosis = data_freshness_pack.get("layer_gap_diagnosis") or {}
    market_memory_pack = market_investment_thesis.get("market_memory_pack") or {}
    market_delta_pack = market_memory_pack.get("market_delta_pack") or {}
    a_bucket_list = list(market_priority_lists.get("a_bucket_priority_list") or [])
    b_bucket_list = list(market_priority_lists.get("b_bucket_priority_list") or [])

    common_blockers = [str(item) for item in (sector_validation.get("common_blockers") or []) if str(item).strip()]
    common_negative_points = [
        str(item) for item in (sector_validation.get("common_negative_points") or []) if str(item).strip()
    ]
    dominant_cycle_tags = [str(item) for item in (sector_validation.get("dominant_cycle_tags") or []) if str(item).strip()]

    def _candidate_line(item: dict) -> str:
        code = str(item.get("security_code") or "").strip()
        name = str(item.get("security_name") or "").strip()
        action_label = str(item.get("action_label") or "").strip()
        tier = str((item.get("same_bucket_priority") or {}).get("priority_tier") or "").strip()
        sector_summary = str(item.get("sector_summary") or "").strip()
        blocker_text = ",".join(str(point).strip() for point in (item.get("sector_key_blockers") or []) if str(point).strip())
        reason_summary = str(item.get("reason_summary") or "").strip()

        parts = [part for part in [sector_summary, reason_summary] if part]
        detail = "；".join(parts[:2])
        if blocker_text:
            detail = f"{detail}；卡点: {blocker_text}" if detail else f"卡点: {blocker_text}"

        head = " ".join(part for part in [code, name, action_label] if part).strip()
        if tier:
            head = f"{head} [{tier}]"
        return f"- {head}: {detail or '补充同档优先级原因和赛道验证链说明'}"

    a_bucket_lines = [_candidate_line(item) for item in a_bucket_list[:3]]
    b_bucket_lines = [_candidate_line(item) for item in b_bucket_list[:3]]

    market_verdict = str(market_investment_thesis.get("market_stance") or "").strip()
    dominant_view = str(sector_validation.get("dominant_view") or "").strip()
    blocker_summary = "、".join(common_blockers[:3]) if common_blockers else "暂无明显重复 blockers"
    negative_summary = "、".join(common_negative_points[:3]) if common_negative_points else "暂无明显重复负向验证项"
    cycle_summary = "、".join(dominant_cycle_tags[:3]) if dominant_cycle_tags else "暂无主导周期阶段标签"
    a_brief_lines = [
        f"- {str(item.get('security_code') or '').strip()} {str(item.get('security_name') or '').strip()}: {str(item.get('sector_summary') or item.get('reason_summary') or '').strip() or '补充关注理由'}"
        for item in a_bucket_list[:2]
    ]
    b_brief_lines = [
        f"- {str(item.get('security_code') or '').strip()} {str(item.get('security_name') or '').strip()}: {str(item.get('sector_summary') or item.get('reason_summary') or '').strip() or '补充跟踪理由'}"
        for item in b_bucket_list[:2]
    ]

    standard_plain_text_template = "\n".join(
        [
            "市场结论：",
            f"- 风格判断：{market_verdict or '引用 market_investment_thesis.market_stance'}",
            "- 广度说明：引用 breadth_snapshot 的优先比例、风险均值和防守比例",
            f"- 新闻刷新：{data_freshness_pack.get('summary') or '引用 data_freshness_pack.summary'}",
            f"- 覆盖趋势：{news_coverage_trend_pack.get('summary') or '引用 news_coverage_trend_pack.summary'}",
            f"- 分层趋势：{news_coverage_trend_pack.get('layer_trend_summary') or '引用 news_coverage_trend_pack.layer_trend_summary'}",
            f"- 层级缺口：{layer_gap_diagnosis.get('summary') or '引用 data_freshness_pack.layer_gap_diagnosis.summary'}",
            f"- 与上次相比：{market_delta_pack.get('summary') or '引用 market_memory_pack.market_delta_pack.summary'}",
            f"- 刷新建议：{data_freshness_pack.get('recommended_action') or '引用 data_freshness_pack.recommended_action'}",
            "",
            "共性赛道卡点：",
            f"- 共性 blockers：{blocker_summary}",
            f"- 共性负向验证项：{negative_summary}",
            f"- 主导周期阶段：{cycle_summary}",
            f"- 收束判断：{dominant_view or '引用 market_sector_validation.dominant_view'}",
            "",
            "A档优先关注：",
            *(a_bucket_lines or ["- 暂无 A 档优先候选"]),
            "",
            "B档优先跟踪：",
            *(b_bucket_lines or ["- 暂无 B 档优先候选"]),
            "",
            "风险与限制：",
            "- 说明文本证据仍是部分覆盖，不能替代量价与特征主链路",
            "- 说明候选名单是结构化跟踪优先级，不是实盘下单清单",
        ]
    )
    brief_plain_text_template = "\n".join(
        [
            "市场快报：",
            f"- 风格判断：{market_verdict or '引用 market_investment_thesis.market_stance'}",
            f"- 新闻刷新：{data_freshness_pack.get('summary') or '引用 data_freshness_pack.summary'}",
            f"- 覆盖趋势：{news_coverage_trend_pack.get('summary') or '引用 news_coverage_trend_pack.summary'}",
            f"- 分层趋势：{news_coverage_trend_pack.get('layer_trend_summary') or '引用 news_coverage_trend_pack.layer_trend_summary'}",
            f"- 层级缺口：{layer_gap_diagnosis.get('summary') or '引用 data_freshness_pack.layer_gap_diagnosis.summary'}",
            f"- 与上次相比：{market_delta_pack.get('summary') or '引用 market_memory_pack.market_delta_pack.summary'}",
            f"- 共性卡点：{dominant_view or blocker_summary or '引用 market_sector_validation.dominant_view'}",
            "A档关注：",
            *(a_brief_lines or ["- 暂无 A 档优先候选"]),
            "B档跟踪：",
            *(b_brief_lines or ["- 暂无 B 档优先候选"]),
            "- 风险提示：名单是结构化跟踪优先级，不是实盘下单清单。",
        ]
    )
    modes = {
        "brief": {
            "mode": "brief",
            "scene": "微信群快报/晨会一句话摘要",
            "writing_order": [
                "市场快报",
                "A档关注",
                "B档跟踪",
                "风险提示",
            ],
            "section_blueprint": [
                {
                    "section": "市场快报",
                    "instruction": "用最短篇幅概括 market_stance、dominant_view 和 1 到 2 个共性卡点。",
                    "required_fields": [
                        "market_investment_thesis.market_stance",
                        "market_investment_thesis.market_sector_validation.dominant_view",
                        "market_investment_thesis.market_sector_validation.common_blockers",
                    ],
                },
                {
                    "section": "A档关注",
                    "instruction": "最多点 1 到 2 只 A 档候选，只保留最核心赛道摘要。",
                    "required_fields": [
                        "market_priority_lists.a_bucket_priority_list",
                        "sector_summary",
                    ],
                },
                {
                    "section": "B档跟踪",
                    "instruction": "最多点 1 到 2 只 B 档候选，强调继续验证而非直接上调。",
                    "required_fields": [
                        "market_priority_lists.b_bucket_priority_list",
                        "sector_summary",
                    ],
                },
                {
                    "section": "风险提示",
                    "instruction": "始终保留一句名单边界说明，避免写成交易指令。",
                    "required_fields": [
                        "market_priority_lists",
                    ],
                },
            ],
            "plain_text_template": brief_plain_text_template,
        },
        "standard": {
            "mode": "standard",
            "scene": "Dify 市场总览/晨会扫描",
            "writing_order": [
                "市场结论",
                "共性赛道卡点",
                "A档优先关注",
                "B档优先跟踪",
                "风险与限制",
            ],
            "section_blueprint": [
                {
                    "section": "市场结论",
                    "instruction": "先引用 market_investment_thesis.stance_tag、market_stance、breadth_snapshot 和 data_freshness_pack，判断市场偏进攻、防守还是分化，并交代是否应先刷新。",
                    "required_fields": [
                        "market_investment_thesis.stance_tag",
                        "market_investment_thesis.market_stance",
                        "market_investment_thesis.breadth_snapshot",
                        "market_investment_thesis.data_freshness_pack",
                    ],
                },
                {
                    "section": "共性赛道卡点",
                    "instruction": "优先提炼 market_sector_validation 的 common_blockers、common_negative_points、dominant_cycle_tags 和 dominant_view。",
                    "required_fields": [
                        "market_investment_thesis.market_sector_validation.common_blockers",
                        "market_investment_thesis.market_sector_validation.common_negative_points",
                        "market_investment_thesis.market_sector_validation.dominant_cycle_tags",
                        "market_investment_thesis.market_sector_validation.dominant_view",
                    ],
                },
                {
                    "section": "A档优先关注",
                    "instruction": "逐只解释 A 档候选，优先引用 same_bucket_priority.summary、sector_summary、sector_key_blockers。",
                    "required_fields": [
                        "market_priority_lists.a_bucket_priority_list",
                        "same_bucket_priority.summary",
                        "sector_summary",
                        "sector_key_blockers",
                    ],
                },
                {
                    "section": "B档优先跟踪",
                    "instruction": "逐只解释 B 档候选，说明为何仍需跟踪验证而不是直接上调。",
                    "required_fields": [
                        "market_priority_lists.b_bucket_priority_list",
                        "same_bucket_priority.summary",
                        "sector_summary",
                        "sector_evidence_negative_points",
                    ],
                },
                {
                    "section": "风险与限制",
                    "instruction": "明确说明文本证据覆盖边界、样本限制，以及候选名单不等于交易指令。",
                    "required_fields": [
                        "market_investment_thesis.market_knowledge_pressure",
                        "market_priority_lists",
                    ],
                },
            ],
            "plain_text_template": standard_plain_text_template,
        },
    }

    return {
        "status": "READY",
        "template_name": "MARKET_SCAN_BRIEF_V1",
        "scene": "晨会快报/市场扫描",
        "preferred_mode": "standard",
        "available_modes": ["brief", "standard"],
        "writing_order": list(modes["standard"]["writing_order"]),
        "section_blueprint": list(modes["standard"]["section_blueprint"]),
        "filled_outline": {
            "market_verdict": market_verdict,
            "common_blockers": common_blockers[:4],
            "common_negative_points": common_negative_points[:4],
            "dominant_cycle_tags": dominant_cycle_tags[:4],
            "a_bucket_focus_lines": a_bucket_lines,
            "b_bucket_focus_lines": b_bucket_lines,
        },
        "modes": modes,
        "plain_text_template": standard_plain_text_template,
    }


def get_market_analysis_pack(
    top_limit: int = 10,
    bottom_limit: int = 10,
    output_mode: str | None = None,
) -> dict:
    overview = get_prediction_overview(top_limit=top_limit, bottom_limit=bottom_limit)
    news_observability_pack = _build_news_observability_pack()
    news_coverage_trend_pack = dict(news_observability_pack.get("news_coverage_trend_pack") or {})
    latest_pool = list_latest_predictions(limit=100)
    focus_list = list_focus_predictions(limit=min(top_limit, 20))
    market_priority_lists = _build_market_priority_lists(candidate_limit=min(3, max(1, top_limit // 3 or 1)))
    market_documents = list_market_documents(limit=24)
    market_investment_thesis = _build_market_investment_thesis(
        overview=overview,
        latest_pool=latest_pool,
        focus_list=focus_list,
        market_priority_lists=market_priority_lists,
        market_documents=market_documents,
        news_coverage_trend_pack=news_coverage_trend_pack,
    )
    market_investment_thesis["news_coverage_trend_pack"] = news_coverage_trend_pack
    market_memory_record = _build_market_memory_record(
        market_investment_thesis=market_investment_thesis,
        market_priority_lists=market_priority_lists,
    )
    market_memory_write = append_market_memory_record(market_memory_record)
    market_memory_records = list_market_memory_artifacts(limit=6)
    market_delta_pack = _build_market_delta_pack(
        current_record=market_memory_record,
        artifact_records=market_memory_records,
    )
    market_memory_pack = {
        "status": "AVAILABLE",
        "summary": "市场总览记忆已启用，可直接比较本次市场风格与上次扫描结果的差异。",
        "market_memory_record": market_memory_record,
        "market_delta_pack": market_delta_pack,
        "artifact_write": market_memory_write,
        "artifact_status": str(market_memory_write.get("status") or "UNKNOWN"),
        "artifact_records": market_memory_records,
    }
    if market_delta_pack.get("status") == "AVAILABLE":
        market_memory_pack["summary"] = str(market_delta_pack.get("summary") or market_memory_pack["summary"])
    market_investment_thesis["market_memory_pack"] = market_memory_pack
    market_brief_template = _build_market_brief_template(
        market_investment_thesis=market_investment_thesis,
        market_priority_lists=market_priority_lists,
    )
    selected_output_mode, selected_output_template = _select_template_mode(market_brief_template, output_mode)
    return {
        "tool_readiness": get_tool_readiness_overview(),
        "news_observability_pack": news_observability_pack,
        "news_coverage_trend_pack": news_coverage_trend_pack,
        "prediction_overview": overview,
        "focus_list": focus_list,
        "leaderboard_top": list_prediction_leaderboard(limit=top_limit, ascending=False),
        "leaderboard_bottom": list_prediction_leaderboard(limit=bottom_limit, ascending=True),
        "market_priority_lists": market_priority_lists,
        "market_investment_thesis": market_investment_thesis,
        "market_memory_pack": market_memory_pack,
        "market_delta_pack": market_delta_pack,
        "market_brief_template": market_brief_template,
        "market_documents_snapshot": {
            "count": len(market_documents),
            "doc_type_mix": dict(Counter(item.doc_type for item in market_documents)),
            "source_name_top": dict(Counter(item.source_name for item in market_documents).most_common(5)),
        },
        "requested_output_mode": output_mode,
        "selected_output_mode": selected_output_mode,
        "selected_output_template": selected_output_template,
        "pool_snapshot": {
            "count": len(latest_pool),
            "buy_add_count": sum(1 for item in latest_pool if item["action_label"] in {"BUY", "ADD"}),
            "hold_watch_count": sum(1 for item in latest_pool if item["action_label"] in {"HOLD", "WATCH"}),
            "reduce_sell_count": sum(1 for item in latest_pool if item["action_label"] in {"REDUCE", "SELL"}),
        },
        "llm_instructions": {
            "goal": "基于预测池、重点股票清单和工具就绪度生成市场总览",
            "must_call_tools": [
                "先读取 tool_readiness",
                "再读取 market_overview",
            ],
            "do": [
                "先看 market_investment_thesis.stance_tag、market_stance 和 breadth_snapshot 判断市场风格",
                "可结合 news_observability_pack 判断最近一次刷新产出的类型和来源是否足够支撑当前市场结论",
                "若 news_coverage_trend_pack.status=AVAILABLE，要进一步说明最近几次刷新是持续偏薄还是已经修复，避免只盯住单次结果。",
                "若 news_coverage_trend_pack.layer_trends 可用，要优先点明市场快讯层、公告层、研报层中哪一层在持续偏薄。",
                "若 market_brief_template 可用，优先使用 selected_output_mode 对应模板；未显式指定时再按 preferred_mode 回退，默认使用 modes.standard，用户要求短版快报时切到 modes.brief",
                "若 market_memory_pack.market_delta_pack.status=AVAILABLE，优先说明市场风格相较上次是延续还是切换，并交代优先关注比例、防守比例和新增市场卡点的变化。",
                "再看 focus_list 与 market_priority_lists 提炼最值得跟踪的股票",
                "若 market_sector_validation 可用，优先提炼共性 blockers、负向验证项和主导周期阶段，避免市场总结只剩名单播报",
                "若 market_priority_lists 可用，优先给出 A 档优先关注名单和 B 档优先跟踪名单",
                "若 market_investment_thesis.data_freshness_pack.refresh_recommended=True，要先说明当前市场快讯/主题新闻覆盖偏弱，建议先刷新新闻管道",
                "若 market_investment_thesis.data_freshness_pack.source_statuses.market_news 或 sector_theme_news 显示 missing/stale，要指出缺的是哪一层市场信息",
                "解释名单时要引用 same_bucket_priority.summary、fundamental_guardrail_group、reason_summary 和 sector_summary",
                "若存在 sector_key_blockers 或 sector_evidence_negative_points，必须交代当前验证链卡点，不能把候选名单写成无条件乐观清单",
                "明确说明当前文本证据仍是部分覆盖，不能替代量价与特征主链路",
            ],
            "dont": [
                "不要把市场总览直接解释成确定性的买卖建议",
                "不要忽略样本覆盖限制和证据稀缺问题",
                "不要把 A/B 档优先名单误写成确定性的实盘下单清单",
            ],
            "output_sections": [
                "市场结论: 当前偏强、偏弱还是分化",
                "重点方向: market_investment_thesis、focus_list、风格特征、共性赛道卡点",
                "优先关注名单: A档优先关注、B档优先跟踪、每只票的同档优先级原因、赛道验证链卡点与证据极性",
                "风险与限制: 文本证据覆盖不足、样本边界、不可直接替代交易系统",
            ],
            "preferred_template": "market_brief_template.modes.standard.plain_text_template",
            "alternative_template": "market_brief_template.modes.brief.plain_text_template",
            "selected_output_mode": selected_output_mode,
            "selected_template_path": f"market_brief_template.modes.{selected_output_mode}.plain_text_template",
        },
    }


def get_dify_tool_manifest(base_url: str = "http://127.0.0.1:8000") -> dict:
    return {
        "version": "v1",
        "status": "READY_TO_CONNECT",
        "base_url": base_url.rstrip("/"),
        "connection_recommendation": {
            "mode": "HTTP custom tools",
            "primary_pattern": "工具调用优先，LLM 负责汇总解释",
            "do_not_use": "不要让 Dify 直接脱离工具读取零散新闻后自行预测",
            "preferred_observability": "先读取 tool_readiness.news_observability_pack，再决定是否先刷新新闻",
        },
        "tools": [
            {
                "name": "tool_readiness",
                "method": "GET",
                "path": "/api/analysis/tool-readiness",
                "purpose": "获取工具就绪度、数据覆盖、最近一次新闻刷新观测摘要和当前限制",
                "required_params": [],
            },
            {
                "name": "market_overview",
                "method": "GET",
                "path": "/api/analysis/market-overview",
                "purpose": "获取市场总览包、重点股票、排行榜，以及市场级新闻时效与覆盖判断",
                "required_params": [],
                "optional_params": {"top_limit": 10, "bottom_limit": 10, "output_mode": "standard"},
            },
            {
                "name": "stock_decision_pack",
                "method": "GET",
                "path": "/api/analysis/decision-pack",
                "purpose": "获取单股决策包，包含新闻覆盖观测、刷新建议与适合大模型直接分析的结构化输入",
                "required_params": ["security_code"],
                "optional_params": {
                    "feature_limit": 5,
                    "evidence_limit": 10,
                    "document_limit": 10,
                    "include_knowledge_overlay": True,
                    "output_mode": "standard",
                },
            },
            {
                "name": "stock_analysis_pack",
                "method": "GET",
                "path": "/api/analysis/stock/{security_code}",
                "purpose": "获取单股分析包，包含更完整的预测、特征、证据与文档",
                "required_params": ["security_code"],
                "optional_params": {"feature_limit": 5, "evidence_limit": 10, "document_limit": 10},
            },
            {
                "name": "analysis_memory",
                "method": "GET",
                "path": "/api/analysis/analysis-memory",
                "purpose": "轻量读取某只股票最近已落盘的分析记忆工件，用于比较本次判断与历史判断是否发生变化",
                "required_params": ["security_code"],
                "optional_params": {"limit": 10},
            },
            {
                "name": "market_memory",
                "method": "GET",
                "path": "/api/analysis/market-memory",
                "purpose": "轻量读取最近几次市场总览记忆工件，用于比较当前市场风格与上次扫描结果的差异",
                "required_params": [],
                "optional_params": {"limit": 10},
            },
            {
                "name": "refresh_news_pipeline",
                "method": "POST",
                "path": "/api/tasks/refresh-news-pipeline",
                "purpose": "刷新新闻、公告、研报并执行证据抽取；成功后可在结果中读取 news_ingest_summary 观察采集结构",
                "required_params": [],
                "optional_params": {
                    "news_limit": 40,
                    "evidence_limit": 100,
                    "backend_override": "rule",
                    "wait_for_completion": False,
                },
            },
            {
                "name": "cleanup_local_data",
                "method": "POST",
                "path": "/api/tasks/cleanup-local-data",
                "purpose": "按 retention 策略清理旧新闻、缓存、日志和多余 artifacts",
                "required_params": [],
                "optional_params": {"dry_run": True},
            },
        ],
        "recommended_workflows": {
            "market_brief": [
                "tool_readiness",
                "market_overview",
            ],
            "single_stock_analysis": [
                "stock_decision_pack",
                "analysis_memory",
                "stock_analysis_pack",
            ],
            "refresh_then_analyze": [
                "refresh_news_pipeline",
                "stock_decision_pack",
            ],
            "maintenance_cleanup": [
                "cleanup_local_data",
            ],
        },
    }
