from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from typing import Any

import httpx

from shared.config import settings
from services.extraction.rule_extractor import ExtractedEvidence


def _extract_json_block(text: str) -> dict | list | None:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else text.strip()
    if not candidate:
        return None
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start = min((idx for idx in (candidate.find("{"), candidate.find("[")) if idx != -1), default=-1)
        if start == -1:
            return None
        trimmed = candidate[start:]
        for end in range(len(trimmed), 0, -1):
            try:
                return json.loads(trimmed[:end])
            except json.JSONDecodeError:
                continue
    return None


def _build_prompt(source_name: str, publish_time: datetime | None, content: str) -> str:
    publish_text = publish_time.isoformat() if publish_time else ""
    return f"""
你是股票研投系统里的事件抽取器。请从下面新闻中抽取和股票价格相关的结构化事件。

输出要求：
1. 只返回 JSON，不要输出解释文字。
2. JSON 格式为：
{{
  "items": [
    {{
      "event_type": "earnings|policy|order|capacity|litigation|industry|finance",
      "event_subtype": "字符串",
      "polarity": "POS|NEG|NEU",
      "impact_strength": 0 到 1 之间的小数,
      "impact_horizon": "SHORT|MID|LONG",
      "confidence": 0 到 1 之间的小数,
      "evidence_span": "原文中的关键句",
      "facts": {{"percentages": [], "amounts": [], "keywords": []}}
    }}
  ]
}}
3. 如果没有可抽取事件，返回 {{"items":[]}}。
4. evidence_span 必须来自原文。

来源：{source_name}
发布时间：{publish_text}
正文：
{content[:4000]}
""".strip()


def validate_dify_settings() -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    api_mode = settings.dify_api_mode.lower().strip()
    if not settings.dify_base_url:
        errors.append("缺少 DIFY_BASE_URL")
    if not settings.dify_api_key:
        errors.append("缺少 DIFY_API_KEY")
    if api_mode not in {"workflow", "chat"}:
        errors.append("DIFY_API_MODE 只能是 workflow 或 chat")
    if api_mode == "workflow" and not settings.dify_workflow_endpoint:
        errors.append("workflow 模式缺少 DIFY_WORKFLOW_ENDPOINT")
    if api_mode == "chat" and not settings.dify_chat_endpoint:
        errors.append("chat 模式缺少 DIFY_CHAT_ENDPOINT")
    if not settings.dify_extract_response_key:
        warnings.append("DIFY_EXTRACT_RESPONSE_KEY 为空，系统会尝试自动猜测返回字段")
    return {
        "ok": not errors,
        "api_mode": api_mode,
        "base_url": settings.dify_base_url,
        "response_key": settings.dify_extract_response_key,
        "errors": errors,
        "warnings": warnings,
    }


def _build_request_payload(source_name: str, publish_time: datetime | None, content: str) -> tuple[str, dict]:
    prompt = _build_prompt(source_name, publish_time, content)
    base_url = settings.dify_base_url.rstrip("/")
    if settings.dify_api_mode.lower() == "chat":
        url = f"{base_url}{settings.dify_chat_endpoint}"
        body = {
            "inputs": {
                "source_name": source_name,
                "publish_time": publish_time.isoformat() if publish_time else None,
                "content": content[:4000],
            },
            "query": prompt,
            "response_mode": "blocking",
            "user": settings.dify_user_id,
        }
    else:
        url = f"{base_url}{settings.dify_workflow_endpoint}"
        body = {
            "inputs": {
                "source_name": source_name,
                "publish_time": publish_time.isoformat() if publish_time else None,
                "content": content[:4000],
                "prompt": prompt,
            },
            "response_mode": "blocking",
            "user": settings.dify_user_id,
        }
    return url, body


def run_dify_sample_extraction(
    *,
    source_name: str = "公司公告",
    publish_time: datetime | None = None,
    content: str = "公司公告称，新签订3.2亿元订单并计划推进扩产，预计对未来利润产生积极影响。",
) -> dict[str, Any]:
    validation = validate_dify_settings()
    if not validation["ok"]:
        return {
            "ok": False,
            "stage": "config",
            "validation": validation,
            "error": "Dify 配置不完整",
        }

    try:
        url, body = _build_request_payload(source_name, publish_time, content)
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            response = client.post(
                url,
                headers={
                    "Authorization": f"Bearer {settings.dify_api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
            response.raise_for_status()
            payload = response.json()
        parsed = _parse_response_payload(payload)
        items = parsed if isinstance(parsed, list) else (parsed.get("items") if isinstance(parsed, dict) else None)
        item_count = len(items) if isinstance(items, list) else 0
        return {
            "ok": parsed is not None,
            "stage": "request",
            "validation": validation,
            "item_count": item_count,
            "parsed_preview": parsed,
        }
    except Exception as exc:
        return {
            "ok": False,
            "stage": "request",
            "validation": validation,
            "error": str(exc),
        }


def _parse_response_payload(payload: dict) -> dict | list | None:
    response_key = settings.dify_extract_response_key
    if response_key and isinstance(payload.get(response_key), (dict, list)):
        return payload[response_key]
    if response_key and isinstance(payload.get(response_key), str):
        parsed = _extract_json_block(payload[response_key])
        if parsed is not None:
            return parsed

    data = payload.get("data")
    if isinstance(data, dict):
        outputs = data.get("outputs")
        if isinstance(outputs, dict):
            if response_key and isinstance(outputs.get(response_key), (dict, list)):
                return outputs[response_key]
            if response_key and isinstance(outputs.get(response_key), str):
                parsed = _extract_json_block(outputs[response_key])
                if parsed is not None:
                    return parsed
            for value in outputs.values():
                if isinstance(value, (dict, list)):
                    return value
                if isinstance(value, str):
                    parsed = _extract_json_block(value)
                    if parsed is not None:
                        return parsed

        answer = data.get("answer")
        if isinstance(answer, str):
            parsed = _extract_json_block(answer)
            if parsed is not None:
                return parsed

    answer = payload.get("answer")
    if isinstance(answer, str):
        return _extract_json_block(answer)
    return None


def _normalize_item(item: dict, source_name: str, publish_time: datetime | None) -> ExtractedEvidence | None:
    evidence_span = str(item.get("evidence_span") or "").strip()
    if not evidence_span:
        return None
    event_type = str(item.get("event_type") or "industry").strip() or "industry"
    event_subtype = str(item.get("event_subtype") or event_type).strip() or event_type
    polarity = str(item.get("polarity") or "NEU").upper()
    if polarity not in {"POS", "NEG", "NEU"}:
        polarity = "NEU"
    impact_horizon = str(item.get("impact_horizon") or "MID").upper()
    if impact_horizon not in {"SHORT", "MID", "LONG"}:
        impact_horizon = "MID"
    facts = item.get("facts") if isinstance(item.get("facts"), dict) else {}

    return ExtractedEvidence(
        evidence_uuid=uuid.uuid4().hex,
        event_type=event_type,
        event_subtype=event_subtype,
        polarity=polarity,
        impact_strength=max(0.0, min(1.0, float(item.get("impact_strength") or 0.5))),
        impact_horizon=impact_horizon,
        confidence=max(0.0, min(1.0, float(item.get("confidence") or 0.6))),
        source_weight=0.70 if source_name else 0.60,
        evidence_span=evidence_span[:500],
        fact_json={
            "publish_time": publish_time.isoformat() if publish_time else None,
            "facts": facts,
            "backend": "dify",
        },
        extract_model=f"dify-{settings.llm_model_name}",
        extract_version="dify_v1",
    )


def extract_evidence_via_dify(
    *,
    source_name: str,
    publish_time: datetime | None,
    content: str,
) -> list[ExtractedEvidence]:
    validation = validate_dify_settings()
    if not validation["ok"]:
        raise RuntimeError("; ".join(validation["errors"]))
    url, body = _build_request_payload(source_name, publish_time, content)

    with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
        response = client.post(
            url,
            headers={
                "Authorization": f"Bearer {settings.dify_api_key}",
                "Content-Type": "application/json",
            },
            json=body,
        )
        response.raise_for_status()
        payload = response.json()

    parsed = _parse_response_payload(payload)
    if parsed is None:
        raise RuntimeError("Dify 返回中未解析到结构化 JSON")

    if isinstance(parsed, list):
        raw_items = parsed
    elif isinstance(parsed, dict):
        raw_items = parsed.get("items") or []
    else:
        raw_items = []

    extracted: list[ExtractedEvidence] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        normalized = _normalize_item(item, source_name, publish_time)
        if normalized is not None:
            extracted.append(normalized)
    return extracted
