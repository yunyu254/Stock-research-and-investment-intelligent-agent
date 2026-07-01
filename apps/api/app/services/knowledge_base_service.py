from __future__ import annotations

import http.client
import json
import math
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib import error, request

from apps.api.app.schemas.knowledge_base import (
    KnowledgeSearchItem,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)
from shared.config import settings


class KnowledgeBaseSearchError(RuntimeError):
    pass


def _is_connection_refused_message(message: str) -> bool:
    normalized = str(message or "").lower()
    return "10061" in normalized or "actively refused" in normalized or "积极拒绝" in normalized


def _remote_kb_circuit_open() -> bool:
    return time.monotonic() < REMOTE_KB_UNAVAILABLE_UNTIL


def _mark_remote_kb_unavailable(reason: str) -> None:
    global REMOTE_KB_UNAVAILABLE_UNTIL, REMOTE_KB_LAST_ERROR
    REMOTE_KB_UNAVAILABLE_UNTIL = time.monotonic() + REMOTE_KB_COOLDOWN_SECONDS
    REMOTE_KB_LAST_ERROR = str(reason or "").strip()


def _clear_remote_kb_unavailable() -> None:
    global REMOTE_KB_UNAVAILABLE_UNTIL, REMOTE_KB_LAST_ERROR
    REMOTE_KB_UNAVAILABLE_UNTIL = 0.0
    REMOTE_KB_LAST_ERROR = ""


PROJECT_ROOT = Path(__file__).resolve().parents[4]
KB_CARD_ROOT = PROJECT_ROOT / "docs" / "knowledge_base" / "v1"
CARD_SKIP_NAMES = {"round1_index.md"}
TOKEN_SPLIT_RE = re.compile(r"[，。；：、！？,.!?\s/()（）\[\]\-]+")
FIELD_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_./-]*)`")
REMOTE_KB_UNAVAILABLE_UNTIL = 0.0
REMOTE_KB_LAST_ERROR = ""
REMOTE_KB_COOLDOWN_SECONDS = 60.0


def _normalize_backend_mode() -> str:
    mode = settings.knowledge_base_search_backend.strip().lower()
    if mode not in {"auto", "remote", "local"}:
        raise KnowledgeBaseSearchError(
            "KNOWLEDGE_BASE_SEARCH_BACKEND 仅支持 auto、remote、local。"
        )
    return mode


def _resolve_index_file(doc_target: str) -> Path:
    base_dir = settings.vector_output_dir
    if doc_target == "cards":
        return base_dir / "kb_cards_v1.jsonl"
    if doc_target == "evidence":
        return base_dir / "kb_evidence_v1.jsonl"
    raise KnowledgeBaseSearchError(f"不支持的检索目标: {doc_target}")


@lru_cache(maxsize=8)
def _load_rows_cached(file_path_str: str, mtime_ns: int) -> list[dict[str, Any]]:
    file_path = Path(file_path_str)
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def _load_rows(file_path: Path) -> list[dict[str, Any]]:
    if not file_path.exists():
        raise KnowledgeBaseSearchError(
            f"未找到向量索引文件: {file_path}. 请先运行 build_kb_vector_index.py 生成 JSONL 索引。"
        )
    stat = file_path.stat()
    return _load_rows_cached(str(file_path), stat.st_mtime_ns)


def _normalize_markdown(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\ufeff", "")).strip()


def _extract_title(markdown_text: str, fallback: str) -> str:
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or fallback
    return fallback


def _extract_card_fields(markdown_text: str) -> list[str]:
    return sorted({match.group(1) for match in FIELD_RE.finditer(markdown_text)})


@lru_cache(maxsize=1)
def _load_local_card_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not KB_CARD_ROOT.exists():
        return rows
    for file_path in sorted(KB_CARD_ROOT.rglob("*.md")):
        if file_path.name in CARD_SKIP_NAMES:
            continue
        raw_text = file_path.read_text(encoding="utf-8")
        rows.append(
            {
                "id": str(file_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "doc_type": "knowledge_card",
                "title": _extract_title(raw_text, file_path.stem),
                "text": _normalize_markdown(raw_text),
                "metadata": {
                    "category": file_path.parent.name,
                    "source_path": str(file_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "mapped_fields": _extract_card_fields(raw_text),
                },
            }
        )
    return rows


def _tokenize_lexical_text(text: str) -> set[str]:
    normalized = _normalize_markdown(text).lower()
    tokens: set[str] = set()
    for part in TOKEN_SPLIT_RE.split(normalized):
        part = part.strip()
        if not part:
            continue
        if re.fullmatch(r"[a-z0-9_./]+", part):
            if len(part) >= 2:
                tokens.add(part)
            continue
        if re.search(r"[\u4e00-\u9fff]", part):
            compact = re.sub(r"[^\u4e00-\u9fff]", "", part)
            if len(compact) >= 2:
                for size in range(2, min(6, len(compact)) + 1):
                    for start in range(0, len(compact) - size + 1):
                        token = compact[start : start + size]
                        if token not in {"什么", "为什么", "不能", "直接", "当前", "应该", "如何", "如果"}:
                            tokens.add(token)
    return tokens


def _score_local_card_rows(rows: list[dict[str, Any]], query: str, request_payload: KnowledgeSearchRequest) -> list[dict[str, Any]]:
    query_tokens = _tokenize_lexical_text(query)
    if not query_tokens:
        return []

    scored_rows: list[dict[str, Any]] = []
    for row in rows:
        if not _matches_filters(row, request_payload):
            continue
        title = str(row.get("title") or "")
        text = str(row.get("text") or "")
        title_tokens = _tokenize_lexical_text(title)
        text_tokens = _tokenize_lexical_text(text)
        title_hits = query_tokens & title_tokens
        text_hits = query_tokens & text_tokens
        if not title_hits and not text_hits:
            continue
        weighted_hit = sum(len(token) * 2 for token in title_hits) + sum(len(token) for token in text_hits)
        score = weighted_hit / max(8.0, sum(len(token) for token in query_tokens))
        scored_rows.append(
            {
                "id": str(row.get("id", "")),
                "doc_type": str(row.get("doc_type", "")),
                "title": title,
                "text": text,
                "metadata": row.get("metadata") or {},
                "score": round(score, 6),
            }
        )

    scored_rows.sort(key=lambda item: item["score"], reverse=True)
    return scored_rows


def _search_local_card_fallback(request_payload: KnowledgeSearchRequest, reason: str) -> KnowledgeSearchResponse:
    if request_payload.target not in {"all", "cards"}:
        raise KnowledgeBaseSearchError(reason)

    rows = _load_local_card_rows()
    scored_rows = _score_local_card_rows(rows, request_payload.query, request_payload)
    items = _coerce_response_items(
        [
            {
                "id": item["id"],
                "doc_type": item["doc_type"],
                "title": item["title"],
                "score": item["score"],
                "rerank_score": None,
                "metadata": item["metadata"],
                "text_preview": item["text"][:320],
            }
            for item in scored_rows[: request_payload.top_k]
        ]
    )
    if not items:
        raise KnowledgeBaseSearchError(reason)

    return KnowledgeSearchResponse(
        query=request_payload.query,
        target="cards" if request_payload.target == "cards" else request_payload.target,
        count=len(items),
        reranker_status="disabled",
        reranker_error=f"fallback:{reason}",
        items=items,
    )


def _post_json(url: str, payload: dict[str, Any], timeout_seconds: int) -> dict[str, Any]:
    request_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_exception: Exception | None = None
    for attempt in range(2):
        req = request.Request(
            url,
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=timeout_seconds) as response:
                body = response.read().decode("utf-8")
            break
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise KnowledgeBaseSearchError(f"向量服务请求失败: status={exc.code}, detail={detail}") from exc
        except (error.URLError, http.client.RemoteDisconnected, ConnectionResetError) as exc:
            last_exception = exc
            if _is_connection_refused_message(exc):
                raise KnowledgeBaseSearchError(f"向量服务请求失败: {exc}") from exc
            if attempt == 0:
                time.sleep(0.8)
                continue
            raise KnowledgeBaseSearchError(f"向量服务请求失败: {exc}") from exc
    else:
        raise KnowledgeBaseSearchError(f"向量服务请求失败: {last_exception}")
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise KnowledgeBaseSearchError(f"向量服务返回了非 JSON 响应: {body[:300]}") from exc


def _coerce_response_items(items: list[dict[str, Any]]) -> list[KnowledgeSearchItem]:
    parsed_items: list[KnowledgeSearchItem] = []
    for item in items:
        parsed_items.append(
            KnowledgeSearchItem(
                id=str(item.get("id", "")),
                doc_type=str(item.get("doc_type", "")),
                title=str(item.get("title", "")),
                score=round(float(item.get("score", 0.0)), 6),
                rerank_score=round(float(item["rerank_score"]), 6) if item.get("rerank_score") is not None else None,
                metadata=item.get("metadata") or {},
                text_preview=str(item.get("text_preview", "")),
            )
        )
    return parsed_items


def _search_remote_knowledge_base(request_payload: KnowledgeSearchRequest) -> KnowledgeSearchResponse:
    remote_url = settings.knowledge_base_remote_search_url.strip()
    if not remote_url:
        raise KnowledgeBaseSearchError("KNOWLEDGE_BASE_REMOTE_SEARCH_URL 为空，无法转调远端知识检索服务。")

    payload = request_payload.model_dump()
    parsed = _post_json(remote_url, payload, settings.knowledge_base_remote_timeout_seconds)
    if not parsed.get("success", False):
        message = parsed.get("message") or parsed.get("detail") or "远端知识检索服务返回失败。"
        raise KnowledgeBaseSearchError(str(message))

    data = parsed.get("data")
    if not isinstance(data, dict):
        raise KnowledgeBaseSearchError("远端知识检索服务返回缺少 data 字段。")

    items = data.get("items")
    if not isinstance(items, list):
        raise KnowledgeBaseSearchError("远端知识检索服务返回缺少 items 字段。")

    return KnowledgeSearchResponse(
        query=str(data.get("query", request_payload.query)),
        target=str(data.get("target", request_payload.target)),
        count=int(data.get("count", len(items))),
        reranker_status=str(data.get("reranker_status", "disabled")),
        reranker_error=data.get("reranker_error"),
        items=_coerce_response_items(items),
    )


def _embed_query(query: str) -> list[float]:
    if not settings.vector_embedding_url:
        raise KnowledgeBaseSearchError("VECTOR_EMBEDDING_URL 为空，无法执行知识检索。")
    payload = {"model": settings.vector_embedding_model, "input": [query]}
    parsed = _post_json(settings.vector_embedding_url, payload, settings.vector_timeout_seconds)
    data = parsed.get("data")
    if not isinstance(data, list) or not data:
        raise KnowledgeBaseSearchError("embedding 服务返回缺少 data 字段。")
    embedding = data[0].get("embedding")
    if not isinstance(embedding, list) or not embedding:
        raise KnowledgeBaseSearchError("embedding 服务返回缺少 embedding 向量。")
    return embedding


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _matches_filters(row: dict[str, Any], request_payload: KnowledgeSearchRequest) -> bool:
    if request_payload.doc_types:
        doc_type = str(row.get("doc_type", ""))
        if doc_type not in request_payload.doc_types:
            return False
    if request_payload.categories:
        metadata = row.get("metadata") or {}
        category = metadata.get("category")
        if category not in request_payload.categories:
            return False
    return True


def _score_rows(rows: list[dict[str, Any]], query_embedding: list[float], request_payload: KnowledgeSearchRequest) -> list[dict[str, Any]]:
    scored_rows: list[dict[str, Any]] = []
    for row in rows:
        if not _matches_filters(row, request_payload):
            continue
        embedding = row.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            continue
        score = _cosine_similarity(query_embedding, embedding)
        scored_rows.append(
            {
                "id": str(row.get("id", "")),
                "doc_type": str(row.get("doc_type", "")),
                "title": str(row.get("title", "")),
                "text": str(row.get("text", "")),
                "metadata": row.get("metadata") or {},
                "score": score,
            }
        )
    scored_rows.sort(key=lambda item: item["score"], reverse=True)
    return scored_rows


def _parse_rerank_response(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(parsed.get("results"), list):
        return parsed["results"]
    if isinstance(parsed.get("data"), list):
        return parsed["data"]
    raise KnowledgeBaseSearchError("reranker 返回中未找到 results/data 字段。")


def _apply_reranker(query: str, candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str, str | None]:
    if not settings.vector_reranker_url:
        return candidates, "disabled", None
    if not candidates:
        return candidates, "disabled", None

    payload = {
        "query": query,
        "documents": [item["text"] for item in candidates],
        "top_n": len(candidates),
        "return_documents": False,
    }

    try:
        parsed = _post_json(settings.vector_reranker_url, payload, settings.vector_timeout_seconds)
        results = _parse_rerank_response(parsed)
        mapped_scores: dict[int, float] = {}
        for item in results:
            index = item.get("index")
            if not isinstance(index, int):
                continue
            score = item.get("relevance_score", item.get("score"))
            if isinstance(score, (int, float)):
                mapped_scores[index] = float(score)

        reranked: list[dict[str, Any]] = []
        for index, candidate in enumerate(candidates):
            updated = dict(candidate)
            updated["rerank_score"] = mapped_scores.get(index)
            reranked.append(updated)

        reranked.sort(
            key=lambda item: (
                item["rerank_score"] is not None,
                item["rerank_score"] if item["rerank_score"] is not None else item["score"],
            ),
            reverse=True,
        )
        return reranked, "applied", None
    except KnowledgeBaseSearchError as exc:
        return candidates, "failed", str(exc)


def _collect_target_rows(target: str) -> list[dict[str, Any]]:
    if target == "all":
        return _load_rows(_resolve_index_file("cards")) + _load_rows(_resolve_index_file("evidence"))
    return _load_rows(_resolve_index_file(target))


def search_knowledge_base(request_payload: KnowledgeSearchRequest) -> KnowledgeSearchResponse:
    backend_mode = _normalize_backend_mode()
    if backend_mode == "remote":
        try:
            response = _search_remote_knowledge_base(request_payload)
            _clear_remote_kb_unavailable()
            return response
        except KnowledgeBaseSearchError as exc:
            return _search_local_card_fallback(request_payload, str(exc))
    if backend_mode == "auto" and settings.knowledge_base_remote_search_url.strip():
        if _remote_kb_circuit_open():
            fallback_reason = REMOTE_KB_LAST_ERROR or "远端知识检索服务暂时不可用。"
            return _search_local_card_fallback(request_payload, fallback_reason)
        try:
            response = _search_remote_knowledge_base(request_payload)
            _clear_remote_kb_unavailable()
            return response
        except KnowledgeBaseSearchError as exc:
            if _is_connection_refused_message(exc):
                _mark_remote_kb_unavailable(str(exc))

    try:
        rows = _collect_target_rows(request_payload.target)
        query_embedding = _embed_query(request_payload.query)
        scored_rows = _score_rows(rows, query_embedding, request_payload)
    except KnowledgeBaseSearchError as exc:
        return _search_local_card_fallback(request_payload, str(exc))
    rerank_pool_size = max(request_payload.top_k * 3, request_payload.top_k)
    top_candidates = scored_rows[:rerank_pool_size]

    reranker_status = "disabled"
    reranker_error: str | None = None
    if request_payload.use_reranker:
        top_candidates, reranker_status, reranker_error = _apply_reranker(request_payload.query, top_candidates)

    items = _coerce_response_items(
        [
            {
                "id": item["id"],
                "doc_type": item["doc_type"],
                "title": item["title"],
                "score": item["score"],
                "rerank_score": item.get("rerank_score"),
                "metadata": item["metadata"],
                "text_preview": item["text"][:320],
            }
            for item in top_candidates[: request_payload.top_k]
        ]
    )

    return KnowledgeSearchResponse(
        query=request_payload.query,
        target=request_payload.target,
        count=len(items),
        reranker_status=reranker_status,
        reranker_error=reranker_error,
        items=items,
    )
