from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


SearchTarget = Literal["all", "cards", "evidence"]
RerankerStatus = Literal["disabled", "applied", "failed"]


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1, description="检索问题或解释需求")
    target: SearchTarget = Field(default="all", description="检索范围")
    top_k: int = Field(default=8, ge=1, le=20, description="返回结果数量")
    use_reranker: bool = Field(default=True, description="是否尝试使用 reranker")
    categories: list[str] | None = Field(default=None, description="按知识卡类别过滤")
    doc_types: list[str] | None = Field(default=None, description="按文档类型过滤")


class KnowledgeSearchItem(BaseModel):
    id: str
    doc_type: str
    title: str
    score: float
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    text_preview: str


class KnowledgeSearchResponse(BaseModel):
    query: str
    target: SearchTarget
    count: int
    reranker_status: RerankerStatus
    reranker_error: str | None = None
    items: list[KnowledgeSearchItem]
