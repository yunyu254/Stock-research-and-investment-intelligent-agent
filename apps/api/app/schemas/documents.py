from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class RawDocumentItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    doc_hash: str
    source_type: str
    source_name: str
    doc_type: str
    title: str
    url: str | None
    publish_time: datetime | None
    crawl_time: datetime | None
    language: str
    clean_content: str | None
    storage_path: str | None
    meta_json: dict | None
