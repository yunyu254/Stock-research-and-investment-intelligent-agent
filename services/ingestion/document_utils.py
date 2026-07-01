from __future__ import annotations

import hashlib
from pathlib import Path


def build_document_hash(source_type: str, title: str, publish_time: str, content: str) -> str:
    raw = "||".join([source_type.strip(), title.strip(), publish_time.strip(), content.strip()])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def resolve_storage_path(base_dir: Path, doc_hash: str, extension: str = ".txt") -> Path:
    shard = doc_hash[:2]
    directory = base_dir / shard
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{doc_hash}{extension}"
