from __future__ import annotations

import re
import uuid
from datetime import datetime
from pathlib import Path

from sqlalchemy import select

from apps.api.app.services.security_service import load_pool
from services.ingestion.document_utils import build_document_hash, resolve_storage_path
from services.ingestion.market_collector import (
    fetch_a_share_daily_snapshot,
    fetch_index_snapshot,
    load_index_csv,
    load_market_csv,
)
from services.ingestion.news_collector import collect_latest_news, enrich_news_document_item
from services.ingestion.security_linking import extract_pool_relevance, pool_code_map
from shared.config import settings
from shared.db.models import DocumentSecurityLink, IndexDaily, MarketDaily, RawDocument
from shared.db.session import SessionLocal


def _normalize_text(text: str) -> str:
    return re.sub(r"[\s\-\(\)（）\.·:：]+", "", text or "").upper()


def _resolve_document_security_links(item: dict) -> list[tuple[str, float, str]]:
    meta_json = item.get("meta_json") or {}
    title = str(item.get("title") or "")
    raw_content = str(item.get("raw_content") or "")
    full_text = f"{title}\n{raw_content}"
    normalized_text = _normalize_text(full_text)

    direct_codes = [str(code).strip() for code in (meta_json.get("security_codes") or []) if str(code).strip()]
    results: list[tuple[str, float, str]] = []
    seen: set[str] = set()

    for code in direct_codes:
        if code not in seen:
            results.append((code, 1.0, "meta_security_code"))
            seen.add(code)

    theme_codes = [str(code).strip() for code in (meta_json.get("theme_security_codes") or []) if str(code).strip()]
    for code in theme_codes:
        if code not in seen:
            results.append((code, 0.62, "meta_theme_code"))
            seen.add(code)

    meta_security_name = str(meta_json.get("security_name") or "").strip()
    pool_items = [item for item in load_pool() if item["market_type"] in {"A_SHARE", "INDEX"}]
    if meta_security_name:
        for pool_item in pool_items:
            if pool_item["security_name"] == meta_security_name and pool_item["security_code"] not in seen:
                results.append((pool_item["security_code"], 0.98, "meta_security_name"))
                seen.add(pool_item["security_code"])

    text_codes = set(re.findall(r"(?<!\d)(\d{6})(?!\d)", full_text))
    for pool_item in pool_items:
        code = pool_item["security_code"]
        name = pool_item["security_name"]
        if code in seen:
            continue
        if code in text_codes:
            results.append((code, 0.97, "content_code"))
            seen.add(code)
            continue
        if name and name in full_text:
            results.append((code, 0.95, "content_name"))
            seen.add(code)
            continue
        normalized_name = _normalize_text(name)
        if normalized_name and normalized_name in normalized_text:
            results.append((code, 0.88, "content_name_normalized"))
            seen.add(code)

    inferred_direct_codes, inferred_theme_codes, _ = extract_pool_relevance(pool_code_map(), full_text)
    for code in inferred_direct_codes:
        if code not in seen:
            results.append((code, 0.90, "inferred_direct_match"))
            seen.add(code)
    for code in inferred_theme_codes:
        if code not in seen:
            results.append((code, 0.58, "inferred_theme_match"))
            seen.add(code)

    return results


def ingest_market_snapshot(limit: int = 200) -> dict:
    records = fetch_a_share_daily_snapshot(limit=limit)
    if not records:
        return {"batch_id": None, "inserted": 0, "updated": 0, "message": "no_market_records"}
    batch_id = f"market-{uuid.uuid4().hex[:8]}"
    inserted = 0
    updated = 0

    with SessionLocal() as session:
        for record in records:
            stmt = select(MarketDaily).where(
                MarketDaily.security_code == record["security_code"],
                MarketDaily.trade_date == record["trade_date"],
            )
            existing = session.scalar(stmt)
            if existing is None:
                session.add(MarketDaily(**record, ingest_batch_id=batch_id))
                inserted += 1
            else:
                for key, value in record.items():
                    setattr(existing, key, value)
                existing.ingest_batch_id = batch_id
                updated += 1
        session.commit()
    return {"batch_id": batch_id, "inserted": inserted, "updated": updated}


def ingest_index_snapshot() -> dict:
    records = fetch_index_snapshot()
    if not records:
        return {"batch_id": None, "inserted": 0, "updated": 0, "message": "no_index_records"}
    batch_id = f"index-{uuid.uuid4().hex[:8]}"
    inserted = 0
    updated = 0

    with SessionLocal() as session:
        for record in records:
            stmt = select(IndexDaily).where(
                IndexDaily.index_code == record["index_code"],
                IndexDaily.trade_date == record["trade_date"],
            )
            existing = session.scalar(stmt)
            if existing is None:
                session.add(IndexDaily(**record, ingest_batch_id=batch_id))
                inserted += 1
            else:
                for key, value in record.items():
                    setattr(existing, key, value)
                existing.ingest_batch_id = batch_id
                updated += 1
        session.commit()
    return {"batch_id": batch_id, "inserted": inserted, "updated": updated}


def ingest_latest_news(limit: int = 50) -> dict:
    documents, vendor_runtime_status = collect_latest_news(limit=limit)
    inserted = 0
    linked = 0
    batch_id = f"news-{uuid.uuid4().hex[:8]}"
    base_dir = settings.raw_data_dir / "news"
    doc_type_counts: dict[str, int] = {}
    collector_counts: dict[str, int] = {}
    source_tier_counts: dict[str, int] = {}

    with SessionLocal() as session:
        for item in documents:
            publish_time_text = item["publish_time"]
            doc_hash = build_document_hash(
                item["source_type"],
                item["title"],
                publish_time_text,
                item["raw_content"],
            )
            stmt = select(RawDocument).where(RawDocument.doc_hash == doc_hash)
            existing = session.scalar(stmt)
            if existing is not None:
                continue

            storage_path = resolve_storage_path(base_dir, doc_hash)
            storage_path.write_text(item["raw_content"], encoding="utf-8")
            publish_time = None
            try:
                publish_time = datetime.fromisoformat(publish_time_text.replace("Z", "+00:00"))
            except ValueError:
                publish_time = None

            document = RawDocument(
                doc_hash=doc_hash,
                source_type=item["source_type"],
                source_name=item["source_name"],
                doc_type=item["doc_type"],
                title=item["title"],
                url=item["url"],
                publish_time=publish_time,
                language=item["language"],
                raw_content=item["raw_content"],
                clean_content=item["clean_content"],
                storage_path=str(storage_path),
                meta_json={**(item.get("meta_json") or {}), "batch_id": batch_id},
            )
            session.add(document)
            session.flush()
            inserted += 1
            doc_type = str(item.get("doc_type") or "UNKNOWN").strip() or "UNKNOWN"
            doc_type_counts[doc_type] = doc_type_counts.get(doc_type, 0) + 1
            meta_json = item.get("meta_json") or {}
            collector = str(meta_json.get("collector") or "unknown").strip() or "unknown"
            source_tier = str(meta_json.get("source_tier") or "unknown").strip() or "unknown"
            collector_counts[collector] = collector_counts.get(collector, 0) + 1
            source_tier_counts[source_tier] = source_tier_counts.get(source_tier, 0) + 1

            matches = _resolve_document_security_links(item)
            for idx, (security_code, confidence, link_method) in enumerate(matches):
                session.add(
                    DocumentSecurityLink(
                        doc_id=document.id,
                        security_code=security_code,
                        link_confidence=confidence,
                        link_method=link_method,
                        is_primary_target=idx == 0,
                    )
                )
                linked += 1

        session.commit()
    return {
        "batch_id": batch_id,
        "inserted": inserted,
        "linked": linked,
        "doc_type_counts": doc_type_counts,
        "collector_counts": collector_counts,
        "source_tier_counts": source_tier_counts,
        "vendor_runtime_status": vendor_runtime_status,
    }


def backfill_document_security_links(limit: int = 300) -> dict:
    scanned = 0
    linked = 0
    with SessionLocal() as session:
        documents = list(
            session.scalars(
                select(RawDocument).order_by(RawDocument.crawl_time.desc()).limit(limit)
            ).all()
        )
        for document in documents:
            scanned += 1
            item = {
                "title": document.title,
                "raw_content": document.raw_content,
                "meta_json": document.meta_json or {},
            }
            matches = _resolve_document_security_links(item)
            existing_codes = {
                row.security_code
                for row in session.scalars(
                    select(DocumentSecurityLink).where(DocumentSecurityLink.doc_id == document.id)
                ).all()
            }
            for idx, (security_code, confidence, link_method) in enumerate(matches):
                if security_code in existing_codes:
                    continue
                session.add(
                    DocumentSecurityLink(
                        doc_id=document.id,
                        security_code=security_code,
                        link_confidence=confidence,
                        link_method=link_method,
                        is_primary_target=(idx == 0 and not existing_codes),
                    )
                )
                existing_codes.add(security_code)
                linked += 1
        session.commit()
    return {"scanned": scanned, "linked": linked}


def backfill_news_metadata(limit: int = 500, only_missing: bool = True) -> dict:
    scanned = 0
    updated = 0
    skipped = 0
    required_keys = {
        "event_tags",
        "scope_tag",
        "source_tier",
        "region_tag",
        "market_target_tag",
        "dedupe_signature",
        "priority_score",
        "priority_tag",
        "priority_reasons",
    }
    with SessionLocal() as session:
        documents = list(
            session.scalars(
                select(RawDocument).order_by(RawDocument.crawl_time.desc()).limit(limit)
            ).all()
        )
        for document in documents:
            scanned += 1
            original_meta = dict(document.meta_json or {})
            if only_missing and required_keys.issubset(original_meta.keys()):
                skipped += 1
                continue
            enriched = enrich_news_document_item(
                {
                    "source_type": document.source_type,
                    "source_name": document.source_name,
                    "doc_type": document.doc_type,
                    "title": document.title,
                    "url": document.url,
                    "publish_time": document.publish_time.isoformat() if document.publish_time else None,
                    "language": document.language,
                    "raw_content": document.raw_content or document.clean_content or "",
                    "clean_content": document.clean_content or document.raw_content or "",
                    "meta_json": original_meta,
                }
            )
            new_meta = dict(enriched.get("meta_json") or {})
            if new_meta == original_meta:
                skipped += 1
                continue
            document.meta_json = new_meta
            updated += 1
        session.commit()
    return {
        "scanned": scanned,
        "updated": updated,
        "skipped": skipped,
        "only_missing": only_missing,
    }


def ingest_market_csv(file_path: str | Path) -> dict:
    records = load_market_csv(file_path)
    if not records:
        return {"batch_id": None, "inserted": 0, "updated": 0, "message": "no_market_csv_records"}
    batch_id = f"market-csv-{uuid.uuid4().hex[:8]}"
    inserted = 0
    updated = 0
    with SessionLocal() as session:
        for record in records:
            stmt = select(MarketDaily).where(
                MarketDaily.security_code == record["security_code"],
                MarketDaily.trade_date == record["trade_date"],
            )
            existing = session.scalar(stmt)
            if existing is None:
                session.add(MarketDaily(**record, ingest_batch_id=batch_id))
                inserted += 1
            else:
                for key, value in record.items():
                    setattr(existing, key, value)
                existing.ingest_batch_id = batch_id
                updated += 1
        session.commit()
    return {"batch_id": batch_id, "inserted": inserted, "updated": updated, "source_file": str(file_path)}


def ingest_index_csv(file_path: str | Path) -> dict:
    records = load_index_csv(file_path)
    if not records:
        return {"batch_id": None, "inserted": 0, "updated": 0, "message": "no_index_csv_records"}
    batch_id = f"index-csv-{uuid.uuid4().hex[:8]}"
    inserted = 0
    updated = 0
    with SessionLocal() as session:
        for record in records:
            stmt = select(IndexDaily).where(
                IndexDaily.index_code == record["index_code"],
                IndexDaily.trade_date == record["trade_date"],
            )
            existing = session.scalar(stmt)
            if existing is None:
                session.add(IndexDaily(**record, ingest_batch_id=batch_id))
                inserted += 1
            else:
                for key, value in record.items():
                    setattr(existing, key, value)
                existing.ingest_batch_id = batch_id
                updated += 1
        session.commit()
    return {"batch_id": batch_id, "inserted": inserted, "updated": updated, "source_file": str(file_path)}
