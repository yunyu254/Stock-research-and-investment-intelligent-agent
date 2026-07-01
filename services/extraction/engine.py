from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from shared.config import settings
from services.extraction.llm_extractor import extract_evidence_via_dify
from services.extraction.rule_extractor import ExtractedEvidence, extract_evidence_from_document


@dataclass
class ExtractionResult:
    evidences: list[ExtractedEvidence]
    backend: str
    used_fallback: bool
    error_message: str | None = None


def extract_evidence(
    *,
    source_name: str,
    publish_time: datetime | None,
    content: str,
    backend_override: str | None = None,
) -> ExtractionResult:
    backend = (backend_override or settings.evidence_extractor_backend).lower().strip()
    if backend == "dify":
        try:
            evidences = extract_evidence_via_dify(
                source_name=source_name,
                publish_time=publish_time,
                content=content,
            )
            return ExtractionResult(evidences=evidences, backend="dify", used_fallback=False)
        except Exception as exc:
            fallback = extract_evidence_from_document(
                source_name=source_name,
                publish_time=publish_time,
                content=content,
            )
            return ExtractionResult(
                evidences=fallback,
                backend="rule",
                used_fallback=True,
                error_message=str(exc),
            )

    evidences = extract_evidence_from_document(
        source_name=source_name,
        publish_time=publish_time,
        content=content,
    )
    return ExtractionResult(evidences=evidences, backend="rule", used_fallback=False)
