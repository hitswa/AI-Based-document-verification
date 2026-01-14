"""
Report Generator

Builds the final JSON-friendly verification report, including:
- inputs metadata
- per-module outputs (quality, classification, extraction, forensic)
- score breakdown
- warnings + recommendations
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional
import uuid


@dataclass(frozen=True)
class VerificationReport:
    report: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return self.report


class ReportGenerator:
    def __init__(self):
        pass

    def build(
        self,
        *,
        document_type: str,
        score_breakdown: Dict[str, Any],
        input_meta: Optional[Dict[str, Any]] = None,
        quality: Optional[Dict[str, Any]] = None,
        classification: Optional[Dict[str, Any]] = None,
        extraction: Optional[Dict[str, Any]] = None,
        qr: Optional[Dict[str, Any]] = None,
        forensic: Optional[Dict[str, Any]] = None,
        signature: Optional[Dict[str, Any]] = None,
        warnings: Optional[list[str]] = None,
        recommendations: Optional[list[str]] = None,
    ) -> VerificationReport:
        rid = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()

        report = {
            "document_id": rid,
            "timestamp": ts,
            "document_type": document_type,
            "overall_score": score_breakdown.get("overall_score"),
            "category_scores": score_breakdown.get("category_scores", {}),
            "score_penalties": score_breakdown.get("penalties", {}),
            "score_notes": score_breakdown.get("notes", []),
            "input": input_meta or {},
            "modules": {
                "quality": quality or {},
                "classification": classification or {},
                "extraction": extraction or {},
                "qr": qr or {},
                "forensic": forensic or {},
                "signature": signature or {},
            },
            "warnings": warnings or [],
            "recommendations": recommendations or [],
        }

        return VerificationReport(report=report)

