"""
Score Calculator

Combines outputs from modules into a consistent scoring model (0-100):
- quality_score: from QualityAnalyzer
- authenticity_score: from forensic signals (penalty-based)
- completeness_score: required fields extracted & validated
- verification_score: QR consistency / signature presence signals

All scores are designed to be explainable and configurable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


@dataclass(frozen=True)
class ScoreBreakdown:
    overall_score: float
    category_scores: Dict[str, float]
    penalties: Dict[str, float]
    notes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_score": self.overall_score,
            "category_scores": self.category_scores,
            "penalties": self.penalties,
            "notes": self.notes,
        }


class ScoreCalculator:
    """
    Default scoring model. Weights come from config (pipeline.scoring.weights),
    with sensible defaults.
    """

    DEFAULT_WEIGHTS = {
        "quality": 0.30,
        "authenticity": 0.40,
        "completeness": 0.20,
        "verification": 0.10,
    }

    def __init__(self, scoring_weights: Optional[Dict[str, float]] = None):
        w = dict(self.DEFAULT_WEIGHTS)
        if scoring_weights:
            for k, v in scoring_weights.items():
                try:
                    w[k] = float(v)
                except Exception:
                    continue
        # Normalize weights to sum to 1
        s = sum(w.values()) or 1.0
        self.weights = {k: v / s for k, v in w.items()}

    def compute(
        self,
        *,
        quality_result: Optional[Dict[str, Any]] = None,
        document_type: Optional[str] = None,
        required_fields: Optional[List[str]] = None,
        extracted_fields: Optional[Dict[str, Any]] = None,
        validation_result: Optional[Dict[str, Any]] = None,
        qr_result: Optional[Dict[str, Any]] = None,
        forensic_result: Optional[Dict[str, Any]] = None,
        signature_result: Optional[Dict[str, Any]] = None,
    ) -> ScoreBreakdown:
        notes: List[str] = []
        penalties: Dict[str, float] = {}

        quality_score = self._quality_score(quality_result, notes)
        completeness_score = self._completeness_score(required_fields, extracted_fields, validation_result, notes)
        authenticity_score, auth_penalties = self._authenticity_score(forensic_result, signature_result, notes)
        penalties.update(auth_penalties)
        verification_score = self._verification_score(qr_result, signature_result, notes)

        category_scores = {
            "quality": quality_score,
            "authenticity": authenticity_score,
            "completeness": completeness_score,
            "verification": verification_score,
        }

        overall = 0.0
        for k, score in category_scores.items():
            overall += score * self.weights.get(k, 0.0)

        overall = round(_clamp(overall), 2)
        category_scores = {k: round(_clamp(v), 2) for k, v in category_scores.items()}
        penalties = {k: round(v, 2) for k, v in penalties.items()}
        return ScoreBreakdown(overall_score=overall, category_scores=category_scores, penalties=penalties, notes=notes)

    def _quality_score(self, quality_result: Optional[Dict[str, Any]], notes: List[str]) -> float:
        if not quality_result:
            notes.append("quality_score_missing")
            return 0.0
        # Our QualityAnalyzer already computes overall_score (0-100)
        if "overall_score" in quality_result:
            return float(quality_result["overall_score"])
        if "scores" in quality_result:
            # Fall back to average of sub-scores
            s = quality_result["scores"] or {}
            if not s:
                return 0.0
            return float(sum(float(v) for v in s.values()) / len(s))
        return 0.0

    def _completeness_score(
        self,
        required_fields: Optional[List[str]],
        extracted_fields: Optional[Dict[str, Any]],
        validation_result: Optional[Dict[str, Any]],
        notes: List[str],
    ) -> float:
        if not required_fields:
            notes.append("completeness_required_fields_missing")
            return 0.0
        extracted_fields = extracted_fields or {}

        present = 0
        for f in required_fields:
            if f in extracted_fields and extracted_fields[f] not in (None, "", {}):
                present += 1

        base = (present / max(1, len(required_fields))) * 100.0

        # Penalize validation errors (but keep explainable)
        if validation_result:
            errors = validation_result.get("errors", []) or []
            warnings = validation_result.get("warnings", []) or []
            base -= min(30.0, 5.0 * len(errors))
            base -= min(10.0, 1.0 * len(warnings))

        return _clamp(base)

    def _authenticity_score(
        self,
        forensic_result: Optional[Dict[str, Any]],
        signature_result: Optional[Dict[str, Any]],
        notes: List[str],
    ) -> tuple[float, Dict[str, float]]:
        # Start from 100 and subtract penalties based on strong/weak signals.
        penalties: Dict[str, float] = {}
        score = 100.0

        if not forensic_result:
            notes.append("forensic_missing")
            # Don't zero out authenticity entirely; absence of module isn't proof.
            score -= 20.0
            penalties["missing_forensic"] = 20.0
            forensic_result = {}

        # Aggregate warnings (weak signals)
        warnings = forensic_result.get("warnings", []) if isinstance(forensic_result, dict) else []
        if warnings:
            p = min(20.0, 2.0 * len(warnings))
            score -= p
            penalties["forensic_warnings"] = p

        # Specific signals
        # Tampering detector
        tamper = forensic_result.get("tampering", forensic_result.get("tamper", forensic_result.get("tampering_detector", {})))
        if isinstance(tamper, dict):
            ela = tamper.get("ela", {})
            if isinstance(ela, dict) and ela.get("suspected"):
                score -= 25.0
                penalties["ela_suspected"] = 25.0
            cm = tamper.get("copy_move_orb", {})
            if isinstance(cm, dict) and cm.get("suspected"):
                score -= 25.0
                penalties["copy_move_suspected"] = 25.0

        # EXIF
        exif = forensic_result.get("exif", {})
        if isinstance(exif, dict):
            if exif.get("signals", {}).get("editing_software_detected"):
                score -= 15.0
                penalties["exif_editing_software"] = 15.0
            if exif.get("signals", {}).get("timestamp_anomaly"):
                score -= 10.0
                penalties["exif_timestamp_anomaly"] = 10.0

        # PDF overwrite suspicion
        pdf = forensic_result.get("pdf", {})
        if isinstance(pdf, dict):
            per_page = pdf.get("per_page", []) or []
            if any(p.get("overwrite_suspected") for p in per_page if isinstance(p, dict)):
                score -= 20.0
                penalties["pdf_overwrite_suspected"] = 20.0

        # Signature presence: if expected and missing, it affects authenticity (weakly)
        if signature_result and isinstance(signature_result, dict):
            signed = bool(signature_result.get("signed"))
            if not signed:
                # Not all documents should be signed; keep this mild.
                score -= 5.0
                penalties["not_signed"] = 5.0

        return _clamp(score), penalties

    def _verification_score(
        self,
        qr_result: Optional[Dict[str, Any]],
        signature_result: Optional[Dict[str, Any]],
        notes: List[str],
    ) -> float:
        score = 0.0

        # QR component (up to 70)
        if qr_result and isinstance(qr_result, dict):
            decoded = qr_result.get("decoded", []) or []
            if decoded:
                score += 40.0
            # If parsed Aadhaar XML has uid/name, give extra
            parsed = qr_result.get("aadhaar_xml", {})
            if isinstance(parsed, dict) and parsed.get("is_xml"):
                if parsed.get("uid"):
                    score += 20.0
                if parsed.get("name"):
                    score += 10.0
        else:
            notes.append("qr_verification_missing")

        # Signature component (up to 30)
        if signature_result and isinstance(signature_result, dict):
            if signature_result.get("signed"):
                score += 30.0

        return _clamp(score)

