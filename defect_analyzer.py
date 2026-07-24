"""
defect_analyzer.py
--------------------
Module 5 & 6: AI Analysis Panel + Pass/Fail Logic.

Turns raw (verified) detections into rich, human-readable analysis
records — severity, likely cause, recommended action — and applies the
final Pass/Fail decision for the board.
"""

from dataclasses import dataclass, asdict
from typing import List, Dict, Any

from detection.hybrid_verifier import VerifiedDetection
from utils.config import DEFAULT_SEVERITY, DEFECT_KNOWLEDGE, SEVERITY_CRITICAL, SEVERITY_MODERATE
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DefectRecord:
    defect_name: str
    confidence: float
    severity: str
    cause: str
    recommendation: str
    bbox: tuple
    verified: bool
    verification_score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DefectAnalyzer:
    """
    Applies severity rules, attaches root-cause/recommendation text, and
    computes the overall board Pass/Fail result.

    Severity escalation rule: if a defect's YOLO confidence is very high
    (>= 0.85) it is escalated one level (Minor -> Moderate,
    Moderate -> Critical) since high-confidence detections of otherwise
    "minor" defects are more likely to be real and worth extra scrutiny.
    """

    ESCALATION_CONFIDENCE = 0.85
    SEVERITY_ORDER = ["Minor", "Moderate", "Critical"]

    def __init__(self, only_use_verified: bool = True):
        self.only_use_verified = only_use_verified

    def _escalate(self, severity: str, confidence: float) -> str:
        if confidence < self.ESCALATION_CONFIDENCE:
            return severity
        idx = self.SEVERITY_ORDER.index(severity)
        return self.SEVERITY_ORDER[min(idx + 1, len(self.SEVERITY_ORDER) - 1)]

    def analyze(self, detections: List[VerifiedDetection]) -> List[DefectRecord]:
        records: List[DefectRecord] = []
        for det in detections:
            if self.only_use_verified and not det.verified:
                logger.debug(f"Skipping unverified detection: {det.class_name}")
                continue

            base_severity = DEFAULT_SEVERITY.get(det.class_name, SEVERITY_MODERATE)
            severity = self._escalate(base_severity, det.confidence)

            knowledge = DEFECT_KNOWLEDGE.get(
                det.class_name,
                {"cause": "Unknown / not in knowledge base.", "recommendation": "Manual review required."},
            )

            records.append(
                DefectRecord(
                    defect_name=det.class_name,
                    confidence=round(det.confidence * 100, 2),
                    severity=severity,
                    cause=knowledge["cause"],
                    recommendation=knowledge["recommendation"],
                    bbox=det.bbox,
                    verified=det.verified,
                    verification_score=round(det.verification_score, 3),
                )
            )
        return records

    @staticmethod
    def pass_fail(records: List[DefectRecord]) -> str:
        """
        Business rule (per spec):
            If Critical defects > 0 -> FAIL
            Otherwise                -> PASS
        """
        critical_count = sum(1 for r in records if r.severity == SEVERITY_CRITICAL)
        return "FAIL" if critical_count > 0 else "PASS"

    @staticmethod
    def severity_summary(records: List[DefectRecord]) -> Dict[str, int]:
        summary = {"Minor": 0, "Moderate": 0, "Critical": 0}
        for r in records:
            summary[r.severity] = summary.get(r.severity, 0) + 1
        return summary
