"""
analysis/defect_knowledge.py
------------------------------
Module 5: AI Analysis Panel (cause + recommendation per defect).
Module 6: Pass / Fail Logic.

Turns raw VerifiedDetection objects into the rich, human-readable
analysis rows the UI/report display, and applies the board-level
accept/reject decision.
"""

from dataclasses import dataclass, field
from typing import List

import config
from analysis.hybrid_analyzer import VerifiedDetection
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DefectAnalysis:
    defect_name: str
    confidence: float
    severity: str
    cause: str
    recommendation: str
    opencv_confirmed: bool

    def as_dict(self) -> dict:
        return {
            "Defect": self.defect_name.replace("_", " ").title(),
            "Confidence": f"{self.confidence * 100:.1f}%",
            "Severity": self.severity,
            "Cause": self.cause,
            "Recommendation": self.recommendation,
            "OpenCV Verified": "Yes" if self.opencv_confirmed else "AI-only",
        }


@dataclass
class InspectionVerdict:
    total_defects: int
    critical_count: int
    moderate_count: int
    minor_count: int
    result: str  # "PASS" or "FAIL"
    analyses: List[DefectAnalysis] = field(default_factory=list)

    @property
    def is_pass(self) -> bool:
        return self.result == "PASS"


class DefectAnalysisEngine:
    """Builds the AI Analysis Panel content and computes the final verdict."""

    def __init__(self, knowledge_base: dict = None):
        self.knowledge_base = knowledge_base or config.DEFECT_KNOWLEDGE_BASE

    def analyze(self, verified_detections: List[VerifiedDetection]) -> InspectionVerdict:
        analyses: List[DefectAnalysis] = []
        critical_count = moderate_count = minor_count = 0

        for vd in verified_detections:
            kb_entry = self.knowledge_base.get(
                vd.class_name,
                {"cause": "Unclassified anomaly.", "action": "Manual review recommended."},
            )
            analysis = DefectAnalysis(
                defect_name=vd.class_name,
                confidence=vd.confidence,
                severity=vd.severity,
                cause=kb_entry["cause"],
                recommendation=kb_entry["action"],
                opencv_confirmed=vd.opencv_confirmed,
            )
            analyses.append(analysis)

            if vd.severity == "Critical":
                critical_count += 1
            elif vd.severity == "Moderate":
                moderate_count += 1
            else:
                minor_count += 1

        result = "FAIL" if critical_count > 0 else "PASS"

        logger.info(
            f"Verdict computed: {result} "
            f"(critical={critical_count}, moderate={moderate_count}, minor={minor_count})"
        )

        return InspectionVerdict(
            total_defects=len(analyses),
            critical_count=critical_count,
            moderate_count=moderate_count,
            minor_count=minor_count,
            result=result,
            analyses=analyses,
        )
