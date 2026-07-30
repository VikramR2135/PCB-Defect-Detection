"""
analysis/defect_knowledge.py
------------------------------
Module 5: AI Analysis Panel (cause + recommendation per defect).
Module 6: Pass / Fail Logic.

Turns raw VerifiedDetection objects into the rich, human-readable
analysis rows the UI/report display, and applies the board-level
accept/reject decision.

Also carries the three "novelty" enrichments when supplied by the
pipeline:
    - fused_confidence / agreement_level  (Novelty 2: confidence fusion)
    - severity_score / expected_failure / repair cost+time (Novelty 3)
    - replacement_part / inspection_steps  (Novelty 4)

These fields are optional (default None/empty) so this module - and
anything that consumes InspectionVerdict - keeps working unchanged if
the pipeline is run without the novelty engines wired in (e.g. in the
lightweight smoke tests).
"""

from dataclasses import dataclass, field
from typing import List, Optional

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

    # --- Novelty 2: AI Confidence Verification / Fusion ---
    fused_confidence: Optional[float] = None
    agreement_level: Optional[str] = None

    # --- Novelty 3: Defect Severity Index ---
    severity_score: Optional[float] = None
    expected_failure: Optional[str] = None
    repair_cost_inr: Optional[float] = None
    repair_time_minutes: Optional[float] = None

    # --- Novelty 4: Repair Recommendation Engine ---
    replacement_part: Optional[str] = None
    inspection_steps: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = {
            "Defect": self.defect_name.replace("_", " ").title(),
            "Confidence": f"{self.confidence * 100:.1f}%",
            "Severity": self.severity,
            "Cause": self.cause,
            "Recommendation": self.recommendation,
            "OpenCV Verified": "Yes" if self.opencv_confirmed else "AI-only",
        }
        if self.fused_confidence is not None:
            d["Fused Confidence"] = f"{self.fused_confidence * 100:.1f}%"
            d["Agreement"] = self.agreement_level
        if self.severity_score is not None:
            d["Severity Index"] = f"{self.severity_score:.1f} / 10"
        return d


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

    def analyze(
        self,
        verified_detections: List[VerifiedDetection],
        fusion_results: Optional[list] = None,
        severity_results: Optional[list] = None,
        repair_results: Optional[list] = None,
    ) -> InspectionVerdict:
        """
        Build the AI Analysis Panel + Pass/Fail verdict. `fusion_results`,
        `severity_results`, and `repair_results` are optional, index-aligned
        lists from analysis/confidence_fusion.py, analysis/severity_index.py,
        and analysis/repair_recommendation.py respectively - when provided,
        their output is merged into each DefectAnalysis row.
        """
        analyses: List[DefectAnalysis] = []
        critical_count = moderate_count = minor_count = 0

        for i, vd in enumerate(verified_detections):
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

            if fusion_results and i < len(fusion_results):
                fr = fusion_results[i]
                analysis.fused_confidence = fr.fused_confidence
                analysis.agreement_level = fr.agreement_level

            if severity_results and i < len(severity_results):
                sr = severity_results[i]
                analysis.severity_score = sr.score
                analysis.expected_failure = sr.expected_failure
                analysis.repair_cost_inr = sr.repair_cost_inr
                analysis.repair_time_minutes = sr.repair_time_minutes

            if repair_results and i < len(repair_results):
                rr = repair_results[i]
                analysis.replacement_part = rr.replacement_part
                analysis.inspection_steps = rr.inspection_steps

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
