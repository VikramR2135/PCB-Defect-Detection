"""
analysis/severity_index.py
------------------------------
NOVELTY 3: Defect Severity Index.

Replaces a flat "Minor / Moderate / Critical" label with a continuous
0-10 severity score plus the actionable context an inspection line
actually needs: WHY it scored that way, what happens if the board
ships as-is, and a rough repair cost/time estimate.

The score blends:
    - a per-defect-class base severity (config.DEFECT_KNOWLEDGE_BASE)
    - the fused AI confidence from analysis/confidence_fusion.py
      (a low-confidence detection pulls the score down; the system
      should not report high severity on something it isn't sure about)

Critical-class defects are floored at config.SEVERITY_INDEX_CRITICAL_FLOOR
so a high-confidence Critical defect can never be scored as if it were
merely Moderate, even if some evidence sources disagreed.
"""

from dataclasses import dataclass
from typing import List, Optional

import config
from analysis.confidence_fusion import ConfidenceFusionResult
from analysis.hybrid_analyzer import VerifiedDetection
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SeverityIndexResult:
    defect_name: str
    score: float  # 0.0 - 10.0
    reason: str
    expected_failure: str
    repair_cost_inr: float
    repair_time_minutes: float

    @property
    def rating_label(self) -> str:
        if self.score >= 8.0:
            return "Critical"
        if self.score >= 5.0:
            return "Moderate"
        return "Minor"

    def as_dict(self) -> dict:
        return {
            "Defect": self.defect_name.replace("_", " ").title(),
            "Severity Index": f"{self.score:.1f} / 10",
            "Reason": self.reason,
            "Expected Failure": self.expected_failure,
            "Repair Cost": f"₹{self.repair_cost_inr:.0f}",
            "Repair Time": f"{self.repair_time_minutes:.0f} min",
        }


class SeverityIndexEngine:
    """Computes the blended 0-10 Defect Severity Index for each detection."""

    def __init__(self, knowledge_base: dict = None):
        self.knowledge_base = knowledge_base or config.DEFECT_KNOWLEDGE_BASE

    def _score_one(
        self,
        verified_detection: VerifiedDetection,
        fusion: Optional[ConfidenceFusionResult],
    ) -> SeverityIndexResult:
        det = verified_detection.detection
        kb_entry = self.knowledge_base.get(det.class_name, {})

        base_score = float(kb_entry.get("base_severity_score", 5.0))
        confidence = fusion.fused_confidence if fusion else det.confidence

        # Confidence adjustment: scale the base score toward (confidence * 10)
        # by SEVERITY_INDEX_CONFIDENCE_WEIGHT, so a shaky detection can't
        # claim full severity, but a strong one can push right up to the cap.
        confidence_component = confidence * 10.0
        blended = (
            (1 - config.SEVERITY_INDEX_CONFIDENCE_WEIGHT) * base_score
            + config.SEVERITY_INDEX_CONFIDENCE_WEIGHT * confidence_component
        )

        if det.severity == "Critical":
            blended = max(blended, config.SEVERITY_INDEX_CRITICAL_FLOOR)

        blended = max(0.0, min(10.0, blended))

        reason = kb_entry.get("cause", "Unclassified anomaly requiring manual review.")
        expected_failure = kb_entry.get("expected_failure", "Impact unknown - manual review recommended.")
        repair_cost = float(kb_entry.get("repair_cost_inr", 0))
        repair_time = float(kb_entry.get("repair_time_minutes", 0))

        return SeverityIndexResult(
            defect_name=det.class_name,
            score=round(blended, 1),
            reason=reason,
            expected_failure=expected_failure,
            repair_cost_inr=repair_cost,
            repair_time_minutes=repair_time,
        )

    def score_all(
        self,
        verified_detections: List[VerifiedDetection],
        fusion_results: Optional[List[ConfidenceFusionResult]] = None,
    ) -> List[SeverityIndexResult]:
        results = []
        for i, vd in enumerate(verified_detections):
            fusion = fusion_results[i] if fusion_results and i < len(fusion_results) else None
            results.append(self._score_one(vd, fusion))

        logger.info(f"Severity index computed for {len(results)} detection(s): "
                    f"{[r.score for r in results]}")
        return results
