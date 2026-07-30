"""
analysis/repair_recommendation.py
------------------------------------
NOVELTY 4: Repair Recommendation Engine.

Moves the system beyond "here's a defect" to "here's exactly what to
do about it" - a specific replacement part/material (where applicable),
a short technician checklist, and a repair time estimate. This is what
makes the output usable directly on a rework bench rather than needing
a human to re-derive the fix from a raw defect label.
"""

from dataclasses import dataclass, field
from typing import List

import config
from analysis.hybrid_analyzer import VerifiedDetection
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RepairRecommendation:
    defect_name: str
    replacement_part: str
    inspection_steps: List[str] = field(default_factory=list)
    estimated_repair_time_minutes: float = 0.0

    def as_dict(self) -> dict:
        return {
            "Defect": self.defect_name.replace("_", " ").title(),
            "Recommended Replacement / Fix": self.replacement_part,
            "Inspection Checklist": self.inspection_steps,
            "Estimated Repair Time": f"{self.estimated_repair_time_minutes:.0f} min",
        }

    def as_report_text(self) -> str:
        steps = "\n".join(f"  - {s}" for s in self.inspection_steps)
        return (
            f"Detected: {self.defect_name.replace('_', ' ').title()}\n"
            f"Recommendation:\n"
            f"  Replace/Fix: {self.replacement_part}\n"
            f"Inspection:\n{steps}\n"
            f"Estimated repair: {self.estimated_repair_time_minutes:.0f} min"
        )


class RepairRecommendationEngine:
    """
    Generates concrete, technician-actionable repair recommendations for
    each detected defect, using config.DEFECT_KNOWLEDGE_BASE (structural
    PCB defects) and config.COMPONENT_REPLACEMENT_HINTS (component-level
    defects, for when the model is extended with classes like
    "missing_capacitor" / "missing_resistor").
    """

    def __init__(self, knowledge_base: dict = None, component_hints: dict = None):
        self.knowledge_base = knowledge_base or config.DEFECT_KNOWLEDGE_BASE
        self.component_hints = component_hints or config.COMPONENT_REPLACEMENT_HINTS

    def _recommend_one(self, verified_detection: VerifiedDetection) -> RepairRecommendation:
        det = verified_detection.detection
        class_name = det.class_name

        # Component-level defect (e.g. "missing_capacitor") takes priority
        # if the detector/model has been extended with such classes.
        if class_name in self.component_hints:
            hint = self.component_hints[class_name]
            return RepairRecommendation(
                defect_name=class_name,
                replacement_part=hint["part"],
                inspection_steps=[
                    "Confirm component value/footprint against the schematic.",
                    "Check adjacent pads for solder bridging or lifted pads before placing the new part.",
                    "Reflow and visually inspect solder joints after replacement.",
                ],
                estimated_repair_time_minutes=float(hint.get("time_minutes", 5)),
            )

        kb_entry = self.knowledge_base.get(class_name)
        if kb_entry is None:
            return RepairRecommendation(
                defect_name=class_name,
                replacement_part="Manual review required - defect type not in knowledge base.",
                inspection_steps=["Escalate to a senior inspector for manual classification."],
                estimated_repair_time_minutes=0.0,
            )

        return RepairRecommendation(
            defect_name=class_name,
            replacement_part=kb_entry.get("replacement_part", "N/A"),
            inspection_steps=list(kb_entry.get("inspection_steps", [])),
            estimated_repair_time_minutes=float(kb_entry.get("repair_time_minutes", 0)),
        )

    def recommend_all(self, verified_detections: List[VerifiedDetection]) -> List[RepairRecommendation]:
        results = [self._recommend_one(vd) for vd in verified_detections]
        logger.info(f"Repair recommendations generated for {len(results)} detection(s).")
        return results
