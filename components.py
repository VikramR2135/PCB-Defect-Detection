"""
ui/components.py
------------------
Reusable Streamlit rendering helpers, kept separate from app.py so the
main app file stays focused on page flow / layout only.
"""

import pandas as pd
import streamlit as st

from analysis.defect_knowledge import InspectionVerdict
from preprocessing.adaptive_calibration import CalibrationResult
from ui.compat import safe_dataframe


def render_verdict_banner(verdict: InspectionVerdict):
    if verdict.is_pass:
        st.success(f"### ✅ PASS — Board accepted ({verdict.total_defects} minor/moderate defect(s))"
                    if verdict.total_defects else "### ✅ PASS — No defects detected")
    else:
        st.error(f"### ❌ FAIL — {verdict.critical_count} critical defect(s) found. Board rejected.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Defects", verdict.total_defects)
    c2.metric("Critical", verdict.critical_count)
    c3.metric("Moderate", verdict.moderate_count)
    c4.metric("Minor", verdict.minor_count)


def render_defect_table(verdict: InspectionVerdict):
    if not verdict.analyses:
        st.info("No defects detected on this board.")
        return
    rows = [a.as_dict() for a in verdict.analyses]
    df = pd.DataFrame(rows)
    safe_dataframe(df, use_container_width=True, hide_index=True)


def render_ai_analysis_panel(verdict: InspectionVerdict):
    if not verdict.analyses:
        return
    for a in verdict.analyses:
        icon = {"Critical": "🔴", "Moderate": "🟠", "Minor": "🟢"}.get(a.severity, "⚪")
        header = f"{icon} {a.defect_name.replace('_', ' ').title()} — {a.confidence*100:.1f}% confidence"
        if a.severity_score is not None:
            header += f" · Severity Index {a.severity_score:.1f}/10"
        with st.expander(header):
            st.markdown(f"**Severity:** {a.severity}")
            st.markdown(f"**OpenCV Verified:** {'Yes ✅' if a.opencv_confirmed else 'AI-only (unconfirmed) ⚠️'}")
            st.markdown(f"**Possible Cause:** {a.cause}")
            st.markdown(f"**Suggested Action:** {a.recommendation}")

            # --- Novelty 2: Confidence Fusion ---
            if a.fused_confidence is not None:
                st.divider()
                st.markdown("**🔗 AI Confidence Verification (Fusion)**")
                fc1, fc2, fc3 = st.columns(3)
                fc1.metric("YOLO Confidence", f"{a.confidence*100:.1f}%")
                fc2.metric("Fused Confidence", f"{a.fused_confidence*100:.1f}%",
                           delta=f"{(a.fused_confidence - a.confidence)*100:+.1f}pp")
                fc3.metric("Agreement", (a.agreement_level or "-").title())

            # --- Novelty 3: Severity Index ---
            if a.severity_score is not None:
                st.divider()
                st.markdown("**📊 Defect Severity Index**")
                st.progress(min(a.severity_score / 10.0, 1.0),
                            text=f"{a.severity_score:.1f} / 10 — {a.severity}")
                st.markdown(f"**Expected Failure:** {a.expected_failure}")
                cc1, cc2 = st.columns(2)
                cc1.metric("Repair Cost", f"₹{a.repair_cost_inr:.0f}")
                cc2.metric("Repair Time", f"{a.repair_time_minutes:.0f} min")

            # --- Novelty 4: Repair Recommendation ---
            if a.replacement_part:
                st.divider()
                st.markdown("**🛠️ Repair Recommendation**")
                st.markdown(f"**Replace/Fix:** {a.replacement_part}")
                if a.inspection_steps:
                    st.markdown("**Inspection Checklist:**")
                    for step in a.inspection_steps:
                        st.markdown(f"- {step}")


def render_calibration_report(calibration: CalibrationResult):
    """Novelty 1: shows what the adaptive self-calibration stage detected/corrected."""
    icon = {"dark": "🌑", "bright": "☀️", "uneven": "🌗", "normal": "✅"}.get(
        calibration.lighting_condition, "ℹ️"
    )
    with st.expander(f"{icon} Adaptive Self-Calibration — lighting: {calibration.lighting_condition}"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Brightness", f"{calibration.mean_brightness:.1f}")
        c2.metric("Gain Applied", f"{calibration.gain_applied:.2f}x")
        c3.metric("Gamma Applied", f"{calibration.gamma_applied:.2f}")

        if calibration.shift_detected:
            dx, dy = calibration.shift_offset_px
            st.info(
                f"📷 Camera shift compensated: ({dx:.1f}px, {dy:.1f}px), "
                f"rotation {calibration.rotation_detected_deg:.2f}°"
            )
        for w in calibration.warnings:
            st.caption(f"ℹ️ {w}")


def render_severity_summary(verdict: InspectionVerdict):
    """Novelty 3: quick top-line view of the highest-severity defects."""
    scored = [a for a in verdict.analyses if a.severity_score is not None]
    if not scored:
        return
    scored_sorted = sorted(scored, key=lambda a: a.severity_score, reverse=True)
    top = scored_sorted[0]
    total_cost = sum(a.repair_cost_inr or 0 for a in scored)
    total_time = sum(a.repair_time_minutes or 0 for a in scored)

    c1, c2, c3 = st.columns(3)
    c1.metric("Highest Severity", f"{top.severity_score:.1f} / 10",
               help=top.defect_name.replace("_", " ").title())
    c2.metric("Total Est. Repair Cost", f"₹{total_cost:.0f}")
    c3.metric("Total Est. Repair Time", f"{total_time:.0f} min")


def render_history_table(records: list):
    if not records:
        st.info("No inspection history yet.")
        return
    df = pd.DataFrame(records)
    preferred_cols = [
        "pcb_id", "inspection_date", "total_defects", "result",
        "processing_time_seconds", "inspector_name",
    ]
    existing_cols = [c for c in preferred_cols if c in df.columns]
    other_cols = [c for c in df.columns if c not in existing_cols]
    df = df[existing_cols + other_cols]
    safe_dataframe(df, use_container_width=True, hide_index=True)
