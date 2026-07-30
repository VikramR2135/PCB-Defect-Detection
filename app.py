"""
app.py
-------
Main Streamlit application for the PCB Real-Time Fault Identification
System.

Layout (per spec):
    Left panel   -> Upload image, Inspect button, Download report
    Right panel  -> Original image, Detection result, Defect table,
                    AI analysis, Pass/Fail
    Bottom       -> Inspection history / cloud records, search by PCB ID

Run with:  streamlit run app.py
"""

import os
import time
import uuid

import cv2
import streamlit as st

import config
from pipeline import InspectionPipeline
from preprocessing.image_processor import ImageAcquisition
from ui.components import (
    render_verdict_banner,
    render_defect_table,
    render_ai_analysis_panel,
    render_history_table,
    render_calibration_report,
    render_severity_summary,
)
from ui.compat import safe_image, safe_button, safe_download_button
from utils.logger import get_logger
from utils.validators import ValidationError, validate_file_extension, validate_file_size, validate_pcb_id

logger = get_logger(__name__)

st.set_page_config(page_title=config.APP_TITLE, page_icon="🔍", layout="wide")

# --------------------------------------------------------------------------
# Light custom styling (industrial / inspection-line palette, not defaults)
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.1rem; font-weight: 800; color: #0b3d91;
            letter-spacing: -0.5px; margin-bottom: 0px;
        }
        .sub-title { color: #55627a; font-size: 0.95rem; margin-top: -6px; }
        div[data-testid="stMetricValue"] { font-size: 1.6rem; }
        .stButton>button {
            background-color: #0b3d91; color: white; font-weight: 600;
            border-radius: 6px; border: none;
        }
        .stButton>button:hover { background-color: #092e6e; color: white; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading inspection pipeline (YOLOv8 + OpenCV)...")
def get_pipeline() -> InspectionPipeline:
    return InspectionPipeline()


def init_session_state():
    defaults = {
        "raw_image": None,
        "uploaded_filename": None,
        "inspection_output": None,
        "pcb_id": f"PCB-{uuid.uuid4().hex[:8].upper()}",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main():
    init_session_state()

    st.markdown(f'<div class="main-title">🔍 {config.APP_TITLE}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">YOLOv8 + OpenCV Hybrid Inspection · '
        'Real-time defect detection, severity scoring, and automated reporting</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    pipeline = get_pipeline()
    if not pipeline.detector.is_ready:
        st.warning(
            "⚠️ No YOLOv8 model weights loaded (ultralytics missing or no weights file found). "
            "The app will still run preprocessing + OpenCV analysis, but AI defect detection "
            "will return zero results until you train/place a model. "
            "See `training/train_yolo.py` and `docs/TRAINING_GUIDE.md`."
        )

    left_col, right_col = st.columns([1, 2], gap="large")

    # ---------------------------------------------------------------- LEFT
    with left_col:
        st.subheader("📤 Input")
        input_mode = st.radio(
            "Source", ["Upload Image", "Folder Batch (paths)"], horizontal=False
        )

        pcb_id_input = st.text_input("PCB ID", value=st.session_state.pcb_id)
        inspector_name = st.text_input("Inspector Name", value=config.INSPECTOR_DEFAULT_NAME)

        if input_mode == "Upload Image":
            uploaded_file = st.file_uploader(
                "Upload PCB Image", type=["jpg", "jpeg", "png"], accept_multiple_files=False
            )
            if uploaded_file is not None:
                try:
                    validate_file_extension(uploaded_file.name)
                    file_bytes = uploaded_file.getvalue()
                    validate_file_size(len(file_bytes))
                    st.session_state.raw_image = ImageAcquisition.read_from_bytes(file_bytes)
                    st.session_state.uploaded_filename = uploaded_file.name
                except ValidationError as e:
                    st.error(f"Invalid file: {e}")
                    st.session_state.raw_image = None

            st.caption("📷 Live webcam inspection is available as a future-ready module — "
                       "see `capture/webcam_stream.py` for the ready-to-enable hook.")

            if st.session_state.raw_image is not None:
                if safe_button("📌 Set as Calibration Reference (fixed rig)", use_container_width=True,
                              help="On a fixed inspection rig, save this frame as the reference "
                                   "so future inspections can detect and compensate for camera shift/tilt."):
                    pipeline.set_calibration_reference(st.session_state.raw_image)
                    st.success("Reference frame set. Camera shift/tilt will now be detected automatically.")

        else:
            folder_path = st.text_input("Folder path containing PCB images")
            batch_files = []
            if folder_path and os.path.isdir(folder_path):
                batch_files = [
                    f for f in sorted(os.listdir(folder_path))
                    if os.path.splitext(f)[1].lower() in config.ALLOWED_IMAGE_EXTENSIONS
                ]
                st.info(f"Found {len(batch_files)} image(s) in folder.")
            elif folder_path:
                st.error("Folder not found.")

            selected_file = None
            if batch_files:
                selected_file = st.selectbox("Select image to inspect", batch_files)
                if selected_file:
                    full_path = os.path.join(folder_path, selected_file)
                    st.session_state.raw_image = ImageAcquisition.read_from_path(full_path)
                    st.session_state.uploaded_filename = selected_file

        st.divider()
        inspect_clicked = safe_button("🚀 Inspect PCB", use_container_width=True, type="primary")

        if st.session_state.inspection_output is not None:
            output = st.session_state.inspection_output
            st.divider()
            st.subheader("⬇️ Downloads")
            with open(output.pdf_path, "rb") as f:
                safe_download_button(
                    "Download PDF Report", data=f.read(),
                    file_name=os.path.basename(output.pdf_path), mime="application/pdf",
                    use_container_width=True,
                )
            with open(output.annotated_image_path, "rb") as f:
                safe_download_button(
                    "Download Annotated Image", data=f.read(),
                    file_name=os.path.basename(output.annotated_image_path), mime="image/png",
                    use_container_width=True,
                )

    # --------------------------------------------------------------- RIGHT
    with right_col:
        valid, msg = validate_pcb_id(pcb_id_input)

        if inspect_clicked:
            if st.session_state.raw_image is None:
                st.error("Please upload or select a PCB image first.")
            elif not valid:
                st.error(msg)
            else:
                with st.spinner("Running preprocessing, YOLOv8 detection, and hybrid OpenCV analysis..."):
                    try:
                        output = pipeline.run(
                            image=st.session_state.raw_image,
                            pcb_id=pcb_id_input,
                            inspector_name=inspector_name or config.INSPECTOR_DEFAULT_NAME,
                        )
                        st.session_state.inspection_output = output
                        st.session_state.pcb_id = pcb_id_input
                    except Exception as exc:
                        logger.exception("Inspection pipeline failed")
                        st.error(f"Inspection failed: {exc}")

        output = st.session_state.inspection_output

        st.subheader("🖼️ Original vs. Detection Result")
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.caption("Original Image")
            if st.session_state.raw_image is not None:
                safe_image(cv2.cvtColor(st.session_state.raw_image, cv2.COLOR_BGR2RGB), use_container_width=True)
            else:
                st.info("No image loaded yet.")
        with img_col2:
            st.caption("Detection Result (annotated)")
            if output is not None:
                safe_image(cv2.cvtColor(output.annotated_image, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.caption("🔴 Critical  🟠 Moderate  🟢 Minor")
            else:
                st.info("Run inspection to see results.")

        if output is not None:
            st.divider()
            st.subheader("🎛️ Adaptive Self-Calibration")
            render_calibration_report(output.calibration_result)

            st.divider()
            st.subheader("✅ Pass / Fail Result")
            render_verdict_banner(output.verdict)
            st.caption(
                f"Processing time: {output.total_processing_time_seconds:.3f}s · "
                f"Model: {output.model_used} · DB record: {output.db_record_id or 'n/a'}"
            )
            render_severity_summary(output.verdict)

            st.divider()
            st.subheader("📋 Defect Table")
            render_defect_table(output.verdict)

            st.divider()
            st.subheader("🧠 AI Analysis Panel")
            st.caption("Includes AI Confidence Fusion, Defect Severity Index, and Repair Recommendations per defect.")
            render_ai_analysis_panel(output.verdict)

    # -------------------------------------------------------------- BOTTOM
    st.divider()
    st.subheader("🗄️ Inspection History & Cloud Records")

    hist_col1, hist_col2 = st.columns([3, 1])
    with hist_col2:
        search_id = st.text_input("Search by PCB ID", key="search_pcb_id")
        search_clicked = safe_button("Search", use_container_width=True)

    try:
        if search_clicked and search_id.strip():
            records = pipeline.database.search_by_pcb_id(search_id.strip())
            st.caption(f"{len(records)} result(s) for PCB ID '{search_id.strip()}'")
        else:
            records = pipeline.database.get_history(limit=50)
            st.caption(f"Backend: {pipeline.database.backend_name} · showing latest {len(records)} record(s)")
        render_history_table(records)
    except Exception as exc:
        logger.exception("Failed to load inspection history")
        st.error(f"Could not load inspection history: {exc}")


if __name__ == "__main__":
    main()
