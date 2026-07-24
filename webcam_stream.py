"""
capture/webcam_stream.py
--------------------------
Phase 7: Real-time webcam inspection module.

This is intentionally kept decoupled from app.py so it can be dropped
into the Streamlit UI later using `streamlit-webrtc` (recommended) or
run as a standalone OpenCV loop for edge devices (Jetson/RPi with a
USB/CSI camera) without needing a browser at all.

Two usage patterns are provided:

1. `run_standalone_loop()` - a plain OpenCV window loop. Good for
   Jetson Nano / Raspberry Pi headless-with-HDMI setups, or local
   testing without Streamlit.

2. `WebcamFrameGrabber` - a minimal, thread-safe frame grabber class
   that a Streamlit `streamlit-webrtc` VideoProcessor can wrap, so the
   same InspectionPipeline used for uploaded images can run per-frame
   (e.g. every Nth frame, since running YOLOv8 at full webcam FPS on a
   CPU-only edge device is usually not necessary or feasible).

To activate inside app.py later:
    pip install streamlit-webrtc
    from capture.webcam_stream import WebcamFrameGrabber
    (wire a VideoProcessorBase subclass that calls pipeline.run() every N frames)
"""

import time
from typing import Optional

import cv2
import numpy as np

from pipeline import InspectionPipeline
from utils.logger import get_logger

logger = get_logger(__name__)


class WebcamFrameGrabber:
    """
    Minimal wrapper around cv2.VideoCapture. Kept separate from any
    UI framework so it can be reused by Streamlit, a Tkinter app, or a
    bare edge-device script identically.
    """

    def __init__(self, camera_index: int = 0, frame_width: int = 1280, frame_height: int = 720):
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        self.cap = cv2.VideoCapture(self.camera_index)
        if self.frame_width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        if self.frame_height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        opened = self.cap.isOpened()
        if not opened:
            logger.error(f"Could not open camera at index {self.camera_index}")
        return opened

    def read_frame(self) -> Optional[np.ndarray]:
        if self.cap is None or not self.cap.isOpened():
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def release(self):
        if self.cap is not None:
            self.cap.release()


def run_standalone_loop(
    camera_index: int = 0,
    inspect_every_n_frames: int = 30,
    pcb_id_prefix: str = "LIVE",
):
    """
    Runs a plain OpenCV window loop that:
        - Continuously displays the live camera feed
        - Every `inspect_every_n_frames`, runs the full InspectionPipeline
          on the current frame and overlays the Pass/Fail verdict

    This is meant for direct execution on an edge device
    (`python capture/webcam_stream.py`) - not imported by the Streamlit
    app, which uses streamlit-webrtc instead for browser-based streaming.
    """
    grabber = WebcamFrameGrabber(camera_index=camera_index)
    if not grabber.open():
        print("Failed to open webcam. Exiting.")
        return

    pipeline = InspectionPipeline()
    frame_count = 0
    last_verdict_text = "Awaiting first inspection..."
    last_verdict_color = (200, 200, 200)

    print("Press 'q' to quit the live webcam inspection window.")
    try:
        while True:
            frame = grabber.read_frame()
            if frame is None:
                print("Warning: failed to read frame from camera.")
                break

            frame_count += 1
            display_frame = frame.copy()

            if frame_count % inspect_every_n_frames == 0:
                pcb_id = f"{pcb_id_prefix}-{int(time.time())}"
                try:
                    output = pipeline.run(frame, pcb_id=pcb_id, save_to_db=True)
                    display_frame = output.annotated_image.copy()
                    last_verdict_text = f"{output.verdict.result} ({output.verdict.total_defects} defects)"
                    last_verdict_color = (0, 0, 255) if output.verdict.result == "FAIL" else (0, 200, 0)
                except Exception as exc:
                    logger.exception("Live inspection frame failed")
                    last_verdict_text = f"ERROR: {exc}"
                    last_verdict_color = (0, 0, 255)

            cv2.putText(
                display_frame, last_verdict_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, last_verdict_color, 2, cv2.LINE_AA,
            )
            cv2.imshow("PCB Live Inspection (press q to quit)", display_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        grabber.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_standalone_loop()
