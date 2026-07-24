"""
main.py
--------
Headless CLI entry point — useful for edge deployment (Jetson Nano /
Raspberry Pi) where a full Streamlit UI is unnecessary, e.g. running
inspection as a triggered service on a production line.

Usage:
    python main.py --image path/to/board.jpg
    python main.py --folder path/to/batch_dir
    python main.py --webcam 0        # future-ready live camera mode
"""

import argparse
import os
import sys
import time

import cv2

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pipeline import InspectionPipeline
from utils.image_utils import load_image, InvalidImageError
from utils.logger import get_logger

logger = get_logger(__name__)


def inspect_single(pipeline: InspectionPipeline, image_path: str, inspector: str):
    image = load_image(image_path)
    result = pipeline.inspect(image, inspector_name=inspector)
    print_result(result)


def inspect_folder(pipeline: InspectionPipeline, folder: str, inspector: str):
    valid_exts = (".jpg", ".jpeg", ".png")
    files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith(valid_exts)]
    logger.info(f"Batch inspecting {len(files)} image(s) in {folder}")
    for fname in files:
        path = os.path.join(folder, fname)
        try:
            image = load_image(path)
        except InvalidImageError as e:
            logger.warning(f"Skipping {fname}: {e}")
            continue
        result = pipeline.inspect(image, inspector_name=inspector)
        print_result(result)


def inspect_webcam(pipeline: InspectionPipeline, camera_index: int, inspector: str):
    """
    Module 1 (future-ready): Real-time webcam inspection.
    Press SPACE to capture + inspect the current frame, ESC to quit.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        logger.error(f"Could not open camera index {camera_index}")
        return

    logger.info("Webcam live feed started. Press SPACE to inspect a frame, ESC to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow("PCB Live Feed - SPACE to inspect, ESC to quit", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == 32:  # SPACE
            result = pipeline.inspect(frame, inspector_name=inspector)
            print_result(result)

    cap.release()
    cv2.destroyAllWindows()


def print_result(result):
    print("\n" + "=" * 60)
    print(f"PCB ID           : {result.pcb_id}")
    print(f"Result           : {result.pass_fail}")
    print(f"Total Defects    : {len(result.defect_records)}")
    print(f"Severity Summary : {result.severity_summary}")
    print(f"Processing Time  : {result.processing_time:.3f}s")
    print(f"Annotated Image  : {result.annotated_image_path}")
    print(f"PDF Report       : {result.pdf_path}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="PCB Fault Identification System (CLI)")
    parser.add_argument("--image", type=str, help="Path to a single PCB image")
    parser.add_argument("--folder", type=str, help="Path to a folder of PCB images for batch inspection")
    parser.add_argument("--webcam", type=int, help="Camera index for live webcam inspection (e.g. 0)")
    parser.add_argument("--inspector", type=str, default="Automated System", help="Inspector name for the report")
    args = parser.parse_args()

    if not any([args.image, args.folder, args.webcam is not None]):
        parser.print_help()
        return

    pipeline = InspectionPipeline(use_hybrid_verification=True, save_to_db=True)

    if args.image:
        inspect_single(pipeline, args.image, args.inspector)
    if args.folder:
        inspect_folder(pipeline, args.folder, args.inspector)
    if args.webcam is not None:
        inspect_webcam(pipeline, args.webcam, args.inspector)


if __name__ == "__main__":
    main()
