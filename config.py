"""
config.py
---------
Central configuration for the PCB Fault Identification System.
Keeping all tunables in one place makes the system easy to port to
Raspberry Pi / Jetson Nano later (just edit this file, nothing else).
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Base paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
DATASETS_DIR = BASE_DIR / "datasets"
OUTPUTS_DIR = BASE_DIR / "outputs"
ANNOTATED_DIR = OUTPUTS_DIR / "annotated"
REPORTS_DIR = OUTPUTS_DIR / "reports"
TEMP_DIR = OUTPUTS_DIR / "temp"
LOGS_DIR = BASE_DIR / "logs"

for d in (MODELS_DIR, DATASETS_DIR, OUTPUTS_DIR, ANNOTATED_DIR, REPORTS_DIR, TEMP_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# YOLOv8 model configuration
# --------------------------------------------------------------------------
# Path to the trained weights. If this file does not exist, the detector
# automatically falls back to a base "yolov8n.pt" (auto-downloaded by
# ultralytics) so the app never hard-crashes on a missing model - it will
# just not know PCB-specific classes until you train it (see training/).
YOLO_WEIGHTS_PATH = str(MODELS_DIR / "best.pt")
YOLO_FALLBACK_WEIGHTS = "yolov8n.pt"

YOLO_CONFIDENCE_THRESHOLD = 0.35
YOLO_IOU_THRESHOLD = 0.45
YOLO_IMAGE_SIZE = 640
YOLO_DEVICE = "cpu"  # set to "0" for CUDA GPU, "cpu" for Raspberry Pi/Jetson without GPU accel

# --------------------------------------------------------------------------
# PCB defect classes (DeepPCB / PCB-DEFECT style taxonomy)
# --------------------------------------------------------------------------
DEFECT_CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short_circuit",
    "spur",
    "spurious_copper",
    "missing_conductor",
]

# Severity mapping per defect type (used when confidence alone doesn't tell
# the full story). CRITICAL defects fail the board outright.
DEFECT_SEVERITY = {
    "missing_hole": "Moderate",
    "mouse_bite": "Minor",
    "open_circuit": "Critical",
    "short_circuit": "Critical",
    "spur": "Minor",
    "spurious_copper": "Moderate",
    "missing_conductor": "Critical",
}

# Human-readable cause + recommendation, shown in the AI Analysis Panel
DEFECT_KNOWLEDGE_BASE = {
    "missing_hole": {
        "cause": "Drilling process error or misaligned drill template during PCB fabrication.",
        "action": "Verify drill file alignment; re-drill or reject board if hole is load-bearing.",
    },
    "mouse_bite": {
        "cause": "Etching over-exposure or contamination causing small notches on the conductor edge.",
        "action": "Inspect trace width tolerance; rework if within repairable limits, else reject.",
    },
    "open_circuit": {
        "cause": "Broken or incomplete copper trace, often from etching or handling damage.",
        "action": "Reject PCB - open circuits are not field-repairable without rerouting.",
    },
    "short_circuit": {
        "cause": "Unwanted copper bridge between two traces due to etching residue or solder bridging.",
        "action": "Reject PCB immediately - risk of component damage or fire if powered on.",
    },
    "spur": {
        "cause": "Excess copper protrusion left after etching, not part of the intended trace.",
        "action": "Trim spur if isolated from other traces; re-inspect clearance after rework.",
    },
    "spurious_copper": {
        "cause": "Residual copper left in unintended areas due to incomplete etching.",
        "action": "Clean/rework if isolated; reject if bridging active nets.",
    },
    "missing_conductor": {
        "cause": "A required conductive path was never formed - design/manufacturing mismatch.",
        "action": "Reject PCB - functional path is absent and board will not operate correctly.",
    },
}

CRITICAL_SEVERITIES = {"Critical"}

# --------------------------------------------------------------------------
# Preprocessing configuration
# --------------------------------------------------------------------------
RESIZE_DIM = (640, 640)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
DENOISE_H = 10  # strength for fastNlMeansDenoising
SHARPEN_STRENGTH = 1.0

# --------------------------------------------------------------------------
# Hybrid OpenCV verification thresholds
# --------------------------------------------------------------------------
CANNY_THRESH1 = 50
CANNY_THRESH2 = 150
MIN_CONTOUR_AREA = 15          # px^2, contours smaller than this are noise
MORPH_KERNEL_SIZE = (3, 3)
IOU_VERIFICATION_THRESHOLD = 0.10  # min overlap between YOLO box and OpenCV blob to "confirm" a defect

# --------------------------------------------------------------------------
# Report / company configuration
# --------------------------------------------------------------------------
COMPANY_NAME = "NovaBoard Electronics Pvt. Ltd."
REPORT_LOGO_PATH = None  # optional path to a company logo image for the PDF

# --------------------------------------------------------------------------
# Database configuration
# --------------------------------------------------------------------------
# Firebase: place your service-account JSON at this path and set USE_FIREBASE=True.
# If Firebase credentials are not found, the system automatically falls back to
# a local SQLite database (database/local_inspections.db) so the app is always
# usable, even offline / during development.
FIREBASE_CREDENTIALS_PATH = str(BASE_DIR / "database" / "firebase_credentials.json")
FIREBASE_COLLECTION_NAME = "pcb_inspections"
USE_FIREBASE = os.environ.get("USE_FIREBASE", "false").lower() == "true"

LOCAL_DB_PATH = str(BASE_DIR / "database" / "local_inspections.db")

# MySQL alternative (used only if you switch database/db_client.py backend)
MYSQL_CONFIG = {
    "host": os.environ.get("MYSQL_HOST", "localhost"),
    "user": os.environ.get("MYSQL_USER", "root"),
    "password": os.environ.get("MYSQL_PASSWORD", ""),
    "database": os.environ.get("MYSQL_DATABASE", "pcb_inspection"),
    "port": int(os.environ.get("MYSQL_PORT", 3306)),
}

# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_IMAGE_SIZE_MB = 15
APP_TITLE = "PCB Real-Time Fault Identification System"
INSPECTOR_DEFAULT_NAME = "Unassigned"
