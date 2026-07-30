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
def _detect_default_device() -> str:
    """
    Auto-detect whether a CUDA GPU is available and default to it.
    Override any time via the YOLO_DEVICE environment variable
    (e.g. YOLO_DEVICE=cpu to force CPU even with a GPU present, or
    YOLO_DEVICE=1 to select a specific GPU on a multi-GPU machine).
    """
    env_override = os.environ.get("YOLO_DEVICE")
    if env_override:
        return env_override
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
    except ImportError:
        pass
    return "cpu"


YOLO_DEVICE = _detect_default_device()  # "0" (GPU) if a CUDA GPU is detected, else "cpu"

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

# Human-readable cause + recommendation, shown in the AI Analysis Panel.
# Extended with severity-index and repair-recommendation fields:
#   base_severity_score   -> 0-10 starting point for the Defect Severity Index
#   expected_failure      -> what happens to the board if shipped as-is
#   repair_cost_inr       -> approximate repair cost in INR (edit for your currency/market)
#   repair_time_minutes   -> approximate hands-on repair time
#   replacement_part      -> suggested replacement component/material, if applicable
#   inspection_steps      -> what a technician should check before/after repair
DEFECT_KNOWLEDGE_BASE = {
    "missing_hole": {
        "cause": "Drilling process error or misaligned drill template during PCB fabrication.",
        "action": "Verify drill file alignment; re-drill or reject board if hole is load-bearing.",
        "base_severity_score": 6.5,
        "expected_failure": "Component cannot be mounted/soldered at this pad; assembly failure at this position.",
        "repair_cost_inr": 25,
        "repair_time_minutes": 6,
        "replacement_part": "N/A (mechanical re-drill required, not a component swap)",
        "inspection_steps": [
            "Confirm hole is missing vs. merely under-etched/obscured by soldermask.",
            "Check drill file registration against the Gerber/NC drill data.",
            "Re-drill to spec if board material allows; otherwise reject.",
        ],
    },
    "mouse_bite": {
        "cause": "Etching over-exposure or contamination causing small notches on the conductor edge.",
        "action": "Inspect trace width tolerance; rework if within repairable limits, else reject.",
        "base_severity_score": 3.0,
        "expected_failure": "Reduced trace cross-section may cause intermittent connectivity or premature failure under load.",
        "repair_cost_inr": 10,
        "repair_time_minutes": 3,
        "replacement_part": "N/A (conductive epoxy / trace repair pen if within tolerance)",
        "inspection_steps": [
            "Measure remaining trace width against minimum design rule.",
            "Apply conductive repair epoxy if within tolerance.",
            "Re-test continuity after repair.",
        ],
    },
    "open_circuit": {
        "cause": "Broken or incomplete copper trace, often from etching or handling damage.",
        "action": "Reject PCB - open circuits are not field-repairable without rerouting.",
        "base_severity_score": 9.0,
        "expected_failure": "PCB non-functional - the affected net has no continuity; dependent circuitry will not operate.",
        "repair_cost_inr": 15,
        "repair_time_minutes": 4,
        "replacement_part": "Jumper wire (30AWG) bridging the break, if accessible",
        "inspection_steps": [
            "Continuity-test the affected net end-to-end.",
            "Locate exact break point visually or via thermal/continuity probing.",
            "Bridge with a fine jumper wire and re-test; reject if break is under a component.",
        ],
    },
    "short_circuit": {
        "cause": "Unwanted copper bridge between two traces due to etching residue or solder bridging.",
        "action": "Reject PCB immediately - risk of component damage or fire if powered on.",
        "base_severity_score": 9.5,
        "expected_failure": "Power section failure - risk of component damage, overheating, or fire if the board is powered on.",
        "repair_cost_inr": 15,
        "repair_time_minutes": 4,
        "replacement_part": "N/A (solder wick / bridge removal, not a component swap)",
        "inspection_steps": [
            "Visually confirm the bridging location under magnification.",
            "Remove excess copper/solder with solder wick or a precision blade.",
            "Re-test isolation resistance between the two nets before re-powering.",
        ],
    },
    "spur": {
        "cause": "Excess copper protrusion left after etching, not part of the intended trace.",
        "action": "Trim spur if isolated from other traces; re-inspect clearance after rework.",
        "base_severity_score": 2.5,
        "expected_failure": "Usually cosmetic; risk of future short if spur grows toward an adjacent net over time/vibration.",
        "repair_cost_inr": 5,
        "repair_time_minutes": 2,
        "replacement_part": "N/A (mechanical trim)",
        "inspection_steps": [
            "Confirm spur does not already bridge an adjacent net.",
            "Trim with a precision blade or re-etch pass.",
            "Re-inspect clearance against minimum design rule.",
        ],
    },
    "spurious_copper": {
        "cause": "Residual copper left in unintended areas due to incomplete etching.",
        "action": "Clean/rework if isolated; reject if bridging active nets.",
        "base_severity_score": 4.0,
        "expected_failure": "Isolated residue is cosmetic; residue bridging active nets behaves like a short circuit.",
        "repair_cost_inr": 8,
        "repair_time_minutes": 3,
        "replacement_part": "N/A (mechanical/chemical copper removal)",
        "inspection_steps": [
            "Check whether residue contacts any active net.",
            "Remove with a precision blade or re-etch touch-up.",
            "Re-test isolation resistance for adjacent nets.",
        ],
    },
    "missing_conductor": {
        "cause": "A required conductive path was never formed - design/manufacturing mismatch.",
        "action": "Reject PCB - functional path is absent and board will not operate correctly.",
        "base_severity_score": 9.7,
        "expected_failure": "PCB non-functional - an entire required signal/power path is absent.",
        "repair_cost_inr": 15,
        "repair_time_minutes": 4,
        "replacement_part": "Jumper wire (30AWG) routing the missing path, if geometrically feasible",
        "inspection_steps": [
            "Confirm against the schematic/netlist that a conductor is genuinely required here.",
            "Route a jumper wire replicating the missing path if physically accessible.",
            "Full continuity + isolation re-test before accepting the repair.",
        ],
    },
}

# Common component-level defects the Repair Recommendation Engine can also
# speak to when a detection's class name matches (useful once the model is
# extended with component-presence classes, e.g. "missing_capacitor").
COMPONENT_REPLACEMENT_HINTS = {
    "missing_resistor": {"part": "Check schematic for value/package (e.g. 10k Ohm, 0805)", "time_minutes": 3},
    "missing_capacitor": {"part": "100nF Ceramic Capacitor (confirm value from schematic)", "time_minutes": 2},
    "missing_diode": {"part": "1N4148 or schematic-specified diode (check polarity)", "time_minutes": 3},
    "missing_ic": {"part": "Schematic-specified IC (verify pinout/orientation before reflow)", "time_minutes": 8},
}

CRITICAL_SEVERITIES = {"Critical"}

# --------------------------------------------------------------------------
# Severity Index configuration (Novelty 3)
# --------------------------------------------------------------------------
# The final 0-10 Severity Index blends the defect type's base score with
# the fused AI confidence (see analysis/confidence_fusion.py) - a high-
# confidence Critical defect scores higher than a low-confidence one of
# the same type, which a fixed per-class score alone cannot express.
SEVERITY_INDEX_CONFIDENCE_WEIGHT = 0.30  # how much fused confidence can shift the base score
SEVERITY_INDEX_CRITICAL_FLOOR = 8.0      # Critical-class defects never score below this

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
