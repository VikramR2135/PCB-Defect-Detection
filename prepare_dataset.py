"""
datasets/prepare_dataset.py
------------------------------
Converts the raw DeepPCB dataset into YOLOv8 training format
(images/ + labels/ with normalized xywh .txt annotations), and writes
the dataset YAML that training/train_yolo.py consumes.

DeepPCB's real on-disk layout (https://github.com/tangsanli5201/DeepPCB)
after cloning is:

    PCBData/
        group00041/
            00041/            <- images: 00041000_test.jpg, 00041000_temp.jpg, ...
            00041_not/        <- annotations: 00041000.txt, ... (NOTE: separate
                                  sibling folder, suffix stripped from filename)
        group12000/
            12000/
            12000_not/
        ...

Each annotation file corresponds to the "_test" image (the one WITH
defects; "_temp" is the defect-free template/reference and is not used
for training here). Annotation lines are `x1 y1 x2 y2 label` (space or
comma-separated depending on release), where label is an integer 1-6:
    1 = open, 2 = short, 3 = mousebite, 4 = spur,
    5 = copper (spurious copper), 6 = pin-hole (missing hole)

This script walks the tree looking for "*_not" folders (the real
layout above), and falls back to a same-name-stem image+.txt pairing
in the same folder for other DeepPCB-derived distributions that use
that simpler layout instead.

It remaps DeepPCB's labels to our 7-class taxonomy (config.DEFECT_CLASSES),
converts absolute pixel boxes to normalized YOLO xywh, and performs an
80/20 train/val split.

Usage:
    python datasets/prepare_dataset.py --source datasets/deeppcb_raw --output datasets/yolo_format

    # If you cloned the repo and your images are under deeppcb_raw/PCBData/,
    # point --source directly at PCBData for a small speedup (skips walking
    # the repo's other files):
    python datasets/prepare_dataset.py --source datasets/deeppcb_raw/PCBData --output datasets/yolo_format
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2

# Ensure the project root (parent of this file's folder) is importable,
# so `import config` works whether this script is run as
# `python datasets/prepare_dataset.py` (script dir only on sys.path by
# default) or `python -m datasets.prepare_dataset` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

# Maps DeepPCB's original numeric labels to our defect taxonomy.
# NOTE: DeepPCB has no direct "missing_conductor" class; if your source
# data includes it under a different label, add the mapping here.
DEEPPCB_LABEL_MAP = {
    1: "open_circuit",
    2: "short_circuit",
    3: "mouse_bite",
    4: "spur",
    5: "spurious_copper",
    6: "missing_hole",
}

CLASS_TO_INDEX = {name: idx for idx, name in enumerate(config.DEFECT_CLASSES)}


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare DeepPCB dataset for YOLOv8 training")
    parser.add_argument("--source", type=str, default=str(config.DATASETS_DIR / "deeppcb_raw"),
                         help="Path to the raw, unzipped DeepPCB dataset")
    parser.add_argument("--output", type=str, default=str(config.DATASETS_DIR / "yolo_format"),
                         help="Output directory for YOLO-formatted dataset")
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def convert_annotation_line(line: str, img_w: int, img_h: int):
    """Convert one DeepPCB annotation line to a YOLO-format label line, or None if unmapped."""
    line = line.strip()
    if not line:
        return None
    # DeepPCB releases vary between space- and comma-separated annotation lines.
    parts = line.replace(",", " ").split()
    if len(parts) != 5:
        return None
    x1, y1, x2, y2, label = (float(parts[0]), float(parts[1]), float(parts[2]),
                              float(parts[3]), int(float(parts[4])))
    class_name = DEEPPCB_LABEL_MAP.get(label)
    if class_name is None:
        return None
    class_idx = CLASS_TO_INDEX[class_name]

    x_center = ((x1 + x2) / 2.0) / img_w
    y_center = ((y1 + y2) / 2.0) / img_h
    width = abs(x2 - x1) / img_w
    height = abs(y2 - y1) / img_h

    return f"{class_idx} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def find_pairs(source_dir: Path):
    """
    Yield (image_path, annotation_path) pairs, supporting both DeepPCB
    layouts seen in the wild:

    1. Real DeepPCB repo layout (the common case): annotations live in a
       sibling "*_not" folder, e.g. images in "00041/00041000_test.jpg"
       pair with the annotation "00041_not/00041000.txt" - the "_test"
       suffix is stripped and the folder swaps "00041" -> "00041_not".
       Only "_test" images are used (they contain the actual defects;
       "_temp" images are the defect-free template/reference).

    2. Simple flat layout: image and same-stem ".txt" annotation sit in
       the same folder (used by some re-packaged DeepPCB mirrors).
    """
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    found_any = False

    # --- Layout 1: "_not" sibling folders (the real DeepPCB layout) ---
    not_dirs = [p for p in source_dir.rglob("*_not") if p.is_dir()]
    for not_dir in not_dirs:
        image_dir = not_dir.parent / not_dir.name[: -len("_not")]
        if not image_dir.is_dir():
            continue
        for ann_path in sorted(not_dir.glob("*.txt")):
            stem = ann_path.stem  # e.g. "00041000"
            test_image = None
            for ext in image_extensions:
                candidate = image_dir / f"{stem}_test{ext}"
                if candidate.exists():
                    test_image = candidate
                    break
                candidate_upper = image_dir / f"{stem}_test{ext.upper()}"
                if candidate_upper.exists():
                    test_image = candidate_upper
                    break
            if test_image is not None:
                found_any = True
                yield test_image, ann_path

    if found_any:
        return

    # --- Layout 2: fallback - same-stem image + .txt in the same folder ---
    images = [p for p in source_dir.rglob("*") if p.suffix.lower() in image_extensions]
    for img_path in images:
        ann_path = img_path.with_suffix(".txt")
        if ann_path.exists():
            yield img_path, ann_path


def main():
    args = parse_args()
    random.seed(args.seed)

    source_dir = Path(args.source)
    output_dir = Path(args.output)

    if not source_dir.exists():
        print(f"ERROR: Source directory not found: {source_dir}")
        print("Download DeepPCB from https://github.com/tangsanli5201/DeepPCB and unzip it here first.")
        return

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    pairs = list(find_pairs(source_dir))
    if not pairs:
        print(f"No image/annotation pairs found under {source_dir}.")
        print("Expected either:")
        print("  1. DeepPCB's real layout: <source>/**/<name>/<id>_test.jpg paired with")
        print("     <source>/**/<name>_not/<id>.txt (e.g. PCBData/group00041/00041/00041000_test.jpg")
        print("     + PCBData/group00041/00041_not/00041000.txt)")
        print("  2. A flat layout: <image>.jpg next to a same-named <image>.txt")
        print(f"Try pointing --source directly at the PCBData folder if it exists under {source_dir}, e.g.:")
        print(f"  python datasets/prepare_dataset.py --source {source_dir / 'PCBData'} --output <output>")
        return

    random.shuffle(pairs)
    val_count = max(1, int(len(pairs) * args.val_split))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    print(f"Found {len(pairs)} annotated images -> {len(train_pairs)} train / {len(val_pairs)} val")

    def process_split(split_pairs, split_name):
        converted = 0
        for img_path, ann_path in split_pairs:
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"Skipping unreadable image: {img_path}")
                continue
            h, w = image.shape[:2]

            yolo_lines = []
            with open(ann_path, "r") as f:
                for line in f:
                    converted_line = convert_annotation_line(line, w, h)
                    if converted_line:
                        yolo_lines.append(converted_line)

            if not yolo_lines:
                continue  # skip images with no mappable defects

            dest_img = output_dir / "images" / split_name / img_path.name
            dest_label = output_dir / "labels" / split_name / (img_path.stem + ".txt")

            shutil.copy(img_path, dest_img)
            with open(dest_label, "w") as f:
                f.write("\n".join(yolo_lines))
            converted += 1
        return converted

    train_converted = process_split(train_pairs, "train")
    val_converted = process_split(val_pairs, "val")

    print(f"Converted {train_converted} train / {val_converted} val images to YOLO format.")

    # Write dataset YAML
    yaml_path = config.DATASETS_DIR / "pcb_defect.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"path: {output_dir.resolve()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n\n")
        f.write(f"nc: {len(config.DEFECT_CLASSES)}\n")
        f.write("names:\n")
        for idx, name in enumerate(config.DEFECT_CLASSES):
            f.write(f"  {idx}: {name}\n")

    print(f"Wrote dataset YAML to {yaml_path}")
    print("Next step: python training/train_yolo.py --data", str(yaml_path))


if __name__ == "__main__":
    main()
