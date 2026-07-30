"""
datasets/merge_custom_dataset.py
------------------------------------
Merges your own labeled real-board images (from LabelImg / Roboflow /
CVAT, already exported in YOLO format) into the DeepPCB-derived dataset
produced by prepare_dataset.py - so training/train_yolo.py trains on
one combined set instead of DeepPCB alone.

This matters because DeepPCB alone often won't generalize to your
actual camera/lighting/board setup (see docs/TRAINING_GUIDE.md,
step 6) - and it has no direct "missing_conductor" class, so that
class specifically depends on data merged in by this script.

Expects your custom dataset in standard YOLO layout:
    your_custom_dataset/
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/

with label files using the SAME class indices as config.DEFECT_CLASSES
(0=missing_hole, 1=mouse_bite, 2=open_circuit, 3=short_circuit,
 4=spur, 5=spurious_copper, 6=missing_conductor) - if your labeling
tool used different class ordering, use --class-map to remap.

Usage:
    python datasets/merge_custom_dataset.py --custom-source path/to/your_custom_dataset

    # If your labeling tool ordered classes differently, e.g. your
    # class 0 = open_circuit (our class 2):
    python datasets/merge_custom_dataset.py --custom-source path/to/your_custom_dataset \\
        --class-map "0:2,1:0,2:6"
"""

import argparse
import shutil
import sys
from pathlib import Path

# Ensure the project root is importable regardless of invocation directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config


def parse_args():
    parser = argparse.ArgumentParser(description="Merge a custom labeled dataset into the YOLO training set")
    parser.add_argument("--custom-source", type=str, required=True,
                         help="Path to your custom dataset (YOLO layout: images/{train,val}, labels/{train,val})")
    parser.add_argument("--target", type=str, default=str(config.DATASETS_DIR / "yolo_format"),
                         help="The combined YOLO dataset directory (default: datasets/yolo_format, "
                              "same one prepare_dataset.py writes to)")
    parser.add_argument("--class-map", type=str, default=None,
                         help="Optional remap 'src_idx:dst_idx,src_idx:dst_idx,...' if your custom "
                              "dataset used different class indices than config.DEFECT_CLASSES")
    parser.add_argument("--prefix", type=str, default="custom",
                         help="Filename prefix added to merged files to avoid collisions with DeepPCB filenames")
    return parser.parse_args()


def parse_class_map(spec: str) -> dict:
    if not spec:
        return {}
    mapping = {}
    for pair in spec.split(","):
        src, dst = pair.split(":")
        mapping[int(src.strip())] = int(dst.strip())
    return mapping


def remap_label_file(src_path: Path, dst_path: Path, class_map: dict) -> int:
    """Copy a YOLO label file, remapping class indices if a map was given. Returns line count."""
    lines_out = []
    with open(src_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            cls_idx = int(parts[0])
            if class_map:
                if cls_idx not in class_map:
                    print(f"  WARNING: class index {cls_idx} in {src_path.name} has no mapping - skipping this box.")
                    continue
                cls_idx = class_map[cls_idx]
            parts[0] = str(cls_idx)
            lines_out.append(" ".join(parts))

    with open(dst_path, "w") as f:
        f.write("\n".join(lines_out))
    return len(lines_out)


def merge_split(custom_source: Path, target: Path, split: str, class_map: dict, prefix: str) -> int:
    src_images_dir = custom_source / "images" / split
    src_labels_dir = custom_source / "labels" / split
    dst_images_dir = target / "images" / split
    dst_labels_dir = target / "labels" / split

    if not src_images_dir.exists():
        print(f"  No '{split}' split found in custom dataset at {src_images_dir} - skipping.")
        return 0

    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_labels_dir.mkdir(parents=True, exist_ok=True)

    merged_count = 0
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    for img_path in sorted(src_images_dir.iterdir()):
        if img_path.suffix.lower() not in image_extensions:
            continue
        label_path = src_labels_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            print(f"  WARNING: no label file for {img_path.name} - skipping (unlabeled image).")
            continue

        new_stem = f"{prefix}_{img_path.stem}"
        dst_img_path = dst_images_dir / f"{new_stem}{img_path.suffix}"
        dst_label_path = dst_labels_dir / f"{new_stem}.txt"

        shutil.copy(img_path, dst_img_path)
        box_count = remap_label_file(label_path, dst_label_path, class_map)
        if box_count > 0:
            merged_count += 1

    return merged_count


def main():
    args = parse_args()
    custom_source = Path(args.custom_source)
    target = Path(args.target)
    class_map = parse_class_map(args.class_map)

    if not custom_source.exists():
        print(f"ERROR: custom dataset source not found: {custom_source}")
        return

    if class_map:
        print(f"Using class remap: {class_map}")
    else:
        print("No class remap given - assuming your custom dataset already uses "
              "config.DEFECT_CLASSES indices:")
        for i, name in enumerate(config.DEFECT_CLASSES):
            print(f"  {i}: {name}")

    total_merged = 0
    for split in ("train", "val"):
        print(f"\nMerging '{split}' split...")
        merged = merge_split(custom_source, target, split, class_map, args.prefix)
        print(f"  Merged {merged} labeled image(s) into {target / 'images' / split}")
        total_merged += merged

    print(f"\nDone. Merged {total_merged} custom-labeled image(s) into {target}.")
    print("Your combined dataset now includes both DeepPCB and your own labeled images.")
    print(f"Re-run training against the same YAML: python training/train_yolo.py --data {config.DATASETS_DIR / 'pcb_defect.yaml'}")
    print("\nTip: after merging, run training/evaluate_model.py and check whether recall improved "
          "specifically on the classes you added custom data for.")


if __name__ == "__main__":
    main()
