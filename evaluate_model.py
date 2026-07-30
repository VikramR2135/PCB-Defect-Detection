"""
training/evaluate_model.py
------------------------------
Generates a detailed, per-class evaluation report for a trained YOLOv8
PCB defect model - not just overall mAP, but per-class precision/recall,
a confusion matrix, and a flagged list of "weak classes" that need more
labeled data before the model is production-ready.

For a fault-detection line, RECALL on Critical-severity classes
(open_circuit, short_circuit, missing_conductor) matters far more than
overall mAP - a missed critical defect ships a bad board, while a false
positive just costs a re-check. This script surfaces that explicitly
instead of burying it in a single aggregate score.

Usage:
    python training/evaluate_model.py --weights models/best.pt --data datasets/pcb_defect.yaml
    python training/evaluate_model.py --weights models/best.pt --data datasets/pcb_defect.yaml --min-recall 0.85
"""

import argparse
import sys
from pathlib import Path

# Ensure the project root is importable regardless of invocation directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLOv8 PCB defect model")
    parser.add_argument("--weights", type=str, default=config.YOLO_WEIGHTS_PATH,
                         help="Path to trained weights (best.pt)")
    parser.add_argument("--data", type=str, default=str(config.DATASETS_DIR / "pcb_defect.yaml"),
                         help="Path to the dataset YAML file")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"],
                         help="Which split to evaluate against")
    parser.add_argument("--conf", type=float, default=config.YOLO_CONFIDENCE_THRESHOLD)
    parser.add_argument("--iou", type=float, default=config.YOLO_IOU_THRESHOLD)
    parser.add_argument("--min-recall", type=float, default=0.85,
                         help="Recall threshold below which a class is flagged as 'weak' "
                              "and needs more labeled data")
    parser.add_argument("--critical-min-recall", type=float, default=0.92,
                         help="Higher recall bar applied to Critical-severity classes "
                              "(open_circuit, short_circuit, missing_conductor)")
    parser.add_argument("--output-dir", type=str, default="runs/evaluate",
                         help="Where to save the confusion matrix plot and PR curves")
    return parser.parse_args()


def main():
    args = parse_args()

    if not Path(args.weights).exists():
        print(f"ERROR: weights file not found: {args.weights}")
        print("Train a model first (see training/train_yolo.py) or point --weights at your best.pt")
        sys.exit(1)

    from ultralytics import YOLO

    print(f"Loading model: {args.weights}")
    model = YOLO(args.weights)

    print(f"Running validation on '{args.split}' split of {args.data} "
          f"(conf={args.conf}, iou={args.iou})...")
    metrics = model.val(
        data=args.data, split=args.split, conf=args.conf, iou=args.iou,
        project=args.output_dir, name="eval", plots=True, exist_ok=True,
    )

    class_names = model.names if hasattr(model, "names") else {i: n for i, n in enumerate(config.DEFECT_CLASSES)}
    critical_classes = {
        name for name, sev in config.DEFECT_SEVERITY.items() if sev == "Critical"
    }

    print("\n" + "=" * 72)
    print("OVERALL METRICS")
    print("=" * 72)
    print(f"  mAP50:     {metrics.box.map50:.4f}")
    print(f"  mAP50-95:  {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall:    {metrics.box.mr:.4f}")

    print("\n" + "=" * 72)
    print("PER-CLASS METRICS")
    print("=" * 72)
    print(f"{'Class':<22}{'Precision':>10}{'Recall':>10}{'mAP50':>10}  Status")
    print("-" * 72)

    weak_classes = []
    weak_critical_classes = []

    try:
        per_class_precision = metrics.box.p
        per_class_recall = metrics.box.r
        per_class_map50 = metrics.box.ap50
        class_indices = metrics.box.ap_class_index
    except AttributeError:
        print("Could not extract per-class arrays from this Ultralytics version's metrics object.")
        print("Overall metrics above are still valid.")
        class_indices = []

    for idx_pos, cls_idx in enumerate(class_indices):
        cls_idx = int(cls_idx)
        name = class_names.get(cls_idx, f"class_{cls_idx}")
        precision = float(per_class_precision[idx_pos])
        recall = float(per_class_recall[idx_pos])
        map50 = float(per_class_map50[idx_pos])

        is_critical = name in critical_classes
        threshold = args.critical_min_recall if is_critical else args.min_recall

        if recall < threshold:
            status = "⚠ WEAK (Critical)" if is_critical else "⚠ WEAK"
            if is_critical:
                weak_critical_classes.append(name)
            else:
                weak_classes.append(name)
        else:
            status = "✓ OK"

        tag = " [CRITICAL]" if is_critical else ""
        print(f"{name + tag:<22}{precision:>10.3f}{recall:>10.3f}{map50:>10.3f}  {status}")

    print("\n" + "=" * 72)
    print("RECOMMENDATIONS")
    print("=" * 72)
    if weak_critical_classes:
        print(f"🔴 URGENT - Critical-severity classes below {args.critical_min_recall:.0%} recall:")
        for name in weak_critical_classes:
            print(f"     - {name}: collect more labeled examples before deploying to production.")
    if weak_classes:
        print(f"🟠 Non-critical classes below {args.min_recall:.0%} recall (lower priority, still worth addressing):")
        for name in weak_classes:
            print(f"     - {name}")
    if not weak_critical_classes and not weak_classes:
        print("✅ All classes meet the configured recall thresholds. Model looks ready for field testing.")

    print(f"\nConfusion matrix + PR curves saved to: {args.output_dir}/eval/")
    print("Review confusion_matrix.png to see which classes get confused with each other - ")
    print("that tells you exactly which class PAIRS need more distinguishing examples,")
    print("not just which single class needs more data overall.")


if __name__ == "__main__":
    main()
