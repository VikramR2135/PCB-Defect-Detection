"""
training/train_yolo.py
------------------------
Trains a YOLOv8 model on the PCB defect dataset (DeepPCB, converted to
YOLO format - see datasets/prepare_dataset.py and docs/TRAINING_GUIDE.md).

Usage:
    python training/train_yolo.py --epochs 100 --batch 16 --model yolov8n.pt

After training, copy the best weights into models/best.pt:
    cp runs/detect/pcb_defect_model/weights/best.pt models/best.pt
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

# Ensure the project root is importable regardless of invocation directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on the PCB defect dataset")
    parser.add_argument("--data", type=str, default=str(Path(config.DATASETS_DIR) / "pcb_defect.yaml"),
                         help="Path to the dataset YAML file")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                         help="Base model to fine-tune (yolov8n/s/m/l/x.pt)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16,
                         help="Batch size. On a VRAM-limited GPU (e.g. 4-6GB laptop cards), pass "
                              "-1 to let Ultralytics auto-select a batch size that targets ~60%% "
                              "GPU memory usage instead of guessing a fixed number yourself.")
    parser.add_argument("--imgsz", type=int, default=config.YOLO_IMAGE_SIZE)
    parser.add_argument("--device", type=str, default=config.YOLO_DEVICE,
                         help="'0' for GPU, 'cpu' for CPU-only training")
    parser.add_argument("--workers", type=int, default=(0 if os.name == "nt" else 8),
                         help="DataLoader worker processes. Defaults to 0 on Windows, since "
                              "Windows must reload the full torch+CUDA DLL stack in every "
                              "spawned worker process, which commonly fails with "
                              "'paging file is too small' on machines with a small virtual "
                              "memory allocation. 0 keeps data loading in the main process "
                              "(slightly slower per-epoch, but avoids the crash entirely). "
                              "If you've increased your Windows paging file size, 2-4 workers "
                              "is a reasonable middle ground.")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="pcb_defect_model")
    parser.add_argument("--auto-deploy", action="store_true",
                         help="Automatically copy best.pt into models/best.pt after training")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading base model: {args.model}")
    model = YOLO(args.model)

    print(
        f"Starting training | data={args.data} | epochs={args.epochs} | "
        f"batch={args.batch} | imgsz={args.imgsz} | device={args.device} | workers={args.workers}"
    )
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=20,           # early stopping
        save=True,
        plots=True,
        exist_ok=True,
        # Augmentations tuned for small, high-contrast PCB defect regions:
        mosaic=1.0,
        mixup=0.1,
        degrees=5.0,           # small rotation only - PCB orientation is usually fixed
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        flipud=0.0,             # PCBs are rarely inspected upside down
    )

    print("\nTraining complete.")
    print(f"Best weights: {args.project}/{args.name}/weights/best.pt")

    # Validate on the val split
    print("\nRunning validation...")
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")

    if args.auto_deploy:
        best_path = Path(args.project) / args.name / "weights" / "best.pt"
        if best_path.exists():
            shutil.copy(best_path, config.YOLO_WEIGHTS_PATH)
            print(f"Deployed best weights to {config.YOLO_WEIGHTS_PATH}")
        else:
            print(f"Could not find {best_path} to auto-deploy.")
    else:
        print(
            f"\nTo deploy this model, run:\n"
            f"  cp {args.project}/{args.name}/weights/best.pt {config.YOLO_WEIGHTS_PATH}"
        )


if __name__ == "__main__":
    main()
