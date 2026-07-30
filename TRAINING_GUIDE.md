# YOLOv8 Training Guide — PCB Defect Detection

This guide covers preparing the **DeepPCB** dataset and training the
YOLOv8 model used by `detection/yolo_detector.py`.

## 📅 Suggested 4-week roadmap (if you have the time to do this properly)

| Week | Focus | Commands |
|---|---|---|
| 1 | Baseline pipeline | `prepare_dataset.py` → quick `yolov8n`, ~50 epochs → confirm end-to-end pipeline works |
| 2 | Real data collection | Label 200–500 of your own board images (LabelImg/Roboflow) → `merge_custom_dataset.py` → prioritize `missing_conductor` (no DeepPCB equivalent) |
| 3 | Full training + evaluation | `yolov8s`/`yolov8m`, more epochs → `evaluate_model.py` → check **per-class recall**, especially Critical classes |
| 4 | Hardening | Fine-tune weak classes found in week 3 → test edge cases (lighting/tilt) → export for edge deployment if needed |

See `training/evaluate_model.py --help` and `datasets/merge_custom_dataset.py --help`
for the two tools that support weeks 2–4.

---

## 1. Get the dataset

DeepPCB: https://github.com/tangsanli5201/DeepPCB

```bash
cd datasets
git clone https://github.com/tangsanli5201/DeepPCB.git deeppcb_raw
```

DeepPCB provides paired "template / test" image groups with defect
annotations as `.txt` files (`x1 y1 x2 y2 label`), where `label` is
1–6 using DeepPCB's own numbering (open, short, mousebite, spur,
copper, pin-hole). Our converter remaps these to the 7-class
taxonomy used across this project (`config.DEFECT_CLASSES`):

| DeepPCB label | Our class name       | Severity (default) |
|---------------|-----------------------|---------------------|
| 1 (open)      | `open_circuit`         | Critical            |
| 2 (short)     | `short_circuit`        | Critical            |
| 3 (mousebite) | `mouse_bite`           | Minor               |
| 4 (spur)      | `spur`                 | Minor               |
| 5 (copper)    | `spurious_copper`      | Moderate            |
| 6 (pin-hole)  | `missing_hole`         | Moderate            |
| —             | `missing_conductor`    | Critical (add your own labeled data for this class — DeepPCB has no direct equivalent) |

## 2. Convert to YOLO format

```bash
python datasets/prepare_dataset.py --source datasets/deeppcb_raw --output datasets/yolo_format
```

This will:
- Walk the raw dataset matching each image to its annotation file
- Convert absolute pixel boxes to normalized YOLO `xywh` format
- Split 80/20 into `train`/`val`
- Write `datasets/pcb_defect.yaml` (the file `train_yolo.py` reads)

Resulting structure:

```
datasets/yolo_format/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
datasets/pcb_defect.yaml
```

## 3. Train

```bash
pip install ultralytics

python training/train_yolo.py \
    --data datasets/pcb_defect.yaml \
    --model yolov8n.pt \
    --epochs 100 \
    --batch 16 \
    --imgsz 640 \
    --device 0            # use "cpu" if no GPU is available
```

Model size guidance:
- `yolov8n.pt` — fastest, best for Raspberry Pi / Jetson Nano edge inference
- `yolov8s.pt` / `yolov8m.pt` — higher accuracy, needs a GPU for real-time speed
- Start with `n`, only move up if recall on small defects (mouse bites, spurs) is insufficient

Training produces:
```
runs/detect/pcb_defect_model/weights/best.pt
runs/detect/pcb_defect_model/weights/last.pt
runs/detect/pcb_defect_model/results.png   (loss/mAP curves)
```

## 4. Deploy the trained model

```bash
cp runs/detect/pcb_defect_model/weights/best.pt models/best.pt
```

Or pass `--auto-deploy` to `train_yolo.py` to do this automatically.
`detection/yolo_detector.py` picks up `models/best.pt` automatically on
next app restart — no code changes required.

## 5. Evaluate

```python
from ultralytics import YOLO
model = YOLO("models/best.pt")
metrics = model.val(data="datasets/pcb_defect.yaml")
print(metrics.box.map50, metrics.box.map)
```

Track **mAP50** (localization + classification at IoU 0.5) and recall
per class — for a fault-detection line, recall on Critical-severity
classes (`open_circuit`, `short_circuit`, `missing_conductor`) matters
more than raw mAP, since a missed critical defect is far costlier than
a false positive the OpenCV hybrid stage can help filter out.

## 6. Re-training on your own PCB images

If you're inspecting a specific board family, DeepPCB alone likely
won't generalize perfectly. Recommended process:
1. Collect 200–500 real images of your boards (both good and defective)
2. Label with [LabelImg](https://github.com/heartexlab/labelImg) or
   [Roboflow](https://roboflow.com) directly in YOLO format
3. Merge with the converted DeepPCB set, or fine-tune `models/best.pt`
   further on just your images with a low learning rate (`--epochs 30`)
4. Always keep a held-out validation set from your *own* boards, since
   that's the distribution the system will actually see in production

## 7. Edge deployment notes (Jetson Nano / Raspberry Pi)

- Export to a lighter runtime for faster inference:
  ```bash
  yolo export model=models/best.pt format=onnx        # ONNX Runtime
  yolo export model=models/best.pt format=engine       # TensorRT (Jetson only)
  yolo export model=models/best.pt format=ncnn         # good CPU option for RPi
  ```
- Update `config.YOLO_WEIGHTS_PATH` / `YOLO_DEVICE` accordingly, and
  swap the `YOLO(...)` loader in `detection/yolo_detector.py` for the
  matching Ultralytics export runtime if you move away from `.pt`.
- Lower `config.YOLO_IMAGE_SIZE` (e.g. 416) on constrained devices to
  trade a small amount of accuracy for real-time FPS.
