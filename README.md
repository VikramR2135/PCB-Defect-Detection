# models/

Place your trained YOLOv8 weights here as `best.pt`.

- `best.pt` — trained PCB defect weights (produced by `training/train_yolo.py`, see docs/TRAINING_GUIDE.md)

If `best.pt` is not present, `detection/yolo_detector.py` automatically
falls back to the generic `yolov8n.pt` base model (auto-downloaded by
Ultralytics on first run) so the rest of the app keeps working — it just
won't recognize PCB-specific defect classes until you train and drop a
model here.
