# Edge Deployment Guide — Raspberry Pi / NVIDIA Jetson Nano

This project was built with edge deployment in mind: every module is
decoupled behind plain Python interfaces (no hard dependency on a
desktop OS, GPU, or cloud connectivity to run).

## Raspberry Pi (CPU-only)

1. Use Raspberry Pi OS (64-bit) for best wheel availability.
2. Install system deps:
   ```bash
   sudo apt update
   sudo apt install -y python3-pip python3-opencv libatlas-base-dev
   ```
3. Install Python deps (CPU torch build):
   ```bash
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
   ```
4. In `config.py`, set:
   ```python
   YOLO_DEVICE = "cpu"
   YOLO_IMAGE_SIZE = 416   # smaller = faster on limited CPU
   ```
5. For real-time speed, export the trained model to NCNN (fast on ARM CPUs):
   ```bash
   yolo export model=models/best.pt format=ncnn
   ```
   then point `detection/yolo_detector.py`'s loader at the exported model.
6. Attach a USB or Pi Camera Module and use `capture/webcam_stream.py`
   (`run_standalone_loop()`) for a headless inspection-line script, or
   run the Streamlit UI over the local network:
   ```bash
   streamlit run app.py --server.address 0.0.0.0
   ```

## NVIDIA Jetson Nano (GPU-accelerated)

1. Flash JetPack (includes CUDA, cuDNN, TensorRT) via NVIDIA SDK Manager.
2. Install the Jetson-specific PyTorch wheel (NOT the PyPI `torch` package
   — use NVIDIA's prebuilt wheel matching your JetPack version, see
   https://forums.developer.nvidia.com/t/pytorch-for-jetson).
3. Install remaining requirements:
   ```bash
   pip install ultralytics opencv-python-headless streamlit reportlab firebase-admin pandas
   ```
4. In `config.py`:
   ```python
   YOLO_DEVICE = "0"   # use the Jetson's onboard GPU
   ```
5. For maximum FPS, export to TensorRT:
   ```bash
   yolo export model=models/best.pt format=engine device=0
   ```
   TensorRT engines are hardware-specific — re-export on the exact Jetson
   unit you'll deploy to, don't copy `.engine` files between devices.
6. Use `jtop` (`pip install jetson-stats`) to monitor GPU/thermal load
   during sustained inspection-line operation.

## General edge-deployment checklist

- [ ] Model exported to a lightweight runtime (NCNN / ONNX / TensorRT)
- [ ] `config.YOLO_DEVICE` matches the target hardware
- [ ] Local SQLite fallback verified working (in case the line has no
      internet connectivity to reach Firebase)
- [ ] `outputs/` directory mounted on storage with enough free space for
      annotated images + PDFs (rotate/archive old files periodically)
- [ ] Streamlit run behind a local network address (`--server.address 0.0.0.0`)
      if operators need to view the dashboard from another device on the line
- [ ] Camera exposure/focus locked (autofocus hunting will hurt YOLO
      consistency on a fixed inspection rig)
- [ ] Verify actual achieved FPS matches the line's belt/conveyor speed
      before going live — a slower model than the line requires will
      cause missed boards, not just slow feedback
