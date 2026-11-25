import os
from pathlib import Path

MODEL_DIR = Path(os.getenv("VISION_MODEL_DIR", "models")).resolve()
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
ALLOWED_ORIGINS = os.getenv(
    "VISION_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",")
MODELS = {
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
    "yolov8s-worldv2": "yolov8s-worldv2.pt",
}
