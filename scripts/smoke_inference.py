"""Manual integration check; downloads official YOLO weights and a sample image."""

import io
import json
import urllib.request
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
from app.main import app

url = "https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg"
with urllib.request.urlopen(url, timeout=60) as response:
    image = response.read()
with TestClient(app) as client:
    response = client.post(
        "/api/detect",
        files={"file": ("bus.jpg", image, "image/jpeg")},
        data={"options": '{"device":"cpu","size":640}'},
    )
    response.raise_for_status()
    result = response.json()
    assert result["width"] > 0 and result["height"] > 0
    assert any(d["label"] == "bus" for d in result["detections"]), result
    assert all(
        0 <= d["confidence"] <= 1 and len(d["box"]) == 4 for d in result["detections"]
    )
    assert result["inference_ms"] > 0 and result["device"] == "cpu"
    print(
        json.dumps(
            {
                "model": result["model"],
                "inference_ms": result["inference_ms"],
                "labels": [d["label"] for d in result["detections"]],
                "device": result["device"],
            },
            indent=2,
        )
    )
