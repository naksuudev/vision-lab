"""Optional integration check; downloads YOLO-World/CLIP and/or BLIP weights."""

import argparse
import json
import urllib.request
from fastapi.testclient import TestClient
from app.main import app

parser = argparse.ArgumentParser()
parser.add_argument("--caption", action="store_true")
args = parser.parse_args()
with urllib.request.urlopen(
    "https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg", timeout=60
) as r:
    raw = r.read()
with TestClient(app) as client:
    if args.caption:
        response = client.post(
            "/api/caption", files={"file": ("bus.jpg", raw, "image/jpeg")}
        )
        response.raise_for_status()
        assert response.json()["caption"].strip()
        print(response.json())
    else:
        response = client.post(
            "/api/detect",
            files={"file": ("bus.jpg", raw, "image/jpeg")},
            data={
                "options": json.dumps(
                    {
                        "model": "yolov8s-worldv2",
                        "prompts": ["bus", "person"],
                        "device": "cpu",
                    }
                )
            },
        )
        if response.status_code != 200:
            print(response.text)
        response.raise_for_status()
        result = response.json()
        assert result["detections"], result
        assert all(d["label"] in ("bus", "person") for d in result["detections"])
        print(
            json.dumps(
                {
                    "model": result["model"],
                    "labels": [d["label"] for d in result["detections"]],
                    "inference_ms": result["inference_ms"],
                }
            )
        )
