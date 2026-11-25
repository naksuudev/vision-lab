"""Real model integration check for streaming/tracking and parameter benchmarking."""

import base64
import json
import urllib.request
from fastapi.testclient import TestClient
from app.main import app

with urllib.request.urlopen(
    "https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg", timeout=60
) as r:
    raw = r.read()
with TestClient(app) as client:
    with client.websocket_connect(
        "/api/stream", headers={"origin": "http://localhost:5173"}
    ) as ws:
        for timestamp in (1.0, 1.1, 1.2):
            ws.send_json(
                {
                    "image": base64.b64encode(raw).decode(),
                    "timestamp": timestamp,
                    "options": {"device": "cpu"},
                }
            )
            response = ws.receive_json()
            assert "error" not in response, response
            tracked = [d for d in response["detections"] if d["track_id"] is not None]
            assert tracked, response
        assert any(len(d["path"]) == 3 for d in tracked)
        assert all(d["speed_px_s"] is None or d["speed_px_s"] >= 0 for d in tracked)
        print(
            json.dumps(
                {
                    "tracked_objects": len(tracked),
                    "frames": 3,
                    "path_lengths": [len(d["path"]) for d in tracked],
                }
            )
        )
    response = client.post(
        "/api/benchmark",
        files={"file": ("bus.jpg", raw, "image/jpeg")},
        data={"options": '{"device":"cpu"}'},
    )
    response.raise_for_status()
    rows = response.json()["results"]
    assert len(rows) == 6 and all(r["mean_ms"] > 0 and r["repeats"] == 3 for r in rows)
    print(json.dumps({"benchmark": rows}))
    response = client.post(
        "/api/detect",
        files={"file": ("bus.jpg", raw, "image/jpeg")},
        data={"options": '{"device":"cpu","model":"yolo11s"}'},
    )
    response.raise_for_status()
    assert any(d["label"] == "bus" for d in response.json()["detections"])
    print("YOLO11 small detection passed")
