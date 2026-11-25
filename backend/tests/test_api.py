import base64
import io
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from app import main


@pytest.fixture
def client():
    with TestClient(main.app) as client:
        yield client


@pytest.fixture
def png():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def fake_predict(monkeypatch):
    def predict(image, options, tracker=None, timestamp=None):
        assert image.shape == (48, 64, 3)
        assert image.dtype == np.uint8
        return {
            "width": 64,
            "height": 48,
            "detections": [],
            "inference_ms": 3.0,
            "model": options.model,
            "device": "cpu",
            "crossings": {"up": 0, "down": 0},
            "timestamp": timestamp,
            "confidence_is_accuracy": False,
        }

    monkeypatch.setattr(main.service, "predict", predict)


def test_health_does_not_load_model(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert main.service.model is None


def test_upload_image(client, png, fake_predict):
    response = client.post(
        "/api/detect", files={"file": ("test.png", png, "image/png")}
    )
    assert response.status_code == 200
    assert response.json()["width"] == 64
    assert response.json()["confidence_is_accuracy"] is False
    assert response.json()["detections"] == []


@pytest.mark.parametrize(
    "options",
    [
        '{"confidence":2}',
        '{"model":"untrusted.pt"}',
        '{"size":42}',
        '{"model":"yolov8s-worldv2"}',
        '{"prompts":["dragon"]}',
        '{"device":"unknown"}',
    ],
)
def test_invalid_options(client, png, options):
    assert (
        client.post(
            "/api/detect", files={"file": ("test.png", png)}, data={"options": options}
        ).status_code
        == 422
    )


def test_invalid_upload(client):
    assert (
        client.post(
            "/api/detect", files={"file": ("bad.png", b"not an image")}
        ).status_code
        == 400
    )
    assert client.post("/api/detect").status_code == 422


def test_model_errors_are_visible(client, png, monkeypatch):
    def fail(*args):
        raise RuntimeError("weights download failed")

    monkeypatch.setattr(main.service, "predict", fail)
    response = client.post("/api/detect", files={"file": ("test.png", png)})
    assert response.status_code == 503
    assert "weights download failed" in response.json()["detail"]


def test_websocket_validation_and_recovery(client, png, fake_predict):
    with client.websocket_connect(
        "/api/stream", headers={"origin": "http://localhost:5173"}
    ) as ws:
        ws.send_json({"image": "invalid", "timestamp": 0})
        assert "error" in ws.receive_json()
        ws.send_json({"image": base64.b64encode(png).decode(), "timestamp": 1})
        assert ws.receive_json()["width"] == 64
        ws.send_json({"image": base64.b64encode(png).decode(), "timestamp": 2})
        assert ws.receive_json()["processed_fps"] > 0


def test_websocket_rejects_foreign_origin(client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/api/stream", headers={"origin": "https://untrusted.example"}
        ):
            pass


def test_requires_ground_truth(client):
    response = client.post(
        "/api/evaluate", json={"images": [{"image_id": "a", "predictions": []}]}
    )
    assert response.status_code == 422


def test_eval_endpoint(client):
    box = {"label": "person", "box": [0, 0, 10, 10], "confidence": 0.9}
    response = client.post(
        "/api/evaluate",
        json={
            "images": [{"image_id": "a", "predictions": [box], "ground_truth": [box]}]
        },
    )
    assert response.status_code == 200
    assert response.json()["map50_95"] == 1
