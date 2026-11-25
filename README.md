# Vision Lab

A local computer vision workspace for real object detection, browser-camera and video tracking, performance analysis, and labeled-data evaluation. Python/FastAPI runs inference; React/TypeScript displays the camera, annotations, charts, and results.

**No simulated detection data.** Standard mode uses pretrained YOLO11 COCO models (80 classes). Custom descriptions require optional YOLO-World. Predictions cannot identify every object or exact product model. Confidence is not measured accuracy.

## Windows quick start

Install **Python 3.11 or newer**, **Node.js 22 LTS or newer**, and Git. Python 3.12 was used for verification. Use a supported Python version for the PyTorch build you select.

In PowerShell:

```powershell
git clone https://github.com/SKYRUL16/vision-lab.git
cd vision-lab
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Choose **one** PyTorch installation. For a CPU-only setup:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

For an NVIDIA RTX 4050, update your NVIDIA driver and use the current **Windows / Pip / Python / CUDA** command from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/), substituting `.\.venv\Scripts\python.exe -m pip` for `pip`. Install the matching `torch` and `torchvision` wheels **before** the backend dependencies. The wheel bundles CUDA runtime libraries; a local CUDA toolkit is generally unnecessary for inference.

Install and start the backend:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".\backend[test]"
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --ws-max-size 15000000
```

Open a **second PowerShell terminal** in the repository:

```powershell
cd frontend
npm ci
npm run dev
```

Open **http://localhost:5173**. Keep both terminals running. API documentation is available at **http://127.0.0.1:8000/docs**. Use the same `localhost:5173` or `127.0.0.1:5173` address consistently. Other origins need `VISION_ORIGINS` configuration.

No PowerShell activation-policy changes are needed: the commands invoke the environment's Python directly. If `py -3.12` is unavailable, install Python 3.12 or substitute your supported Python version.

### Linux / macOS (CPU)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e './backend[test]'
cd backend
../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --ws-max-size 15000000
# In another terminal:
cd frontend
npm ci
npm run dev
```

On macOS, install PyTorch from the default PyPI index instead of the Linux/Windows CPU index. This app selects CPU on macOS; MPS acceleration is not implemented.

## Using the workspace

- **Upload an image:** JPEG, PNG, or WebP, up to 10 MiB / 16 megapixels. Upload works without camera permission. Change parameters and click **Analyze again** to rerun it.
- **Camera:** click **Start camera** and allow browser access. Start/stop release and reacquire the device; pause suspends inference. Browser capture requires localhost or HTTPS. Raw frames are sent to your local backend, not a third-party inference service.
- **Video:** upload a browser-supported local video. It plays in the browser and sends sampled frames through the same WebSocket pipeline. This is real-time sampled analysis, not exhaustive frame-by-frame processing. Camera-resolution settings also cap transmitted frame width.
- **Tracking:** ByteTrack assigns session-local IDs, displays trajectories, and estimates speed in pixels/second from capture timestamps. A horizontal virtual line counts directional crossing events. Occlusion, low frame rate, camera motion, and ID changes can affect counts. Physical speed requires calibration and is not inferred here.
- **Charts:** measured completed-frame rate, inference latency, confidence distribution, counts over time, and class frequency. Frequencies are repeated observations, not unique-object totals. Charts retain 120 frames; detection history/export retain up to 5,000 observations in browser memory.
- **Exports:** annotated PNG capture, CSV/JSON observations, and analytics PNG. Use **Clear history** between stopped sessions.
- **Experiments:** benchmark 320/640/960 resolutions at confidence 0.25/0.5, with one warmup and three measurements per configuration. Compare nano and small models on the same image.
- **Evaluation:** upload explicitly labeled prediction JSON. See [evaluation format and methodology](docs/evaluation.md). Unlabeled images never produce accuracy metrics.

First model use downloads official weights and may take a few minutes. The dashboard shows actual loading/inference failures. Standard detection does not depend on optional models.

## Optional recognition

From the repository root:

```powershell
# YOLO-World text descriptions (requires Git)
.\.venv\Scripts\python.exe -m pip install -e ".\backend[open-vocabulary]"
# BLIP scene descriptions
.\.venv\Scripts\python.exe -m pip install -e ".\backend[caption]"
```

Restart the backend afterward. Select **YOLO-World** and enter comma-separated descriptions, or upload an image and click **Describe scene (optional)**. YOLO-World loads its detector and CLIP text encoder on demand. BLIP runs on CPU to preserve GPU memory. Empty detections are valid; captions can be wrong and are not ground truth. Downloads need access to GitHub, official CLIP weight hosting, and Hugging Face. See [model and dependency licensing](docs/licensing.md) before redistribution or commercial deployment.

## RTX 4050 / 6 GB VRAM

Start with **YOLO11 nano, 640 pixels, Auto device, 1280 capture width, 10 FPS cap**. The app uses FP16 inference on CUDA and FP32 on CPU, with batch size one. Only one detector configuration is cached at once. Switching models unloads the previous detector. Actual processing rate includes inference and throttling; it may be below the FPS cap.

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If CUDA is unavailable, Auto uses CPU. Explicit CUDA selection produces an error instead of silently changing devices. For an out-of-memory error, choose nano, lower resolution, or CPU. Optional models consume additional RAM and disk; BLIP stays on CPU. Hardware throughput is not guaranteed.

## Configuration and architecture

```text
backend/app/
  main.py         HTTP/WebSocket API and bounded inference scheduling
  inference.py    Lazy model loading and serialized inference
  imaging.py      Decode, EXIF orientation, size validation, BGR conversion
  tracking.py     Per-WebSocket ByteTrack and motion/crossing state
  evaluation.py   Ground-truth metrics and confusion matrix
  schemas.py      Validated request schemas
  config.py       Model allowlist, limits, origins, weights directory
frontend/src/
  App.tsx         Controls, detections, hardware, history and exports
  useVision.ts    Browser capture, one-frame-in-flight stream, overlays
  Charts.tsx      Recharts analytics and PNG export
  Workspaces.tsx  Experiments and labeled evaluation
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `VISION_MODEL_DIR` | `models` relative to backend working directory | Downloaded detector weights |
| `VISION_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated HTTP and WebSocket origins |

Inference runs in a worker thread behind a bounded gate; the event loop remains responsive. The frontend sends one frame and waits for its response before sending another. Model errors and stream timeouts stop capture and release the camera. Tracking resets on source/geometry/model/line changes, timestamp reversal, or gaps of three seconds or more. Short pauses preserve tracker state.

This is an **unauthenticated, single-user local application**, not a production internet service. Keep the backend bound to loopback. Frames are not permanently stored or logged; multipart uploads can use temporary files managed by the web framework. Model weights are cached. Exports save only when explicitly requested. No recording database or telemetry is added by this project. Do not expose this API remotely without authentication, TLS, request limits, and a deployment review.

## Tests and builds

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -q
cd ..\frontend
npm test
npm run build
```

A real inference smoke check downloads an official example image and pretrained weights:

```powershell
cd backend
..\.venv\Scripts\python.exe ..\scripts\smoke_inference.py
```

The frontend build writes `frontend/dist`. Its `/api` calls require a reverse proxy to FastAPI when served outside Vite's development server. Vite preview alone does not provide the API proxy.

See [verification notes](docs/verification.md) for what was tested and the remaining hardware/browser checks.
