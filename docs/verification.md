# Verification record

Verified in a Linux cloud environment using Python 3.12.14 and Node.js 24.22.3.

## Automated checks

- Backend: 30 tests passed. Covers API health, image upload, invalid model/settings, image validation and EXIF rotation, visible inference failures, WebSocket validation/recovery and origin rejection, ByteTrack association/reset, motion speed and crossing hysteresis, required labels, duplicate detections, class confusion, empty labeled images, AP ordering, and image-isolated matching.
- Frontend: 6 tests passed in jsdom. Covers one frame in flight, pause/resume, camera cleanup, late responses, permission denial, a camera opening after cancellation, and stream timeout.
- Production frontend: TypeScript compilation and Vite build passed. Vite reports a non-blocking large bundle advisory because charting is included in the initial bundle.
- Real YOLO11 nano image inference passed against the official Ultralytics bus sample: bus and four people detected, with finite coordinates and valid confidence scores.
- Real YOLO11 small image inference passed against the same sample.
- Optional YOLO-World with CLIP passed on CPU using custom prompts `bus, person`; returned detections used only the requested labels.
- Optional BLIP captioning passed on CPU and returned a nonempty scene description. This verifies execution, not caption accuracy.
- Real WebSocket inference/tracking passed across three frames: five objects retained track IDs and three-point paths.
- Benchmark endpoint completed all six configurations with one warmup and three measured runs each. Observed warm CPU latency ranged approximately 15–64 ms on this cloud machine. This is not an RTX 4050 benchmark or an accuracy claim.

## Versions used

Ultralytics 8.4.218 (pinned because tracker API compatibility matters), torch 2.15.0+cpu, torchvision 0.29.2+cpu, FastAPI 0.165.0, NumPy 2.5.5, OpenCV 4.14.0.94, pandas 3.1.1, pytest 9.2.0, Vite 6.4.6, Vitest 3.2.7. Frontend package versions are locked in package-lock.json. PyTorch builds vary by operating system and GPU support; choose an officially compatible torch/torchvision pair.

## Not verified on physical hardware

- Physical webcam permissions, selection and image quality.
- NVIDIA CUDA inference / FP16 execution / RTX 4050 VRAM use.
- Windows installation and video-codec compatibility.
- Browser layout, annotated screenshot export, and graph PNG export. The managed preview relay failed to become ready, so browser QA could not run. Build and jsdom tests passed; they do not replace browser testing.

## Local acceptance checklist

1. Start both services following the README and open localhost:5173.
2. Upload an image. Confirm correctly aligned boxes, real labels, latency, and a clean no-detection result on an empty image. Download its annotated PNG.
3. Start the webcam and accept the browser prompt. Move an object across the virtual line and inspect IDs, paths, pixel speeds, and crossing count. Camera movement and occlusion can disrupt tracking.
4. Pause/resume, then stop. Confirm the browser's camera-in-use indicator turns off after stopping. Deny camera permission and verify image upload still works.
5. Upload a supported local video and verify sampled frame tracking, pause/resume, and stop at end.
6. Change confidence, model, resolution and device. On CPU-only systems, explicit CUDA should fail with an actionable message; Auto should work.
7. Export CSV, JSON and chart PNG. Confirm observations correspond to your session and bounded history.
8. Run the experiment workspace, then evaluate an independently labeled JSON dataset. Verify a deliberately wrong prediction lowers metrics.
9. Install optional dependencies, restart the backend, and test custom descriptions and scene captioning.

GitHub Actions includes backend and frontend checks without downloading model weights. The scripts under scripts/ perform opt-in real-model integration checks that require network access and additional downloads.
