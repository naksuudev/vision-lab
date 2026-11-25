import asyncio
import json
import time
from contextlib import asynccontextmanager
from functools import partial
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from .config import ALLOWED_ORIGINS, MAX_IMAGE_BYTES, MODELS
from .schemas import EvaluationRequest, FrameRequest, Options
from .imaging import decode_image, decode_frame
from .inference import InferenceService
from .tracking import Tracker
from .evaluation import evaluate

service = InferenceService()
# This local application supports one inference job at a time, with bounded waiting.
gate = asyncio.Semaphore(1)


@asynccontextmanager
async def lifespan(app):
    yield


app = FastAPI(title="Vision Lab", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


async def compute(fn, *args, **kwargs):
    try:
        await asyncio.wait_for(gate.acquire(), timeout=2)
    except TimeoutError as exc:
        raise HTTPException(
            503, "Inference is busy. Try again when the active job finishes."
        ) from exc
    try:
        # Shield keeps the semaphore held if a request disconnects during inference.
        task = asyncio.create_task(run_in_threadpool(partial(fn, *args, **kwargs)))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, f"{type(exc).__name__}: {exc}") from exc
    finally:
        gate.release()


def parse_options(text):
    try:
        return Options.model_validate_json(text)
    except ValidationError as exc:
        raise HTTPException(422, str(exc)) from exc


async def read_image(file):
    try:
        raw = await file.read(MAX_IMAGE_BYTES + 1)
        return await run_in_threadpool(decode_image, raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        await file.close()


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "models": list(MODELS),
        "storage": "Frames are processed in memory and not retained",
    }


@app.get("/api/hardware")
async def hardware():
    try:
        return await run_in_threadpool(service.hardware)
    except ImportError as exc:
        raise HTTPException(503, f"Inference dependency missing: {exc}") from exc


@app.post("/api/detect")
async def detect(file: UploadFile = File(...), options: str = Form("{}")):
    settings = parse_options(options)
    image = await read_image(file)
    return await compute(service.predict, image, settings)


@app.post("/api/caption")
async def caption(file: UploadFile = File(...)):
    image = await read_image(file)
    return await compute(service.caption, image)


@app.post("/api/benchmark")
async def benchmark(file: UploadFile = File(...), options: str = Form("{}")):
    settings = parse_options(options)
    image = await read_image(file)

    def run():
        import pandas as pd

        rows = []
        for size in (320, 640, 960):
            for confidence in (0.25, 0.5):
                selected = settings.model_copy(
                    update={"size": size, "confidence": confidence}
                )
                service.predict(image, selected)  # warm up; exclude model loading
                measurements = [service.predict(image, selected) for _ in range(3)]
                series = pd.Series([m["inference_ms"] for m in measurements])
                rows.append(
                    {
                        "size": size,
                        "confidence": confidence,
                        "mean_ms": round(series.mean(), 2),
                        "std_ms": round(series.std(), 2),
                        "count": len(measurements[-1]["detections"]),
                        "repeats": 3,
                    }
                )
        return {
            "model": settings.model,
            "results": rows,
            "note": "One warmup and three timed runs per configuration. Latency includes pre/postprocessing; network excluded.",
        }

    return await compute(run)


@app.post("/api/evaluate")
async def evaluation(request: EvaluationRequest):
    return await run_in_threadpool(evaluate, request)


@app.websocket("/api/stream")
async def stream(websocket: WebSocket):
    if websocket.headers.get("origin") not in ALLOWED_ORIGINS:
        await websocket.close(code=1008, reason="Origin not allowed")
        return
    await websocket.accept()
    tracker = Tracker()
    previous = None
    try:
        while True:
            raw = await websocket.receive_text()
            if len(raw) > 14_100_000:
                await websocket.close(code=1009, reason="Frame too large")
                break
            try:
                request = FrameRequest.model_validate_json(raw)
                frame = await run_in_threadpool(decode_frame, request.image)
                result = await compute(
                    service.predict, frame, request.options, tracker, request.timestamp
                )
                now = time.perf_counter()
                result["processed_fps"] = (
                    round(1 / (now - previous), 2) if previous else None
                )
                previous = now
                await websocket.send_json(result)
            except (ValueError, ValidationError, HTTPException) as exc:
                await websocket.send_json(
                    {
                        "error": exc.detail
                        if isinstance(exc, HTTPException)
                        else str(exc)
                    }
                )
    except WebSocketDisconnect:
        pass
