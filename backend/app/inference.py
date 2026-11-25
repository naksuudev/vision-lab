import gc
import importlib.util
import threading
import time
from .config import MODELS, MODEL_DIR


class InferenceService:
    """One lazy model cache and lock; no shared tracker state between clients."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.key = None
        self.captioner = None

    def hardware(self):
        import psutil
        import torch

        cuda = torch.cuda.is_available()
        info = {
            "cuda_available": cuda,
            "cpu_percent": psutil.cpu_percent(),
            "ram_percent": psutil.virtual_memory().percent,
            "loaded_model": self.key[0] if self.key else None,
        }
        if cuda:
            free, total = torch.cuda.mem_get_info()
            info.update(
                gpu_name=torch.cuda.get_device_name(0),
                gpu_free_mb=round(free / 2**20),
                gpu_total_mb=round(total / 2**20),
            )
        return info

    def predict(self, image, options, tracker=None, timestamp=None):
        import torch
        from ultralytics import YOLO, YOLOWorld

        with self.lock:
            start = time.perf_counter()
            cuda = torch.cuda.is_available()
            if options.device == "cuda" and not cuda:
                raise ValueError(
                    "CUDA was selected but is unavailable. Install a compatible PyTorch CUDA build or select CPU/Auto."
                )
            device = "cuda:0" if cuda and options.device != "cpu" else "cpu"
            key = (options.model, device, tuple(options.prompts))
            if options.prompts and importlib.util.find_spec("clip") is None:
                raise ValueError(
                    "Open-vocabulary recognition needs CLIP. Install with: pip install -e '.[open-vocabulary]'"
                )
            if key != self.key:
                self.model = None
                self.key = None
                gc.collect()
                if cuda:
                    torch.cuda.empty_cache()
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                cls = YOLOWorld if options.model.endswith("worldv2") else YOLO
                candidate = cls(str(MODEL_DIR / MODELS[options.model]))
                if options.prompts:
                    candidate.set_classes(options.prompts)
                self.model, self.key = candidate, key
            load_ms = (time.perf_counter() - start) * 1000
            started = time.perf_counter()
            result = self.model.predict(
                image,
                conf=min(options.confidence, 0.1) if tracker else options.confidence,
                imgsz=options.size,
                device=device,
                quantize=16 if device != "cpu" else 32,
                verbose=False,
                max_det=300,
            )[0]
            predictions = []
            tracked = {}
            if tracker:
                for row in tracker.apply(result.boxes, image, options, timestamp):
                    tracked[int(row[-1])] = int(row[4])
            for i, box in enumerate(result.boxes):
                score = float(box.conf.item())
                if score < options.confidence:
                    continue
                class_id = int(box.cls.item())
                predictions.append(
                    {
                        "label": str(result.names[class_id]),
                        "class_id": class_id,
                        "confidence": round(score, 5),
                        "box": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                        "track_id": tracked.get(i),
                        "path": [],
                        "speed_px_s": None,
                    }
                )
            crossings = (
                tracker.motion.update(
                    predictions, timestamp, image.shape[0], options.line
                )
                if tracker
                else {"up": 0, "down": 0}
            )
            inference_ms = (time.perf_counter() - started) * 1000
            return {
                "detections": predictions,
                "width": image.shape[1],
                "height": image.shape[0],
                "inference_ms": round(inference_ms, 2),
                "load_ms": round(load_ms, 2),
                "model": options.model,
                "device": device,
                "crossings": crossings,
                "timestamp": timestamp,
                "confidence_is_accuracy": False,
            }

    def caption(self, image):
        from PIL import Image

        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
        except ImportError as exc:
            raise ValueError(
                "Captioning is optional. Install backend with pip install -e '.[caption]' first."
            ) from exc
        with self.lock:
            if self.captioner is None:
                name = "Salesforce/blip-image-captioning-base"
                self.captioner = (
                    BlipProcessor.from_pretrained(name),
                    BlipForConditionalGeneration.from_pretrained(name),
                )
            processor, model = self.captioner
            inputs = processor(
                images=Image.fromarray(image[:, :, ::-1]), return_tensors="pt"
            )
            import torch

            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=50)
            return {
                "caption": processor.decode(output[0], skip_special_tokens=True),
                "model": "Salesforce/blip-image-captioning-base",
                "note": "Generated description may be incorrect; it is not ground truth.",
            }
