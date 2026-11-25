import base64
import io
import warnings
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from .config import MAX_IMAGE_BYTES, MAX_PIXELS


def decode_image(data: bytes) -> np.ndarray:
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image must be between 1 byte and 10 MiB")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError("Image exceeds the 16 megapixel limit")
                rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
                return rgb[:, :, ::-1].copy()
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ValueError("Invalid or oversized image; use JPEG, PNG or WebP") from exc


def decode_frame(encoded: str) -> np.ndarray:
    if encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[-1]
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        raise ValueError("Invalid base64 frame") from exc
    return decode_image(data)
