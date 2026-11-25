import io
import numpy as np
import pytest
from PIL import Image
from app.imaging import decode_image, decode_frame


def test_bgr_conversion():
    b = io.BytesIO()
    Image.new("RGB", (2, 2), (255, 0, 0)).save(b, "PNG")
    result = decode_image(b.getvalue())
    assert result[0, 0].tolist() == [0, 0, 255]
    assert result.dtype == np.uint8


def test_exif_orientation():
    image = Image.new("RGB", (8, 4), "red")
    exif = Image.Exif()
    exif[274] = 6
    b = io.BytesIO()
    image.save(b, "JPEG", exif=exif)
    assert decode_image(b.getvalue()).shape == (8, 4, 3)


def test_bad_and_oversize_input():
    for raw in (b"", b"x" * (10 * 1024 * 1024 + 1)):
        with pytest.raises(ValueError):
            decode_image(raw)
    with pytest.raises(ValueError):
        decode_frame("!not_base64")
