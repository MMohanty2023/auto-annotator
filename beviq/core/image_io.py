"""Image reading/writing that works with non-ASCII Windows paths."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def read_image(path: str | Path) -> Optional[np.ndarray]:
    """Decode an image as BGR. ``cv2.imread`` fails on non-ASCII paths on Windows.

    ``IMREAD_COLOR`` applies EXIF orientation, matching what users see.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        try:
            from PIL import Image, ImageOps
            with Image.open(str(path)) as pil:
                pil = ImageOps.exif_transpose(pil)
                image = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    return image


def write_image(path: str | Path, image: np.ndarray, jpeg_quality: int = 95) -> bool:
    path = Path(path)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if ext in {".jpg", ".jpeg"} else []
    ok, buffer = cv2.imencode(ext, image, params)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer.tofile(str(path))
    return True
