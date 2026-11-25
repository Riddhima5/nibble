"""Shared fixtures. Tests always run without real weights (demo mode) unless they create some."""

import io
import os
import tempfile

import cv2
import numpy as np
import pytest
from PIL import Image

# Point the app at an empty weights folder *before* the app module reads settings.
_EMPTY_WEIGHTS = tempfile.mkdtemp(prefix="nibble-test-weights-")
os.environ["NIBBLE_WEIGHTS_DIR"] = _EMPTY_WEIGHTS
os.environ["NIBBLE_DEVICE"] = "cpu"

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import Settings, get_settings  # noqa: E402

# Tests must not depend on a developer's local backend/.env (e.g. NIBBLE_DEEPLAB_INPUT_SIZE).
Settings.model_config["env_file"] = None
get_settings.cache_clear()

from app.main import app  # noqa: E402


def make_plate_image(width: int = 800, height: int = 600) -> np.ndarray:
    """A synthetic top-down photo: brown table, white plate, rice, greens and tomato."""
    img = np.full((height, width, 3), (120, 90, 70), np.uint8)
    cx, cy = width // 2, height // 2
    r = int(min(width, height) * 0.43)
    cv2.circle(img, (cx, cy), r, (245, 245, 242), -1)
    cv2.circle(img, (cx - r // 4, cy - r // 6), r // 3, (235, 228, 205), -1)
    cv2.ellipse(img, (cx + r // 3, cy + r // 10), (r // 3, r // 4), 0, 0, 360, (60, 140, 50), -1)
    cv2.circle(img, (cx - r // 12, cy + r // 2 - 10), r // 5, (200, 60, 40), -1)
    return img


def encode(img: np.ndarray, fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="session")
def plate_image() -> np.ndarray:
    return make_plate_image()


@pytest.fixture(scope="session")
def plate_jpeg(plate_image) -> bytes:
    return encode(plate_image, "JPEG")


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:  # runs the lifespan -> registry loads once
        yield c
