import numpy as np
import pytest

from app.core.config import get_settings
from tests.conftest import encode


def post(client, name, data, ctype, **form):
    return client.post("/api/predict", files={"file": (name, data, ctype)}, data=form)


def test_rejects_text_file(client):
    r = post(client, "notes.txt", b"hello", "text/plain")
    assert r.status_code == 415
    assert "JPEG, PNG or WebP" in r.json()["detail"]


def test_rejects_gif_even_with_image_mime(client):
    gif = encode(np.zeros((20, 20, 3), np.uint8), "GIF")
    r = post(client, "anim.gif", gif, "image/gif")
    assert r.status_code == 415


def test_rejects_gif_renamed_to_jpg(client):
    gif = encode(np.zeros((20, 20, 3), np.uint8), "GIF")
    r = post(client, "sneaky.jpg", gif, "image/jpeg")
    assert r.status_code == 415
    assert "GIF" in r.json()["detail"]


def test_rejects_empty_file(client):
    r = post(client, "empty.jpg", b"", "image/jpeg")
    assert r.status_code == 400
    assert "empty" in r.json()["detail"]


def test_rejects_corrupt_image(client):
    r = post(client, "broken.jpg", b"\xff\xd8\xff\xe0 definitely not a jpeg", "image/jpeg")
    assert r.status_code == 400
    assert "could not be read" in r.json()["detail"]


def test_rejects_too_large(client, monkeypatch, plate_jpeg):
    monkeypatch.setattr(get_settings(), "max_upload_mb", len(plate_jpeg) / 2 / 1024 / 1024)
    r = post(client, "big.jpg", plate_jpeg, "image/jpeg")
    assert r.status_code == 413
    assert "too large" in r.json()["detail"]


def test_rejects_unknown_model(client, plate_jpeg):
    r = post(client, "plate.jpg", plate_jpeg, "image/jpeg", model="resnet")
    assert r.status_code == 400
    assert "Unknown model" in r.json()["detail"]


@pytest.mark.parametrize("value", ["0", "-3", "500", "abc"])
def test_rejects_bad_plate_diameter(client, plate_jpeg, value):
    r = post(client, "plate.jpg", plate_jpeg, "image/jpeg", plate_diameter_cm=value)
    assert r.status_code == 422


def test_accepts_png_and_webp(client, plate_image):
    small = plate_image[::4, ::4].copy()
    for fmt, ctype in (("PNG", "image/png"), ("WEBP", "image/webp")):
        r = post(client, f"p.{fmt.lower()}", encode(small, fmt), ctype, model="unet")
        assert r.status_code == 200, (fmt, r.text)


def test_missing_file_is_422(client):
    r = client.post("/api/predict", data={"model": "unet"})
    assert r.status_code == 422


def test_large_images_are_downscaled(client, plate_image, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_image_side", 400)
    r = post(client, "plate.jpg", encode(plate_image), "image/jpeg", model="unet")
    assert r.status_code == 200
    body = r.json()
    assert max(body["width"], body["height"]) == 400
    assert any("downscaled" in a for a in body["assumptions"])
