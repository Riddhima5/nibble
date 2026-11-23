"""Shared request helpers: registry access and upload validation."""

from __future__ import annotations

import io

from fastapi import HTTPException, Request, UploadFile, status
from PIL import Image

from app.core.config import Settings, get_settings
from app.ml.inference import DecodedImage, InvalidImageError, decode_image
from app.ml.registry import ModelRegistry

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
# Formats Pillow actually detected in the bytes (guards against renamed files).
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"}  # MPO = JPEG variant some phones write


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


async def read_upload(file: UploadFile, settings: Settings | None = None) -> DecodedImage:
    settings = settings or get_settings()
    name = (file.filename or "").lower()
    ext = name[name.rfind(".") :] if "." in name else ""
    ctype = (file.content_type or "").lower()
    if ctype not in ALLOWED_CONTENT_TYPES and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "Unsupported file type. Please upload a JPEG, PNG or WebP image.",
        )

    max_bytes = int(settings.max_upload_mb * 1024 * 1024)
    data = await file.read(max_bytes + 1)
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The uploaded file is empty.")
    if len(data) > max_bytes:
        raise HTTPException(
            413,
            f"Image is too large. The limit is {settings.max_upload_mb:g} MB.",
        )

    try:
        fmt = Image.open(io.BytesIO(data)).format
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "The file could not be read as an image."
        ) from exc
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported image format ({fmt}). Please upload a JPEG, PNG or WebP image.",
        )
    try:
        return decode_image(data, settings.max_image_side)
    except InvalidImageError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
