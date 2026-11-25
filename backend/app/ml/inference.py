"""Image -> segmentation -> items with calories.

``analyze_image`` is the single entry point used by the API for both trained models and demo
mode. It returns a plain dict that matches ``schemas.PredictResponse``.
"""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

from app.nutrition.calories import (
    FoodDB,
    PlateDetection,
    base_assumptions,
    compute_scale,
    detect_plate,
    estimate_item,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Segmenter(Protocol):
    def predict(self, image_rgb: np.ndarray, plate: PlateDetection) -> tuple:
        """Return (labels HxW int, per-pixel confidence HxW float) at input resolution.

        Trained models also return a third element: class probabilities (C x h x w) at model
        resolution, used to suggest alternative labels for each detected item.
        """


# Alternative labels: classes whose average probability over an item's pixels is at least
# this high are offered as "did you mean ...?" choices.
MIN_ALTERNATIVE_PROB = 0.03
MAX_ALTERNATIVES = 3
# An item is "ambiguous" when its best alternative is nearly as likely as the chosen label.
AMBIGUOUS_RATIO = 0.6


class InvalidImageError(ValueError):
    pass


# --------------------------------------------------------------------------- decoding


@dataclass
class DecodedImage:
    rgb: np.ndarray  # HxWx3 uint8, possibly downscaled
    original_size: tuple[int, int]  # (width, height) as uploaded
    resized: bool


def decode_image(data: bytes, max_side: int) -> DecodedImage:
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)  # phone photos carry their rotation in EXIF
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("The file could not be read as an image.") from exc
    original = img.size
    resized = False
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        resized = True
    return DecodedImage(np.asarray(img, dtype=np.uint8).copy(), original, resized)


# --------------------------------------------------------------------------- torch wrapper


class TorchSegmenter:
    """Wraps a trained ``nn.Module``: resize -> normalize -> logits -> full-res argmax."""

    def __init__(self, model: torch.nn.Module, input_size: int, device: torch.device):
        self.model = model.to(device).eval()
        self.input_size = input_size
        self.device = device

    def predict(
        self, image_rgb: np.ndarray, plate: PlateDetection
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = image_rgb.shape[:2]
        resized = cv2.resize(
            image_rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA
        )
        x = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            if isinstance(logits, dict):  # e.g. torchvision models return {"out": ...}
                logits = logits["out"]
            logits = logits.float()
            # Upsampling all ~104 channels to full resolution costs hundreds of MB, so only
            # the classes that win somewhere at model resolution are upsampled. The softmax
            # denominator (logsumexp over *all* classes) is upsampled as one extra channel so
            # the confidences are still true softmax probabilities.
            low_res_argmax = logits.argmax(dim=1)
            present = torch.unique(low_res_argmax)
            lse = torch.logsumexp(logits, dim=1, keepdim=True)
            subset = torch.cat([logits[:, present], lse], dim=1)
            up = F.interpolate(subset, size=(h, w), mode="bilinear", align_corners=False)[0]
            sub_logits, up_lse = up[:-1], up[-1]
            best_val, best_idx = sub_logits.max(dim=0)
            labels = present[best_idx]
            conf = torch.exp(best_val - up_lse).clamp(0, 1)
            probs = torch.softmax(logits[0], dim=0)  # C x input_size x input_size

        return (
            labels.cpu().numpy().astype(np.int32),
            conf.cpu().numpy().astype(np.float32),
            probs.cpu().numpy().astype(np.float32),
        )


# --------------------------------------------------------------------------- rendering


def _png_base64(array: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_mask(labels: np.ndarray, db: FoodDB) -> np.ndarray:
    """RGBA mask: each class in its colour, background fully transparent."""
    safe = np.clip(labels, 0, len(db.palette) - 1)
    rgba = np.zeros((*labels.shape, 4), dtype=np.uint8)
    rgba[..., :3] = db.palette[safe]
    rgba[..., 3] = np.where(labels > 0, 255, 0).astype(np.uint8)
    return rgba


def render_overlay(image_rgb: np.ndarray, mask_rgba: np.ndarray, alpha: float) -> np.ndarray:
    food = mask_rgba[..., 3:4] > 0
    blended = image_rgb.astype(np.float32) * (1 - alpha) + mask_rgba[..., :3] * alpha
    return np.where(food, blended, image_rgb).astype(np.uint8)


# --------------------------------------------------------------------------- pipeline


def _alternatives(
    labels: np.ndarray,
    probs: np.ndarray | None,
    class_id: int,
    pixel_count: int,
    px_per_cm: float,
    total_factor: float,
    db: FoodDB,
) -> tuple[float, list[dict]]:
    """The item's own average probability, plus the next most likely foods for its pixels.

    Each alternative carries its own grams/kcal, because portion rules (thickness, density,
    serving size, caps) differ per food.
    """
    if probs is None:
        return 0.0, []
    h, w = labels.shape
    ph, pw = probs.shape[1:]
    ys, xs = np.nonzero(labels == class_id)
    if len(ys) > 20_000:  # a sample is plenty for an average
        pick = np.random.default_rng(0).choice(len(ys), 20_000, replace=False)
        ys, xs = ys[pick], xs[pick]
    ly = np.minimum((ys * ph / h).astype(int), ph - 1)
    lx = np.minimum((xs * pw / w).astype(int), pw - 1)
    avg = probs[:, ly, lx].mean(axis=1)
    order = np.argsort(avg)[::-1]
    alternatives = []
    for alt in order:
        alt = int(alt)
        if alt in (0, class_id) or alt >= db.size:
            continue
        if avg[alt] < MIN_ALTERNATIVE_PROB or len(alternatives) >= MAX_ALTERNATIVES:
            break
        food = db.get(alt)
        est = estimate_item(pixel_count, px_per_cm, food)
        alternatives.append(
            {
                "class_id": alt,
                "name": food.name,
                "category": food.category,
                "probability": round(float(avg[alt]), 3),
                "est_grams": int(round(est.est_grams * total_factor)),
                "kcal_per_100g": food.kcal_per_100g,
                "est_kcal": (
                    int(est.est_kcal * total_factor)
                    if total_factor < 1
                    else int(round(est.est_kcal))
                ),
                "portion_basis": est.basis,
                "capped": est.capped or total_factor < 1,
            }
        )
    return float(avg[class_id]) if class_id < len(avg) else 0.0, alternatives


def analyze_image(
    image: DecodedImage,
    segmenter: Segmenter,
    *,
    model_key: str,
    demo_mode: bool,
    db: FoodDB,
    plate_diameter_cm: float,
    fallback_image_width_cm: float,
    min_class_fraction: float,
    overlay_alpha: float,
    plate: PlateDetection | None = None,
    max_total_kcal: float | None = None,
) -> dict:
    rgb = image.rgb
    h, w = rgb.shape[:2]
    plate = plate if plate is not None else detect_plate(rgb)

    start = time.perf_counter()
    output = segmenter.predict(rgb, plate)
    labels, conf = output[0], output[1]
    probs = output[2] if len(output) > 2 else None  # demo segmenter has no probabilities
    inference_ms = (time.perf_counter() - start) * 1000.0

    # Drop tiny classes (noise) back to background.
    total_px = labels.size
    class_ids, counts = np.unique(labels, return_counts=True)
    for cid, n in zip(class_ids, counts, strict=True):
        if cid != 0 and n / total_px < min_class_fraction:
            labels[labels == cid] = 0

    scale = compute_scale(w, plate, plate_diameter_cm, fallback_image_width_cm)
    estimates = []
    class_ids, counts = np.unique(labels, return_counts=True)
    for cid, n in zip(class_ids.tolist(), counts.tolist(), strict=True):
        if cid == 0:
            continue
        food = db.get(cid)
        estimates.append((cid, n, food, estimate_item(n, scale.px_per_cm, food)))

    # Whole-photo sanity cap: a total above max_total_kcal almost always means the scale was
    # over-estimated, so every portion is scaled down by the same factor.
    raw_total = sum(est.est_kcal for *_, est in estimates)
    total_factor = 1.0
    if max_total_kcal and raw_total > max_total_kcal:
        total_factor = max_total_kcal / raw_total

    items = []
    for cid, n, food, est in estimates:
        label_prob, alternatives = _alternatives(
            labels, probs, cid, n, scale.px_per_cm, total_factor, db
        )
        ambiguous = bool(alternatives) and alternatives[0]["probability"] >= (
            AMBIGUOUS_RATIO * label_prob
        )
        items.append(
            {
                "class_id": cid,
                "name": food.name,
                "color": food.color,
                "category": food.category,
                "pixel_fraction": round(n / total_px, 4),
                "area_cm2": round(est.area_cm2, 1),
                "est_grams": int(round(est.est_grams * total_factor)),
                "kcal_per_100g": food.kcal_per_100g,
                # floor when scaling so the rounded items never add up to more than the cap
                "est_kcal": (
                    int(est.est_kcal * total_factor)
                    if total_factor < 1
                    else int(round(est.est_kcal))
                ),
                "confidence": round(float(conf[labels == cid].mean()), 3),
                "portion_basis": est.basis,
                "capped": est.capped or total_factor < 1,
                "label_probability": round(label_prob, 3),
                "ambiguous": ambiguous,
                "alternatives": alternatives,
            }
        )
    items.sort(key=lambda it: it["est_kcal"], reverse=True)

    mask_rgba = render_mask(labels, db)
    overlay = render_overlay(rgb, mask_rgba, overlay_alpha)

    assumptions = [scale.assumption, *base_assumptions()]
    if any(it["ambiguous"] for it in items):
        assumptions.append(
            "Some labels were a close call between similar foods (marked 'check label'); "
            "you can pick the right food in the results table."
        )
    servings = [(food, est) for _, _, food, est in estimates if est.basis == "serving"]
    if servings:
        listed = ", ".join(f"{food.name} ({food.serving_g:g} ml)" for food, _ in servings)
        assumptions.append(
            f"Drinks and soups are counted as one typical serving instead of from their "
            f"visible area: {listed}."
        )
    capped = [(food, est) for _, _, food, est in estimates if est.capped]
    if capped:
        listed = ", ".join(f"{food.name} (max {food.max_grams:g} g)" for food, _ in capped)
        assumptions.append(
            f"Some portions looked implausibly large and were capped at a typical maximum: "
            f"{listed}."
        )
    if total_factor < 1:
        assumptions.append(
            f"The raw estimate was {raw_total:,.0f} kcal, above the {max_total_kcal:,.0f} kcal "
            f"limit for one photo, so all portions were scaled down by "
            f"{(1 - total_factor) * 100:.0f}% (the size scale was probably over-estimated)."
        )
    if image.resized:
        assumptions.append(
            f"The photo was downscaled from {image.original_size[0]}x{image.original_size[1]} "
            f"to {w}x{h} pixels for processing; masks are returned at {w}x{h}."
        )
    assumptions.append(
        f"Regions smaller than {min_class_fraction * 100:g}% of the image are ignored as noise."
    )
    if demo_mode:
        assumptions.append(
            "Demo mode: trained weights are not loaded, so foods are guessed from colour "
            "clusters. Treat the labels and calories as illustrative only."
        )

    return {
        "model": model_key,
        "inference_ms": int(round(inference_ms)),
        "width": w,
        "height": h,
        "mask_png_base64": _png_base64(mask_rgba),
        "overlay_png_base64": _png_base64(overlay),
        "items": items,
        "total_kcal": int(sum(it["est_kcal"] for it in items)),
        "plate_detected": plate.found,
        "px_per_cm": round(float(scale.px_per_cm), 2),
        "scale_method": scale.method,
        "assumptions": assumptions,
        "demo_mode": demo_mode,
    }
