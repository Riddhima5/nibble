"""Mask -> area -> grams -> kcal.

The method is deliberately simple and transparent. Every assumption that feeds a number is
returned as plain text so the UI can show it under "How we estimated this".

1. Scale: find the plate (Hough circle, then largest ellipse). pixels/cm = plate diameter in
   pixels / real plate diameter. If no plate is found, assume the image width spans a fixed
   number of centimetres.
2. Area: class pixel count / (pixels per cm)^2 -> cm^2.
3. Grams: area_cm2 * avg_thickness_cm * density_g_per_cm3 (per class, see food_db.json).
4. kcal: grams * kcal_per_100g / 100.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FOOD_DB_PATH = Path(__file__).with_name("food_db.json")


@dataclass(frozen=True)
class FoodClass:
    id: int
    name: str
    category: str
    kcal_per_100g: float
    avg_thickness_cm: float
    density_g_per_cm3: float
    color: str
    aliases: tuple[str, ...]

    @property
    def rgb(self) -> tuple[int, int, int]:
        h = self.color.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


class FoodDB:
    """Lookup table for class id -> name / colour / nutrition."""

    def __init__(self, classes: list[FoodClass], meta: dict):
        self.classes = {c.id: c for c in classes}
        self.meta = meta
        self.size = max(self.classes) + 1
        palette = np.zeros((max(self.size, 256), 3), dtype=np.uint8)
        for c in classes:
            palette[c.id] = c.rgb
        self.palette = palette

    def get(self, class_id: int) -> FoodClass:
        if class_id in self.classes:
            return self.classes[class_id]
        # Unknown ids (e.g. a model trained with extra classes) fall back to "other".
        fallback = self.classes[max(self.classes)]
        return FoodClass(
            id=class_id,
            name=f"class {class_id}",
            category=fallback.category,
            kcal_per_100g=fallback.kcal_per_100g,
            avg_thickness_cm=fallback.avg_thickness_cm,
            density_g_per_cm3=fallback.density_g_per_cm3,
            color=fallback.color,
            aliases=(),
        )

    @classmethod
    def load(cls, path: Path = FOOD_DB_PATH) -> FoodDB:
        data = json.loads(path.read_text(encoding="utf-8"))
        classes = [
            FoodClass(
                id=int(c["id"]),
                name=c["name"],
                category=c["category"],
                kcal_per_100g=float(c["kcal_per_100g"]),
                avg_thickness_cm=float(c["avg_thickness_cm"]),
                density_g_per_cm3=float(c["density_g_per_cm3"]),
                color=c["color"],
                aliases=tuple(c.get("aliases", [])),
            )
            for c in data["classes"]
        ]
        return cls(classes, data.get("_meta", {}))


@lru_cache
def get_food_db() -> FoodDB:
    return FoodDB.load()


# --------------------------------------------------------------------------- plate / scale


@dataclass(frozen=True)
class PlateDetection:
    found: bool
    center: tuple[float, float] = (0.0, 0.0)  # (x, y) in image pixels
    axes: tuple[float, float] = (0.0, 0.0)  # full (major, minor) diameters in pixels
    angle: float = 0.0  # ellipse rotation in degrees
    method: str = "none"  # "hough" | "ellipse" | "none"

    @property
    def diameter_px(self) -> float:
        return max(self.axes)

    def mask(self, height: int, width: int) -> np.ndarray:
        """Boolean mask of pixels inside the plate."""
        m = np.zeros((height, width), dtype=np.uint8)
        if self.found:
            cv2.ellipse(
                m,
                (int(round(self.center[0])), int(round(self.center[1]))),
                (int(round(self.axes[0] / 2)), int(round(self.axes[1] / 2))),
                self.angle,
                0,
                360,
                1,
                thickness=-1,
            )
        return m.astype(bool)


def detect_plate(image_rgb: np.ndarray, work_side: int = 640) -> PlateDetection:
    """Find the dominant plate. Returns ``found=False`` if nothing convincing is found."""
    h, w = image_rgb.shape[:2]
    scale = work_side / max(h, w) if max(h, w) > work_side else 1.0
    small = cv2.resize(image_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5)
    sh, sw = gray.shape
    min_side = min(sh, sw)
    min_diameter = 0.35 * min_side  # plates smaller than this are unlikely to be "the" plate

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.5,
        minDist=min_side / 2,
        param1=120,
        param2=60,
        minRadius=int(min_diameter / 2),
        maxRadius=int(0.75 * max(sh, sw)),
    )
    if circles is not None and len(circles[0]):
        # Hough returns the strongest votes first; among the top few prefer the largest.
        top = sorted(circles[0][:3], key=lambda c: c[2], reverse=True)
        x, y, r = top[0]
        d = 2 * r / scale
        return PlateDetection(True, (x / scale, y / scale), (d, d), 0.0, "hough")

    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best: PlateDetection | None = None
    for cnt in contours:
        if len(cnt) < 30:
            continue
        (cx, cy), (a1, a2), ang = cv2.fitEllipse(cnt)
        major, minor = max(a1, a2), min(a1, a2)
        if major < min_diameter or minor / max(major, 1e-6) < 0.5:
            continue
        # The ellipse must fit the contour well (contour area close to ellipse area).
        ellipse_area = np.pi * a1 * a2 / 4
        if cv2.contourArea(cnt) < 0.75 * ellipse_area:
            continue
        if not (0 <= cx < sw and 0 <= cy < sh):
            continue
        if best is None or major / scale > best.diameter_px:
            best = PlateDetection(
                True, (cx / scale, cy / scale), (a1 / scale, a2 / scale), ang, "ellipse"
            )
    return best or PlateDetection(False)


@dataclass(frozen=True)
class Scale:
    px_per_cm: float
    method: str  # "plate" | "image_width"
    assumption: str


def compute_scale(
    image_width_px: int,
    plate: PlateDetection,
    plate_diameter_cm: float,
    fallback_image_width_cm: float,
) -> Scale:
    if plate.found and plate.diameter_px > 0:
        ppcm = plate.diameter_px / plate_diameter_cm
        return Scale(
            ppcm,
            "plate",
            f"Plate detected ({plate.method}); its diameter is assumed to be "
            f"{plate_diameter_cm:g} cm, giving {ppcm:.1f} pixels per cm.",
        )
    ppcm = image_width_px / fallback_image_width_cm
    return Scale(
        ppcm,
        "image_width",
        f"No plate detected, so the photo is assumed to span about "
        f"{fallback_image_width_cm:g} cm across ({ppcm:.1f} pixels per cm).",
    )


# --------------------------------------------------------------------------- per-item maths


@dataclass(frozen=True)
class ItemEstimate:
    area_cm2: float
    est_grams: float
    est_kcal: float


def estimate_item(pixel_count: int, px_per_cm: float, food: FoodClass) -> ItemEstimate:
    """Convert a pixel count to area, grams and kcal for one food class."""
    if px_per_cm <= 0:
        raise ValueError("px_per_cm must be positive")
    area_cm2 = pixel_count / (px_per_cm**2)
    grams = area_cm2 * food.avg_thickness_cm * food.density_g_per_cm3
    kcal = grams * food.kcal_per_100g / 100.0
    return ItemEstimate(area_cm2=area_cm2, est_grams=grams, est_kcal=kcal)


def base_assumptions() -> list[str]:
    return [
        "The photo is assumed to be taken roughly from above (top-down).",
        "Weight = visible area x typical thickness x typical density for each food type "
        "(see food_db.json); hidden or stacked food is not counted.",
        "Calories per 100 g are approximate USDA-style averages for a typical cooked or "
        "ready-to-eat form; oil, butter, sugar and dressings vary a lot.",
    ]
