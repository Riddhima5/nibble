"""Demo-mode segmenter used when trained weights are missing.

It is *not* a learned model. It produces a plausible food mask so the whole app (UI, calorie
maths, comparison page) can be demonstrated without checkpoints:

1. Smooth the image and convert it to CIELAB.
2. Cluster the colours with k-means.
3. Remove background: everything outside the detected plate, near-white low-chroma pixels
   (plate surface), very dark pixels (shadows), and clusters that mostly touch the image border
   when no plate is found.
4. Map each remaining cluster to the nearest of a few food colour prototypes (rice, bread,
   greens, tomato, meat, ...).

Each model key gets slightly different settings so the Compare page shows visible differences.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.nutrition.calories import PlateDetection

# (FoodSeg103 class id, name, L*, a*, b*). L* in 0..100, a*/b* centred on 0.
PROTOTYPES: list[tuple[int, str, float, float, float]] = [
    (66, "rice", 84, 1, 14),
    (65, "noodles", 74, 4, 28),
    (70, "potato", 78, 3, 34),
    (24, "egg", 80, 6, 58),
    (3, "french fries", 72, 10, 50),
    (58, "bread", 62, 12, 34),
    (48, "chicken duck", 58, 16, 30),
    (50, "fried meat", 46, 18, 32),
    (46, "steak", 32, 14, 16),
    (52, "sauce", 48, 28, 44),
    (57, "soup", 56, 14, 38),
    (73, "tomato", 48, 48, 34),
    (84, "carrot", 62, 32, 58),
    (87, "broccoli", 42, -24, 26),
    (80, "lettuce", 68, -26, 42),
    (69, "eggplant", 26, 14, -8),
]
_PROTO_LAB = np.array([p[2:] for p in PROTOTYPES], dtype=np.float32)
_PROTO_IDS = np.array([p[0] for p in PROTOTYPES], dtype=np.int32)


@dataclass(frozen=True)
class DemoConfig:
    k: int  # number of colour clusters
    blur: int  # bilateral filter diameter
    morph: int  # morphology kernel size for clean-up
    seed: int


DEMO_CONFIGS: dict[str, DemoConfig] = {
    "unet": DemoConfig(k=5, blur=5, morph=3, seed=1),
    "attention_unet": DemoConfig(k=6, blur=7, morph=5, seed=2),
    "deeplabv3plus": DemoConfig(k=7, blur=9, morph=7, seed=3),
}


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


class DemoSegmenter:
    """Colour-clustering stand-in with the same interface as a trained model wrapper."""

    def __init__(self, config: DemoConfig, work_side: int = 320):
        self.config = config
        self.work_side = work_side

    def predict(
        self, image_rgb: np.ndarray, plate: PlateDetection
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (labels HxW int32, confidence HxW float32) at the input resolution."""
        h, w = image_rgb.shape[:2]
        s = self.work_side / max(h, w) if max(h, w) > self.work_side else 1.0
        sw, sh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        small = cv2.resize(image_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.bilateralFilter(small, self.config.blur, 60, 60)
        lab = _to_lab(small)
        pixels = lab.reshape(-1, 3)

        k = min(self.config.k, max(1, len(pixels)))
        cv2.setRNGSeed(self.config.seed)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        _, cluster_ids, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        cluster_ids = cluster_ids.reshape(sh, sw)

        # ---- background removal
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        chroma = np.sqrt(a**2 + b**2)
        background = (L > 86) & (chroma < 9)  # white plate / tablecloth
        background |= L < 12  # deep shadows
        background_outside_plate = np.zeros((sh, sw), dtype=bool)
        if plate.found:
            small_plate = PlateDetection(
                True,
                (plate.center[0] * s, plate.center[1] * s),
                (plate.axes[0] * s * 0.97, plate.axes[1] * s * 0.97),  # skip the rim
                plate.angle,
                plate.method,
            )
            background_outside_plate = ~small_plate.mask(sh, sw)
            background |= background_outside_plate

        border = np.zeros((sh, sw), dtype=bool)
        band = max(2, int(0.04 * min(sh, sw)))
        border[:band], border[-band:], border[:, :band], border[:, -band:] = (True,) * 4

        labels = np.zeros((sh, sw), dtype=np.int32)
        conf = np.zeros((sh, sw), dtype=np.float32)
        inside = ~background
        candidate_clusters = []
        for c in range(k):
            members = cluster_ids == c
            n = int(members.sum())
            if n == 0:
                continue
            cl, ca, cb = centers[c]
            c_chroma = float(np.hypot(ca, cb))
            # Neutral clusters: plate, table, napkins.
            if c_chroma < 8 and cl > 55:
                continue
            if not plate.found and (members & border).sum() > 0.5 * border.sum() / k:
                continue  # dominates the border -> table, not food
            candidate_clusters.append((c, members))

        # With a plate, the largest low-chroma cluster on it is the plate surface (e.g. a cream
        # or grey plate that escaped the white filter). Pick it among *all* clusters so an
        # already-removed white plate is not mistaken for, say, rice.
        if plate.found and candidate_clusters:
            on_plate = ~background_outside_plate
            neutral_area = [
                (np.hypot(*centers[c][1:]) < 14) * int(((cluster_ids == c) & on_plate).sum())
                for c in range(k)
            ]
            surface = int(np.argmax(neutral_area))
            if neutral_area[surface] > 0:
                candidate_clusters = [t for t in candidate_clusters if t[0] != surface]

        for c, members in candidate_clusters:
            d = np.linalg.norm(_PROTO_LAB - centers[c], axis=1)
            probs = np.exp(-(d - d.min()) / 8.0)
            probs /= probs.sum()
            best = int(np.argmax(probs))
            region = members & inside
            labels[region] = _PROTO_IDS[best]
            # Confidence: prototype match prob, damped (this is a heuristic, not a model).
            conf[region] = 0.35 + 0.5 * float(probs[best])

        # ---- clean-up: per-class opening then closing
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.config.morph, self.config.morph)
        )
        cleaned = np.zeros_like(labels)
        for cid in np.unique(labels):
            if cid == 0:
                continue
            m = (labels == cid).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
            cleaned[(m > 0) & (cleaned == 0)] = cid
        conf = np.where(cleaned > 0, np.maximum(conf, 0.35), 0.0).astype(np.float32)
        conf[cleaned == 0] = 0.9  # background confidence (not reported)

        labels_full = cv2.resize(cleaned, (w, h), interpolation=cv2.INTER_NEAREST)
        conf_full = cv2.resize(conf, (w, h), interpolation=cv2.INTER_NEAREST)
        return labels_full.astype(np.int32), conf_full.astype(np.float32)
