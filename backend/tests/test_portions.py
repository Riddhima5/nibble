"""Serving sizes for liquids, portion caps, the per-photo kcal cap, plate rejection, warm-up."""

import cv2
import numpy as np
import pytest

from app.core.config import Settings
from app.ml.inference import DecodedImage, analyze_image
from app.ml.registry import ModelRegistry
from app.nutrition.calories import (
    FoodClass,
    PlateDetection,
    detect_plate,
    estimate_item,
    get_food_db,
)
from tests.conftest import make_plate_image


def test_drinks_and_soups_use_a_fixed_serving():
    db = get_food_db()
    for name, expected in [("milkshake", 250), ("juice", 250), ("soup", 250), ("wine", 150)]:
        food = next(c for c in db.classes.values() if c.name == name)
        small = estimate_item(1_000, 10, food)
        huge = estimate_item(1_000_000, 10, food)
        assert small.basis == huge.basis == "serving"
        assert small.est_grams == huge.est_grams == expected  # independent of area
        assert huge.est_kcal == pytest.approx(expected * food.kcal_per_100g / 100)


def test_solid_food_still_uses_area():
    rice = get_food_db().get(66)
    est = estimate_item(10_000, 10.0, rice)  # 100 cm2 -> 160 g, below the 450 g cap
    assert est.basis == "area" and not est.capped
    assert est.est_grams == pytest.approx(160)


def test_item_is_capped_at_max_grams():
    rice = get_food_db().get(66)
    est = estimate_item(1_000_000, 10.0, rice)  # 10 000 cm2 of rice
    assert est.capped
    assert est.est_grams == rice.max_grams == 450
    assert est.est_kcal == pytest.approx(450 * 1.30)


def test_every_class_has_a_finite_cap():
    for c in get_food_db().classes.values():
        if c.id:
            assert 0 < c.max_grams < 1000, c.name


class FullFrame:
    """Stub segmenter: the whole photo is one class."""

    def __init__(self, class_id: int):
        self.class_id = class_id

    def predict(self, image_rgb, plate):
        h, w = image_rgb.shape[:2]
        return np.full((h, w), self.class_id, np.int32), np.full((h, w), 0.9, np.float32)


class Split:
    """Stub segmenter: left half steak, right half rice."""

    def predict(self, image_rgb, plate):
        h, w = image_rgb.shape[:2]
        labels = np.full((h, w), 66, np.int32)
        labels[:, : w // 2] = 46
        return labels, np.full((h, w), 0.8, np.float32)


def run(segmenter, max_total_kcal=2000.0, width_cm=35):
    img = np.full((300, 400, 3), 128, np.uint8)
    return analyze_image(
        DecodedImage(img, (400, 300), False),
        segmenter,
        model_key="unet",
        demo_mode=False,
        db=get_food_db(),
        plate_diameter_cm=26,
        fallback_image_width_cm=width_cm,
        min_class_fraction=0.005,
        overlay_alpha=0.5,
        plate=PlateDetection(False),
        max_total_kcal=max_total_kcal,
    )


def test_serving_and_cap_notes_in_assumptions():
    drink = run(FullFrame(12))  # milkshake fills the frame
    assert drink["items"][0]["est_grams"] == 250
    assert drink["items"][0]["portion_basis"] == "serving"
    notes = drink["assumptions"]
    assert any("one typical serving" in a and "milkshake (250 ml)" in a for a in notes)

    rice = run(FullFrame(66))  # 35 x 26 cm of rice -> far above 450 g
    assert rice["items"][0]["capped"] is True
    assert rice["items"][0]["est_grams"] == 450
    assert any("capped at a typical maximum: rice (max 450 g)" in a for a in rice["assumptions"])


def test_total_is_capped_per_photo():
    # 100 cm wide photo, half steak half rice: each item hits its own cap -> 400 g steak
    # (1084 kcal) + 450 g rice (585 kcal) = 1669 kcal; a 1000 kcal limit scales everything.
    uncapped = run(Split(), max_total_kcal=0, width_cm=100)
    assert uncapped["total_kcal"] == 1084 + 585
    capped = run(Split(), max_total_kcal=1000, width_cm=100)
    assert capped["total_kcal"] <= 1000
    assert capped["total_kcal"] >= 995
    assert all(it["capped"] for it in capped["items"])
    ratio = capped["items"][0]["est_grams"] / uncapped["items"][0]["est_grams"]
    assert ratio == pytest.approx(1000 / 1669, abs=0.01)
    note = next(a for a in capped["assumptions"] if "limit for one photo" in a)
    assert "1,669 kcal" in note and "1,000 kcal" in note


def test_no_total_cap_note_below_limit():
    result = run(FullFrame(87))  # broccoli, low calorie
    assert result["total_kcal"] < 2000
    assert not any("limit for one photo" in a for a in result["assumptions"])


def test_plate_detector_rejects_small_circle():
    img = np.full((600, 800, 3), (120, 90, 70), np.uint8)
    cv2.circle(img, (400, 300), 100, (245, 245, 242), -1)  # 200 px glass/bowl: 0.33 x short side
    assert detect_plate(img).found is False


def test_plate_detector_rejects_circle_mostly_outside_frame():
    img = np.full((600, 800, 3), (120, 90, 70), np.uint8)
    cv2.circle(img, (400, 700), 330, (245, 245, 242), -1)  # only the top arc is visible
    assert detect_plate(img).found is False


def test_plate_detector_ignores_textured_food_without_a_rim():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)  # busy texture, edges everywhere
    img = cv2.GaussianBlur(img, (3, 3), 0)
    assert detect_plate(img).found is False


def test_plate_detector_still_finds_a_real_plate():
    plate = detect_plate(make_plate_image())
    assert plate.found and plate.method == "hough"


def test_warmup_runs_and_first_request_is_excluded(tmp_path):
    reg = ModelRegistry(Settings(weights_dir=tmp_path, unet_base_channels=4))
    entry = reg.get("unet")
    assert entry.warmup_ms is not None and entry.warmup_ms >= 0
    entry.record_time(5000)  # first (cold) request: ignored
    assert entry.runtime_avg_ms is None
    entry.record_time(100)
    entry.record_time(200)
    assert entry.runtime_avg_ms == 150


def test_warmup_can_be_disabled(tmp_path):
    reg = ModelRegistry(Settings(weights_dir=tmp_path, unet_base_channels=4, warmup=False))
    assert reg.get("unet").warmup_ms is None


def test_unknown_class_keeps_a_cap():
    food = get_food_db().get(250)
    assert isinstance(food, FoodClass) and food.max_grams == get_food_db().get(103).max_grams


def _info(key, miou, demo=False):
    from app.schemas import ModelInfo, ModelMetrics

    return ModelInfo(
        key=key,
        name=key,
        description="",
        params=1,
        input_size=256,
        demo_mode=demo,
        metrics=ModelMetrics(miou=miou),
    )


def test_recommended_model_is_best_trained_miou():
    from app.api.models import recommended_model

    models = [_info("unet", 0.06), _info("attention_unet", 0.11), _info("deeplabv3plus", 0.21)]
    assert recommended_model(models) == "deeplabv3plus"
    models = [_info("unet", 0.5), _info("attention_unet", 0.11), _info("deeplabv3plus", 0.9, True)]
    assert recommended_model(models) == "unet"  # demo-mode models never win
    assert recommended_model([_info("unet", None)]) == "deeplabv3plus"


def test_models_endpoint_exposes_recommended_model(client):
    assert client.get("/api/models").json()["recommended_model"] == "deeplabv3plus"
