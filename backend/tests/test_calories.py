import json

import numpy as np
import pytest

from app.nutrition.calories import (
    FOOD_DB_PATH,
    FoodClass,
    PlateDetection,
    compute_scale,
    detect_plate,
    estimate_item,
    get_food_db,
)
from tests.conftest import make_plate_image


def test_food_db_covers_all_foodseg103_classes():
    db = get_food_db()
    assert set(db.classes) == set(range(104))
    assert db.get(0).name == "background"
    assert db.get(66).name == "rice"
    for c in db.classes.values():
        if c.id == 0:
            continue
        assert c.kcal_per_100g >= 0
        assert c.avg_thickness_cm > 0
        assert c.density_g_per_cm3 > 0
        assert len(c.color) == 7
    colours = [c.color for c in db.classes.values()]
    assert len(set(colours)) == len(colours), "class colours must be unique for the UI"


def test_food_db_is_marked_approximate():
    meta = json.loads(FOOD_DB_PATH.read_text(encoding="utf-8"))["_meta"]
    assert meta["approximate"] is True
    assert "APPROXIMATE" in meta["disclaimer"]


def test_unknown_class_falls_back_to_other():
    food = get_food_db().get(250)
    assert food.name == "class 250"
    assert food.kcal_per_100g == get_food_db().get(103).kcal_per_100g


def test_known_area_gives_known_grams_and_kcal():
    rice = FoodClass(66, "rice", "grain", 130, 2.0, 0.8, "#ffffff", ())
    # 10 px per cm -> 10 000 px = 100 cm^2 -> 100 * 2.0 * 0.8 = 160 g -> 160 * 1.30 = 208 kcal
    est = estimate_item(10_000, 10.0, rice)
    assert est.area_cm2 == pytest.approx(100.0)
    assert est.est_grams == pytest.approx(160.0)
    assert est.est_kcal == pytest.approx(208.0)


def test_estimate_uses_food_db_values():
    broccoli = get_food_db().get(87)
    est = estimate_item(400, 2.0, broccoli)  # 100 cm^2
    expected_g = 100 * broccoli.avg_thickness_cm * broccoli.density_g_per_cm3
    assert est.est_grams == pytest.approx(expected_g)
    assert est.est_kcal == pytest.approx(expected_g * broccoli.kcal_per_100g / 100)


def test_zero_scale_is_rejected():
    with pytest.raises(ValueError):
        estimate_item(10, 0, get_food_db().get(66))


def test_scale_from_plate():
    plate = PlateDetection(True, (100, 100), (520, 520), 0, "hough")
    scale = compute_scale(800, plate, 26, 35)
    assert scale.method == "plate"
    assert scale.px_per_cm == pytest.approx(20.0)
    assert "26 cm" in scale.assumption


def test_scale_fallback_to_image_width():
    scale = compute_scale(700, PlateDetection(False), 26, 35)
    assert scale.method == "image_width"
    assert scale.px_per_cm == pytest.approx(20.0)
    assert "35 cm" in scale.assumption


def test_detects_synthetic_plate():
    img = make_plate_image(800, 600)
    plate = detect_plate(img)
    assert plate.found
    expected_d = 2 * int(600 * 0.43)
    assert plate.diameter_px == pytest.approx(expected_d, rel=0.06)
    assert plate.center[0] == pytest.approx(400, abs=15)
    assert plate.center[1] == pytest.approx(300, abs=15)
    m = plate.mask(600, 800)
    assert m[300, 400] and not m[5, 5]


def test_detects_ellipse_plate_photographed_at_angle():
    import cv2

    img = np.full((600, 800, 3), (110, 80, 60), np.uint8)
    cv2.ellipse(img, (400, 300), (330, 210), 0, 0, 360, (240, 240, 238), -1)
    plate = detect_plate(img)
    assert plate.found
    # The major axis is the true diameter of a tilted round plate.
    assert plate.diameter_px == pytest.approx(660, rel=0.08)


def test_no_plate_on_plain_image():
    img = np.full((480, 640, 3), (90, 120, 150), np.uint8)
    assert detect_plate(img).found is False
