"""Alternative labels and the 'ambiguous' flag (lets users correct wrong labels)."""

import numpy as np
import pytest

from app.ml.inference import DecodedImage, analyze_image
from app.nutrition.calories import PlateDetection, get_food_db

H, W, C = 300, 400, 104


class StubWithProbs:
    """Left half 'chicken duck' (48), right half 'green beans' (95), with chosen probabilities.

    Probabilities are given at a lower 'model' resolution (75 x 100), like a real model.
    """

    def __init__(self, left: dict[int, float], right: dict[int, float]):
        self.left, self.right = left, right

    def predict(self, image_rgb, plate):
        labels = np.full((H, W), 95, np.int32)
        labels[:, : W // 2] = 48
        conf = np.full((H, W), 0.6, np.float32)
        probs = np.full((C, 75, 100), 0.0, np.float32)
        for cid, p in self.left.items():
            probs[cid, :, :50] = p
        for cid, p in self.right.items():
            probs[cid, :, 50:] = p
        return labels, conf, probs


def run(segmenter):
    return analyze_image(
        DecodedImage(np.full((H, W, 3), 128, np.uint8), (W, H), False),
        segmenter,
        model_key="deeplabv3plus",
        demo_mode=False,
        db=get_food_db(),
        plate_diameter_cm=26,
        fallback_image_width_cm=35,
        min_class_fraction=0.005,
        overlay_alpha=0.5,
        plate=PlateDetection(False),
        max_total_kcal=0,
    )


def by_name(result, name):
    return next(it for it in result["items"] if it["name"] == name)


def test_alternatives_are_ranked_with_their_own_portions():
    # sausage-like case: pork 28 %, chicken duck 27 % ... the model picked chicken duck
    result = run(StubWithProbs({48: 0.27, 47: 0.28, 46: 0.12, 49: 0.02}, {95: 0.64}))
    chicken = by_name(result, "chicken duck")
    assert chicken["label_probability"] == pytest.approx(0.27, abs=1e-3)
    names = [a["name"] for a in chicken["alternatives"]]
    assert names == ["pork", "steak"]  # sausage at 2 % is below the 3 % threshold
    pork = chicken["alternatives"][0]
    assert pork["probability"] == pytest.approx(0.28, abs=1e-3)
    db = get_food_db()
    # same pixels, pork's own thickness/density/kcal -> different grams and kcal
    expected_kcal = pork["est_grams"] * db.get(47).kcal_per_100g / 100
    assert pork["est_kcal"] == pytest.approx(expected_kcal, abs=2)
    assert pork["est_grams"] != chicken["est_grams"] or pork["est_kcal"] != chicken["est_kcal"]


def test_close_call_is_marked_ambiguous_but_clear_win_is_not():
    result = run(StubWithProbs({48: 0.27, 47: 0.28}, {95: 0.64, 90: 0.05}))
    assert by_name(result, "chicken duck")["ambiguous"] is True
    beans = by_name(result, "green beans")
    assert beans["ambiguous"] is False
    assert [a["name"] for a in beans["alternatives"]] == ["snow peas"]
    assert any("check label" in a for a in result["assumptions"])


def test_background_and_own_class_never_offered():
    result = run(StubWithProbs({48: 0.5, 0: 0.4, 47: 0.1}, {95: 0.9}))
    alts = [a["class_id"] for a in by_name(result, "chicken duck")["alternatives"]]
    assert 0 not in alts and 48 not in alts and alts == [47]


def test_at_most_three_alternatives():
    many = {48: 0.3, 47: 0.1, 46: 0.09, 51: 0.08, 49: 0.07, 50: 0.06}
    result = run(StubWithProbs(many, {95: 0.9}))
    assert len(by_name(result, "chicken duck")["alternatives"]) == 3


def test_demo_segmenter_without_probabilities_has_no_alternatives():
    class TwoTuple:
        def predict(self, image_rgb, plate):
            return np.full((H, W), 66, np.int32), np.full((H, W), 0.9, np.float32)

    item = run(TwoTuple())["items"][0]
    assert item["alternatives"] == [] and item["ambiguous"] is False


def test_api_items_include_alternative_fields(client, plate_jpeg):
    r = client.post(
        "/api/predict",
        files={"file": ("plate.jpg", plate_jpeg, "image/jpeg")},
        data={"model": "unet"},
    )
    item = r.json()["items"][0]
    assert {"alternatives", "ambiguous", "label_probability"} <= item.keys()


def test_foods_endpoint_lists_every_food_class(client):
    foods = client.get("/api/foods").json()
    assert len(foods) == 103  # background excluded
    by_id = {f["class_id"]: f for f in foods}
    assert by_id[49]["name"] == "sausage" and by_id[49]["max_grams"] == 400
    assert by_id[12]["serving_g"] == 250  # milkshake: fixed serving
    names = [f["name"].lower() for f in foods]
    assert names == sorted(names)
