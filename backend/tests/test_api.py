import base64
import io

from PIL import Image

from tests.conftest import encode, make_plate_image


def test_health_reports_demo_mode(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["demo_mode"] is True
    assert {m["key"] for m in body["models"]} == {"unet", "attention_unet", "deeplabv3plus"}
    assert all(m["demo_mode"] and "not found" in m["reason"] for m in body["models"])


def test_models_lists_three_with_params(client):
    r = client.get("/api/models")
    assert r.status_code == 200
    models = r.json()["models"]
    assert [m["key"] for m in models] == ["unet", "attention_unet", "deeplabv3plus"]
    for m in models:
        assert m["params"] > 1_000_000
        assert m["input_size"] == 512
        assert m["metrics"]["miou"] is None  # no metrics.json in the test weights dir


def test_predict_demo_mode_end_to_end(client, plate_jpeg):
    r = client.post(
        "/api/predict",
        files={"file": ("plate.jpg", plate_jpeg, "image/jpeg")},
        data={"model": "deeplabv3plus"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "deeplabv3plus"
    assert body["demo_mode"] is True
    assert body["plate_detected"] is True
    assert body["scale_method"] == "plate"
    assert body["items"], "demo segmenter should find food on the synthetic plate"
    assert body["total_kcal"] == sum(i["est_kcal"] for i in body["items"])
    names = {i["name"] for i in body["items"]}
    assert "rice" in names
    for item in body["items"]:
        assert item["pixel_fraction"] >= 0.005
        assert 0 <= item["confidence"] <= 1
        assert item["color"].startswith("#")
    assert any("Demo mode" in a for a in body["assumptions"])
    assert any("26 cm" in a for a in body["assumptions"])

    mask = Image.open(io.BytesIO(base64.b64decode(body["mask_png_base64"])))
    overlay = Image.open(io.BytesIO(base64.b64decode(body["overlay_png_base64"])))
    assert mask.size == overlay.size == (800, 600)
    assert mask.mode == "RGBA"


def test_predict_uses_custom_plate_diameter(client, plate_jpeg):
    def total(cm: str) -> int:
        r = client.post(
            "/api/predict",
            files={"file": ("plate.jpg", plate_jpeg, "image/jpeg")},
            data={"model": "unet", "plate_diameter_cm": cm},
        )
        assert r.status_code == 200
        return r.json()["total_kcal"]

    assert total("32") > total("20")  # a bigger real plate means more food


def test_predict_without_plate_falls_back_to_image_width(client):
    img = make_plate_image()
    img[:] = (120, 90, 70)
    img[200:400, 300:500] = (60, 140, 50)  # a green square, no plate
    r = client.post(
        "/api/predict",
        files={"file": ("x.png", encode(img, "PNG"), "image/png")},
        data={"model": "unet"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["scale_method"] == "image_width"
    assert any("35 cm" in a for a in body["assumptions"])


def test_compare_runs_all_three(client, plate_jpeg):
    r = client.post("/api/compare", files={"file": ("plate.jpg", plate_jpeg, "image/jpeg")})
    assert r.status_code == 200
    results = r.json()["results"]
    assert [x["model"] for x in results] == ["unet", "attention_unet", "deeplabv3plus"]
    assert all(x["inference_ms"] >= 0 for x in results)


def test_history_records_and_clears(client, plate_jpeg):
    client.delete("/api/history")
    client.post(
        "/api/predict",
        files={"file": ("plate.jpg", plate_jpeg, "image/jpeg")},
        data={"model": "attention_unet"},
    )
    entries = client.get("/api/history").json()["entries"]
    assert len(entries) == 1 and entries[0]["model"] == "attention_unet"
    assert client.delete("/api/history").status_code == 204
    assert client.get("/api/history").json()["entries"] == []


def test_runtime_inference_time_is_tracked(client, plate_jpeg):
    client.post(
        "/api/predict",
        files={"file": ("plate.jpg", plate_jpeg, "image/jpeg")},
        data={"model": "deeplabv3plus"},
    )
    models = {m["key"]: m for m in client.get("/api/models").json()["models"]}
    assert models["deeplabv3plus"]["runtime_avg_inference_ms"] is not None
