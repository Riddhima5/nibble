"""Find good demo photos: images from the FoodSeg103 TEST split that Nibble's best model gets right.

    python scripts/pick_demo_images.py                    # scan 800 test images
    python scripts/pick_demo_images.py --limit 2135       # scan the whole test split
    python scripts/pick_demo_images.py --parquet path/to/validation.parquet

The best model is the one with the highest test mIoU in weights/metrics*.json. Each image is
run through the same preprocessing as the server (TorchSegmenter) and scored by per-image
mIoU over its ground-truth food classes, preferring photos where every food is found. Only
"clear" photos are considered: 2-5 distinct
foods (each >= 3 % of the image), food covering 20-90 % of the frame, and a normal aspect
ratio. Predicted foods that are not in the image cost points.

Output: backend/demo_candidates/ with the top N photos, candidates.csv and a contact sheet.
The test split is Hugging Face "EduardoPacheco/FoodSeg103", split "validation" (= the
official FoodSeg103 test set); it is downloaded once (~115 MB) unless --parquet is given.
"""

from __future__ import annotations

import argparse
import csv
import io
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from app.api.models import recommended_model  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.ml.architectures import build_model  # noqa: E402
from app.ml.inference import TorchSegmenter  # noqa: E402
from app.ml.registry import ModelRegistry, extract_state_dict, load_checkpoint  # noqa: E402
from app.nutrition.calories import PlateDetection, get_food_db  # noqa: E402
from app.schemas import ModelInfo, ModelMetrics  # noqa: E402

TEST_SPLIT_URL = "https://huggingface.co/api/datasets/EduardoPacheco/FoodSeg103/parquet/default/validation/0.parquet"
OUT_DIR = BACKEND_DIR / "demo_candidates"


def best_model_key(settings: Settings) -> tuple[str, float | None]:
    """Highest test mIoU among models that have weights (same rule as the UI default)."""
    metrics = ModelRegistry._read_metrics(type("R", (), {"settings": settings})())
    infos = [
        ModelInfo(
            key=key,
            name=key,
            description="",
            params=0,
            input_size=settings.input_size_for(key),
            demo_mode=not (settings.weights_dir / f"{key}.pth").exists(),
            metrics=ModelMetrics(miou=metrics.get(key, {}).get("miou")),
        )
        for key in ("unet", "attention_unet", "deeplabv3plus")
    ]
    key = recommended_model(infos)
    return key, metrics.get(key, {}).get("miou")


def load_segmenter(key: str, settings: Settings) -> TorchSegmenter:
    model = build_model(
        key,
        settings.num_classes,
        unet_base_channels=settings.unet_base_channels,
        unet_bilinear=settings.unet_bilinear,
        attention_unet_encoder=settings.attention_unet_encoder,
        deeplab_encoder=settings.deeplab_encoder,
    )
    state = extract_state_dict(load_checkpoint(settings.weights_dir / f"{key}.pth", True))
    model.load_state_dict(state, strict=True)
    return TorchSegmenter(model, settings.input_size_for(key), torch.device("cpu"))


def test_split_file(parquet: Path | None) -> Path:
    if parquet:
        return parquet
    cached = Path(tempfile.gettempdir()) / "nibble_foodseg103_test.parquet"
    if not cached.exists():
        print(f"Downloading the FoodSeg103 test split (~115 MB) to {cached} ...")
        tmp = cached.with_suffix(".part")
        with urllib.request.urlopen(TEST_SPLIT_URL) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f)
        tmp.replace(cached)
    return cached


def is_clear_photo(gt: np.ndarray, width: int, height: int) -> list[int] | None:
    """Return the food classes if this looks like a clear 2-5 food photo, else None."""
    if min(width, height) < 360 or not 0.6 <= width / height <= 1.7:
        return None
    food = [int(c) for c in np.unique(gt) if c != 0 and (gt == c).mean() >= 0.03]
    if not 2 <= len(food) <= 5:
        return None
    if not 0.2 <= (gt > 0).mean() <= 0.9:
        return None
    return food


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=800, help="test images to scan (max 2135)")
    parser.add_argument("--top", type=int, default=8, help="candidates to keep")
    parser.add_argument("--parquet", type=Path, help="local copy of the test split parquet")
    args = parser.parse_args()

    import pyarrow.parquet as pq  # dev dependency (requirements-dev.txt)

    settings = Settings()
    key, miou = best_model_key(settings)
    print(f"Best model: {key} (test mIoU {miou}) at {settings.input_size_for(key)} px")
    segmenter = load_segmenter(key, settings)
    names = {c.id: c.name for c in get_food_db().classes.values()}

    scored = []
    start = time.time()
    seen = 0
    for batch in pq.ParquetFile(test_split_file(args.parquet)).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            if seen >= args.limit:
                break
            seen += 1
            image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            gt = np.asarray(Image.open(io.BytesIO(row["label"]["bytes"])))
            gt = gt[..., 0] if gt.ndim == 3 else gt
            food = is_clear_photo(gt, *image.size)
            if food is None:
                continue
            labels, _, _ = segmenter.predict(np.asarray(image), PlateDetection(False))
            ious = [
                ((labels == c) & (gt == c)).sum() / ((labels == c) | (gt == c)).sum() for c in food
            ]
            extra = [
                int(c)
                for c in np.unique(labels)
                if c != 0 and c not in food and (labels == c).mean() >= 0.02
            ]
            score = float(np.mean(ious)) - 0.15 * len(extra)
            scored.append(
                dict(
                    row=row.get("id", seen - 1),
                    index=seen - 1,
                    score=round(score, 4),
                    miou=round(float(np.mean(ious)), 4),
                    min_iou=round(float(np.min(ious)), 4),
                    foods=", ".join(names[c] for c in food),
                    wrongly_detected=", ".join(names[c] for c in extra),
                    width=image.size[0],
                    height=image.size[1],
                    _image=row["image"]["bytes"],
                    _food=tuple(sorted(food)),
                )
            )
            if seen % 100 == 0:
                print(f"  {seen} scanned, {len(scored)} clear photos, {time.time() - start:.0f}s")
        if seen >= args.limit:
            break

    # Photos where every food is found (worst food IoU >= 0.35) come first, then best score;
    # no two candidates with exactly the same set of foods.
    scored.sort(key=lambda r: (r["min_iou"] >= 0.35, r["score"]), reverse=True)
    picked, seen_sets = [], set()
    for r in scored:
        if r["_food"] in seen_sets:
            continue
        seen_sets.add(r["_food"])
        picked.append(r)
        if len(picked) == args.top:
            break

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    tiles = []
    with open(OUT_DIR / "candidates.csv", "w", newline="", encoding="utf-8") as f:
        fields = [
            "candidate",
            "file",
            "test_index",
            "score",
            "miou",
            "min_iou",
            "foods",
            "wrongly_detected",
            "width",
            "height",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(picked, start=1):
            name = f"candidate{i}.jpg"
            (OUT_DIR / name).write_bytes(r["_image"])
            writer.writerow(
                {
                    "candidate": i,
                    "file": name,
                    "test_index": r["index"],
                    **{k: r[k] for k in fields[3:]},
                }
            )
            img = cv2.imdecode(np.frombuffer(r["_image"], np.uint8), cv2.IMREAD_COLOR)
            tile = cv2.resize(img, (320, int(320 * img.shape[0] / img.shape[1])))
            tile = cv2.copyMakeBorder(
                tile,
                0,
                max(0, 300 - tile.shape[0]),
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )[:300]
            cv2.putText(
                tile,
                f"#{i}  mIoU {r['miou']:.2f}",
                (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                3,
            )
            cv2.putText(
                tile,
                f"#{i}  mIoU {r['miou']:.2f}",
                (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (20, 20, 20),
                1,
            )
            tiles.append(tile)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(OUT_DIR / "contact_sheet.jpg"), np.vstack(rows))

    print(f"\nScanned {seen} test images, {len(scored)} clear photos, {time.time() - start:.0f}s.")
    print(f"Top {len(picked)} saved to {OUT_DIR}:")
    for i, r in enumerate(picked, start=1):
        extra = f" | also predicted: {r['wrongly_detected']}" if r["wrongly_detected"] else ""
        print(
            f"  #{i}  mIoU {r['miou']:.2f} (worst food {r['min_iou']:.2f})  "
            f"{r['width']}x{r['height']}  {r['foods']}{extra}"
        )


if __name__ == "__main__":
    main()
