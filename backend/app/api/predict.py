import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.api.deps import get_registry, read_upload
from app.api.history import record_history
from app.core.config import get_settings
from app.ml.architectures import MODEL_KEYS
from app.ml.inference import DecodedImage, analyze_image
from app.ml.registry import ModelRegistry
from app.nutrition.calories import PlateDetection, detect_plate, get_food_db
from app.schemas import CompareResponse, ErrorResponse, PredictResponse

router = APIRouter(tags=["predict"])

ERRORS = {
    400: {"model": ErrorResponse},
    413: {"model": ErrorResponse},
    415: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
}


def _run(
    registry: ModelRegistry,
    key: str,
    image: DecodedImage,
    plate_cm: float,
    plate: PlateDetection | None = None,
) -> dict:
    settings = get_settings()
    entry = registry.get(key)
    result = analyze_image(
        image,
        entry.segmenter,
        model_key=key,
        demo_mode=entry.demo_mode,
        db=get_food_db(),
        plate_diameter_cm=plate_cm,
        fallback_image_width_cm=settings.fallback_image_width_cm,
        min_class_fraction=settings.min_class_fraction,
        overlay_alpha=settings.overlay_alpha,
        max_total_kcal=settings.max_total_kcal,
        plate=plate,
    )
    entry.record_time(result["inference_ms"])
    return result


@router.post("/predict", response_model=PredictResponse, responses=ERRORS)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="JPEG, PNG or WebP, max 10 MB"),
    model: str = Form("deeplabv3plus"),
    plate_diameter_cm: float | None = Form(None, gt=5, le=80),
    registry: ModelRegistry = Depends(get_registry),
) -> dict:
    if model not in MODEL_KEYS:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Unknown model \"{model}\". Choose one of: {', '.join(MODEL_KEYS)}.",
        )
    image = await read_upload(file)
    plate_cm = plate_diameter_cm or get_settings().default_plate_diameter_cm
    result = await run_in_threadpool(_run, registry, model, image, plate_cm)
    record_history(request.app, result)
    return result


@router.post("/compare", response_model=CompareResponse, responses=ERRORS)
async def compare(
    file: UploadFile = File(..., description="JPEG, PNG or WebP, max 10 MB"),
    plate_diameter_cm: float | None = Form(None, gt=5, le=80),
    registry: ModelRegistry = Depends(get_registry),
) -> dict:
    image = await read_upload(file)
    plate_cm = plate_diameter_cm or get_settings().default_plate_diameter_cm

    def run_all() -> list[dict]:
        plate = detect_plate(image.rgb)  # same scale for every model -> fair comparison
        return [_run(registry, key, image, plate_cm, plate) for key in MODEL_KEYS]

    start = time.perf_counter()
    results = await run_in_threadpool(run_all)
    return {"results": results, "total_ms": int((time.perf_counter() - start) * 1000)}
