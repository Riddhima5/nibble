from fastapi import APIRouter, Depends

from app.api.deps import get_registry
from app.ml.registry import ModelRegistry
from app.schemas import ModelInfo, ModelMetrics, ModelsResponse

router = APIRouter(tags=["models"])


def _num(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


@router.get("/models", response_model=ModelsResponse)
def list_models(registry: ModelRegistry = Depends(get_registry)) -> ModelsResponse:
    models = []
    for m in registry.models.values():
        metrics = ModelMetrics(
            miou=_num(m.metrics.get("miou")),
            pixel_acc=_num(m.metrics.get("pixel_acc")),
            avg_inference_ms=_num(m.metrics.get("avg_inference_ms")),
        )
        models.append(
            ModelInfo(
                key=m.key,
                name=m.name,
                description=m.description,
                params=m.params,
                input_size=m.input_size,
                demo_mode=m.demo_mode,
                metrics=metrics,
                runtime_avg_inference_ms=m.runtime_avg_ms,
            )
        )
    return ModelsResponse(
        models=models,
        metrics_source="weights/metrics*.json" if registry.metrics else None,
        recommended_model=recommended_model(models),
    )


DEFAULT_MODEL = "deeplabv3plus"


def recommended_model(models: list[ModelInfo]) -> str:
    """The trained (non-demo) model with the highest test mIoU; DeepLabV3+ if none has one."""
    scored = [m for m in models if not m.demo_mode and m.metrics.miou is not None]
    if not scored:
        return DEFAULT_MODEL
    return max(scored, key=lambda m: m.metrics.miou).key
