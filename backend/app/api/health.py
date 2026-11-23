from fastapi import APIRouter, Depends

from app.api.deps import get_registry
from app.ml.registry import ModelRegistry
from app.schemas import HealthResponse, ModelStatus

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(registry: ModelRegistry = Depends(get_registry)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        device=str(registry.device),
        demo_mode=registry.any_demo,
        models=[
            ModelStatus(
                key=m.key, loaded=not m.demo_mode, demo_mode=m.demo_mode, reason=m.demo_reason
            )
            for m in registry.models.values()
        ],
    )
