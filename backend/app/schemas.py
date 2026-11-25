from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ModelKey = Literal["unet", "attention_unet", "deeplabv3plus"]


class FoodInfo(BaseModel):
    """One row of the nutrition table (used by the UI to re-estimate a corrected label)."""

    class_id: int
    name: str
    category: str
    kcal_per_100g: float
    avg_thickness_cm: float
    density_g_per_cm3: float
    serving_g: float | None = None
    max_grams: float


class AlternativeLabel(BaseModel):
    """Another food the model considered for the same pixels."""

    class_id: int
    name: str
    category: str
    probability: float
    est_grams: int
    kcal_per_100g: float
    est_kcal: int
    portion_basis: Literal["area", "serving"] = "area"
    capped: bool = False


class FoodItem(BaseModel):
    class_id: int
    name: str
    color: str
    category: str
    pixel_fraction: float
    area_cm2: float
    est_grams: int
    kcal_per_100g: float
    est_kcal: int
    confidence: float
    portion_basis: Literal["area", "serving"] = "area"
    capped: bool = False
    label_probability: float = 0.0  # average probability of this label over its pixels
    ambiguous: bool = False  # best alternative is nearly as likely as this label
    alternatives: list[AlternativeLabel] = []


class PredictResponse(BaseModel):
    model: ModelKey
    inference_ms: int
    width: int
    height: int
    mask_png_base64: str
    overlay_png_base64: str
    items: list[FoodItem]
    total_kcal: int
    plate_detected: bool
    px_per_cm: float
    scale_method: Literal["plate", "image_width"]
    assumptions: list[str]
    demo_mode: bool


class CompareResponse(BaseModel):
    results: list[PredictResponse]
    total_ms: int


class ModelStatus(BaseModel):
    key: ModelKey
    loaded: bool
    demo_mode: bool
    reason: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    device: str
    demo_mode: bool = Field(description="True if at least one model runs in demo mode")
    models: list[ModelStatus]


class ModelMetrics(BaseModel):
    miou: float | None = None
    pixel_acc: float | None = None
    avg_inference_ms: float | None = None


class ModelInfo(BaseModel):
    key: ModelKey
    name: str
    description: str
    params: int
    input_size: int
    demo_mode: bool
    metrics: ModelMetrics
    runtime_avg_inference_ms: float | None = None


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
    metrics_source: str | None
    recommended_model: ModelKey = Field(
        default="deeplabv3plus",
        description="Trained model with the highest test mIoU; the UI uses it as the default",
    )


class HistoryEntry(BaseModel):
    id: int
    timestamp: str
    model: ModelKey
    total_kcal: int
    item_names: list[str]
    demo_mode: bool


class HistoryResponse(BaseModel):
    entries: list[HistoryEntry]


class ErrorResponse(BaseModel):
    detail: str
