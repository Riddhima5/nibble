"""Application settings, read from environment variables (prefix ``NIBBLE_``)."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NIBBLE_", env_file=".env", extra="ignore")

    # Where trained checkpoints and metrics.json live.
    weights_dir: Path = BACKEND_DIR / "weights"

    # Model / training configuration. Must match how the checkpoints were trained.
    num_classes: int = 104  # FoodSeg103: 103 foods + background (id 0)
    input_size: int = 256  # square side the models were trained on (training notebook: 256)
    unet_base_channels: int = 64
    unet_bilinear: bool = False
    attention_unet_encoder: str = "resnet34"
    deeplab_encoder: str = "resnet34"
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    # torch.save(model) checkpoints need full unpickling; only enable for files you trust.
    trust_checkpoints: bool = True
    force_demo: bool = False  # ignore weights and always use demo mode

    # Upload / processing limits.
    max_upload_mb: float = 10.0
    max_image_side: int = 1600  # larger photos are downscaled before processing

    # Post-processing and calorie estimation.
    min_class_fraction: float = 0.005  # drop classes covering < 0.5 % of pixels
    default_plate_diameter_cm: float = 26.0
    fallback_image_width_cm: float = 35.0
    overlay_alpha: float = 0.5
    max_total_kcal: float = 2000.0  # per-photo sanity cap (0 disables)
    warmup: bool = True  # run one dummy inference per model at startup

    # Comma-separated list in the env var, e.g. "http://localhost:5173,https://nibble.app".
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080"
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
