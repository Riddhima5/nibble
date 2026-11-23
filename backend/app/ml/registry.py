"""Loads the three models once at startup and keeps them in memory.

A model whose checkpoint is missing or does not fit the architecture falls back to demo mode,
with the reason recorded so ``/api/health`` can explain it. Startup never fails because of
weights.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from app.core.config import Settings
from app.ml.architectures import MODEL_INFO, MODEL_KEYS, build_model, count_params
from app.ml.demo_model import DEMO_CONFIGS, DemoSegmenter
from app.ml.inference import Segmenter, TorchSegmenter

logger = logging.getLogger("nibble.registry")

STATE_DICT_KEYS = ("model_state_dict", "state_dict", "model", "net")
STRIP_PREFIXES = ("module.", "_orig_mod.")  # DataParallel / torch.compile wrappers


class CheckpointError(RuntimeError):
    pass


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Accept a raw state_dict, a training checkpoint dict, or a pickled nn.Module."""
    if isinstance(checkpoint, nn.Module):
        state = checkpoint.state_dict()
    elif isinstance(checkpoint, dict):
        state = checkpoint
        for key in STATE_DICT_KEYS:
            inner = checkpoint.get(key)
            if isinstance(inner, nn.Module):
                state = inner.state_dict()
                break
            if isinstance(inner, dict) and inner:
                state = inner
                break
    else:
        raise CheckpointError(f"Unsupported checkpoint type: {type(checkpoint).__name__}")

    cleaned: dict[str, torch.Tensor] = OrderedDict()
    for k, v in state.items():
        if not isinstance(v, torch.Tensor):
            continue
        stripped = True
        while stripped:  # wrappers can be stacked, e.g. "_orig_mod.module.encoder..."
            stripped = False
            for prefix in STRIP_PREFIXES:
                if k.startswith(prefix):
                    k = k[len(prefix) :]
                    stripped = True
        cleaned[k] = v
    if not cleaned:
        raise CheckpointError("Checkpoint contains no tensors.")
    return cleaned


def load_checkpoint(path: Path, trust: bool) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as safe_exc:  # noqa: BLE001 - pickled modules fail the safe loader
        if not trust:
            raise CheckpointError(
                f"{path.name} needs full unpickling (e.g. saved with torch.save(model)). "
                "Set NIBBLE_TRUST_CHECKPOINTS=true if you trust this file."
            ) from safe_exc
        return torch.load(path, map_location="cpu", weights_only=False)


def load_weights_into(model: nn.Module, path: Path, trust: bool) -> None:
    state = extract_state_dict(load_checkpoint(path, trust))
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        missing = ", ".join(result.missing_keys[:3])
        unexpected = ", ".join(result.unexpected_keys[:3])
        raise CheckpointError(
            f"{path.name} does not match the architecture "
            f"({len(result.missing_keys)} missing keys e.g. [{missing}]; "
            f"{len(result.unexpected_keys)} unexpected keys e.g. [{unexpected}]). "
            "Check NIBBLE_NUM_CLASSES and the encoder settings."
        )


def resolve_device(pref: str) -> torch.device:
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


@dataclass
class ModelEntry:
    key: str
    name: str
    description: str
    params: int
    input_size: int
    weights_path: Path
    demo_mode: bool
    demo_reason: str | None
    segmenter: Segmenter
    metrics: dict[str, Any] = field(default_factory=dict)
    _times: list[float] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record_time(self, ms: float) -> None:
        with self._lock:
            self._times.append(ms)
            del self._times[:-50]  # keep a rolling window

    @property
    def runtime_avg_ms(self) -> float | None:
        with self._lock:
            return round(sum(self._times) / len(self._times), 1) if self._times else None


class ModelRegistry:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = resolve_device(settings.device)
        self.metrics = self._read_metrics()
        self.models: dict[str, ModelEntry] = {}
        for key in MODEL_KEYS:
            self.models[key] = self._load(key)

    def _read_metrics(self) -> dict[str, Any]:
        path = self.settings.weights_dir / "metrics.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read %s: %s", path, exc)
            return {}

    def _load(self, key: str) -> ModelEntry:
        s = self.settings
        model = build_model(
            key,
            s.num_classes,
            unet_base_channels=s.unet_base_channels,
            unet_bilinear=s.unet_bilinear,
            attention_unet_encoder=s.attention_unet_encoder,
            deeplab_encoder=s.deeplab_encoder,
        )
        weights_path = s.weights_dir / f"{key}.pth"
        demo_reason: str | None = None
        segmenter: Segmenter

        if s.force_demo:
            demo_reason = "Demo mode forced by NIBBLE_FORCE_DEMO."
        elif not weights_path.exists():
            demo_reason = f"Weights not found at weights/{weights_path.name}."
        else:
            try:
                load_weights_into(model, weights_path, s.trust_checkpoints)
            except Exception as exc:  # noqa: BLE001 - any bad checkpoint -> demo mode
                demo_reason = f"Could not load weights: {exc}"
                logger.warning("[%s] %s", key, demo_reason)

        if demo_reason is None:
            segmenter = TorchSegmenter(model, s.input_size, self.device)
            logger.info("[%s] loaded %s on %s", key, weights_path.name, self.device)
        else:
            segmenter = DemoSegmenter(DEMO_CONFIGS[key])
            logger.info("[%s] demo mode: %s", key, demo_reason)

        info = MODEL_INFO[key]
        return ModelEntry(
            key=key,
            name=info["name"],
            description=info["description"],
            params=count_params(model),
            input_size=s.input_size,
            weights_path=weights_path,
            demo_mode=demo_reason is not None,
            demo_reason=demo_reason,
            segmenter=segmenter,
            metrics=self.metrics.get(key, {}) if isinstance(self.metrics.get(key), dict) else {},
        )

    def get(self, key: str) -> ModelEntry:
        if key not in self.models:
            raise KeyError(key)
        return self.models[key]

    @property
    def any_demo(self) -> bool:
        return any(m.demo_mode for m in self.models.values())
