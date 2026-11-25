"""Loads the three models once at startup and keeps them in memory.

A model whose checkpoint is missing or does not fit the architecture falls back to demo mode,
with the reason recorded so ``/api/health`` can explain it. Startup never fails because of
weights.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from app.core.config import Settings
from app.ml.architectures import MODEL_INFO, MODEL_KEYS, build_model, count_params
from app.ml.demo_model import DEMO_CONFIGS, DemoSegmenter
from app.ml.inference import Segmenter, TorchSegmenter
from app.nutrition.calories import PlateDetection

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


@dataclass
class StateDictDiff:
    missing: list[str]
    unexpected: list[str]
    shape_mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]]  # key, ckpt, model

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.shape_mismatches)

    def describe(self, limit: int = 3) -> str:
        parts = []
        if self.shape_mismatches:
            ex = "; ".join(
                f"{k}: checkpoint {tuple(a)} vs model {tuple(b)}"
                for k, a, b in self.shape_mismatches[:limit]
            )
            parts.append(f"{len(self.shape_mismatches)} shape mismatches e.g. [{ex}]")
        if self.missing:
            parts.append(
                f"{len(self.missing)} missing keys e.g. [{', '.join(self.missing[:limit])}]"
            )
        if self.unexpected:
            parts.append(
                f"{len(self.unexpected)} unexpected keys e.g. "
                f"[{', '.join(self.unexpected[:limit])}]"
            )
        return "; ".join(parts) or "matches"


def compare_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> StateDictDiff:
    expected = model.state_dict()
    return StateDictDiff(
        missing=[k for k in expected if k not in state],
        unexpected=[k for k in state if k not in expected],
        shape_mismatches=[
            (k, tuple(state[k].shape), tuple(v.shape))
            for k, v in expected.items()
            if k in state and tuple(state[k].shape) != tuple(v.shape)
        ],
    )


def load_weights_into(model: nn.Module, path: Path, trust: bool) -> None:
    state = extract_state_dict(load_checkpoint(path, trust))
    diff = compare_state_dict(model, state)
    if not diff.ok:
        raise CheckpointError(
            f"{path.name} does not match the architecture ({diff.describe()}). "
            "Check NIBBLE_NUM_CLASSES, NIBBLE_UNET_BASE_CHANNELS and the encoder settings, "
            "or run scripts/verify_weights.py."
        )
    model.load_state_dict(state, strict=True)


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
    warmup_ms: float | None = None
    _times: list[float] = field(default_factory=list)
    _requests: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record_time(self, ms: float) -> None:
        """Track inference time. The first request is excluded from the average: it pays
        one-off costs (memory allocation, kernel selection) that real use doesn't."""
        with self._lock:
            self._requests += 1
            if self._requests == 1:
                return
            self._times.append(ms)
            del self._times[:-50]  # keep a rolling window

    def warm_up(self) -> None:
        """Run one dummy image through the model so the first real request is fast."""
        dummy = np.random.default_rng(0).integers(0, 256, (384, 512, 3), dtype=np.uint8)
        start = time.perf_counter()
        self.segmenter.predict(dummy, PlateDetection(False))
        self.warmup_ms = round((time.perf_counter() - start) * 1000, 1)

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
        if settings.warmup:
            for entry in self.models.values():
                try:
                    entry.warm_up()
                    logger.info("[%s] warm-up inference: %.0f ms", entry.key, entry.warmup_ms)
                except Exception as exc:  # noqa: BLE001 - warm-up must never block startup
                    logger.warning("[%s] warm-up failed: %s", entry.key, exc)

    def _read_metrics(self) -> dict[str, Any]:
        """Merge ``metrics_<model>.json`` files (one per training run) and ``metrics.json``.

        ``metrics.json`` is read last, so values in it win.
        """
        weights_dir = self.settings.weights_dir
        paths = [
            p for p in sorted(weights_dir.glob("metrics_*.json")) if not p.stem.endswith("_quick")
        ] + [weights_dir / "metrics.json"]
        merged: dict[str, Any] = {}
        for path in paths:
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Could not read %s: %s", path, exc)
                continue
            if isinstance(data, dict):
                for key, value in data.items():
                    if isinstance(value, dict):
                        merged.setdefault(key, {}).update(value)
        return merged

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
            segmenter = TorchSegmenter(model, s.input_size_for(key), self.device)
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
            input_size=s.input_size_for(key),
            weights_path=weights_path,
            demo_mode=demo_reason is not None,
            demo_reason=demo_reason,
            segmenter=segmenter,
            metrics=(self.metrics.get(key, {}) if isinstance(self.metrics.get(key), dict) else {}),
        )

    def get(self, key: str) -> ModelEntry:
        if key not in self.models:
            raise KeyError(key)
        return self.models[key]

    @property
    def any_demo(self) -> bool:
        return any(m.demo_mode for m in self.models.values())
