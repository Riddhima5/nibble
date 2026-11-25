from collections import OrderedDict

import numpy as np
import pytest
import torch
from torch import nn

from app.core.config import Settings
from app.ml.architectures import AttentionUNet, build_model
from app.ml.inference import TorchSegmenter, render_mask
from app.ml.registry import (
    CheckpointError,
    ModelRegistry,
    extract_state_dict,
    load_weights_into,
)
from app.nutrition.calories import PlateDetection, get_food_db


def tiny_state() -> dict:
    return OrderedDict(weight=torch.ones(2, 2), bias=torch.zeros(2))


def test_plain_state_dict_passes_through():
    assert list(extract_state_dict(tiny_state())) == ["weight", "bias"]


def test_model_state_dict_key_is_unwrapped():
    ckpt = {"epoch": 10, "optimizer": {"lr": 1}, "model_state_dict": tiny_state()}
    assert list(extract_state_dict(ckpt)) == ["weight", "bias"]


@pytest.mark.parametrize("key", ["state_dict", "model"])
def test_other_common_wrapper_keys(key):
    assert list(extract_state_dict({key: tiny_state()})) == ["weight", "bias"]


def test_module_prefix_is_stripped():
    state = {"module." + k: v for k, v in tiny_state().items()}
    assert list(extract_state_dict({"model_state_dict": state})) == ["weight", "bias"]


def test_compile_prefix_is_stripped():
    state = {"_orig_mod.module." + k: v for k, v in tiny_state().items()}
    assert list(extract_state_dict(state)) == ["weight", "bias"]


def test_pickled_module_is_accepted():
    lin = nn.Linear(2, 2)
    assert set(extract_state_dict(lin)) == {"weight", "bias"}


def test_garbage_checkpoint_rejected():
    with pytest.raises(CheckpointError):
        extract_state_dict([1, 2, 3])
    with pytest.raises(CheckpointError):
        extract_state_dict({"epoch": 3})


def test_mismatched_checkpoint_raises(tmp_path):
    path = tmp_path / "unet.pth"
    torch.save({"something": torch.zeros(1)}, path)
    with pytest.raises(CheckpointError, match="does not match"):
        load_weights_into(build_model("unet", 4, unet_base_channels=4), path, trust=True)


def small_settings(tmp_path, **kw) -> Settings:
    return Settings(weights_dir=tmp_path, num_classes=5, input_size=64, unet_base_channels=4, **kw)


def test_registry_loads_valid_checkpoint_with_prefix(tmp_path):
    model = build_model("unet", 5, unet_base_channels=4)
    state = {"module." + k: v for k, v in model.state_dict().items()}
    torch.save({"epoch": 1, "model_state_dict": state}, tmp_path / "unet.pth")
    reg = ModelRegistry(small_settings(tmp_path))
    assert reg.get("unet").demo_mode is False
    assert isinstance(reg.get("unet").segmenter, TorchSegmenter)
    assert reg.get("deeplabv3plus").demo_mode is True
    assert reg.any_demo


def test_registry_falls_back_on_bad_weights(tmp_path):
    (tmp_path / "deeplabv3plus.pth").write_bytes(b"not a checkpoint")
    reg = ModelRegistry(small_settings(tmp_path))
    entry = reg.get("deeplabv3plus")
    assert entry.demo_mode
    assert entry.demo_reason.startswith("Could not load weights")


def test_force_demo(tmp_path):
    model = build_model("unet", 5, unet_base_channels=4)
    torch.save(model.state_dict(), tmp_path / "unet.pth")
    reg = ModelRegistry(small_settings(tmp_path, force_demo=True))
    assert reg.get("unet").demo_mode


def test_metrics_json_is_read(tmp_path):
    (tmp_path / "metrics.json").write_text(
        '{"unet": {"miou": 0.31, "pixel_acc": 0.78}, "deeplabv3plus": {"miou": 0.42}}'
    )
    reg = ModelRegistry(small_settings(tmp_path))
    assert reg.get("unet").metrics["miou"] == 0.31
    assert reg.get("attention_unet").metrics == {}


def test_broken_metrics_json_is_ignored(tmp_path):
    (tmp_path / "metrics.json").write_text("{oops")
    assert ModelRegistry(small_settings(tmp_path)).metrics == {}


def test_unknown_model_key():
    with pytest.raises(KeyError):
        build_model("vgg", 3)


def test_torch_segmenter_outputs_full_resolution():
    torch.manual_seed(0)
    seg = TorchSegmenter(build_model("unet", 5, unet_base_channels=4), 64, torch.device("cpu"))
    img = np.random.randint(0, 255, (90, 130, 3), dtype=np.uint8)
    labels, conf, probs = seg.predict(img, PlateDetection(False))
    assert labels.shape == conf.shape == (90, 130)
    assert probs.shape == (5, 64, 64)  # class probabilities at model resolution
    assert np.allclose(probs.sum(axis=0), 1.0, atol=1e-4)
    assert labels.min() >= 0 and labels.max() < 5
    assert ((conf > 0) & (conf <= 1.0 + 1e-6)).all()


def test_attention_unet_forward_shape():
    model = AttentionUNet("resnet18", None, num_classes=7).eval()
    with torch.inference_mode():
        out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 7, 64, 64)


def test_render_mask_background_transparent():
    labels = np.array([[0, 66], [87, 0]])
    rgba = render_mask(labels, get_food_db())
    assert rgba[0, 0, 3] == 0 and rgba[0, 1, 3] == 255
    assert tuple(rgba[0, 1, :3]) == get_food_db().get(66).rgb


def test_per_model_input_size_override(tmp_path):
    s = Settings(weights_dir=tmp_path, input_size=256, deeplab_input_size=512, warmup=False)
    assert s.input_size_for("deeplabv3plus") == 512
    assert s.input_size_for("unet") == s.input_size_for("attention_unet") == 256
    reg = ModelRegistry(
        Settings(weights_dir=tmp_path, unet_base_channels=4, deeplab_input_size=512)
    )
    assert reg.get("deeplabv3plus").input_size == 512
    assert reg.get("unet").input_size == 256


def test_per_model_input_size_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("NIBBLE_DEEPLAB_INPUT_SIZE", "512")
    assert Settings(weights_dir=tmp_path).input_size_for("deeplabv3plus") == 512


def test_trained_model_runs_at_its_own_input_size(tmp_path):
    model = build_model("unet", 5, unet_base_channels=4)
    torch.save(model.state_dict(), tmp_path / "unet.pth")
    reg = ModelRegistry(small_settings(tmp_path, unet_input_size=96))
    seg = reg.get("unet").segmenter
    assert isinstance(seg, TorchSegmenter) and seg.input_size == 96
    _, _, probs = seg.predict(np.zeros((50, 70, 3), np.uint8), PlateDetection(False))
    assert probs.shape[1:] == (96, 96)
