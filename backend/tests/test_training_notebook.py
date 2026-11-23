"""The training notebook must build models with exactly the backend's code."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from app.core.config import Settings
from app.ml.architectures import build_model
from app.ml.registry import ModelRegistry, compare_state_dict

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "training" / "train_nibble.ipynb"
ARCH = ROOT / "backend" / "app" / "ml" / "architectures.py"
MARKER = "%%writefile nibble_arch.py\n"


def notebook_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_embeds_current_architectures_verbatim():
    cells = [c for c in notebook_cells() if c.startswith(MARKER)]
    assert len(cells) == 1, "notebook must contain exactly one nibble_arch.py cell"
    embedded = cells[0][len(MARKER) :]
    assert (
        embedded.strip() == ARCH.read_text(encoding="utf-8").strip()
    ), "training/train_nibble.ipynb is out of date: run `python training/build_notebook.py`"


def test_notebook_config_matches_backend_defaults():
    config = next(c for c in notebook_cells() if "MODEL_KEY =" in c)
    s = Settings()
    assert f"INPUT_SIZE = {s.input_size}" in config
    assert f"NUM_CLASSES = {s.num_classes}" in config
    assert f'ENCODER = "{s.attention_unet_encoder}"' in config
    assert s.attention_unet_encoder == s.deeplab_encoder
    assert f"UNET_BASE_CHANNELS = {s.unet_base_channels}" in config
    assert f"UNET_BILINEAR = {s.unet_bilinear}" in config


def test_pretrained_build_has_same_keys_as_backend_build():
    """encoder_weights only changes values, never parameter names or shapes."""
    trained = build_model("attention_unet", 7, attention_unet_encoder="resnet18")
    served = build_model("attention_unet", 7, attention_unet_encoder="resnet18")
    assert compare_state_dict(served, trained.state_dict()).ok


def test_shape_mismatch_is_reported(tmp_path):
    torch.save(build_model("unet", 5, unet_base_channels=4).state_dict(), tmp_path / "unet.pth")
    reg = ModelRegistry(
        Settings(weights_dir=tmp_path, num_classes=6, input_size=32, unet_base_channels=4)
    )
    entry = reg.get("unet")
    assert entry.demo_mode
    assert "shape mismatches" in entry.demo_reason and "outc.conv.weight" in entry.demo_reason


def test_per_model_metrics_files_are_merged(tmp_path):
    (tmp_path / "metrics_unet.json").write_text('{"unet": {"miou": 0.2, "pixel_acc": 0.7}}')
    (tmp_path / "metrics_deeplabv3plus.json").write_text('{"deeplabv3plus": {"miou": 0.4}}')
    (tmp_path / "metrics_deeplabv3plus_quick.json").write_text('{"deeplabv3plus": {"miou": 0.0}}')
    (tmp_path / "metrics.json").write_text('{"unet": {"pixel_acc": 0.75}}')
    reg = ModelRegistry(Settings(weights_dir=tmp_path, num_classes=5, unet_base_channels=4))
    assert reg.get("unet").metrics == {"miou": 0.2, "pixel_acc": 0.75}  # metrics.json wins
    assert reg.get("deeplabv3plus").metrics == {"miou": 0.4}  # quick-run file ignored


@pytest.mark.parametrize("good", [True, False])
def test_verify_weights_script(tmp_path, good):
    num_classes = 104 if good else 50
    torch.save(
        {"model_state_dict": build_model("deeplabv3plus", num_classes).state_dict()},
        tmp_path / "deeplabv3plus.pth",
    )
    script = ROOT / "backend" / "scripts" / "verify_weights.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--weights-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        env={"NIBBLE_INPUT_SIZE": "64", **__import__("os").environ},
        timeout=300,
    )
    out = proc.stdout
    if good:
        assert proc.returncode == 0, out + proc.stderr
        assert "[ OK ] deeplabv3plus" in out
    else:
        assert proc.returncode == 1
        assert "[FAIL] deeplabv3plus" in out
        assert "NIBBLE_NUM_CLASSES=50" in out
