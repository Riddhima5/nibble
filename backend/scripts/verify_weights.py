"""Check that the checkpoints in backend/weights load into Nibble's models.

Usage (from the backend folder, with the virtualenv active):

    python scripts/verify_weights.py               # checks weights/ with current settings
    python scripts/verify_weights.py --weights-dir path/to/folder

It uses the same settings (NIBBLE_* env vars / backend/.env) and the same loading code as the
server, so "OK" here means the server will load the model instead of falling back to demo
mode. Exit code 0 = every file present is OK, 1 = at least one problem.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

import torch  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.ml.architectures import MODEL_KEYS, build_model, count_params  # noqa: E402
from app.ml.registry import compare_state_dict, extract_state_dict, load_checkpoint  # noqa: E402

HEAD_KEYS = {
    "unet": "outc.conv.weight",
    "attention_unet": "segmentation_head.weight",
    "deeplabv3plus": "segmentation_head.0.weight",
}


def hint_for(key: str, state: dict[str, torch.Tensor], settings: Settings) -> list[str]:
    """Turn common mismatches into concrete env-var suggestions."""
    hints = []
    head = state.get(HEAD_KEYS[key])
    if head is not None and head.shape[0] != settings.num_classes:
        hints.append(
            f"checkpoint predicts {head.shape[0]} classes -> set NIBBLE_NUM_CLASSES={head.shape[0]}"
        )
    if key == "unet":
        first = state.get("inc.double_conv.0.weight")
        if first is not None and first.shape[0] != settings.unet_base_channels:
            hints.append(f"set NIBBLE_UNET_BASE_CHANNELS={first.shape[0]}")
        has_transpose = "up1.up.weight" in state
        if has_transpose == settings.unet_bilinear:
            hints.append(f"set NIBBLE_UNET_BILINEAR={'false' if has_transpose else 'true'}")
    if any(k.startswith("encoder.") for k in state) and key != "unet":
        enc_setting = (
            settings.attention_unet_encoder if key == "attention_unet" else settings.deeplab_encoder
        )
        n_enc = sum(1 for k in state if k.startswith("encoder."))
        hints.append(
            f"encoder has {n_enc} tensors; current setting is '{enc_setting}' "
            f"(NIBBLE_{'ATTENTION_UNET' if key == 'attention_unet' else 'DEEPLAB'}_ENCODER)"
        )
    return hints


def verify_model(key: str, settings: Settings) -> bool | None:
    """Return True (OK), False (problem) or None (file missing -> demo mode)."""
    path = settings.weights_dir / f"{key}.pth"
    if not path.exists():
        print(f"[ -- ] {key:15s} {path.name} not found -> this model will run in demo mode")
        return None

    try:
        state = extract_state_dict(load_checkpoint(path, settings.trust_checkpoints))
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {key:15s} could not read {path.name}: {exc}")
        return False

    model = build_model(
        key,
        settings.num_classes,
        unet_base_channels=settings.unet_base_channels,
        unet_bilinear=settings.unet_bilinear,
        attention_unet_encoder=settings.attention_unet_encoder,
        deeplab_encoder=settings.deeplab_encoder,
    )
    diff = compare_state_dict(model, state)
    if not diff.ok:
        print(f"[FAIL] {key:15s} {path.name} does not match the architecture")
        for k, a, b in diff.shape_mismatches[:10]:
            print(f"         shape   {k}: checkpoint {a} vs model {b}")
        for k in diff.missing[:10]:
            print(f"         missing {k}")
        for k in diff.unexpected[:10]:
            print(f"         extra   {k}")
        total = len(diff.shape_mismatches) + len(diff.missing) + len(diff.unexpected)
        if total > 30:
            print(f"         ... {total} problems in total")
        for h in hint_for(key, state, settings):
            print(f"         hint: {h}")
        return False

    model.load_state_dict(state, strict=True)
    model.eval()
    size = settings.input_size_for(key)
    with torch.inference_mode():
        out = model(torch.zeros(1, 3, size, size))
    if tuple(out.shape) != (1, settings.num_classes, size, size):
        print(f"[FAIL] {key:15s} forward pass gave {tuple(out.shape)}")
        return False
    if not torch.isfinite(out).all():
        print(f"[FAIL] {key:15s} forward pass produced NaN/inf - the weights are corrupt")
        return False
    print(
        f"[ OK ] {key:15s} {path.name}: {count_params(model) / 1e6:.1f}M params, "
        f"output {tuple(out.shape)}"
    )
    return True


def verify_metrics(weights_dir: Path) -> bool:
    ok = True
    files = sorted(weights_dir.glob("metrics_*.json")) + [weights_dir / "metrics.json"]
    found = [f for f in files if f.exists()]
    if not found:
        print("[ -- ] metrics.json / metrics_<model>.json not found (Compare page shows '—')")
        return True
    for f in found:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"[FAIL] {f.name}: invalid JSON ({exc})")
            ok = False
            continue
        for key, vals in data.items():
            if key not in MODEL_KEYS or not isinstance(vals, dict):
                print(f"[WARN] {f.name}: unexpected entry '{key}' (ignored by the backend)")
                continue
            bad = [
                m
                for m in ("miou", "pixel_acc")
                if not isinstance(vals.get(m), int | float) or not 0 <= vals[m] <= 1
            ]
            if bad:
                print(f"[WARN] {f.name}: {key} has missing or out-of-range {bad} (expect 0-1)")
            else:
                print(
                    f"[ OK ] {f.name}: {key} mIoU={vals['miou']:.3f} "
                    f"pixel_acc={vals['pixel_acc']:.3f}"
                )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights-dir", type=Path, default=None)
    args = parser.parse_args()
    settings = Settings(**({"weights_dir": args.weights_dir} if args.weights_dir else {}))

    print(f"Weights dir : {settings.weights_dir}")
    print(
        f"Settings    : NIBBLE_NUM_CLASSES={settings.num_classes} "
        f"NIBBLE_INPUT_SIZE={settings.input_size} "
        f"(per model: unet {settings.input_size_for('unet')}, "
        f"attention_unet {settings.input_size_for('attention_unet')}, "
        f"deeplabv3plus {settings.input_size_for('deeplabv3plus')}) "
        f"NIBBLE_UNET_BASE_CHANNELS={settings.unet_base_channels} "
        f"NIBBLE_UNET_BILINEAR={str(settings.unet_bilinear).lower()} "
        f"NIBBLE_ATTENTION_UNET_ENCODER={settings.attention_unet_encoder} "
        f"NIBBLE_DEEPLAB_ENCODER={settings.deeplab_encoder}\n"
    )
    results = [verify_model(k, settings) for k in MODEL_KEYS]
    metrics_ok = verify_metrics(settings.weights_dir)

    failed = [k for k, r in zip(MODEL_KEYS, results, strict=True) if r is False]
    loaded = [k for k, r in zip(MODEL_KEYS, results, strict=True) if r is True]
    print()
    if failed:
        print(f"Problems with: {', '.join(failed)}. These would fall back to demo mode.")
    else:
        print(f"All present weights are OK ({len(loaded)}/3 trained models will load).")
    return 1 if failed or not metrics_ok else 0


if __name__ == "__main__":
    sys.exit(main())
