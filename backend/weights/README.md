# Model weights

Train them with [`training/train_nibble.ipynb`](../../training/README.md), then run
`python scripts/verify_weights.py` from `backend/` to check they load.

Put your trained checkpoints here. `.pth`, `.pt` and `.ckpt` files in this folder are git-ignored.

| File                  | Model                                             |
| --------------------- | ------------------------------------------------- |
| `unet.pth`            | Baseline U-Net (trained from scratch)             |
| `attention_unet.pth`  | Attention U-Net on a pretrained encoder           |
| `deeplabv3plus.pth`   | DeepLabV3+ (`segmentation_models_pytorch`)        |
| `metrics.json`        | Evaluation results shown on the Compare page      |

Any model whose file is missing (or does not fit the architecture) runs in **demo mode**. The
API keeps working, and `GET /api/health` tells you why each model is in demo mode.

## Accepted checkpoint formats

All of these load:

```python
torch.save(model.state_dict(), "unet.pth")                         # plain state_dict
torch.save({"epoch": 40, "model_state_dict": model.state_dict(),   # training checkpoint
            "optimizer_state_dict": opt.state_dict()}, "unet.pth")
torch.save(nn.DataParallel(model).state_dict(), "unet.pth")        # "module." prefix is stripped
torch.save(model, "unet.pth")                                      # full pickled model *
```

`state_dict`, `model` and `net` also work as wrapper keys. The `_orig_mod.` prefix left by
`torch.compile` is stripped too.

\* Full pickles need `weights_only=False`. That is allowed while `NIBBLE_TRUST_CHECKPOINTS=true`
(the default). Only load pickles you created yourself.

## The architecture must match

The backend rebuilds each network and then loads your weights strictly. If you trained with
different settings, change these env vars (see the main README):

| Env var                          | Default    | Meaning                                         |
| -------------------------------- | ---------- | ----------------------------------------------- |
| `NIBBLE_NUM_CLASSES`             | `104`      | FoodSeg103 = 103 foods + background            |
| `NIBBLE_INPUT_SIZE`              | `256`      | Square training resolution                      |
| `NIBBLE_DEEPLAB_INPUT_SIZE` (and `_UNET_`, `_ATTENTION_UNET_`) | unset | Per-model training resolution, overrides `NIBBLE_INPUT_SIZE` |
| `NIBBLE_UNET_BASE_CHANNELS`      | `64`       | Width of the first U-Net block                  |
| `NIBBLE_UNET_BILINEAR`           | `false`    | Bilinear upsampling instead of transposed conv  |
| `NIBBLE_ATTENTION_UNET_ENCODER`  | `resnet34` | Any `segmentation_models_pytorch` encoder name  |
| `NIBBLE_DEEPLAB_ENCODER`         | `resnet34` | Any `segmentation_models_pytorch` encoder name  |

* **U-Net** uses the `milesial/Pytorch-UNet` layer names (`inc`, `down1..4`, `up1..4`, `outc`).
* **Attention U-Net** is defined in `app/ml/architectures.py` (`AttentionUNet`): `encoder`,
  `decoder.{0..4}` (each with `attention`, `conv1`, `conv2`) and `segmentation_head`. If you
  trained your own attention model with a different layout, either copy your class into
  `architectures.py` or save the full model with `torch.save(model, ...)`.
* **DeepLabV3+** is `smp.DeepLabV3Plus(encoder_name=..., classes=NIBBLE_NUM_CLASSES)`.

If the weights don't fit, the startup log (and `/api/health`) lists example missing and
unexpected keys.

Models expect RGB input normalised with ImageNet mean and std and resized to
`NIBBLE_INPUT_SIZE`. Class ids must follow FoodSeg103 `category_id.txt` (0 = background).

## metrics.json

The training notebook writes `metrics_<model>.json`. Drop those files here and the backend
merges them (values in `metrics.json` win). Or copy `metrics.example.json` to `metrics.json` and fill in your test-set numbers. mIoU and
pixel accuracy are fractions (0 to 1). `avg_inference_ms` is optional: the Compare page also
shows the live average measured by the server.

```json
{
  "unet":           { "miou": 0.281, "pixel_acc": 0.742, "avg_inference_ms": 95 },
  "attention_unet": { "miou": 0.364, "pixel_acc": 0.801, "avg_inference_ms": 120 },
  "deeplabv3plus":  { "miou": 0.402, "pixel_acc": 0.823, "avg_inference_ms": 140 }
}
```
